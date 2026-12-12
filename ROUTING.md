# Router replay and numerical stability · 路由回放与数值稳定性

[Reproduce the studies](REPRODUCING.md#routing) · [Rebuild the summary](scripts/summarize_studies.py) · [Machine-readable results](results/study_summary.json)

同一模型在重复前向、带缓存生成、参数更新后三种情况下都可能改变专家选择。下列实验先固定输入和权重，单独检查专家输出的求和方式。再比较生成时采集和整段重算的路由。最后关闭强制回放，观察更新后的自然路由。

Three measurements separate repeated-forward noise, cached generation versus rescoring, and changes after an optimizer step. The Qwen runs used two A100 80 GB GPUs, PyTorch 2.10.0+cu128, Transformers 5.8.1 and Qwen3.5-35B-A3B in BF16. All 40 MoE layers route each token to 8 of 256 experts.

## 1. Repeated forward passes · 固定输入和权重

For each prediction position and layer, the slot difference is `1 − |A ∩ B| / 8`. Reordering the same eight experts gives zero. We average over valid positions and layers. A 4% slot difference can involve more than 4% of tokens.

[The experiment](scripts/study_expert_reduction.py) takes the first 32 GSM8K training questions and their reference answers, split into four batches of eight. Within each batch and method we compare three passes with that method's first pass, in evaluation mode without gradients or KV cache. Each comparison has equal weight. The four methods share the same grouped expert projections and BF16 products.

| Accumulation | Comparisons with a change | Mean slot difference | Max absolute token log-probability change (nats) |
|---|---:|---:|---:|
| BF16 atomic | 12 / 12 | 4.2665% | 2.3496 |
| FP32 atomic | 2 / 12 | 0.0955% | 0.5811 |
| BF16 ordered | 0 / 12 | 0.0000% | 0.0000 |
| FP32 ordered | 0 / 12 | 0.0000% | 0.0000 |

With BF16 atomic accumulation the first change always appeared at layer 1 (zero-based), after the first expert reduction. In [the ordered path](src/litemoe_rl/models/grouped_gemm.py), the inverse permutation restores each expert output to its unique token and slot. A fixed slot reduction avoids concurrent additions to the same BF16 destination. The FP32 path casts back to BF16 after summation. This costs temporary storage for the reordered slots. [Forward timing](results/reduction.json) excludes trace transfer and uses one output logit position. These short timings on shared hardware are descriptive.

这里的 4.27% 指 Top-8 专家集合中被替换的席位比例，专家顺序交换不计为变化。使用 FP32 原子累加仍有 2 次出现变化。固定顺序的两组在当前测试中均未观察到变化。该结果只覆盖当前硬件、输入和前向路径，无法推出跨设备或反向传播完全确定。

## 2. Cached generation versus rescoring · 生成时采集与整段重算

- **R2** records the experts during a teacher-forced forward pass on the sampled sequence.
- **R3** records the original gate outputs during cached generation. With padded prompt width P and generated width C, the hook requires one prefill of width P followed by C−1 calls of width one per layer. Each trace has shape `[batch, P+C−1, 8]`. The first action uses position P−1. The first EOS counts as an action and later padding is excluded. Beam search and speculative decoding are outside this contract.
- **Reference for the errors** is the selected token's actual log probability from the generation scores. Temperature is 0.8, top-p is 1 and top-k filtering is off. The scoring pass uses FP32 temperature division. Each run uses four prompts, four completions per prompt and at most 128 generated tokens. All valid actions contribute before filtering. MAE and p95 are computed per seed and then averaged equally.

| Study | Training rows (zero-based) | Seeds | Valid actions | R2 vs R3 slots | R2 MAE | R3 MAE | R2 / R3 p95 |
|---|---|---|---:|---:|---:|---:|---:|
| [BF16 atomic](results/qwen_routes_atomic_bf16.json) | 0–3 repeated | 42–44 | 4,212 | 4.425% | 0.00959 | 0.00449 | 0.06529 / 0.02200 |
| [FP32 ordered](results/qwen_routes_ordered_fp32.json) | 0–3 repeated | 42–44 | 4,189 | 4.427% | 0.00966 | 0.00428 | 0.06262 / 0.02366 |
| [FP32 ordered, new prompts](results/qwen_routes_disjoint.json) | 4–15 in disjoint blocks | 45–47 | 4,798 | 4.638% | 0.00949 | 0.00427 | 0.05419 / 0.02377 |

Within a window, all methods score exactly the same sampled actions. Samples can change across seeds and accumulation methods. In the ordered runs, training mode and gradient tracking caused zero observed slot changes during repeated scoring before updates. Cached generation still chose different experts. R3 reduced the log-probability error but left a residual. The experiment cannot attribute this residual to a specific attention or matrix kernel.

固定顺序消除了本次同输入重复前向的可见差异，带缓存的逐 token 生成与整段重算仍有约 4.4% 至 4.6% 的席位差异。在额外 12 道题上，R3 将采样 token 对数概率的平均绝对误差从 0.00949 降到 0.00427。该指标衡量更新端对采样分布的还原程度，无法据此推断数学答题准确率。

## 3. Paired policy updates · 控制路由学习率和 KL

[Each window](scripts/run_qwen_route_study.py) starts from the same checkpoint and a seed-specific LoRA initialization. Resetting these parameters and the optimizer between arms keeps the prompts, samples, old log probabilities, frozen reference, rewards and masks paired. We compare one free-routing control with eight combinations of R2/R3, router learning-rate multiplier (0.05 or 1.5) and router KL coefficient (0 or 0.10). The base LR is 0.00012, policy KL weight 0.015, clip range [0.80, 1.28] and gradient norm limit 1. Trainable parameters are rank-16 attention adapters and the routers in the final 16 MoE layers.

Only seeds 42 and 44 in the atomic pilot, 42 in the ordered repeat and 46 on new prompts retained any nonconstant reward groups. The remaining windows have no optimizer steps. Each retained window takes four optimizer steps per arm. After the fourth step, **turn off replay** and score all valid actions. The table compares these natural routes to the original R2 scoring routes. Both sides use full-sequence scoring.

| Ordered FP32 configuration | Seed 42 | Seed 46 |
|---|---:|---:|
| Free routing, LR ×0.05 | 1.46% | 1.39% |
| R2, LR ×0.05, KL off | 1.45% | 1.40% |
| R3, LR ×0.05, KL off | 1.46% | 1.37% |
| R3, LR ×0.05, KL 0.10 | 1.45% | 1.37% |
| R3, LR ×1.5, KL off | 10.89% | 11.28% |
| R3, LR ×1.5, KL 0.10 | 10.01% | 9.62% |

Changing router LR produced a larger change in these two windows than adding the KL term. The low-LR arms are close. This sample is too small to rank methods by task accuracy or establish a training advantage for KL. Full results for all nine arms include a second reference against generation-time routes.

固定顺序的六个采样窗口中，只有两个窗口发生了更新。降低路由学习率对更新后自然路由的影响更明显。低学习率下各组接近，现有证据不足以声称 KL 带来独立的准确率增益。原先 1,319 道测试题的结果来自[历史 R2 组合配置](README_zh.md)，不应用作 R3 的成绩。

## 4. DDP load balancing · 跨卡负载均衡

A separate 379,958,016-parameter model ran on two A100s, with 8 sequences of length 1,024 per GPU. Each arm uses the same initialization seed and cyclic hashed byte pairs from GSM8K training text. There are 3 warm-up updates plus 1,000 timed updates (16,384,000 timed input tokens). The synchronized bias uses all-reduced counts. MaxVio measures the maximum expert load divided by the average load minus one, computed locally and then averaged over layers and ranks.

| Seed | No bias | Synchronized bias |
|---|---:|---:|
| [42](results/ddp_2gpu_1000_seed42.json) | 4.4650 | 0.3857 |
| [43](results/ddp_2gpu_1000_seed43.json) | 3.8236 | 0.3885 |
| [44](results/ddp_2gpu_1000_seed44.json) | 3.5419 | 0.4401 |
| Mean ± sample SD | 3.9435 ± 0.4731 | 0.4048 ± 0.0307 |

Each entry averages ten logged measurements from steps 910 through 1,000, spaced ten steps apart. The ratio of the means gives **89.74% lower MaxVio**. The balanced arm ran first in each pair. Timing can include order and shared-host effects. Training loss on repeated text measures fitting of this stream only.

这里取最后十个日志点的平均值，每个种子先单独汇总，再等权平均。两组的变化方向在三个种子下都一致。训练流循环复用数据，不能将训练损失解释为独立验证集的泛化表现。


## 5. Continuous R3 training · 连续更新与重新加载

The [continuous run](results/qwen_r3_continuous.json) retained one optimizer and the same policy across six rounds on training rows 0–23. Each prompt produced four answers. Six of 24 groups had nonconstant rewards, leaving 2,847 action tokens before epoch reuse. Rounds 1, 3, 4 and 5 each took four optimizer steps. Rounds 2 and 6 were skipped. The base learning rate was 0.00012 with a 0.05 router multiplier and a 0.10 router KL weight. All 12,746,752 trainable parameters came from the upper-layer adapters and routers.

| Greedy evaluation on test rows 0–31 | Numeric match | Correct with required format |
|---|---:|---:|
| Initial | 26 / 32 | 24 / 32 |
| After 16 updates | 26 / 32 | 26 / 32 |
| [Fresh process, reloaded weights](results/qwen_r3_reload.json) | 26 / 32 | 26 / 32 |

Test row 12 changed from correct to incorrect and row 19 changed from incorrect to correct. All 32 final correctness flags matched after reloading 88 tensors on a different pair of A100s. The comparison checks the saved policy's decisions at the level of numeric correctness. It does not check identical output text. See [training and reload commands](REPRODUCING.md#continuous).

连续训练复用了同一份权重及优化器状态。6 轮共采样 24 个训练问题、96 条回答，过滤后保留 6 个问题组，在 4 个有效轮次执行 16 次参数更新。训练前后数值判分均为 26/32，一错一对互相抵消。换一对 A100 独立加载 88 个参数张量后，32 道题的对错标记逐一一致。这只能说明检查点可以恢复并通过小样本复验，无法证明准确率提升。
