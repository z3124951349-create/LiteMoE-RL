# MoE training quality and multi-turn tool decisions

[中文结论](#cn) · [Protocol and commands](#run) · [Recompute the numbers](scripts/report_training.py)

Two small experiments examine what happens when a training diagnostic improves. A load-balanced MoE can still have worse language-model loss. A policy that reproduces the sampler's probabilities more closely can still make worse decisions. All numbers below are from runs on two A100 80 GB GPUs per job. The two studies use separate models and data.

## 1. Does balanced routing preserve validation quality?

[Loss-Free Balancing](https://arxiv.org/abs/2408.15664) motivates using expert-selection biases. [Megatron-LM #7197](https://github.com/NVIDIA/Megatron-LM/issues/7197) describes an aggregation error when microbatches contain different token counts. Our local implementation tests the denominator issue on uneven batches. At evaluation it sums raw assignments across batches and ranks before normalizing per layer. This experiment has no dependency on Megatron and makes no claim to fix its code.

The [training script](scripts/compare_balance.py) starts a 361,083,648-parameter model from scratch. The first feed-forward block is dense. Each of 11 sparse blocks has 2 shared and 32 routed experts, selecting 4. We use the [existing configuration](configs/pretrain_moe_135m_a100.yaml) with an 8,192-token byte-level BPE fit on training text. The available training text could not fill the original 32,768-token vocabulary. This is a different model size and tokenization from the [earlier systems run](ROUTING.md).

- Data comprise the GSM8K main **training** split only. Deduplicate normalized questions and hash the question before tokenization. 6,736 documents go to training and 737 to validation. The text includes the solution. Do not use these scores as a downstream accuracy metric.
- Each arm reads the same 655,360 input tokens without cycling. Each of 320 updates uses two ranks, two sequences per rank and a width of 512. The validation stream has 221 complete blocks with 112,931 next-token targets. The final short remainder is dropped. Validation freezes the routing bias. Each layer's MaxVio is maximum assignment count divided by mean count minus one.
- Compare no balancing, a local batch auxiliary term with coefficient 0.01, and cross-rank signed bias updates with speed 0.005. The shared Z-loss coefficient is 0.0001. The same seed initializes all three arms. The arm order rotates. We report step 320, with sample SD across seeds 42–44. Validation NLL excludes the regularizers.

| Method | Validation NLL in nats ↓ | MaxVio ↓ | Normalized routing entropy ↑ |
|---|---:|---:|---:|
| No balancing | 4.1690 ± 0.0271 | 3.9427 | 0.7819 |
| Batch auxiliary loss | 4.1593 ± 0.0158 | 0.8923 | 0.9849 |
| Dynamic bias | 4.1625 ± 0.0223 | 0.2580 | 0.9987 |

[Raw measurements](results/balance_quality.json) include every layer and evaluations at steps 80, 160, 240 and 320. Bias minus unbalanced NLL was −0.00138, −0.01424 and −0.00396. The auxiliary term had the lowest mean NLL but lost to no balancing on two seeds. The short, domain-specific run supports a load-balancing effect. It cannot establish a durable quality advantage across pretraining scales.

## 2. Does better replay improve tool decisions?

[OpenRLHF #1477](https://github.com/OpenRLHF/OpenRLHF/issues/1477) reports missing rollout probabilities when a client does not request them. [verl #3960](https://github.com/verl-project/verl/issues/3960) describes tool-call tokenization mismatches. We use a local simulator to test these **failure modes**. The model never contacts a booking service. This is a constrained agent experiment, with no open-ended JSON generation or production traffic.

The [environment](src/litemoe_rl/rl/ticket_env.py) generates three offers, each with a price and number of seats. At least two offers are feasible. A, B and C query one offer. D, E and F book one of them. A correct booking is the lowest-priced feasible choice. Only this outcome earns reward 1. Incorrect bookings and four calls without booking earn 0. Repeated calls are allowed. All six actions remain available on every live turn. A correct guess without a lookup is possible.

**Intervention.** In 192 of the 256 evaluation tasks all prices and seats are hidden. Each of 96 pairs shares an identical prompt and swaps two hidden fares so the correct answer changes. The remaining 64 tasks show the whole table upfront. The test template changes the leading instruction. This measures generalization to fresh tables in a single task family. It does not test an unseen tool schema.

**Trajectory integrity.** The [policy](scripts/train_ticket_agent.py) restricts the LM head to six single-token actions and normalizes over those six options at temperature 1. Each cached forward consumes the previous action and the environment response without re-encoding earlier turns. We keep the original token IDs, chosen log probabilities, positions and 40 layers of Top-8 indices. Only live decision tokens receive loss. Tool observations, prompts and rows after termination remain masked. A missing probability or incompatible shape raises an error. A genuine zero log probability remains valid.

**Training.** Qwen3.5-35B-A3B uses ordered FP32 expert summation and 6,373,376 trainable parameters across rank-16 adapters and routers in the top 8 blocks. SFT uses 640 solver trajectories, 40 steps of 16 and LR 0.00012. The solver checks A, B, C in order for hidden tables and immediately books for visible ones. Both RL arms reload the same SFT weights. Each receives 24 rounds of four tasks, four sampled trajectories per task, two epochs per retained round, LR 0.00003 and router LR multiplier 0.05. The objective uses group-relative standardized rewards, zero-variance filtering, asymmetric clipping [0.80, 1.28] and action-token averaging without a reference KL. No resampling fills skipped rounds.

| Greedy policy | Total | Hidden | Visible | Both answers correct in hidden pair | Visible, no calls |
|---|---:|---:|---:|---:|---:|
| Initial | 115/256 | 86/192 | 29/64 | 16/96 | 0/64 |
| SFT | 152/256 | 128/192 | 24/64 | 48/96 | 64/64 |
| SFT + RL, scoring routes (R2) | 130/256 | 106/192 | 24/64 | 28/96 | 64/64 |
| SFT + RL, generation routes (R3) | 130/256 | 106/192 | 24/64 | 28/96 | 64/64 |

[Raw trajectories and training logs](results/ticket.json) give a **14.45 percentage point gain after SFT** and an **8.59 point drop after either RL arm** relative to SFT. For SFT versus initial, 87 mistakes became correct and 50 correct decisions became mistakes. A 4,000-draw paired bootstrap over table pairs, stratified by visibility, gives a 95% interval of +6.25 to +22.66 points. It accounts for table sampling only. There is one training seed. RL hurts mainly on price comparisons. Relative to SFT, R3 incurred 18 extra expensive bookings and four more bookings with too few seats.

| Training stream | Retained groups / 96 | Optimizer steps | Mean action slot mismatch | R2 log-probability MAE | R3 log-probability MAE |
|---|---:|---:|---:|---:|---:|
| R2 | 30 | 40 | 8.09% | 0.05635 | 0.00942 |
| R3 | 31 | 38 | 8.15% | 0.06417 | 0.00952 |

Both scoring methods use identical sampled actions **within** each round before updating. The MAEs in nats average each round equally, including skipped rounds. On-policy samples and update counts diverge across arms. The two RL policies have equal task totals but different answers. Neither policy beats SFT here.

## 3. Interventions and failure analysis

**Does the agent read the observation?** A [fresh process](scripts/probe_ticket_feedback.py) reloaded SFT, R2 and R3 states and reproduced all 256 greedy action strings per checkpoint. Redacting prices and capacities in tool responses leaves queried IDs and the prompt intact. It changes the input distribution, so it is a diagnostic intervention. SFT hidden successes fell from 128 to 65 and solved hidden pairs from 48 to 0. Both RL arms fell from 106 to 65 hidden successes. All 64 visible trajectories per policy remained unchanged. [Intervention data](results/ticket_feedback.json)

**What if the executor silently writes zeros?** On 64 additional simulated tasks, keep the policy fixed and compute the sampled-action ratio against its own log probabilities. Every ratio is 1. Replacing the old log probability with zero puts 32/208 SFT actions, 16/211 R2 actions and 16/211 R3 actions outside [0.80, 1.28]. This controlled fault injection measures the bookkeeping error on our categorical policy. It is not a benchmark of a deployed OpenRLHF server.

**Which actions get credit?** After the first evaluation, [a follow-up](scripts/compare_credit.py) trained from the same SFT tensors on the same prompt schedule with R3. Only the final action received policy loss, keeping the original active-action denominator. The final action is a booking or the query exhausting the budget. The initial sampled batch hash matched. Subsequent samples could differ. The 36 updates used 124 credited actions. On a fresh set of 256 tasks (seed 5505), SFT, R2, R3 and terminal credit scored 167, 129, 130 and 133 respectively. The last three gains over R3 all came from choosing a cheaper valid offer. The paired bootstrap interval for the change is 0.00 to +2.73 points. This change alone did not recover SFT performance. [Follow-up data](results/ticket_credit.json)

**Position bias.** On the first split, SFT chose slot A in 82/192 hidden tasks and R3 chose A in 147/192. Only 65 had A as the correct answer. [Prior work](https://aclanthology.org/2024.findings-naacl.130/) examines sensitivity to option order. We tested a separate [rotation intervention](scripts/compare_order.py). Group each underlying table with all three cyclic labelings and repeat one labeling, rotating the duplicate across groups. The four outcomes now share a relative advantage baseline across equivalent decisions with different labels. This is a heuristic extension to same-prompt grouping. No additional trajectories are used. The training seed, solver demonstrations, SFT checkpoint, RL optimizer, horizon and number of sampled groups stay fixed. The number of non-constant groups and optimizer steps may change.

The evaluation uses a new 128-task split with all three orderings per task. The three views of each task are correlated. We check for overlap with earlier splits even after reordering complete offers, map booked slots back to the original identities and bootstrap over counterfactual pairs including all six related evaluations. Choosing the same offer under each rotation need not mean it was correct.

| Policy | Correct across 384 views | Correct on all 3 views / 128 | Hidden choices A / B / C | Updates after SFT |
|---|---:|---:|---:|---:|
| SFT | 240 | 36 | 129 / 113 / 46 | 0 |
| Standard R3 | 182 | 10 | 225 / 36 / 27 | 38 |
| Rotated groups, equal sampling budget | 232 | 28 | 134 / 116 / 38 | 48 |
| Rotated groups, equal update count | 216 | 20 | 181 / 77 / 30 | 38 |

The [equal sampling run](results/ticket_order.json) retained 59/96 groups, compared with 31/96 for ordinary R3. Its gain was +13.02 percentage points over R3 (paired table bootstrap 95% interval +8.85 to +17.19). It was 2.08 points below SFT. The [matched-update sensitivity check](results/ticket_matched.json) repeated training from SFT and stopped at update 38, after 20 sampling rounds. It gained +8.85 points over R3 (+5.73 to +11.98). Only 8 of its 20 trajectory hashes matched the corresponding rounds of the longer run. This is an independent rerun, not a snapshot at step 38. The budgets control different factors. The intervals do not reflect training randomness. These are exploratory checks on one generated task family with a fixed training seed.

<a id="cn"></a>

## 实验结论与适用边界

**基模。** 用 GSM8K 训练集内的独立文档做验证，按实际预测 token 数计算负对数似然。对 361M 参数模型，动态偏置在三个种子下都降低了验证集负载偏差，平均 MaxVio 从 3.943 降至 0.258。平均验证损失从 4.169 降至 4.163。辅助损失组均值最低，但只有一个种子的验证损失优于无均衡组。单一领域、短预算实验不足以证明大规模预训练质量提升。

**多轮后训练。** 模型最多进行四次操作，在三个查询动作与三个预订动作中选择。第一批 256 题上，基座、SFT、R2 强化学习、R3 强化学习分别答对 115、152、130、130 题。SFT 学会了在已知信息时跳过查询，但该子集的成功数从 29/64 降至 24/64。遮蔽工具返回的价格和余票后，SFT 在隐藏信息题上的成绩从 128/192 降至 65/192。这个对照反映模型依赖工具返回信息。动作词表受限，尚未验证自然语言工具选择或开放式函数参数生成。

**失败分析。** 在 R3 训练流中，对同一批动作比较两种回放，生成时回放把动作对数概率平均绝对误差从 0.06417 降至 0.00952，但整组任务成功数没有超过 R2。将终局奖励仅分给最后一步，在第二批题上从 130/256 变为 133/256，低于同批 SFT 的 167/256。第一批隐藏题中，第一项实际只在 65/192 题中最优，普通 R3 却选了 147 次。由此设计了轮换训练。

**位置偏好。** 同一报价表轮换三种排列，价格与座位始终一起移动，再重复其中一种排列，让每个任务仍有四条采样轨迹。按环境中的真实报价和余票计算终局正确性，不提供最优选项提示。在第三批 128 道新任务的 384 次评估上，普通 R3 答对 182 次，轮换训练答对 232 次，SFT 答对 240 次。三种排列都能答对的任务分别为 10、28 和 36 道。另从同一 SFT 权重独立重跑，固定在 38 次更新时，轮换组答对 216 次。重跑前 20 轮中有 8 轮的轨迹哈希与完整训练一致。轮换训练缓解了位置偏好，SFT 仍是这个对照里表现最好的配置。全部后训练观察仅来自一个训练种子，后续对照是在观察到第一批结果后设计的。

<a id="run"></a>

## Reproducing and auditing

Use [the GPU environment](REPRODUCING.md) with tokenizers 0.22.2. Run from the project root after installing the package. On CPU, the following commands audit the bundled JSON without loading a model. They replay all decision strings against the simulator, check denominators and regenerate paired comparisons.

```bash
python scripts/report_training.py
python -m pytest -q
```

For GPU reruns, expose two allocated A100 80 GB cards and set `MODEL_PATH` to the local Qwen3.5-35B-A3B checkpoint. Use a fresh output directory. The agent scripts use a single process with balanced sharding. The comparison scripts require the original local adapter files. Only aggregate measurements and synthetic action strings are published.

```bash
set -eu
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p outputs/study2
torchrun --standalone --nproc_per_node=2 scripts/compare_balance.py \
  --steps 320 --interval 80 --vocab 8192 --batch 2 --width 512 --seeds 42 43 44 \
  --output outputs/study2/balance_quality.json
python scripts/train_ticket_agent.py --model-path "$MODEL_PATH" \
  --output outputs/study2/ticket.json --save-dir outputs/study2/adapters
python scripts/probe_ticket_feedback.py --model-path "$MODEL_PATH" --run outputs/study2/ticket.json \
  --save-dir outputs/study2/adapters --output outputs/study2/ticket_feedback.json
python scripts/compare_credit.py --model-path "$MODEL_PATH" --run outputs/study2/ticket.json \
  --save-dir outputs/study2/adapters --output outputs/study2/ticket_credit.json \
  --save-terminal outputs/study2/adapters/terminal.pt
python scripts/compare_order.py --model-path "$MODEL_PATH" --run outputs/study2/ticket.json \
  --save-dir outputs/study2/adapters --output outputs/study2/ticket_order.json \
  --save-rotated outputs/study2/adapters/rotated.pt
python scripts/match_updates.py --model-path "$MODEL_PATH" --run outputs/study2/ticket.json \
  --order outputs/study2/ticket_order.json --save-dir outputs/study2/adapters \
  --output outputs/study2/ticket_matched.json
python scripts/report_training.py --results outputs/study2 --output outputs/study2/report.json
```

The [summary](results/training_report.json) uses the saved runs. Reproduction depends on the dataset revision, checkpoint, package versions, device placement and sampling. The group-relative updates here implement a limited subset of GRPO/DAPO mechanics. They do not include a critic, external reward model, or a dynamic replacement queue for skipped groups.
