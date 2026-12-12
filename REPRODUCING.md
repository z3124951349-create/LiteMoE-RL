# Reproducing the benchmarks · 实验复现

[Document holdout, multi-turn tool training, action credit and option order](TRAINING_STUDY.md#run) · [新实验复现与离线复核](TRAINING_STUDY.md#run)

Run commands from the repository root in Bash. Use a fresh environment and an allocation of your own. The examples write to `outputs/`, keeping the published [results](results/) intact. Use a new output path for each repeat.

请在仓库根目录使用 Bash 执行命令，并按实际分配的 GPU 设置可见设备。示例将新结果保存到 `outputs/`，保留仓库中的[原始记录](results/)。多次实验请分别指定输出路径。

## 1. Verify the saved numbers on CPU · 在 CPU 上核对结果

After the [quick start](README.md#quick-start), count the [DDP model](configs/pretrain_moe_135m_a100.yaml) on PyTorch's meta device without allocating weight storage. The model has **379,958,016 total parameters**. This counts all experts and counts the tied embedding and LM head once. The legacy `135m` in the filename is retained for compatibility. It is not an active parameter count.

先完成[环境安装](README_zh.md#快速运行)。下方代码用 meta 设备构造模型，无需为权重分配实存。**总参数量为 379,958,016（约 380M）**，包含所有专家，输入嵌入与输出头的共享权重只计一次。配置文件名中的 `135m` 为兼容旧命令保留，请勿将其用作激活参数量。以下步骤也会根据答对题数复算四组实验的末步准确率。

```bash
python - <<'PY'
import json
from pathlib import Path

import torch

from litemoe_rl.models import MoECausalLM, MoEConfig

cfg = MoEConfig.from_yaml("configs/pretrain_moe_135m_a100.yaml")
with torch.device("meta"):
    model = MoECausalLM(cfg)
count = sum(p.numel() for p in model.parameters())
ddp = json.loads(Path("results/a100_ddp_4gpu_ablation.json").read_text())
assert count == ddp["aux_loss_free"]["total_params"] == 379_958_016
run = json.loads(Path("results/qwen35_35b_gsm8k_ablation.json").read_text())
for arm in run["ablation_arms"]:
    final = arm["eval_trajectory"][-1]
    rate = round(100 * final["exact_hits"] / final["num_eval"], 2)
    assert rate == arm["final_pass_at_1"]
    print(arm["arm"], final["exact_hits"], final["num_eval"], rate)
print(f"{count:,} parameters")
PY
```

## 2. GPU environment · GPU 环境

The recorded kernel run used NVIDIA A100-SXM4-80GB and PyTorch 2.10.0+cu128. Install the CUDA build of PyTorch in a separate Python environment first. The commands below use the versions found in the benchmark environment at verification time. The original run did not capture a full dependency lockfile.

算子记录为 A100-SXM4-80GB、PyTorch 2.10.0+cu128。请先在独立环境安装相应 CUDA 版 PyTorch。下面列出核对服务器环境时可见的依赖版本，原始实验没有保存完整的环境锁文件。确认能读取 GSM8K 的训练集和 1,319 道测试题。

```bash
python -m pip install -e ".[dev]"
python -m pip install "transformers==5.8.1" "datasets==4.8.4" "accelerate==1.13.0"
python - <<'PY'
import torch
from datasets import load_dataset

assert torch.cuda.is_available() and hasattr(torch, "_grouped_mm")
print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.device_count())
dataset = load_dataset("openai/gsm8k", "main")
print(len(dataset["train"]), len(dataset["test"]))
assert len(dataset["test"]) == 1319
PY
```

## 3. Kernel and pretraining runs · 算子和预训练实验

The [benchmark script](scripts/benchmark_a100_systems.py) measures the SwiGLU expert block on one GPU. It compares a Python expert loop with Grouped GEMM over 15 timed iterations after warm-up. The 28.71× figure applies to forward plus backward with 256 experts, BF16, 2,048 tokens and Top-8 routing. It does not measure end-to-end training throughput.

[算子记录](results/a100_grouped_gemm_benchmark.json)中的 28.71 倍针对单卡 256 专家、BF16、2,048 tokens、Top-8 下的专家计算前反向耗时。基准在预热后计时 15 轮，对照为逐专家 Python 循环。端到端预训练吞吐见下方独立的分布式实验。

```bash
mkdir -p outputs
python scripts/benchmark_a100_systems.py --mode kernel \
  --output outputs/a100_grouped_gemm_benchmark.json

for n in 1 2
do
  torchrun --standalone --nproc_per_node="$n" scripts/benchmark_a100_systems.py \
    --mode ddp --steps 30 --micro-batch-size 8 --seq-len 1024 \
    --output "outputs/a100_ddp_${n}gpu.json"
done

torchrun --standalone --nproc_per_node=4 scripts/benchmark_a100_systems.py \
  --mode ddp_ablation --steps 100 --micro-batch-size 8 --seq-len 1024 \
  --output outputs/a100_ddp_4gpu_ablation.json
```

Compare [one GPU](results/a100_ddp_1gpu.json), [two GPUs](results/a100_ddp_2gpu.json) and [four GPUs](results/a100_ddp_4gpu_ablation.json). The first two runs time 30 steps each. The four-GPU run times 100 steps per configuration with and without synchronized routing bias. All runs exclude three warm-up steps. The input uses hashed byte pairs from GSM8K training text. The current script stops on a dataset error. Archived logs lack a source field and cannot rule out the previous synthetic fallback.

单卡和双卡各计时 30 步，四卡在启用和关闭跨卡路由偏置两种设置下各计时 100 步，均排除 3 步预热。每卡每步 8 条、每条 1,024 tokens。脚本将 GSM8K 训练文本的相邻字节对映射为 token。当前脚本在加载失败时停止。旧日志没有数据来源字段，无法仅凭日志排除当时使用合成文本的可能。

## 4. Qwen3.5-35B-A3B on GSM8K · 强化学习后训练

The [archived source](https://github.com/z3124951349-create/LiteMoE-RL/tree/217d4041e9e3bd559de244d5bb9a07adca6168e1) used old-policy rescoring (R2), BF16 atomic reduction and placeholder zeros for skipped rounds. For the original protocol use that revision and omit the reduction option. Current code uses a shifted predictor mask, all configured EOS IDs, explicit update counts and ordered FP32 reduction. The old-policy log-probability in this four-arm script remains an untruncated rescore of top-p samples. For probabilities recorded at sampling time see section 5.

历史版本在旧策略重算阶段采集路由（R2），使用 BF16 原子累加，零方差跳过轮以零填充。若复现历史协议，使用上方旧版本并省略累加方式参数。当前脚本对齐了预测位置、多个终止符和更新次数，默认按固定顺序用 FP32 求和。四组老协议仍用未截断分布重算 top-p 样本的旧策略概率。第 5 节直接使用生成时的分数。

Replace `MODEL_PATH` with the local checkpoint directory. The [four-arm script](scripts/run_qwen35_gsm8k_ablation.py) runs as **one process** with `device_map="auto"`. The recorded run exposed six A100 GPUs. This is the visible device count. The summary does not record per-GPU utilization. If both data and model are cached, set `HF_DATASETS_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for the offline launch used in the experiment.

将 `MODEL_PATH` 替换为本地模型目录。原始运行用单进程自动分配模型，进程可见 6 张 A100，未记录逐卡利用率。此处无需 torchrun。已缓存数据与模型时可按原运行方式启用离线模式。注意显式传入学习率和轮次，脚本默认值与本次实验不同。

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
mkdir -p outputs
python scripts/run_qwen35_gsm8k_ablation.py \
  --model-path "$MODEL_PATH" --num-eval 1319 --eval-batch-size 64 --eval-every 6 \
  --rl-steps 12 --prompts-per-step 4 --group-size 4 --ppo-epochs 4 \
  --lr 1.5e-4 --upper-layers 16 --lora-rank 16 --reduction ordered_fp32 \
  --output outputs/qwen35_35b_gsm8k_ablation.json
```

- **Training.** Seed 42, 12 rounds per arm, 4 training prompts per round and 4 completions per prompt. Sample at temperature 0.8 and top-p 0.95 with up to 128 new tokens. Train rank-16 LoRA adapters and routers in the last 16 MoE layers. Each retained round runs four optimizer steps. In the anchored run 7 of 12 rounds retained groups, giving 28 updates.
- **训练。** 随机种子 42。每组 12 轮，每轮从训练集取 4 个问题，各采样 4 条回答。温度 0.8，top-p 0.95，最多生成 128 个 token。仅训练最后 16 个 MoE 层的路由器和秩为 16 的 LoRA。整轮无有效组时跳过优化。带 KL 约束的方案有 7 轮保留样本，共执行 28 次参数更新。
- **Evaluation.** Greedy decoding on the held-out test split at rounds 0, 6 and 12. Numeric matching accepts a `####` answer, a boxed number or the last number. Strict scoring also requires the `####` format. The [saved JSON](results/qwen35_35b_gsm8k_ablation.json) contains aggregate metrics and paired win counts, not model weights or individual predictions.
- **评测。** 第 0、6、12 轮在完整测试集贪心解码。普通匹配依次尝试 `####` 后的数字、方框内数字和最后一个数字。严格匹配还要求 `####` 标记。末轮命中 1,155/1,319，数值匹配率 87.57%，严格匹配率 85.44%。JSON 保存汇总指标和配对胜负数，未保存权重或逐题预测。
- **Interpretation.** The anchored arm changes both router KL weight (0 to 0.10) and router learning-rate multiplier (1.5 to 0.05). The difference from replay alone cannot be attributed to KL in isolation. Replay fixes the selected indices by design. Its zero flip rate is a property of the replay rule.
- **结果解读。** 从无约束回放到带约束回放时，路由 KL 权重从 0 改为 0.10，路由器学习率倍率也从 1.5 改为 0.05。两组差距反映组合配置的效果。回放模式直接复用索引，翻转率为零由该规则决定。


<a id="routing"></a>

## 5. Routing study · 复算及重跑新实验

From a CPU checkout, regenerate [the historical audit](results/qwen35_35b_update_audit.json) and [the study summary](results/study_summary.json). The second command uses only Python's standard library.

在 CPU 上核对统计口径。第二条命令只依赖 Python 标准库，直接读取仓库中的各组实测记录。

```bash
python scripts/audit_ablation.py results/qwen35_35b_gsm8k_ablation.json
python scripts/summarize_studies.py
```

The runs below used **two allocated A100 80 GB cards** visible to each command, with the versions in section 2. Run sequentially with a fresh output directory. The Qwen scripts shard one process over the visible devices. The DDP script launches one process per GPU. Set `MODEL_PATH` as in section 4. See [ROUTING.md](ROUTING.md) for measurement details.

每条命令在两张已分配的 A100 80 GB 上运行。按第 2 节准备环境和第 4 节设置模型路径。依次执行，避免不同命令争用同一组卡。Qwen 使用单进程模型分片，DDP 每卡一个进程。

```bash
set -eu
mkdir -p outputs/study
for seed in 42 43 44
do
  torchrun --standalone --nproc_per_node=2 scripts/benchmark_a100_systems.py \
    --mode ddp_ablation --steps 1000 --seed "$seed" --micro-batch-size 8 --seq-len 1024 \
    --output "outputs/study/ddp_2gpu_1000_seed${seed}.json"
done
python scripts/study_expert_reduction.py --model-path "$MODEL_PATH" \
  --batches 4 --batch-size 8 --repeats 3 --output outputs/study/reduction.json
for mode in atomic_bf16 ordered_fp32
do
  python scripts/run_qwen_route_study.py --model-path "$MODEL_PATH" \
    --reduction "$mode" --seeds 42 43 44 --prompts 4 --group-size 4 --epochs 4 \
    --output "outputs/study/qwen_routes_${mode}.json"
done
python scripts/run_qwen_route_study.py --model-path "$MODEL_PATH" \
  --reduction ordered_fp32 --seeds 45 46 47 --disjoint --row-offset 4 \
  --output outputs/study/qwen_routes_disjoint.json
python scripts/summarize_studies.py --results outputs/study --output outputs/study/summary.json
```

The JSON reports contain aggregate measurements, generation hashes and seed metadata. Model weights and generated texts are excluded. Atomic operations, sampling, library versions and GPU placement can affect exact replay across runs. The first atomic pilot predates the explicit reduction field. Its path was the original BF16 `index_add_`. The later runs also skip unused weight gradients for frozen experts.

记录保留汇总指标、生成 token 哈希和实验种子。仓库未包含模型权重或回答原文。原子操作、随机采样、依赖版本和 GPU 分片均可能影响复现。第一份原子累加实验记录生成时还没有单独的累加方式字段，当时使用原始 BF16 `index_add_`。后续版本跳过了冻结专家不需要的权重梯度计算。


<a id="continuous"></a>

## 6. Continuous R3 and checkpoint reload · 连续训练与独立复验

The [continuous trainer](scripts/train_qwen_r3.py) keeps its AdamW state and updates the same adapters and routers across rounds. It always reads from the training split for updates. Initial and final evaluation use the same first N test questions in greedy mode with free routing. The optional checkpoint contains only trainable parameters. Optimizer and RNG state are excluded, so this file supports inference and evaluation only.

训练只使用训练集，评测固定测试集前 N 题，关闭路由回放并贪心生成。保存文件仅包含可训练的 LoRA 和路由器参数，独立进程加载前校验张量名称、形状、类型与有限性。文件不含优化器和随机数状态，不能用于精确续训。

```bash
mkdir -p outputs/study
python scripts/train_qwen_r3.py --model-path "$MODEL_PATH" --seed 42 \
  --rounds 6 --epochs 4 --num-eval 32 --eval-batch-size 32 \
  --output outputs/study/qwen_r3_continuous.json --save-adapters outputs/study/adapters.pt
python scripts/train_qwen_r3.py --model-path "$MODEL_PATH" \
  --eval-adapters outputs/study/adapters.pt --num-eval 32 --eval-batch-size 32 \
  --output outputs/study/qwen_r3_reload.json
python - <<'PY'
import json
from pathlib import Path

p = Path("outputs/study")
run = json.loads((p / "qwen_r3_continuous.json").read_text())
check = json.loads((p / "qwen_r3_reload.json").read_text())
assert run["test_indices"] == check["test_indices"]
assert run["final_flags"] == check["flags"]
assert run["final"]["strict_hits"] == check["metrics"]["strict_hits"]
print(run["optimizer_steps"], "optimizer steps,", sum(check["flags"]), "correct after reload")
PY
```
