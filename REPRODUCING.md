# Reproducing the benchmarks · 实验复现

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

Compare [one GPU](results/a100_ddp_1gpu.json), [two GPUs](results/a100_ddp_2gpu.json) and [four GPUs](results/a100_ddp_4gpu_ablation.json). The first two runs time 30 steps each. The four-GPU run times 100 steps per configuration with and without synchronized routing bias. All runs exclude three warm-up steps. The input uses hashed byte pairs from GSM8K training text. If dataset loading fails the script falls back to repeated synthetic text, so check data access before comparing results.

单卡和双卡各计时 30 步，四卡在启用和关闭跨卡路由偏置两种设置下各计时 100 步，均排除 3 步预热。每卡每步 8 条、每条 1,024 tokens。脚本将 GSM8K 训练文本的相邻字节对映射为 token。加载失败时会改用重复的合成文本，比较吞吐与损失前请先确认数据可读。

## 4. Qwen3.5-35B-A3B on GSM8K · 强化学习后训练

Replace `MODEL_PATH` with the local checkpoint directory. The [four-arm script](scripts/run_qwen35_gsm8k_ablation.py) runs as **one process** with `device_map="auto"`. The recorded run exposed six A100 GPUs. This is the visible device count. The summary does not record per-GPU utilization. If both data and model are cached, set `HF_DATASETS_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for the offline launch used in the experiment.

将 `MODEL_PATH` 替换为本地模型目录。原始运行用单进程自动分配模型，进程可见 6 张 A100，未记录逐卡利用率。此处无需 torchrun。已缓存数据与模型时可按原运行方式启用离线模式。注意显式传入学习率和轮次，脚本默认值与本次实验不同。

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
mkdir -p outputs
python scripts/run_qwen35_gsm8k_ablation.py \
  --model-path "$MODEL_PATH" --num-eval 1319 --eval-batch-size 64 --eval-every 6 \
  --rl-steps 12 --prompts-per-step 4 --group-size 4 --ppo-epochs 4 \
  --lr 1.5e-4 --upper-layers 16 --lora-rank 16 \
  --output outputs/qwen35_35b_gsm8k_ablation.json
```

- **Training.** Seed 42, 12 rounds per arm, 4 training prompts per round and 4 completions per prompt. Sample at temperature 0.8 and top-p 0.95 with up to 128 new tokens. Train rank-16 LoRA adapters and routers in the last 16 MoE layers. Each retained round runs four optimizer steps. In the anchored run 7 of 12 rounds retained groups, giving 28 updates.
- **训练。** 随机种子 42。每组 12 轮，每轮从训练集取 4 个问题，各采样 4 条回答。温度 0.8，top-p 0.95，最多生成 128 个 token。仅训练最后 16 个 MoE 层的路由器和秩为 16 的 LoRA。整轮无有效组时跳过优化。带 KL 约束的方案有 7 轮保留样本，共执行 28 次参数更新。
- **Evaluation.** Greedy decoding on the held-out test split at rounds 0, 6 and 12. Numeric matching accepts a `####` answer, a boxed number or the last number. Strict scoring also requires the `####` format. The [saved JSON](results/qwen35_35b_gsm8k_ablation.json) contains aggregate metrics and paired win counts, not model weights or individual predictions.
- **评测。** 第 0、6、12 轮在完整测试集贪心解码。普通匹配依次尝试 `####` 后的数字、方框内数字和最后一个数字。严格匹配还要求 `####` 标记。末轮命中 1,155/1,319，数值匹配率 87.57%，严格匹配率 85.44%。JSON 保存汇总指标和配对胜负数，未保存权重或逐题预测。
- **Interpretation.** The anchored arm changes both router KL weight (0 to 0.10) and router learning-rate multiplier (1.5 to 0.05). The difference from replay alone cannot be attributed to KL in isolation. Replay fixes the selected indices by design. Its zero flip rate is a property of the replay rule.
- **结果解读。** 从无约束回放到带约束回放时，路由 KL 权重从 0 改为 0.10，路由器学习率倍率也从 1.5 改为 0.05。两组差距反映组合配置的效果。回放模式直接复用索引，翻转率为零由该规则决定。
