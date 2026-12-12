# LiteMoE-RL

[![CI](https://github.com/z3124951349-create/LiteMoE-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/z3124951349-create/LiteMoE-RL/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** 是基于 PyTorch 的细粒度混合专家模型训练框架，支持多卡预训练、跨卡负载均衡以及 GRPO / DAPO 后训练。CUDA BF16 路径使用 Grouped GEMM，其他设备可使用逐专家实现。

## 快速运行

在已安装 PyTorch 的 Python 3.11+ 环境中，从仓库根目录执行。以下命令只验证基本训练流程，CPU 环境会跳过 CUDA BF16 测试。

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts
python -m pytest -q
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 2 --batch-size 2 --seq-len 32
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml --warmup-steps 2 --rl-steps 1
```

**[实验复现指南](REPRODUCING.md)** 提供 A100 环境准备、参数量核对、算子基准和 1/2/4 卡 DDP 命令。完整 GSM8K 对照实验使用以下参数。请先按指南安装模型依赖，并替换本地模型路径。

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
mkdir -p outputs
python scripts/run_qwen35_gsm8k_ablation.py \
  --model-path "$MODEL_PATH" --num-eval 1319 --eval-batch-size 64 --eval-every 6 \
  --rl-steps 12 --prompts-per-step 4 --group-size 4 --ppo-epochs 4 \
  --lr 1.5e-4 --upper-layers 16 --lora-rank 16 \
  --output outputs/qwen35_35b_gsm8k_ablation.json
```

## 模型与训练架构

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## 主要模块与特性

1. **融合 Grouped-GEMM 与细粒度共享+路由 MoE**
   - 按专家重排 token，用 `torch._grouped_mm` 批量执行 SwiGLU 专家计算。A100 上 256 专家的前反向微基准耗时由逐专家循环的 1,017.99 ms 降至 35.46 ms（**28.71 倍**）。
   - **分布式无辅助损失负载均衡**：解耦专家选择（`scores + expert_bias`）与门控权重（未偏置 `scores`），在多卡 DDP 下通过 `all_reduce` 同步全局专家负载计数并在梯度图外更新偏置。
   - **深度缩放 Sandwich RMSNorm**：在注意力与前馈子层前后施加 RMSNorm 并按 $`(l+1)^{-1/2}`$ 缩放残差。

2. **面向超细粒度 MoE 稳定性的全单纯形锚定路由重放（Simplex-Anchored `R3`）**
   - **路由回放**　对生成后的完整序列执行前向计算，记录各层的 Top-k 专家索引，并在多轮策略更新中复用。
   - **全分布 KL 约束**　对当前路由分布和参考路由分布计算 KL，使未被 Top-k 选中的专家也能接收路由正则项的梯度。
   - **后训练目标**　支持非对称裁剪、零方差组过滤、按 token 归一化、K3 KL 估计，以及 FP32 温度缩放。

3. **HuggingFace 开源 MoE 模型非侵入式适配器（`hf_moe_adapter.py`）**
   - 提供 `patch_hf_moe_grouped_gemm` 与 `HFRouterReplayController`，可直接挂载于 `Qwen3.5-35B-A3B`（40 层 × 256 专家）等大规模开源 MoE 模型进行加速与 `R3` 后训练。

## 核心公式

### 1. 跨卡同步无辅助损失路由

```math
s_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(s_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad (i \in \mathcal{T}_t)
```

```math
c_i = \sum_{r=1}^{W} c_i^{(r)}, \qquad b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. 配分函数相消性质与全单纯形锚定 `R3` 目标函数

在重放索引 $`\tau^{\mathrm{R3}}_{i,t}`$ 上对 Softmax 路由概率局部重归一化时，`E` 维配分函数 $`Z_E`$ 发生代数约分，导致所有非重放专家对策略损失偏导恒为零：

```math
g_{t,i}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \frac{p_{t,i}(\theta)}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} p_{t,j}(\theta)} = \frac{\exp(z_{t,i}(\theta))}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} \exp(z_{t,j}(\theta))} \quad \Longrightarrow \quad \frac{\partial g_{t,i}}{\partial z_{t,u}} \equiv 0 \;\;\forall\, u \notin \tau^{\mathrm{R3}}_{i,t}
```

引入全单纯形路由器 KL 锚定后的完整优化目标为：

```math
\mathcal{L}_{\mathrm{LiteMoE}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right) + \beta_{\mathrm{rt}}\, D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}^{\mathrm{rt}} \,\|\, p_\theta^{\mathrm{rt}}\right)
```

## 实验结果（`NVIDIA A100-SXM4-80GB`，`PyTorch 2.10 + cu128`）

<p align="center">
  <img src="assets/empirical_results.svg" width="100%" alt="A100 算子加速、分布式负载均衡与 Qwen3.5-35B-A3B 全量 GSM8K (N=1319) 消融实验结果" />
</p>

### 1. `Qwen3.5-35B-A3B`（35B 总参数 / 3B 激活，40 层 × 256 专家，Top-8）全量 `GSM8K`（`N = 1,319`）四组消融实验

在 6 张 A100 对进程可见的环境中，使用 `device_map="auto"`，微调最后 16 个 MoE 层的 LoRA 和路由器。每组运行 12 个采样轮次。第 6、12 轮在全部 1,319 道测试题上贪心解码。[完整结果](results/qwen35_35b_gsm8k_ablation.json) · [运行配置及评分规则](REPRODUCING.md)

| 方法 | 裁剪区间 | 第 4 轮专家翻转率 (↓) | `\|r - 1\|_p95` (↓) | 平均 K3 KL (↓) | Step 6 `Pass@1` | Step 12 `Pass@1 ± SE` (`命中 / 1319`) | 严格 `####` | 配对 McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-35B-A3B` 零样本基座 | — | — | — | — | — | 81.43% ± 1.07% (`1074 / 1319`) | 78.09% | `< 1e-11` (`108胜/27负`) |
| `DAPO + Unanchored R3` | `[0.80, 1.28]` | 0.00% | 0.255 | 0.087 | 79.30% (`1046`) | 82.41% ± 1.05% (`1087 / 1319`) | 80.82% | `4.0e-6` (`142胜/74负`) |
| Standard `GRPO` (`w/o R3`) | `[0.80, 1.20]` | 6.88% (最高 13.65%) | 0.306 | 0.238 | 85.29% (`1125`) | 84.53% ± 1.00% (`1115 / 1319`) | 82.87% | `5.2e-4` (`84胜/44负`) |
| `DAPO` (`w/o R3`) | `[0.80, 1.28]` | 5.12% (最高 13.90%) | 0.226 | 0.127 | 86.73% (`1144`) | 86.13% ± 0.95% (`1136 / 1319`) | 84.08% | `0.110` (`73胜/54负`) |
| **`LiteMoE-RL` (`DAPO + Simplex-Anchored R3`)** | **`[0.80, 1.28]`** | **`0.00%`** | **`0.096`** | **`0.033`** | **`88.25%` (`1164`)** | **`87.57% ± 0.91%` (`1155 / 1319`)** | **`85.44%`** | — |

> 第 12 轮，带 KL 约束的回放配置答对 **1,155/1,319 题（87.57%）**，比标准 GRPO 多 40 题，比不回放的 DAPO 多 19 题。与后者的双侧配对 McNemar 检验 p 为 0.110，在 0.05 水平未达显著。
>
> 带 KL 约束的配置同时降低了路由器学习率倍率，无法单独归因于 KL。回放直接固定专家索引，0% 翻转率由设计决定。温度缩放偏差来自前 8 道测试题的独立诊断。

### 2. CUTLASS `torch._grouped_mm` 融合算子 vs. 逐专家循环加速比（`A100-SXM4-80GB`，BF16，`Tokens=2048, D=2048, I=512, Top-8`）

| 路由专家数 (`E`) | 循环前向 (ms) | Grouped-GEMM 前向 (ms) | 前向加速比 | 循环前反向 (ms) | Grouped-GEMM 前反向 (ms) | **前反向加速比** | 最大数值误差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 3.09 | 2.24 | 1.38× | 7.64 | 5.58 | **1.37×** | 0.0078 |
| 16 | 4.63 | 2.72 | 1.70× | 14.79 | 5.91 | **2.50×** | 0.0078 |
| 32 | 7.80 | 2.53 | 3.08× | 29.79 | 7.18 | **4.15×** | 0.0049 |
| 64 | 15.58 | 3.13 | 4.98× | 82.45 | 11.61 | **7.10×** | 0.0039 |
| 128 | 29.56 | 4.64 | 6.37× | 276.34 | 23.70 | **11.66×** | 0.0078 |
| **256** | **62.02** | **7.93** | **7.82×** | **1017.99** | **35.46** | **`28.71×`** | **0.0078** |

### 3. 多卡 DDP 预训练与负载均衡（约 380M 总参数）

[预训练配置](configs/pretrain_moe_135m_a100.yaml)共有 12 层，首层为稠密层，其余 11 层各含 32 个路由专家和 2 个共享专家。共享权重只计一次，共 **379,958,016 个参数**。文件名保留旧标识以兼容已有命令。查看[单卡](results/a100_ddp_1gpu.json)、[双卡](results/a100_ddp_2gpu.json)和[四卡](results/a100_ddp_4gpu_ablation.json)记录。

| 实验配置 | GPU 规模 (`A100-80GB` NVLink) | 稳态训练吞吐 | 多卡扩展效率 | 初始 `MaxVio` | 100 步 `MaxVio` (↓) | 100 步语言模型损失 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoECausalLM-380M`（无辅助损失动态偏置） | 1 × A100 | 56,366 tok/s | 100.0% | 6.99 | — | — |
| `MoECausalLM-380M`（无辅助损失动态偏置） | 2 × A100 | 107,852 tok/s | 95.7% | 7.00 | — | — |
| `MoECausalLM-380M`（无偏置未均衡基线） | 4 × A100 | 203,167 tok/s | 90.1% | 7.00 | 3.88（专家坍缩） | 1.8241 |
| **`MoECausalLM-380M`（跨卡同步动态偏置）** | **4 × A100** | **199,032 tok/s** | **88.3%** | **7.00** | **`0.52 (-92.5%)`** | **1.8285** |

## 开源协议

[Apache-2.0 License](LICENSE)
