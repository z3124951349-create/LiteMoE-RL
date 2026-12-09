# LiteMoE-RL

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** 提供细粒度混合专家（MoE）语言模型预训练与组相对策略优化（`GRPO` / `DAPO`）强化学习后训练的 PyTorch 实现，包含 **基于 CUTLASS `torch._grouped_mm` 的 Token 重排融合算子**、**多卡同步无辅助损失负载均衡** 以及 **全单纯形锚定路由重放（Simplex-Anchored Router Replay, `R3`）**，支持 **昇腾 NPU（`torch_npu` / `HCCL`）**、**NVIDIA GPU（`CUDA` / `NCCL`）** 与 **CPU（`Gloo`）**。

## 模型与训练架构

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## 主要模块与特性

1. **融合 Grouped-GEMM 与细粒度共享+路由 MoE**
   - 将路由专家权重组织为连续 3D 参数张量（`[E, 2I, D]` 与 `[E, D, I]`），通过列主序 16 字节对齐的自定义 `GroupedLinearFn` 调用 CUTLASS `torch._grouped_mm`，在 `NVIDIA A100-SXM4-80GB` 上对 256 专家 SwiGLU 层取得 **`28.71×` 前反向融合加速**（`1017.99 ms -> 35.46 ms`）。
   - **分布式无辅助损失负载均衡**：解耦专家选择（`scores + expert_bias`）与门控权重（未偏置 `scores`），在多卡 DDP 下通过 `all_reduce` 同步全局专家负载计数并在梯度图外更新偏置。
   - **深度缩放 Sandwich RMSNorm**：在注意力与前馈子层前后施加 RMSNorm 并按 $(l+1)^{-1/2}$ 缩放残差。

2. **面向超细粒度 MoE 稳定性的全单纯形锚定路由重放（Simplex-Anchored `R3`）**
   - **路由重放（`R3`）**：缓存 Rollout 采样阶段各层激活的精确 Top-`k` 专家索引 $`\tau^{\mathrm{R3}}`$，在多轮 PPO/DAPO 内循环中锁定激活专家子集，将 256 专家模型的跨轮专家翻转率由 `5.1%~13.9%` 降至 **`0.00%`**。
   - **全单纯形路由器 KL 锚定（解决配分函数相消零空间漂移）**：理论推导与 35B 全量 `GSM8K`（`N = 1,319`）实验表明，对重放的 Top-`k` 专家概率做局部重归一化会代数消去全局 Softmax 分母 $`Z_E = \sum_{m=1}^{E}\exp(z_m)`$，使未选中的 `E - k` 个专家落入策略梯度零空间并在测试期引发路由偏移（Step 6 跌至 `79.30%`，末步 `82.41%`）；引入全 `E` 维路由器单纯形 KL 正则项后消除该零空间漂移，全量测试集 `Pass@1` 提升至 **`88.25%`（Step 6）/ `87.57% ± 0.91%`（末步 `1,155 / 1,319`，配对 McNemar `p = 4.0e-6`）**。
   - **非对称 Clip-Higher 与 FP32 温度对齐**：支持上下解耦裁剪（`[0.80, 1.28]`）、零方差组过滤（$\sigma_R=0$）、Token 均值归一化、K3 KL 估计及 FP32 温度除法（消除 $T \in [0.6, 1.0]$ 下 `32.4%~70.0%` 的 BF16 虚假重要性采样比误差）。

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

在重放索引 $`\tau^{\mathrm{R3}}_{i,t}`$ 上对 Softmax 路由概率局部重归一化时，$`E`$ 维配分函数 $`Z_E`$ 发生代数约分，导致所有非重放专家对策略损失偏导恒为零：

```math
g_{t,i}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \frac{p_{t,i}(\theta)}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} p_{t,j}(\theta)} = \frac{\exp(z_{t,i}(\theta))}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} \exp(z_{t,j}(\theta))} \quad \Longrightarrow \quad \frac{\partial g_{t,i}}{\partial z_{t,u}} \equiv 0 \;\;\forall\, u \notin \tau^{\mathrm{R3}}_{i,t}
```

引入全单纯形路由器 KL 锚定后的完整优化目标为：

```math
\mathcal{L}_{\mathrm{LiteMoE}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right) + \beta_{\mathrm{rt}}\, D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}^{\mathrm{rt}} \,\|\, p_\theta^{\mathrm{rt}}\right)
```

## 实验结果（`NVIDIA A100-SXM4-80GB`，`PyTorch 2.10 + cu128`）

<p align="center">
  <img src="assets/empirical_results.png" width="100%" alt="A100 算子加速、分布式负载均衡与 Qwen3.5-35B-A3B 全量 GSM8K (N=1319) 消融实验结果" />
</p>

### 1. `Qwen3.5-35B-A3B`（35B 总参数 / 3B 激活，40 层 × 256 专家，Top-8）全量 `GSM8K`（`N = 1,319`）四组消融实验

每步采样后执行 4 轮 PPO 内循环优化（`group_size=4`，12 步迭代，`6 × A100-SXM4-80GB`，训练上层 16 个 MoE 层的 LoRA 与 256 维路由器参数，在官方全量 `GSM8K` 测试集 `N = 1,319` 道题上评测贪心精确匹配率与双侧配对 McNemar 检验，完整日志见 [`results/qwen35_35b_gsm8k_ablation.json`](results/qwen35_35b_gsm8k_ablation.json)）：

| 方法 | 裁剪区间 | 第 4 轮专家翻转率 (↓) | `\|r - 1\|_p95` (↓) | 平均 K3 KL (↓) | Step 6 `Pass@1` | Step 12 `Pass@1 ± SE` (`命中 / 1319`) | 严格 `####` 匹配 | 相对本文配对 McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-35B-A3B` 零样本基座 | — | — | — | — | — | 81.43% ± 1.07% (`1074 / 1319`) | 78.09% | `p < 1e-11` (`108胜 / 27负`) |
| `DAPO + Unanchored R3`（零空间路由漂移） | `[0.80, 1.28]` | 0.00% | 0.255 | 0.087 | 79.30% (`1046`) | 82.41% ± 1.05% (`1087 / 1319`) | 80.82% | `p = 4.0e-6` (`142胜 / 74负`) |
| Standard `GRPO` (`w/o R3`) | `[0.80, 1.20]` | 6.88% (最高 13.65%) | 0.306 | 0.238 | 85.29% (`1125`) | 84.53% ± 1.00% (`1115 / 1319`) | 82.87% | `p = 5.2e-4` (`84胜 / 44负`) |
| `DAPO` (`w/o R3`) | `[0.80, 1.28]` | 5.12% (最高 13.90%) | 0.226 | 0.127 | 86.73% (`1144`) | 86.13% ± 0.95% (`1136 / 1319`) | 84.08% | `p = 0.110` (`73胜 / 54负`) |
| **`LiteMoE-RL` (`DAPO + Simplex-Anchored R3`)** | **`[0.80, 1.28]`** | **`0.00%`** | **`0.096`** | **`0.033`** | **`88.25%` (`1164`)** | **`87.57% ± 0.91%` (`1155 / 1319`)** | **`85.44%`** | — |

> **实证结论 1（配分函数零空间漂移与全单纯形锚定显著性）**：在 `N = 1,319` 全量测试集上，未加单纯形锚定的朴素 `R3` 在 Step 6 掉点至基座以下（`79.30%`，`1,046 / 1,319`），末步仅 `82.41%`（`1,087 / 1,319`）；加入全单纯形路由器 KL 锚定后，Step 6 与末步分别净增 **`+118` 题（`+8.95 pp`）** 与 **`+68` 题（`+5.16 pp`，双侧配对 McNemar `p = 4.0e-6`）**，相对标准 `GRPO` 净增 **`+40` 题（`+3.04 pp`，`p = 5.2e-4`）**，相对 `DAPO (w/o R3)` 在 Step 6 / 末步保持 **`+20 / +19` 题（`+1.52 / +1.44 pp`，`p = 0.11`）** 正向增益，同时将重要性采样比偏移压缩 **`2.4×`**（`0.096` vs. `0.226`）、K3 KL 降低 **`3.9×`**（`0.033` vs. `0.127`）。
>
> **实证结论 2（算子非结合性与 BF16 温度除法误差）**：零梯度更新的 PPO 第 1 轮仅从 `torch.no_grad()` 切换至训练算子即触发 **`3.7%~4.5%`** 专家翻转；同一权重下使用 BF16 进行温度缩放会产生 **`53.60%`**（`T=0.60`）、**`32.44%`**（`T=0.70`）、**`38.20%`**（`T=0.85`）与 **`69.98%`**（`T=1.00`）的虚假采样比误差。

### 2. CUTLASS `torch._grouped_mm` 融合算子 vs. 逐专家循环加速比（`A100-SXM4-80GB`，BF16，`Tokens=2048, D=2048, I=512, Top-8`）

| 路由专家数 (`E`) | 循环前向 (ms) | Grouped-GEMM 前向 (ms) | 前向加速比 | 循环前反向 (ms) | Grouped-GEMM 前反向 (ms) | **前反向加速比** | 最大数值误差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 3.09 | 2.24 | 1.38× | 7.64 | 5.58 | **1.37×** | 0.0078 |
| 16 | 4.63 | 2.72 | 1.70× | 14.79 | 5.91 | **2.50×** | 0.0078 |
| 32 | 7.80 | 2.53 | 3.08× | 29.79 | 7.18 | **4.15×** | 0.0049 |
| 64 | 15.58 | 3.13 | 4.98× | 82.45 | 11.61 | **7.10×** | 0.0039 |
| 128 | 29.56 | 4.64 | 6.37× | 276.34 | 23.70 | **11.66×** | 0.0078 |
| **256** | **62.02** | **7.93** | **7.82×** | **1017.99** | **35.46** | **`28.71×`** | **0.0078** |

### 3. 多卡 DDP 扩展吞吐与无辅助损失负载均衡（`135M` 12 层 32 路由 + 2 共享专家，`seq_len=1024`）

| 实验配置 | GPU 规模 (`A100-80GB` NVLink) | 稳态训练吞吐 | 多卡扩展效率 | 初始 `MaxVio` | 100 步 `MaxVio` (↓) | 100 步语言模型损失 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoECausalLM-135M`（无辅助损失动态偏置） | 1 × A100 | 56,366 tok/s | 100.0% | 6.99 | — | — |
| `MoECausalLM-135M`（无辅助损失动态偏置） | 2 × A100 | 107,852 tok/s | 95.7% | 7.00 | — | — |
| `MoECausalLM-135M`（无偏置未均衡基线） | 4 × A100 | 203,167 tok/s | 90.1% | 7.00 | 3.88（专家坍缩） | 1.8241 |
| **`MoECausalLM-135M`（跨卡同步动态偏置）** | **4 × A100** | **199,032 tok/s** | **88.3%** | **7.00** | **`0.52 (-92.5%)`** | **1.8285** |

## 快速运行

```bash
pip install -e ".[dev]"

# 代码规范检查与全量单元测试
ruff check src tests scripts
pytest -v

# A100 融合算子基准与 4 卡 DDP 预训练负载均衡消融
python scripts/benchmark_a100_systems.py --mode kernel --output results/a100_grouped_gemm_benchmark.json
torchrun --standalone --nproc_per_node=4 scripts/benchmark_a100_systems.py --mode ddp_ablation --steps 100

# Qwen3.5-35B-A3B (256 专家) 全量 GSM8K (N=1,319) 四组强化学习消融实验
python scripts/run_qwen35_gsm8k_ablation.py --model-path /data/models/Qwen3.5-35B-A3B --eval-size 1319 --rl-steps 12
```

## 开源协议

[Apache-2.0 License](LICENSE)
