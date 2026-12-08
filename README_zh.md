# LiteMoE-RL（轻量级细粒度 MoE 预训练与可验证强化学习后训练框架）

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Hardware](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-orange)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** 是一个面向大模型算法研究与工程验证的模块化 PyTorch 开源框架，贯通 **细粒度混合专家（Fine-Grained MoE）预训练架构** 与 **可验证奖励强化学习（GRPO / DAPO）后训练** 全链路，并在底层提供对 **华为昇腾 NPU（`torch_npu` / `HCCL`）**、**NVIDIA GPU（`CUDA` / `NCCL`）** 与 **CPU（`Gloo`）** 的统一硬件抽象。

---

## 模型结构与强化学习训练架构图

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL 模型结构与 Router-Replay RLVR 训练架构" />
</p>

---

## 核心技术特性

1. **细粒度共享+路由混合专家架构（Fine-Grained Shared + Routed MoE）**
   - 融合常驻激活共享专家（Shared Experts）、稀疏 Top-`k` Sigmoid/Softmax 路由专家与基于 RoPE 的分组查询注意力（GQA）。
   - **无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing）**：将专家选择决策（`scores + expert_bias`）与连续门控权重（未偏置 `scores`）解耦，通过无梯度动态偏置更新消除传统 Switch 辅助损失对语言建模主目标的梯度干扰，并实时监控最大负载违背度（`MaxVio`）与 Router Z-Loss。
   - **深度缩放三明治归一化（Depth-Scaled Sandwich RMSNorm）**：在注意力与 MoE 子层前后引入 RMSNorm 及 $1/\sqrt{l+1}$ 深度残差缩放，抑制深层 MoE 预训练 Loss Spike。

2. **面向 MoE 稳定性的强化学习后训练（GRPO / DAPO + Router Replay）**
   - **MoE 路由重放（Router Replay, `R3`）**：在 Rollout 采样阶段记录每个 Token 激活的精确专家索引，并在 Actor 多轮策略更新时重放路由拓扑，消除离散 Top-`k` 路由跳变导致的 Off-policy 重要性采样比爆炸。
   - **DAPO 非对称高裁剪（Clip-Higher）与动态零方差组过滤**：解耦上下裁剪边界（`clip_eps_low=0.20, clip_eps_high=0.28`）防止策略熵坍缩；自动过滤全对/全错的零方差 Prompt 组；采用 Token 级均值聚合消除长短思维链长度偏置。
   - **FP32 温度对齐 Log-Probs 与无偏 K3 KL 散度**：严格在 FP32 精度下执行温度缩放，彻底消除非单位温度系数下 BF16 舍入导致的训练端与采样端数值漂移。

3. **昇腾 NPU / CUDA 双生态硬件解耦抽象**
   - `litemoe_rl.distributed.AcceleratorBackend` 自动探测 `torch_npu`（`hccl`）、`cuda`（`nccl`）与 `cpu`（`gloo`），支持无缝跨平台开发与单测。

---

## 核心数学形式化

### 1. 无辅助损失专家选择与无偏门控加权

路由选择通过动态偏置 $b_i$ 调节负载边界，而连续门控权重 $g_{t,i}$ 仅由未偏置亲和度 $S_{t,i}$ 归一化得到，对语言建模交叉熵主损失零梯度污染：

```math
S_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(S_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{S_{t,i}}{\sum_{j \in \mathcal{T}_t} S_{t,j}} \quad (i \in \mathcal{T}_t)
```

每步训练后根据各专家实际分配 Token 数 $c_i$ 与理想均值 $\bar{c}$ 执行无梯度动态偏置更新：

```math
b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. 融合 MoE 路由重放（`R3`）的 Token 级 DAPO 目标函数

```math
\mathcal{L}_{\mathrm{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
```

---

## 快速上手

```bash
# 1. 安装依赖
pip install -e ".[dev]"

# 2. 运行代码规范检查与单元测试
ruff check src tests scripts
pytest -v

# 3. 运行细粒度 MoE 预训练与无辅助损失负载均衡基准测试
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 40

# 4. 运行冷启动 SFT + GRPO/DAPO + MoE Router Replay 可验证推理后训练实验
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml
```

---

## 实验复现基线（单机 CPU 快速验证，`seed=42`）

- **MoE 预训练无辅助损失负载均衡**：40 步迭代内语言模型交叉熵损失从 `5.5669` 降至 `2.2321`，专家最大负载不均衡度 `MaxVio` 从 `0.630` 自动收敛至 `0.185`（**不均衡度下降 70.6%**，且对主损失零梯度污染）。
- **CoT 符号推理 RLVR 后训练**：在含噪冷启动 SFT 基线（贪心精确匹配率 `57.8%`）基础上，经 40 步 `GRPO/DAPO + Router Replay` 训练后，评估集精确匹配率提升至 **`90.6%`（绝对提升 `+32.8%`）**，可验证平均奖励由 `1.069` 提升至 `1.378`。

## 开源协议

本项目基于 [Apache-2.0 协议](LICENSE) 开源。
