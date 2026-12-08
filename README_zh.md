# LiteMoE-RL

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** 提供细粒度混合专家（MoE）语言模型预训练与基于组相对策略优化（`GRPO` / `DAPO`）的强化学习后训练 PyTorch 实现，支持 **昇腾 NPU（`torch_npu` / `HCCL`）**、**NVIDIA GPU（`CUDA` / `NCCL`）** 与 **CPU（`Gloo`）** 运行环境。

## 模型与训练架构

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## 主要模块

1. **细粒度共享+路由混合专家模型（Shared + Routed MoE）**
   - 结合共享 SwiGLU 专家、稀疏 Top-`k` Sigmoid/Softmax 路由专家以及带 RoPE 位置编码的分组查询注意力（GQA）。
   - **无辅助损失负载均衡（Aux-Loss-Free Balancing）**：专家选择使用 `scores + expert_bias`，门控加权仅对未偏置 `scores` 归一化，在梯度图外按负载误差符号更新路由偏置，并记录最大负载违背度 `MaxVio` 与 Router Z-Loss。
   - **深度缩放 Sandwich RMSNorm**：在注意力与前馈子层前后均施加 RMSNorm，并按 $(l+1)^{-1/2}$ 缩放残差分支。

2. **融合路由重放的强化学习后训练（GRPO / DAPO + Router Replay）**
   - **MoE 路由重放（Router Replay, `R3`）**：在 Rollout 阶段缓存每个 Token 的 Top-`k` 激活专家索引 $\tau^{\mathrm{R3}}$，在多轮 Actor 更新与 Reference 评估时锁定相同专家子网，避免离散路由跳变引发重要性采样比失真。
   - **非对称 Clip-Higher 与零方差组过滤**：分别设置上下裁剪阈值（`clip_eps_low=0.20, clip_eps_high=0.28`），过滤组内奖励标准差 $\sigma_R = 0$ 的样本组，并按有效 Token 数均值聚合策略损失。
   - **FP32 温度缩放与 K3 KL 估计**：在 FP32 精度下执行 `logits / temperature` 与 `log_softmax`，消除 BF16 温度除法舍入误差，并采用非负 K3 KL 散度估计器。

3. **多设备后端封装**
   - `AcceleratorBackend` 统一管理 `npu`（`hccl`）、`cuda`（`nccl`）与 `cpu`（`gloo`）设备初始化、混合精度上下文及确定性随机种子。

## 核心公式

### 1. 无辅助损失专家选择与门控

```math
s_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(s_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad (i \in \mathcal{T}_t)
```

每步迭代后根据各专家分配 Token 数 $c_i$ 与均值 $\bar{c}$ 更新偏置：

```math
b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. 带路由重放（`R3`）的 Token 级 DAPO 损失

```math
\mathcal{L}_{\mathrm{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
```

## 快速运行

```bash
pip install -e ".[dev]"

# 代码检查与单元测试
ruff check src tests scripts
pytest -v

# MoE 预训练与负载均衡测试
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 40

# SFT 冷启动 + GRPO/DAPO 路由重放训练
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml
```

## 实验基线（`seed=42`，CPU）

- **MoE 预训练负载均衡**：40 步迭代内语言模型损失从 `5.5669` 降至 `2.2321`，专家负载不均衡度 `MaxVio` 从 `0.630` 降至 `0.185`（下降 `70.6%`）。
- **符号推理后训练**：在含噪冷启动 SFT 基线（精确匹配率 `57.8%`）基础上，经 40 步 `GRPO/DAPO + R3` 训练后，评估集精确匹配率达 `90.6%`（`+32.8%`），平均奖励由 `1.069` 升至 `1.378`。

## 开源协议

[Apache-2.0 License](LICENSE)
