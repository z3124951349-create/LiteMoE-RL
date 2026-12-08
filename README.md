# LiteMoE-RL

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** is a PyTorch implementation of fine-grained Mixture-of-Experts (MoE) language model pre-training and group-relative reinforcement learning (`GRPO` / `DAPO`) post-training, supporting **Ascend NPU (`torch_npu` / `HCCL`)**, **NVIDIA GPU (`CUDA` / `NCCL`)**, and **CPU (`Gloo`)**.

## Architecture

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## Features

- **Fine-Grained Shared + Routed MoE**
  - Combines shared SwiGLU experts with sparse Top-`k` sigmoid/softmax routed experts and Grouped-Query Attention (GQA) with RoPE.
  - **Auxiliary-Loss-Free Load Balancing**: Decouples expert selection (`scores + expert_bias`) from gating weights (`unbiased scores`), updating per-expert routing biases outside the gradient graph while logging load violation (`MaxVio`) and Router Z-Loss.
  - **Depth-Scaled Sandwich RMSNorm**: Applies pre- and post-sublayer RMSNorm with $(l+1)^{-1/2}$ residual scaling across layers.
- **GRPO / DAPO Post-Training with MoE Router Replay**
  - **Router Replay (`R3`)**: Caches token-level `selected_experts` indices during rollout and replays the same expert assignments during multi-epoch policy updates to prevent discrete top-`k` routing shifts.
  - **Asymmetric Clip-Higher & Dynamic Group Filtering**: Decouples lower/upper clipping thresholds (`clip_eps_low=0.20`, `clip_eps_high=0.28`), filters zero-variance prompt groups ($\sigma_R = 0$), and normalizes policy loss per active token.
  - **FP32 Temperature Scaling & K3 KL**: Evaluates temperature-scaled `log_softmax` in FP32 across rollout, actor, and reference passes, paired with the non-negative K3 KL estimator.
- **Device & Distributed Backend**
  - `AcceleratorBackend` wraps device detection, mixed-precision `autocast`, synchronization, and deterministic RNG seeding across `npu` (`hccl`), `cuda` (`nccl`), and `cpu` (`gloo`).

## Formulation

### 1. Auxiliary-Loss-Free Routing

Expert selection shifts routing thresholds via per-expert biases $b_i$, while gating weights $g_{t,i}$ normalize unbiased affinity scores $s_{t,i}$:

```math
s_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(s_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad (i \in \mathcal{T}_t)
```

After each forward-backward step, routing biases update according to per-expert token load $c_i$ and mean load $\bar{c}$:

```math
b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. Token-Level DAPO Objective with Router Replay (`R3`)

Cached rollout expert indices $\tau^{\mathrm{R3}}_{i,t}$ fix the active experts per token during actor and reference evaluation:

```math
\mathcal{L}_{\mathrm{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
```

```math
r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \exp\!\left(\log \pi_\theta\!\left(o_{i,t} \mid q, o_{i, \lt t};\, \tau^{\mathrm{R3}}_{i,t}\right) - \log \pi_{\mathrm{old}}\!\left(o_{i,t} \mid q, o_{i, \lt t}\right)\right), \qquad D_{\mathrm{KL}}^{\mathrm{K3}} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1
```

## Quick Start

```bash
# Install package and dev dependencies
pip install -e ".[dev]"

# Run linter and unit tests
ruff check src tests scripts
pytest -v

# Run MoE pre-training & load-balancing script
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 40

# Run cold-start SFT + GRPO/DAPO with Router Replay
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml
```

## Experimental Results (`seed=42`, CPU)

### 1. MoE Pre-training Load Balancing (`1.33M` Params, 8 Routed + 1 Shared Expert, Top-2)

| Step | LM Loss | Router Z-Loss | Load Violation (`MaxVio` ↓) | Throughput |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 5.5669 | 4.3193 | 0.630 | 11,391 tok/s |
| 20 | 3.8263 | 4.5465 | 0.595 | 14,509 tok/s |
| 30 | 3.0249 | 4.6413 | 0.329 | 14,666 tok/s |
| **40** | **2.2321** | **4.7856** | **0.185 (-70.6%)** | **14,397 tok/s** |

### 2. Symbolic Reasoning Post-Training (`GRPO/DAPO` + `R3`)

| Stage | Exact-Match Accuracy | Mean Reward | Active Groups ($\sigma_R > 0$) |
| :--- | :---: | :---: | :---: |
| Cold-Start SFT (Noisy Targets) | 57.8% | 1.069 | 100% |
| GRPO/DAPO + R3 (Step 10) | 69.5% | 0.937 | 88% |
| GRPO/DAPO + R3 (Step 30) | 86.7% | 1.134 | 50% |
| **GRPO/DAPO + R3 (Final Eval)** | **90.6% (+32.8%)** | **1.378 (+28.9%)** | **25%** |

## Directory Layout

```text
LiteMoE-RL/
├── assets/
│   ├── architecture.png
│   └── architecture.svg
├── configs/
│   ├── pretrain_moe.yaml
│   └── grpo_dapo_moe.yaml
├── scripts/
│   ├── run_pretrain.py
│   └── run_grpo_reasoning.py
├── src/litemoe_rl/
│   ├── distributed/backend.py
│   ├── models/
│   │   ├── config.py
│   │   ├── moe_layer.py
│   │   └── transformer.py
│   └── rl/
│       └── grpo_dapo.py
├── tests/
│   └── test_moe_and_rl.py
└── pyproject.toml
```

## License

[Apache-2.0 License](LICENSE)
