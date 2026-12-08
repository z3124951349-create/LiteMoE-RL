# LiteMoE-RL

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Hardware](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-orange)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** is a clean, modular PyTorch research & engineering framework bridging **Fine-Grained Mixture-of-Experts (MoE) Pre-training** and **Verifiable Reinforcement Learning (GRPO / DAPO) Post-Training**, with unified hardware abstraction across **Huawei Ascend NPU (`torch_npu` / `HCCL`)**, **NVIDIA GPU (`CUDA` / `NCCL`)**, and **CPU (`Gloo`)**.

---

## Model & RLVR Architecture

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Neural Backbone and Router-Replay RLVR Architecture" />
</p>

---

## Key Highlights

- **Fine-Grained Shared + Routed MoE Architecture**
  - Combines always-active shared SwiGLU experts with sparse Top-`k` sigmoid/softmax routed experts and Grouped-Query Attention (GQA) with RoPE.
  - **Auxiliary-Loss-Free Load Balancing**: Decouples routing selection (`scores + expert_bias`) from continuous gating weights (`unbiased scores`), dynamically updating per-expert routing biases without polluting language-modeling gradients, while tracking real-time load violation (`MaxVio`) and Router Z-Loss.
  - **Depth-Scaled Sandwich RMSNorm**: Pre- and post-sublayer RMSNorm with $1/\sqrt{l+1}$ depth residual scaling to prevent deep MoE pre-training loss spikes.
- **MoE-Stabilized RLVR Post-Training (GRPO & DAPO)**
  - **MoE Router Replay (`R3`)**: Caches exact token-level `selected_experts` indices during rollout and replays them during multi-epoch policy updates, eliminating off-policy discrete routing jumps across expert boundaries.
  - **DAPO Asymmetric Clip-Higher & Dynamic Group Filtering**: Decouples upper/lower PPO clipping (`clip_eps_low=0.20`, `clip_eps_high=0.28`) to prevent entropy collapse, filters zero-variance prompt groups, and uses token-level loss normalization to remove CoT length bias.
  - **FP32 Temperature-Aligned Log-Probs**: Performs logit temperature scaling strictly in FP32 to eliminate BF16 rounding drift between rollout sampling and actor/reference evaluation, paired with the non-negative K3 KL estimator.
- **Dual-Ecosystem Accelerator Abstraction**
  - Zero-intrusion runtime detection for **Ascend NPU (`npu` / `hccl`)**, **NVIDIA GPU (`cuda` / `nccl`)**, and **CPU (`gloo`)** in `litemoe_rl.distributed.AcceleratorBackend`.

---

## Core Formulations

### 1. Auxiliary-Loss-Free Expert Selection & Unbiased Gating

Expert selection shifts routing boundaries via dynamic biases $b_i$, whereas continuous gating weights $g_{t,i}$ use **unbiased** affinity scores $S_{t,i}$ so language-modeling gradients remain unpolluted:

```math
S_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(S_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{S_{t,i}}{\sum_{j \in \mathcal{T}_t} S_{t,j}} \quad (i \in \mathcal{T}_t)
```

Routing biases update without gradients after each step according to per-expert token load $c_i$ and mean load $\bar{c}$:

```math
b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. DAPO Token-Level Objective with MoE Router Replay (`R3`)

During multi-epoch RL policy optimization, cached rollout expert indices $\mathcal{T}^{\mathrm{R3}}_{i,t}$ lock the active experts per token while differentiating through actor gate probabilities, combined with asymmetric Clip-Higher and the non-negative K3 KL estimator:

```math
\mathcal{L}_{\mathrm{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
```

where the importance-sampling ratio $r_{i,t}$ and per-token K3 KL divergence are evaluated in FP32 temperature precision:

```math
r_{i,t}\!\left(\theta;\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right) = \exp\!\left(\log \pi_\theta\!\left(o_{i,t} \mid q, o_{i, \lt t};\, \mathcal{T}^{\mathrm{R3}}_{i,t}\right) - \log \pi_{\mathrm{old}}\!\left(o_{i,t} \mid q, o_{i, \lt t}\right)\right), \qquad D_{\mathrm{KL}}^{\mathrm{K3}} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1
```

---

## Quick Start

### 1. Installation

```bash
pip install -e ".[dev]"
```

### 2. Run Unit Tests & Linter

```bash
ruff check src tests scripts
pytest -v
```

### 3. Run Fine-Grained MoE Pre-training Benchmark

```bash
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 40
```

### 4. Run Verifiable Reasoning RLVR (Cold-Start SFT + GRPO/DAPO + Router Replay)

```bash
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml
```

---

## Reproducible Benchmarks (Single CPU Smoke Verification, `seed=42`)

### 1. MoE Pre-training & Aux-Loss-Free Load Balancing (`1.33M` Params, 8 Routed + 1 Shared Expert, Top-2)

| Step | LM Cross-Entropy Loss | Router Z-Loss | Expert Load Violation (`MaxVio` ↓) | Throughput (CPU) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 5.5669 | 4.3193 | 0.630 | 11,391 tok/s |
| 20 | 3.8263 | 4.5465 | 0.595 | 14,509 tok/s |
| 30 | 3.0249 | 4.6413 | 0.329 | 14,666 tok/s |
| **40** | **2.2321** | **4.7856** | **0.185 (-70.6%)** | **14,397 tok/s** |

### 2. Symbolic CoT Reasoning RLVR (`GRPO/DAPO` + `Router Replay R3`)

| Stage | Greedy Exact-Match Accuracy | Mean Verifiable Reward | Active Non-Zero-Var Prompt Groups |
| :--- | :---: | :---: | :---: |
| Cold-Start SFT (Noisy CoT) | 57.8% | 1.069 | 100% |
| GRPO/DAPO + R3 (Step 10) | 69.5% | 0.937 (rollout) | 88% |
| GRPO/DAPO + R3 (Step 30) | 86.7% | 1.134 (rollout) | 50% |
| **GRPO/DAPO + R3 (Final Eval)** | **90.6% (+32.8%)** | **1.378 (+28.9%)** | **25%** |

---

## Repository Structure

```text
LiteMoE-RL/
├── assets/
│   ├── architecture.png          # High-DPI Neural Backbone & RLVR Architecture Figure
│   └── architecture.svg          # Vector Architecture Figure
├── configs/
│   ├── pretrain_moe.yaml         # Fine-grained MoE architecture & Aux-Loss-Free hyperparameters
│   └── grpo_dapo_moe.yaml        # GRPO/DAPO asymmetric clipping & Router Replay settings
├── scripts/
│   ├── run_pretrain.py           # MoE pre-training & MaxVio load-balancing benchmark
│   └── run_grpo_reasoning.py     # Cold-start SFT -> Verifiable RL post-training pipeline
├── src/litemoe_rl/
│   ├── distributed/backend.py    # Ascend NPU (torch_npu/HCCL), CUDA (NCCL), CPU (Gloo) abstraction
│   ├── models/
│   │   ├── config.py             # Validated YAML-serializable MoEConfig
│   │   ├── moe_layer.py          # Shared+Routed SwiGLU MoE, Aux-Loss-Free bias, Router Replay (R3)
│   │   └── transformer.py        # RoPE GQA, Depth-Scaled Sandwich RMSNorm, FP32 logprob rollout
│   └── rl/
│       └── grpo_dapo.py          # Group advantage filter, Clip-Higher token-mean loss, K3 KL, trainer
├── tests/
│   └── test_moe_and_rl.py        # Unit test suite covering MoE routing, R3 replay, BF16 drift & DAPO
├── .github/workflows/ci.yml      # Automated Ruff + Pytest CI workflow
└── pyproject.toml
```

## License

Released under the [Apache-2.0 License](LICENSE).
