# LiteMoE-RL

[![CI](https://img.shields.io/badge/CI-Pytest_%26_Ruff_Passing-brightgreen)](https://github.com/z3124951349-create/LiteMoE-RL/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** is a PyTorch framework for fine-grained Mixture-of-Experts (MoE) language model pre-training and group-relative reinforcement learning (`GRPO` / `DAPO`) post-training, featuring **token-permuted CUTLASS Grouped-GEMM kernels (`torch._grouped_mm`)**, **distributed auxiliary-loss-free load balancing**, and **Simplex-Anchored Router Replay (`R3`)** across **Ascend NPU (`torch_npu` / `HCCL`)**, **NVIDIA GPU (`CUDA` / `NCCL`)**, and **CPU (`Gloo`)**.

## Architecture

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## Features

- **Fused Grouped-GEMM & Fine-Grained Shared+Routed MoE**
  - Stores routed SwiGLU expert weights as packed 3D tensors (`[E, 2I, D]`, `[E, D, I]`) and executes token-permuted forward/backward passes via custom 16-byte-aligned `GroupedLinearFn` (`torch._grouped_mm`), achieving **`28.71x` forward+backward speedup** at `E = 256` experts on NVIDIA A100-SXM4-80GB (`1018.0 ms -> 35.5 ms`).
  - **Distributed Aux-Loss-Free Balancing**: Decouples expert selection (`scores + expert_bias`) from continuous gating weights (`unbiased scores`) and synchronizes token counts via cross-rank `all_reduce` under multi-GPU DDP.
  - **Depth-Scaled Sandwich RMSNorm**: Applies pre- and post-sublayer RMSNorm with $(l+1)^{-1/2}$ residual scaling.
- **Simplex-Anchored Router Replay (`R3`) for Multi-Epoch MoE RLVR**
  - **Router Replay (`R3`)**: Records token-level `selected_experts` indices during rollout and locks the same active expert subset across multi-epoch `GRPO`/`DAPO` updates, eliminating discrete off-policy expert boundary flips (`0.00%` flip rate vs. `5.1%–13.9%` without replay on 256-expert MoE).
  - **Full-Simplex Router KL Anchoring**: Resolves the partition-function cancellation pathology of Top-`k` subset renormalization (where unselected `E - k` expert logits fall into the policy gradient null space under unanchored replay) by regularizing the full `E`-way router distribution against the reference policy.
  - **Asymmetric Clip-Higher & FP32 Temperature Alignment**: Combines decoupled upper clipping (`clip_eps_low=0.20`, `clip_eps_high=0.28`), zero-variance group filtering ($\sigma_R = 0$), token-mean normalization, non-negative K3 KL, and FP32 temperature-scaled `log_softmax` (preventing `32.4%–70.0%` BF16 spurious importance-ratio drift across $T \in [0.6, 1.0]$).
- **HuggingFace Sparse MoE Adapter (`litemoe_rl.rl.hf_moe_adapter`)**
  - Drop-in `patch_hf_moe_grouped_gemm` and `HFRouterReplayController` enabling fused Grouped-GEMM execution and Simplex-Anchored `R3` on frontier open-weight MoE checkpoints (validated on `Qwen3.5-35B-A3B` with 40 layers and 256 routed experts per layer).

## Formulation

### 1. Auxiliary-Loss-Free Routing

Expert selection shifts routing thresholds via per-expert biases $`b_i`$, while gating weights $`g_{t,i}`$ normalize unbiased affinity scores $`s_{t,i}`$:

```math
s_{t,i} = \sigma\!\left(\mathbf{u}_t^\top \mathbf{e}_i\right), \qquad \mathcal{T}_t = \mathrm{TopK}_i\!\left(s_{t,i} + b_i,\; k\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad (i \in \mathcal{T}_t)
```

Under distributed data parallelism, per-rank token counts $c_i^{(r)}$ are summed across ranks before updating biases outside the gradient graph:

```math
c_i = \sum_{r=1}^{W} c_i^{(r)}, \qquad b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}\!\left(\bar{c} - c_i\right)
```

### 2. Simplex-Anchored Router Replay (`R3`) & Token-Level DAPO Objective

When softmax router probabilities $`p_{t,i}(\theta) = \exp(z_{t,i}) / Z_E`$ are gathered on fixed rollout indices $`\tau^{\mathrm{R3}}_{i,t}`$ and renormalized over the Top-`k` subset, the global partition function $`Z_E = \sum_{m=1}^{E}\exp(z_{t,m})`$ cancels:

```math
g_{t,i}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \frac{p_{t,i}(\theta)}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} p_{t,j}(\theta)} = \frac{\exp(z_{t,i}(\theta))}{\sum_{j \in \tau^{\mathrm{R3}}_{i,t}} \exp(z_{t,j}(\theta))} \quad \Longrightarrow \quad \frac{\partial g_{t,i}}{\partial z_{t,u}} \equiv 0 \;\;\forall\, u \notin \tau^{\mathrm{R3}}_{i,t}
```

Unanchored updates across $E - k$ zero-gradient router rows induce relative logit shift between replayed and non-replayed experts at test time. Adding full-simplex router KL anchoring restores coupling across all $E$ experts while maintaining `0.00%` discrete expert switching during training:

```math
\mathcal{L}_{\mathrm{LiteMoE}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right) + \beta_{\mathrm{rt}}\, D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}^{\mathrm{rt}} \,\|\, p_\theta^{\mathrm{rt}}\right)
```

```math
r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \exp\!\left(\log \pi_\theta\!\left(o_{i,t} \mid q, o_{i, \lt t};\, \tau^{\mathrm{R3}}_{i,t}\right) - \log \pi_{\mathrm{old}}\!\left(o_{i,t} \mid q, o_{i, \lt t}\right)\right), \qquad D_{\mathrm{KL}}^{\mathrm{K3}} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1
```

## Experimental Results (`NVIDIA A100-SXM4-80GB`, `PyTorch 2.10 + cu128`)

<p align="center">
  <img src="assets/empirical_results.png" width="100%" alt="A100-SXM4-80GB Systems and Qwen3.5-35B-A3B Full GSM8K (N=1319) Ablation Results" />
</p>

### 1. `Qwen3.5-35B-A3B` (35B Total / 3B Active, 40 Layers × 256 Experts, Top-8) RLVR Ablation on Full `GSM8K` (`N = 1,319`)

4-epoch inner PPO optimization per rollout step (`group_size=4`, 12 RL steps on `6 × A100-SXM4-80GB`, upper-16 MoE layer LoRA + trainable 256-way TopK routers, evaluated via greedy `Pass@1` on the full official `GSM8K` test split `N = 1,319`; complete trace and paired McNemar tests in [`results/qwen35_35b_gsm8k_ablation.json`](results/qwen35_35b_gsm8k_ablation.json)):

| Method | Clip Range | Epoch-4 Flip Rate (↓) | `\|r - 1\|_p95` (↓) | Mean K3 KL (↓) | Step 6 `Pass@1` | Step 12 `Pass@1 ± SE` (`Hits / 1319`) | Strict `####` | Paired McNemar `p` vs. Ours |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3.5-35B-A3B` (Zero-Shot) | — | — | — | — | — | 81.43% ± 1.07% (`1074 / 1319`) | 78.09% | `p < 1e-11` (`108W / 27L`) |
| `DAPO + Unanchored R3` (Null-Space Drift) | `[0.80, 1.28]` | 0.00% | 0.255 | 0.087 | 79.30% (`1046`) | 82.41% ± 1.05% (`1087 / 1319`) | 80.82% | `p = 4.0e-6` (`142W / 74L`) |
| Standard `GRPO` (`w/o R3`) | `[0.80, 1.20]` | 6.88% (max 13.65%) | 0.306 | 0.238 | 85.29% (`1125`) | 84.53% ± 1.00% (`1115 / 1319`) | 82.87% | `p = 5.2e-4` (`84W / 44L`) |
| `DAPO` (`w/o R3`) | `[0.80, 1.28]` | 5.12% (max 13.90%) | 0.226 | 0.127 | 86.73% (`1144`) | 86.13% ± 0.95% (`1136 / 1319`) | 84.08% | `p = 0.110` (`73W / 54L`) |
| **`LiteMoE-RL` (`DAPO + Simplex-Anchored R3`)** | **`[0.80, 1.28]`** | **`0.00%`** | **`0.096`** | **`0.033`** | **`88.25%` (`1164`)** | **`87.57% ± 0.91%` (`1155 / 1319`)** | **`85.44%`** | — |

> **Finding 1 (Partition-Function Null-Space Drift vs. Full-Simplex Anchoring)**: Under unanchored `R3`, Top-`k` subset renormalization zeroes out policy gradients to the 248 non-replayed experts, causing `GSM8K` accuracy to drop below zero-shot base at Step 6 (`79.30%`, `1,046 / 1,319`) and lag at Step 12 (`82.41%`, `1,087 / 1,319`). Restoring 256-way coupling via full-simplex router KL anchoring recovers **`+8.95 pp` (`+118` problems)** at Step 6 and **`+5.16 pp` (`+68` problems, two-sided McNemar `p = 4.0e-6`)** at Step 12, while outperforming `Standard GRPO` by **`+3.04 pp` (`+40` problems, `p = 5.2e-4`)** and maintaining a **`+1.44 pp` to `+1.52 pp` (`+19` to `+20` problems, `p = 0.11`)** positive margin with `2.4×` tighter ratio excursion (`0.096` vs. `0.226`) and `3.9×` lower K3 KL (`0.033` vs. `0.127`) over `DAPO (w/o R3)`.
>
> **Finding 2 (Kernel Non-Associativity & BF16 Temperature Drift on `Qwen3.5-35B-A3B`)**: Even at PPO Epoch 1 *before any gradient step*, switching from `torch.no_grad()` inference kernels to autograd-enabled training kernels flips **`3.7%–4.5%`** of 256-expert Top-8 assignments across the 40 layers (`5.1%–13.9%` by Epoch 4 without `R3`). Separately, evaluating temperature division in BF16 on identical weights creates spurious importance-sampling ratio errors of **`53.60%`** (`T=0.60`), **`32.44%`** (`T=0.70`), **`38.20%`** (`T=0.85`), and **`69.98%`** (`T=1.00`).

### 2. Fused CUTLASS `torch._grouped_mm` vs. Python Expert Loop (`A100-SXM4-80GB`, BF16, `Tokens=2048, D=2048, I=512, Top-8`)

Full trace in [`results/a100_grouped_gemm_benchmark.json`](results/a100_grouped_gemm_benchmark.json):

| Routed Experts (`E`) | Loop Fwd (ms) | Grouped-GEMM Fwd (ms) | Fwd Speedup | Loop Fwd+Bwd (ms) | Grouped-GEMM Fwd+Bwd (ms) | **Fwd+Bwd Speedup** | Max Abs Diff |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 3.09 | 2.24 | 1.38× | 7.64 | 5.58 | **1.37×** | 0.0078 |
| 16 | 4.63 | 2.72 | 1.70× | 14.79 | 5.91 | **2.50×** | 0.0078 |
| 32 | 7.80 | 2.53 | 3.08× | 29.79 | 7.18 | **4.15×** | 0.0049 |
| 64 | 15.58 | 3.13 | 4.98× | 82.45 | 11.61 | **7.10×** | 0.0039 |
| 128 | 29.56 | 4.64 | 6.37× | 276.34 | 23.70 | **11.66×** | 0.0078 |
| **256** | **62.02** | **7.93** | **7.82×** | **1017.99** | **35.46** | **`28.71×`** | **0.0078** |

### 3. Multi-GPU DDP Scaling & Aux-Loss-Free Pre-training (`135M` 12-Layer 32-Routed + 2-Shared MoE, `seq_len=1024`)

Full traces in [`results/a100_ddp_1gpu.json`](results/a100_ddp_1gpu.json), [`results/a100_ddp_2gpu.json`](results/a100_ddp_2gpu.json), and [`results/a100_ddp_4gpu_ablation.json`](results/a100_ddp_4gpu_ablation.json):

| Configuration | GPUs (`A100-80GB` NVLink) | Steady Throughput | Scaling Efficiency | Step-1 `MaxVio` | Step-100 `MaxVio` (↓) | Step-100 LM Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoECausalLM-135M` (Aux-Loss-Free) | 1 × A100 | 56,366 tok/s | 100.0% | 6.99 | — (30-step bench) | — |
| `MoECausalLM-135M` (Aux-Loss-Free) | 2 × A100 | 107,852 tok/s | 95.7% | 7.00 | — (30-step bench) | — |
| `MoECausalLM-135M` (Unbalanced, No Bias) | 4 × A100 | 203,167 tok/s | 90.1% | 7.00 | 3.88 (Collapsed) | 1.8241 |
| **`MoECausalLM-135M` (Aux-Loss-Free, Synced)** | **4 × A100** | **199,032 tok/s** | **88.3%** | **7.00** | **`0.52 (-92.5%)`** | **1.8285** |

## Quick Start

```bash
pip install -e ".[dev]"

# Run linter and unit test suite (including simplex-anchor null-space & CUDA Grouped-GEMM tests)
ruff check src tests scripts
pytest -v

# Single-node / CPU quick verification
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 40
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml

# A100 Grouped-GEMM kernel sweep & 4xA100 DDP pre-training ablation
python scripts/benchmark_a100_systems.py --mode kernel --output results/a100_grouped_gemm_benchmark.json
torchrun --standalone --nproc_per_node=4 scripts/benchmark_a100_systems.py --mode ddp_ablation --steps 100

# 35B (256-Expert) full GSM8K (N=1,319) 4-arm RLVR ablation
python scripts/run_qwen35_gsm8k_ablation.py --model-path /data/models/Qwen3.5-35B-A3B --eval-size 1319 --rl-steps 12
```

## Directory Layout

```text
LiteMoE-RL/
├── assets/
│   ├── architecture.png
│   ├── architecture.svg
│   ├── empirical_results.png
│   └── empirical_results.svg
├── configs/
│   ├── grpo_dapo_moe.yaml
│   ├── pretrain_moe.yaml
│   └── pretrain_moe_135m_a100.yaml
├── results/
│   ├── a100_ddp_1gpu.json
│   ├── a100_ddp_2gpu.json
│   ├── a100_ddp_4gpu_ablation.json
│   ├── a100_grouped_gemm_benchmark.json
│   └── qwen35_35b_gsm8k_ablation.json
├── scripts/
│   ├── benchmark_a100_systems.py
│   ├── run_grpo_reasoning.py
│   ├── run_pretrain.py
│   └── run_qwen35_gsm8k_ablation.py
├── src/litemoe_rl/
│   ├── distributed/backend.py
│   ├── models/
│   │   ├── config.py
│   │   ├── grouped_gemm.py
│   │   ├── moe_layer.py
│   │   └── transformer.py
│   └── rl/
│       ├── grpo_dapo.py
│       └── hf_moe_adapter.py
├── tests/
│   └── test_moe_and_rl.py
└── pyproject.toml
```

## License

[Apache-2.0 License](LICENSE)
