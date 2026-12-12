# LiteMoE-RL

[![CI](https://github.com/z3124951349-create/LiteMoE-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/z3124951349-create/LiteMoE-RL/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Backend-Ascend_NPU_%7C_CUDA_%7C_CPU-475569)](src/litemoe_rl/distributed/backend.py)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

**LiteMoE-RL** is a PyTorch framework for fine-grained mixture-of-experts pretraining and GRPO / DAPO post-training. It supports distributed load balancing and router replay. The BF16 CUDA path can run Grouped GEMM, with a per-expert fallback on other devices.

## Quick start

Use a Python 3.11+ environment with PyTorch installed. From the repository root, run these short training checks. The CUDA BF16 test skips on CPU.

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts
python -m pytest -q
python scripts/run_pretrain.py --config configs/pretrain_moe.yaml --steps 2 --batch-size 2 --seq-len 32
python scripts/run_grpo_reasoning.py --rl-config configs/grpo_dapo_moe.yaml --warmup-steps 2 --rl-steps 1
```

See **[Reproducing the benchmarks](REPRODUCING.md)** for dependencies, parameter checks, kernel timing and 1/2/4-GPU DDP commands. After installing the GPU dependencies, set the checkpoint path below to reproduce the four-arm GSM8K run.

```bash
export MODEL_PATH=/path/to/Qwen3.5-35B-A3B
mkdir -p outputs
python scripts/run_qwen35_gsm8k_ablation.py \
  --model-path "$MODEL_PATH" --num-eval 1319 --eval-batch-size 64 --eval-every 6 \
  --rl-steps 12 --prompts-per-step 4 --group-size 4 --ppo-epochs 4 \
  --lr 1.5e-4 --upper-layers 16 --lora-rank 16 \
  --output outputs/qwen35_35b_gsm8k_ablation.json
```

## Architecture

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="LiteMoE-RL Architecture" />
</p>

## Features

- **Fused Grouped-GEMM & Fine-Grained Shared+Routed MoE**
  - Token permutation and `torch._grouped_mm` batch the SwiGLU expert projections. In the 256-expert A100 microbenchmark, forward plus backward took 35.46 ms versus 1,017.99 ms for the Python loop (**28.71×**).
  - **Distributed Aux-Loss-Free Balancing**: Decouples expert selection (`scores + expert_bias`) from continuous gating weights (`unbiased scores`) and synchronizes token counts via cross-rank `all_reduce` under multi-GPU DDP.
  - **Depth-Scaled Sandwich RMSNorm**: Applies pre- and post-sublayer RMSNorm with $(l+1)^{-1/2}$ residual scaling.
- **Simplex-Anchored Router Replay (`R3`) for Multi-Epoch MoE RLVR**
  - **Router replay** records per-token Top-k indices on a scoring pass over generated sequences and reuses them across multiple policy updates.
  - **Full-distribution router KL** provides a regularization gradient for router logits outside the selected subset.
  - **Policy objective** supports asymmetric clipping, zero-variance group filtering, token-mean reduction, K3 KL and FP32 temperature scaling.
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

The router KL term compares the full distribution with a reference router. During replay, the same expert indices are used in each update.

```math
\mathcal{L}_{\mathrm{LiteMoE}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} m_{i,t} \min\!\Big(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right)\hat{A}_i,\; \mathrm{clip}\!\left(r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right),\, 1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}\right)\hat{A}_i\Big) + \beta\, D_{\mathrm{KL}}^{\mathrm{K3}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right) + \beta_{\mathrm{rt}}\, D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}^{\mathrm{rt}} \,\|\, p_\theta^{\mathrm{rt}}\right)
```

```math
r_{i,t}\!\left(\theta;\, \tau^{\mathrm{R3}}_{i,t}\right) = \exp\!\left(\log \pi_\theta\!\left(o_{i,t} \mid q, o_{i, \lt t};\, \tau^{\mathrm{R3}}_{i,t}\right) - \log \pi_{\mathrm{old}}\!\left(o_{i,t} \mid q, o_{i, \lt t}\right)\right), \qquad D_{\mathrm{KL}}^{\mathrm{K3}} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1
```

## Experimental Results (`NVIDIA A100-SXM4-80GB`, `PyTorch 2.10 + cu128`)

<p align="center">
  <img src="assets/empirical_results.svg" width="100%" alt="A100-SXM4-80GB Systems and Qwen3.5-35B-A3B Full GSM8K (N=1319) Ablation Results" />
</p>

### 1. `Qwen3.5-35B-A3B` (35B Total / 3B Active, 40 Layers × 256 Experts, Top-8) RLVR Ablation on Full `GSM8K` (`N = 1,319`)

The process could see six A100 GPUs and loaded the checkpoint with `device_map="auto"`. Each arm ran 12 sampling rounds with trainable LoRA adapters and routers in the last 16 MoE layers. Evaluation used greedy decoding on all 1,319 GSM8K test problems. [Recorded results](results/qwen35_35b_gsm8k_ablation.json) · [Launch settings and scoring](REPRODUCING.md)

| Method | Clip | Epoch-4 Flip Rate (↓) | `\|r - 1\|_p95` (↓) | Mean K3 KL (↓) | Step 6 `Pass@1` | Step 12 `Pass@1 ± SE` (`Hits / 1319`) | Strict `####` | Paired McNemar `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Qwen3.5-35B-A3B` (Zero-Shot) | — | — | — | — | — | 81.43% ± 1.07% (`1074 / 1319`) | 78.09% | `< 1e-11` (`108W/27L`) |
| `DAPO + Unanchored R3` | `[0.80, 1.28]` | 0.00% | 0.255 | 0.087 | 79.30% (`1046`) | 82.41% ± 1.05% (`1087 / 1319`) | 80.82% | `4.0e-6` (`142W/74L`) |
| Standard `GRPO` (`w/o R3`) | `[0.80, 1.20]` | 6.88% (max 13.65%) | 0.306 | 0.238 | 85.29% (`1125`) | 84.53% ± 1.00% (`1115 / 1319`) | 82.87% | `5.2e-4` (`84W/44L`) |
| `DAPO` (`w/o R3`) | `[0.80, 1.28]` | 5.12% (max 13.90%) | 0.226 | 0.127 | 86.73% (`1144`) | 86.13% ± 0.95% (`1136 / 1319`) | 84.08% | `0.110` (`73W/54L`) |
| **`LiteMoE-RL` (`DAPO + Simplex-Anchored R3`)** | **`[0.80, 1.28]`** | **`0.00%`** | **`0.096`** | **`0.033`** | **`88.25%` (`1164`)** | **`87.57% ± 0.91%` (`1155 / 1319`)** | **`85.44%`** | — |

> At round 12 the anchored configuration solved **1,155 of 1,319 problems (87.57%)**, 40 more than standard GRPO and 19 more than DAPO without replay. The latter difference did not reach significance at 0.05 (two-sided paired McNemar p = 0.110).
>
> The anchored run also used a smaller router learning-rate multiplier, so the comparison does not isolate the effect of KL. Replay fixes the expert indices by design, giving zero route flips. Temperature drift was diagnosed separately on the first eight test questions.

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

### 3. Multi-GPU DDP pretraining and balancing (~380M total parameters)

The [DDP configuration](configs/pretrain_moe_135m_a100.yaml) has one dense layer and 11 MoE layers with 32 routed and 2 shared experts each. Counting tied weights once gives **379,958,016 total parameters**. The original config filename is retained for compatibility. [One GPU](results/a100_ddp_1gpu.json) · [Two GPUs](results/a100_ddp_2gpu.json) · [Four GPUs](results/a100_ddp_4gpu_ablation.json)

| Configuration | GPUs (`A100-80GB` NVLink) | Steady Throughput | Scaling Efficiency | Step-1 `MaxVio` | Step-100 `MaxVio` (↓) | Step-100 LM Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MoECausalLM-380M` (Aux-Loss-Free) | 1 × A100 | 56,366 tok/s | 100.0% | 6.99 | — (30-step bench) | — |
| `MoECausalLM-380M` (Aux-Loss-Free) | 2 × A100 | 107,852 tok/s | 95.7% | 7.00 | — (30-step bench) | — |
| `MoECausalLM-380M` (Unbalanced, No Bias) | 4 × A100 | 203,167 tok/s | 90.1% | 7.00 | 3.88 (Collapsed) | 1.8241 |
| **`MoECausalLM-380M` (Aux-Loss-Free, Synced)** | **4 × A100** | **199,032 tok/s** | **88.3%** | **7.00** | **`0.52 (-92.5%)`** | **1.8285** |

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
├── REPRODUCING.md
└── pyproject.toml
```

## License

[Apache-2.0 License](LICENSE)
