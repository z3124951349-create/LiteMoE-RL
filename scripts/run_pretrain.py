"""Pre-training & Aux-Loss-Free MoE load-balancing benchmark script."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from litemoe_rl.distributed.backend import AcceleratorBackend, set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.transformer import MoECausalLM


def build_synthetic_structured_batch(
    batch_size: int, seq_len: int, vocab_size: int, device: torch.device
) -> torch.Tensor:
    """Generate structured periodic + Markov token sequences to benchmark MoE pre-training convergence."""
    starts = torch.randint(4, vocab_size // 2, (batch_size, 1), device=device)
    steps = torch.randint(1, 7, (batch_size, 1), device=device)
    pos = torch.arange(seq_len, device=device).unsqueeze(0)
    tokens = (starts + pos * steps) % (vocab_size - 4) + 4
    return tokens.long()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fine-Grained MoE Pre-training benchmark.")
    parser.add_argument("--config", type=str, default="configs/pretrain_moe.yaml")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    backend = AcceleratorBackend.auto_detect()
    cfg = MoEConfig.from_yaml(Path(args.config))
    model = MoECausalLM(cfg).to(backend.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"[LiteMoE-RL Pretrain] Backend={backend.device_type} ({backend.dist_backend}) | "
        f"Params={num_params / 1e6:.2f}M | Routed={cfg.num_routed_experts} (top-{cfg.top_k}) + "
        f"Shared={cfg.num_shared_experts} | AuxLossFree={cfg.use_aux_loss_free}"
    )

    t0 = time.perf_counter()
    total_tokens = 0
    model.train()
    for step in range(1, args.steps + 1):
        batch = build_synthetic_structured_batch(args.batch_size, args.seq_len, cfg.vocab_size, backend.device)
        out = model(input_ids=batch, labels=batch, update_router_bias=True)
        assert out.loss is not None and out.lm_loss is not None

        optimizer.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_tokens += batch.numel()

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tps = total_tokens / elapsed
            print(
                f"Step {step:03d}/{args.steps:03d} | LM Loss={out.lm_loss.item():.4f} | "
                f"Z-Loss={out.z_loss.item():.4f} | MaxVio={out.mean_max_vio:.3f} | "
                f"Throughput={tps:,.0f} tok/s"
            )


if __name__ == "__main__":
    main()
