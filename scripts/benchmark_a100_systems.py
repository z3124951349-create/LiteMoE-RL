"""A100-SXM4-80GB Systems Benchmark: CUTLASS Grouped-GEMM MoE Kernel Scaling & Multi-GPU DDP Pre-training."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.grouped_gemm import fused_grouped_swiglu_moe, loop_swiglu_moe
from litemoe_rl.models.transformer import MoECausalLM


def run_kernel_scaling_benchmark(output_path: Path) -> None:
    """Benchmark Python loop vs Fused CUTLASS `_grouped_mm` across E in {8, 16, 32, 64, 128, 256}."""
    set_global_seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    num_tokens = 2048
    hidden_dim = 2048
    inter_dim = 512
    top_k = 8

    # One-time global CUTLASS / cuBLAS backward context initialization prior to per-expert sweep
    _wx = torch.randn(128, hidden_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    _wg = torch.randn(8, 2 * inter_dim, hidden_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    _wd = torch.randn(8, hidden_dim, inter_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    _wi = torch.randint(0, 8, (128, top_k), device=device)
    _ww = torch.full((128, top_k), 1.0 / top_k, device=device, dtype=torch.bfloat16)
    fused_grouped_swiglu_moe(_wx, _wg, _wd, _wi, _ww).sum().backward()
    del _wx, _wg, _wd, _wi, _ww
    torch.cuda.synchronize()

    records = []
    print(
        f"[Grouped-GEMM Kernel Benchmark] Device={gpu_name} | "
        f"Tokens={num_tokens}, D={hidden_dim}, I={inter_dim}, TopK={top_k}"
    )
    for num_experts in (8, 16, 32, 64, 128, 256):
        x = torch.randn(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        gup = (
            torch.randn(num_experts, 2 * inter_dim, hidden_dim, device=device, dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        dn = (
            torch.randn(num_experts, hidden_dim, inter_dim, device=device, dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        idx = torch.randint(0, num_experts, (num_tokens, top_k), device=device)
        wts = torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1).to(torch.bfloat16)

        with torch.no_grad():
            y_ref = loop_swiglu_moe(x, gup, dn, idx, wts)
            y_fus = fused_grouped_swiglu_moe(x, gup, dn, idx, wts)
            max_diff = float((y_ref - y_fus).abs().max().item())

        for _ in range(4):
            y1 = loop_swiglu_moe(x, gup, dn, idx, wts)
            y1.sum().backward()
            x.grad = gup.grad = dn.grad = None
            y2 = fused_grouped_swiglu_moe(x, gup, dn, idx, wts)
            y2.sum().backward()
            x.grad = gup.grad = dn.grad = None
        torch.cuda.synchronize()

        iters = 15
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.no_grad():
                _ = loop_swiglu_moe(x, gup, dn, idx, wts)
        torch.cuda.synchronize()
        loop_fwd_ms = (time.perf_counter() - t0) / iters * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.no_grad():
                _ = fused_grouped_swiglu_moe(x, gup, dn, idx, wts)
        torch.cuda.synchronize()
        fused_fwd_ms = (time.perf_counter() - t0) / iters * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            yl = loop_swiglu_moe(x, gup, dn, idx, wts)
            yl.sum().backward()
            x.grad = gup.grad = dn.grad = None
        torch.cuda.synchronize()
        loop_fwdbwd_ms = (time.perf_counter() - t0) / iters * 1000.0

        t0 = time.perf_counter()
        for _ in range(iters):
            yf = fused_grouped_swiglu_moe(x, gup, dn, idx, wts)
            yf.sum().backward()
            x.grad = gup.grad = dn.grad = None
        torch.cuda.synchronize()
        fused_fwdbwd_ms = (time.perf_counter() - t0) / iters * 1000.0

        fwd_speedup = loop_fwd_ms / max(fused_fwd_ms, 1e-6)
        fwdbwd_speedup = loop_fwdbwd_ms / max(fused_fwdbwd_ms, 1e-6)
        rec = {
            "num_experts": num_experts,
            "loop_fwd_ms": round(loop_fwd_ms, 3),
            "fused_fwd_ms": round(fused_fwd_ms, 3),
            "fwd_speedup": round(fwd_speedup, 2),
            "loop_fwdbwd_ms": round(loop_fwdbwd_ms, 3),
            "fused_fwdbwd_ms": round(fused_fwdbwd_ms, 3),
            "fwdbwd_speedup": round(fwdbwd_speedup, 2),
            "max_abs_diff": round(max_diff, 6),
        }
        records.append(rec)
        print(
            f"  E={num_experts:3d} | Fwd: {loop_fwd_ms:6.2f} -> {fused_fwd_ms:5.2f} ms ({fwd_speedup:5.2f}x) | "
            f"Fwd+Bwd: {loop_fwdbwd_ms:6.2f} -> {fused_fwdbwd_ms:5.2f} ms ({fwdbwd_speedup:5.2f}x) | "
            f"MaxDiff={max_diff:.5f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "num_tokens": num_tokens,
        "hidden_dim": hidden_dim,
        "intermediate_dim": inter_dim,
        "top_k": top_k,
        "results": records,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved kernel benchmark to {output_path}")


def _load_real_token_stream(vocab_size: int, min_tokens: int = 2_000_000) -> torch.Tensor:
    """Build a deterministic token stream from real GSM8K reasoning text encoded via byte/BPE hashing."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    texts = [f"Question: {row['question']}\nSolution: {row['answer']}\n\n" for row in ds]
    if not texts:
        raise ValueError("GSM8K train split is empty")

    joined = "".join(texts).encode("utf-8")
    raw = torch.tensor(list(joined), dtype=torch.long)
    # Construct 2-byte rolling wordpiece-scale token IDs in [4, vocab_size) with natural Zipfian skew
    pair_ids = (raw[:-1] * 131 + raw[1:]) % (vocab_size - 4) + 4
    repeats = (min_tokens // pair_ids.numel()) + 2
    return pair_ids.repeat(repeats)[:min_tokens].contiguous()


def run_ddp_pretrain_benchmark(
    config_path: Path,
    steps: int,
    micro_batch_size: int,
    seq_len: int,
    use_aux_loss_free: bool,
    output_path: Path | None,
    seed: int = 42,
) -> dict:
    """Run single- or multi-GPU DDP pre-training on real text tokens and log throughput & MaxVio."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    else:
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    set_global_seed(seed)
    if min(steps, micro_batch_size, seq_len) < 1:
        raise ValueError("Expected positive step count, batch size and sequence length")

    cfg = MoEConfig.from_yaml(config_path)
    cfg.use_aux_loss_free = use_aux_loss_free
    cfg.seq_aux_loss_coef = 0.0  # Isolate Aux-Loss-Free dynamic bias vs unbalanced no-aux baseline
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)

    base_model = MoECausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    total_params = sum(p.numel() for p in base_model.parameters())

    model: torch.nn.Module = (
        DDP(base_model, device_ids=[local_rank], broadcast_buffers=False) if is_dist else base_model
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)

    token_stream = _load_real_token_stream(
        cfg.vocab_size, min_tokens=(steps + 8) * world_size * micro_batch_size * seq_len
    )
    stride = micro_batch_size * seq_len

    # Warm-up 3 steps (excluded from steady-state throughput timer)
    model.train()
    for w_step in range(3):
        offset = (w_step * world_size + rank) * stride
        chunk = token_stream[offset : offset + stride].view(micro_batch_size, seq_len).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=chunk, labels=chunk, update_router_bias=use_aux_loss_free)
            assert out.loss is not None
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    history = []
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    measured_tokens = 0

    for step in range(1, steps + 1):
        offset = ((step + 2) * world_size + rank) * stride
        chunk = token_stream[offset : offset + stride].view(micro_batch_size, seq_len).to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(input_ids=chunk, labels=chunk, update_router_bias=use_aux_loss_free)
            assert out.loss is not None and out.lm_loss is not None

        optimizer.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if not bool(torch.isfinite(out.loss)):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        measured_tokens += micro_batch_size * seq_len * world_size

        if step == 1 or step % 10 == 0 or step == steps:
            torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            tok_per_sec = measured_tokens / elapsed
            metrics_t = torch.tensor(
                [float(out.lm_loss.detach().item()), float(out.z_loss.detach().item()), float(out.mean_max_vio)],
                device=device,
            )
            if is_dist:
                dist.all_reduce(metrics_t, op=dist.ReduceOp.AVG)
            rec = {
                "step": step,
                "lm_loss": round(float(metrics_t[0].item()), 4),
                "z_loss": round(float(metrics_t[1].item()), 4),
                "max_vio": round(float(metrics_t[2].item()), 4),
                "tok_per_sec": round(tok_per_sec, 1),
            }
            history.append(rec)
            if rank == 0:
                tag = "AuxLossFree" if use_aux_loss_free else "Unbalanced"
                print(
                    f"[DDP-{world_size}GPU {tag}] Step {step:03d}/{steps:03d} | "
                    f"LM Loss={rec['lm_loss']:.4f} | MaxVio={rec['max_vio']:.3f} | "
                    f"Throughput={rec['tok_per_sec']:,.0f} tok/s"
                )

    summary = {
        "seed": seed,
        "data": "openai/gsm8k main train, cyclic hashed byte pairs",
        "torch_version": str(torch.__version__),
        "steps": steps,
        "warmup_updates": 3,
        "timed_tokens": measured_tokens,
        "rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "world_size": world_size,
        "gpu": torch.cuda.get_device_name(device),
        "total_params": total_params,
        "micro_batch_size": micro_batch_size,
        "seq_len": seq_len,
        "global_tokens_per_step": world_size * micro_batch_size * seq_len,
        "use_aux_loss_free": use_aux_loss_free,
        "steady_tok_per_sec": history[-1]["tok_per_sec"],
        "initial_lm_loss": history[0]["lm_loss"],
        "final_lm_loss": history[-1]["lm_loss"],
        "initial_max_vio": history[0]["max_vio"],
        "final_max_vio": history[-1]["max_vio"],
        "history": history,
    }
    if rank == 0 and output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A100 Grouped-GEMM & Multi-GPU DDP MoE benchmarks.")
    parser.add_argument("--mode", choices=["kernel", "ddp", "ddp_ablation"], required=True)
    parser.add_argument("--config", type=str, default="configs/pretrain_moe_135m_a100.yaml")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42, help="DDP initialization seed")
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--output", type=str, default="results/a100_benchmark.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.mode == "kernel":
        run_kernel_scaling_benchmark(out_path)
    elif args.mode == "ddp":
        run_ddp_pretrain_benchmark(
            Path(args.config),
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.seq_len,
            use_aux_loss_free=True,
            output_path=out_path,
            seed=args.seed,
        )
        if dist.is_initialized():
            dist.destroy_process_group()
    elif args.mode == "ddp_ablation":
        res_free = run_ddp_pretrain_benchmark(
            Path(args.config),
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.seq_len,
            use_aux_loss_free=True,
            output_path=None,
            seed=args.seed,
        )
        res_unbal = run_ddp_pretrain_benchmark(
            Path(args.config),
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.seq_len,
            use_aux_loss_free=False,
            output_path=None,
            seed=args.seed,
        )
        if int(os.environ.get("RANK", "0")) == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps({"aux_loss_free": res_free, "unbalanced_no_bias": res_unbal}, indent=2),
                encoding="utf-8",
            )
            print(f"Saved DDP Aux-Loss-Free ablation to {out_path}")
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
