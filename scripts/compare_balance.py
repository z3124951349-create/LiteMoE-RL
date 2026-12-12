"""Paired MoE pretraining runs on one packed stream with a document-level holdout."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.models import MoECausalLM, MoEConfig
from litemoe_rl.quality import encode_documents, layer_metrics, route_counts, split_documents

MODES = ("none", "aux", "bias")


@torch.no_grad()
def evaluate(model, dev, rank, world, device):
    model.eval()
    before = [model.layers[i].ffn.expert_bias.clone() for i in model.moe_layer_indices]
    stats = torch.zeros(2, device=device, dtype=torch.float64)
    counts = torch.zeros(len(before), model.config.num_routed_experts, device=device, dtype=torch.int64)
    for batch in dev[rank::world].split(4):
        if not len(batch):
            continue
        x = batch.to(device)
        out = model(x, labels=x, update_router_bias=False)
        num = x.size(0) * (x.size(1) - 1)
        stats[0] += out.lm_loss.double() * num
        stats[1] += num
        counts += route_counts(out.routed_experts_by_layer, counts.size(1))
    dist.all_reduce(stats)
    dist.all_reduce(counts)
    for i, old in zip(model.moe_layer_indices, before, strict=True):
        if not torch.equal(old, model.layers[i].ffn.expert_bias):
            raise RuntimeError("Evaluation modified routing bias")
    if int(stats[1]) != len(dev) * (dev.size(1) - 1):
        raise RuntimeError("Invalid held-out token denominator")
    layers = layer_metrics(counts.cpu())
    model.train()
    return {
        "nll": round(float(stats[0] / stats[1]), 7),
        "predictions": int(stats[1]),
        "maxvio": round(fmean(x["maxvio"] for x in layers), 6),
        "entropy_normalized": round(fmean(x["entropy_normalized"] for x in layers), 6),
        "layers": layers,
    }


def train_arm(args, seed, mode, train, dev):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    set_global_seed(seed)
    cfg = MoEConfig.from_yaml(args.config)
    cfg.vocab_size = args.vocab
    cfg.use_aux_loss_free = mode == "bias"
    cfg.seq_aux_loss_coef = args.aux if mode == "aux" else 0.0
    model = MoECausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    ddp = DDP(model, device_ids=[device.index], broadcast_buffers=False)
    optim = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    result = {
        "seed": seed,
        "method": mode,
        "params": sum(p.numel() for p in model.parameters()),
        "aux_coef": cfg.seq_aux_loss_coef,
        "bias_speed": cfg.bias_update_speed if mode == "bias" else 0.0,
        "eval": [],
    }
    running = torch.zeros((), device=device)
    for step in range(1, args.steps + 1):
        start = ((step - 1) * world + rank) * args.batch
        x = train[start : start + args.batch].to(device)
        warmup = max(1, args.steps // 20)
        progress = max(0, step - warmup) / max(1, args.steps - warmup)
        optim.param_groups[0]["lr"] = 6e-4 * min(1, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
        optim.zero_grad(set_to_none=True)
        out = ddp(input_ids=x, labels=x, update_router_bias=mode == "bias")
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        running += out.lm_loss.detach()
        del out
        if step % args.interval == 0:
            dist.all_reduce(running)
            row = evaluate(model, dev, rank, world, device)
            row.update(step=step, train_nll=round(float(running / (world * args.interval)), 6))
            running.zero_()
            result["eval"].append(row)
            if rank == 0:
                print(seed, mode, step, "val", row["nll"], "MaxVio", row["maxvio"], flush=True)
    return result


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_moe_135m_a100.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--interval", type=int, default=80)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--aux", type=float, default=0.01)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.batch, args.interval, args.width - 1) < 1:
        parser.error("Choose positive counts and a new output path")
    if args.steps % args.interval or len(set(args.seeds)) != len(args.seeds):
        parser.error("Interval must divide steps. Seeds must be distinct")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        cfg = MoEConfig.from_yaml(args.config)
        cfg.vocab_size = args.vocab
        source = load_dataset("openai/gsm8k", "main", split="train")
        tr, va = split_documents(source)
        train, dev, bpe_sha = encode_documents(tr, va, cfg.vocab_size)
        digest = hashlib.sha256(train.numpy().tobytes() + dev.numpy().tobytes()).hexdigest()
        hashes = [None] * world
        dist.all_gather_object(hashes, digest)
        if len(set(hashes)) != 1:
            raise RuntimeError("Ranks disagree about tokenization")
        budget = args.steps * args.batch * args.width * world
        if budget > len(train) or len(dev) < args.width:
            raise ValueError(f"Need {budget} train tokens, found {len(train)}. Repetition disabled")
        result = {
            "dataset": "openai/gsm8k main train",
            "dataset_fingerprint": source._fingerprint,
            "train_docs": len(tr),
            "dev_docs": len(va),
            "train_available": len(train),
            "dev_available": len(dev),
            "bpe_sha256": bpe_sha,
            "stream_sha256": digest,
            "input_tokens_per_arm": budget,
            "width": args.width,
            "steps": args.steps,
            "batch_per_rank": args.batch,
            "world": world,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "lr_peak": 6e-4,
            "vocab": cfg.vocab_size,
            "runs": [],
        }
        train = train[:budget].view(-1, args.width)
        dev = dev[: len(dev) // args.width * args.width].view(-1, args.width)
        if rank == 0:
            print("docs", len(tr), len(va), "tokens", budget, "dev blocks", len(dev), flush=True)
        for offset, seed in enumerate(args.seeds):
            i = offset % len(MODES)
            for method in MODES[i:] + MODES[:i]:
                run = train_arm(args, seed, method, train, dev)
                result["runs"].append(run)
                if rank == 0:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    tmp = args.output.with_suffix(".partial")
                    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(args.output)
                dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
