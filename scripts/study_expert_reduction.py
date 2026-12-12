"""Fixed-weight, fixed-input Qwen repeatability study. No optimizer or sampling."""

import argparse
import json
import time
from pathlib import Path
from statistics import fmean

import torch
import transformers
from datasets import load_dataset
from run_qwen35_gsm8k_ablation import format_gsm8k_prompt
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from litemoe_rl.models.grouped_gemm import REDUCTIONS, can_use_grouped_mm
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, compute_topk_flip_rate, patch_hf_moe_grouped_gemm
from litemoe_rl.rl.route_study import logprob_errors


def sync():
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


@torch.no_grad()
def measure_batch(model, ctrl, enc, method, repeats):
    patch_hf_moe_grouped_gemm(model, reduction=method)
    ids, mask = enc.input_ids, enc.attention_mask
    inputs = dict(
        input_ids=ids[:, :-1].contiguous(),
        attention_mask=mask[:, :-1].contiguous(),
        position_ids=(mask[:, :-1].cumsum(-1) - 1).clamp_min(0),
        use_cache=False,
    )
    valid = (mask[:, 1:] * mask[:, :-1]).bool()
    cpu_mask = valid.cpu()

    def recorded_pass():
        ctrl.set_mode("record")
        logits = model(**inputs).logits
        lp = logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None].to(logits.device)).squeeze(-1)
        routes = ctrl.snapshot_recorded()
        if len(routes) != len(ctrl.routers):
            raise RuntimeError("Incomplete router trace")
        return routes, lp

    baseline, ref = recorded_pass()
    trials = []
    for _ in range(repeats):
        routes, lp = recorded_pass()
        layer_pct = [100 * compute_topk_flip_rate(routes[i], baseline[i], cpu_mask) for i in sorted(routes)]
        trials.append(
            {
                "flip_pct": fmean(layer_pct),
                "first_changed_layer_zero_based": next((i for i, x in enumerate(layer_pct) if x > 0), None),
                "last_layer_flip_pct": layer_pct[-1],
                "max_abs_logprob_error": (lp - ref).abs()[valid.to(lp.device)].max().item(),
                **logprob_errors(lp, ref, valid),
            }
        )

    # Separate timing loop: no route transfer, no gathering probabilities.
    ctrl.set_mode("off")
    model(**inputs, logits_to_keep=1)
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        model(**inputs, logits_to_keep=1)
    sync()
    elapsed = (time.perf_counter() - start) * 1000 / repeats
    print(f"{method}: flip={fmean(t['flip_pct'] for t in trials):.6f}% mean_ms={elapsed:.2f}", flush=True)
    return {"method": method, "timed_forward_ms": elapsed, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.batches, args.batch_size, args.repeats) < 1:
        parser.error("Use positive counts and a new output path")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="balanced"
    ).eval()
    ctrl = HFRouterReplayController(model)
    count = patch_hf_moe_grouped_gemm(model)
    if count != 40 or len(ctrl.routers) != count:
        raise RuntimeError("Expected 40 Qwen3.5 MoE layers")
    for module in model.modules():
        if getattr(module, "_litemoe_grouped_patched", False):
            if not can_use_grouped_mm(module.gate_up_proj, module.gate_up_proj, module.down_proj):
                raise RuntimeError("The grouped CUDA path is required for every layer")
    data = load_dataset("openai/gsm8k", "main", split="train")
    summary = {
        "model": "Qwen3.5-35B-A3B",
        "dtype": "bf16",
        "dataset": "openai/gsm8k main train",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "layers": count,
        "batches": [],
    }
    for b in range(args.batches):
        idx = list(range(b * args.batch_size, (b + 1) * args.batch_size))
        texts = [format_gsm8k_prompt(tokenizer, data[i]["question"]) + data[i]["answer"] for i in idx]
        enc = tokenizer(texts, padding=True, return_tensors="pt").to(model.get_input_embeddings().weight.device)
        # Rotate order across batches to limit timing bias.
        shift = b % len(REDUCTIONS)
        methods = REDUCTIONS[shift:] + REDUCTIONS[:shift]
        results = [measure_batch(model, ctrl, enc, method, args.repeats) for method in methods]
        summary["batches"].append(
            {"row_indices": idx, "valid_predictions": int(enc.attention_mask.sum()) - len(idx), "modes": results}
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
