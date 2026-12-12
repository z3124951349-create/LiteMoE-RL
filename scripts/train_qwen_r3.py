"""Continuous Qwen R3 updates with a frozen reference and paired greedy evaluation."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from run_qwen35_gsm8k_ablation import (
    attach_upper_moe_adapters,
    evaluate_gsm8k,
    frozen_reference_context,
    reset_trainable_state,
)
from run_qwen_route_study import LR, TEMPERATURE, flip_pct, sample, score_actions, update_policy
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, patch_hf_moe_grouped_gemm
from litemoe_rl.rl.route_study import logprob_errors, predictor_mask, restore_trainable_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--num-eval", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-adapters", type=Path)
    parser.add_argument("--eval-adapters", type=Path, help="Evaluate saved trainable weights and exit")
    args = parser.parse_args()
    if args.eval_adapters and args.save_adapters:
        parser.error("Choose training or evaluation of existing adapters")
    if min(args.rounds, args.epochs, args.num_eval, args.eval_batch_size) < 1:
        parser.error("All counts must be positive")
    if args.output.exists() or (args.save_adapters and args.save_adapters.exists()):
        parser.error("Choose fresh result and adapter paths")
    if args.save_adapters and args.save_adapters.resolve() == args.output.resolve():
        parser.error("Result and adapter files must be different")
    ds = load_dataset("openai/gsm8k", "main")
    if args.num_eval > len(ds["test"]) or 4 * args.rounds > len(ds["train"]):
        parser.error("Requested rows exceed split size")
    test = [ds["test"][i] for i in range(args.num_eval)]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="balanced"
    )
    patched = patch_hf_moe_grouped_gemm(model, reduction="ordered_fp32")
    ctrl = HFRouterReplayController(model)
    loras, routers, initial = attach_upper_moe_adapters(model, 16, 16)
    if patched != 40 or len(ctrl.routers) != 40 or len(routers) != 16:
        raise RuntimeError("Expected 40 MoE layers and 16 active routers")
    reset_trainable_state(model, 16, loras, initial, seed=args.seed)
    ctrl.refresh_anchor_weights()
    lora_params = [p for lm in loras for p in lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": LR}, {"params": routers, "lr": LR * 0.05}], weight_decay=0.01
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluate = partial(
        evaluate_gsm8k,
        model,
        ctrl,
        tokenizer,
        test,
        model.get_input_embeddings().weight.device,
        batch_size=args.eval_batch_size,
        max_new_tokens=128,
    )
    if args.eval_adapters:
        state = torch.load(args.eval_adapters, weights_only=True, map_location="cpu")
        restore_trainable_state(model, state)
        metrics, flags = evaluate()
        report = {
            "num_tensors": len(state),
            "trainable_params": sum(x.numel() for x in state.values()),
            "test_indices": list(range(len(test))),
            "eval_batch_size": args.eval_batch_size,
            "metrics": metrics,
            "flags": flags,
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    base, base_flags = evaluate()
    result = {
        "model": "Qwen3.5-35B-A3B",
        "precision": "bf16",
        "reduction": "ordered_fp32",
        "seed": args.seed,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "data": "openai/gsm8k main",
        "test_indices": list(range(len(test))),
        "eval_batch_size": args.eval_batch_size,
        "rounds": args.rounds,
        "epochs": args.epochs,
        "group_size": 4,
        "max_new_tokens": 128,
        "temperature": TEMPERATURE,
        "lr": LR,
        "router_lr_scale": 0.05,
        "router_kl_beta": 0.10,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "base": base,
        "base_flags": base_flags,
        "windows": [],
        "optimizer_steps": 0,
    }

    def persist():
        temp = args.output.with_suffix(args.output.suffix + ".partial")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)

    persist()
    for step in range(args.rounds):
        set_global_seed(args.seed + step)
        ids = list(range(step * 4, (step + 1) * 4))
        rows = [ds["train"][i] for i in ids]
        inputs, actions, sampled, valid, adv, keep, traces = sample(model, tokenizer, ctrl, rows, 4, 128)
        width = inputs["input_ids"].size(1) - actions.size(1) + 1
        effective = valid & keep[:, None].bool().to(valid.device)
        score = partial(score_actions, model, inputs, actions)
        window = {
            "train_indices": ids,
            "sampling_seed": args.seed + step,
            "actions_sha256": hashlib.sha256(actions.cpu().numpy().tobytes()).hexdigest(),
            "valid_tokens": int(valid.sum()),
            "training_tokens": int(effective.sum()),
            "kept_groups": int(keep.sum()) // 4,
            "epochs": [],
        }
        with torch.no_grad():
            ctrl.set_mode("record")
            natural = score()
            window["before_flip_pct"] = flip_pct(ctrl.snapshot_recorded(), traces, predictor_mask(width, valid).cpu())
            window["natural"] = logprob_errors(natural, sampled, valid)
            ctrl.set_mode("replay", reference_indices=traces)
            window["replay"] = logprob_errors(score(), sampled, valid)
            ctrl.set_mode("off")
        if effective.any():
            with torch.no_grad(), frozen_reference_context(model, 16, loras, initial):
                ref_lp = score()
            window["epochs"] = update_policy(
                model,
                ctrl,
                optimizer,
                routers,
                lora_params,
                score,
                "r3",
                traces,
                sampled,
                ref_lp,
                adv,
                effective,
                predictor_mask(width, effective),
                0.10,
                args.epochs,
            )
        window["optimizer_steps"] = len(window["epochs"])
        result["optimizer_steps"] += window["optimizer_steps"]
        result["windows"].append(window)
        persist()
        print(f"Round {step + 1} kept={window['kept_groups']} total updates={result['optimizer_steps']}", flush=True)
    final, final_flags = evaluate()
    result.update(final=final, final_flags=final_flags)
    if args.save_adapters:
        args.save_adapters.parent.mkdir(parents=True, exist_ok=True)
        state = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
        with args.save_adapters.open("xb") as target:
            torch.save(state, target)
    persist()


if __name__ == "__main__":
    main()
