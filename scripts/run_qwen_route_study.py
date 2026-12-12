"""Compare R2/R3 on identical sampled actions. One isolated PPO window per seed."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from run_qwen35_gsm8k_ablation import (
    attach_upper_moe_adapters,
    extract_gold_gsm8k,
    format_gsm8k_prompt,
    reset_trainable_state,
    score_gsm8k_completion,
)
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from litemoe_rl.models.grouped_gemm import REDUCTIONS
from litemoe_rl.rl.grpo_dapo import compute_group_advantages, compute_grpo_dapo_loss
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, compute_topk_flip_rate, patch_hf_moe_grouped_gemm
from litemoe_rl.rl.route_study import completion_mask, logprob_errors, predictor_mask

# Mode, router LR multiplier, router KL coefficient. All other optimizer settings fixed.
ARMS = [
    ("off", 0.05, 0.0),
    ("r2", 0.05, 0.0),
    ("r3", 0.05, 0.0),
    ("r2", 0.05, 0.1),
    ("r3", 0.05, 0.1),
    ("r2", 1.5, 0.0),
    ("r2", 1.5, 0.1),
    ("r3", 1.5, 0.0),
    ("r3", 1.5, 0.1),
]
TEMPERATURE = 0.8
LR = 1.2e-4


def flip_pct(candidate, reference, mask):
    if candidate.keys() != reference.keys() or not reference:
        raise ValueError("Missing layers in routing traces")
    rates = [compute_topk_flip_rate(candidate[i], ref, mask) for i, ref in reference.items()]
    return 100 * sum(rates) / len(rates)


@torch.no_grad()
def sample(model, tokenizer, ctrl, rows, group_size, max_new_tokens):
    prompts, golds = [], []
    for row in rows:
        prompts.extend([format_gsm8k_prompt(tokenizer, row["question"])] * group_size)
        golds.extend([extract_gold_gsm8k(row["answer"])] * group_size)
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.get_input_embeddings().weight.device)
    width = enc.input_ids.size(1)
    model.eval()
    ctrl.start_capture(len(prompts))
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        do_sample=True,
        num_beams=1,
        temperature=TEMPERATURE,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    seq = out.sequences
    actions = seq[:, width:]
    traces = ctrl.finish_capture(width, actions.size(1))
    sampled_lp = torch.stack(
        [
            score.float().log_softmax(-1).gather(1, token[:, None].to(score.device)).squeeze(1)
            for score, token in zip(out.scores, actions.unbind(1), strict=True)
        ],
        dim=1,
    )
    valid = completion_mask(actions, model.generation_config.eos_token_id)
    texts = tokenizer.batch_decode(actions, skip_special_tokens=True)
    rewards = torch.tensor([score_gsm8k_completion(t, g)[0] for t, g in zip(texts, golds, strict=True)])
    advantages, keep = compute_group_advantages(rewards, group_size)
    attention = torch.cat([enc.attention_mask, valid.long()], dim=1)[:, :-1].contiguous()
    inputs = dict(
        input_ids=seq[:, :-1].contiguous(),
        attention_mask=attention,
        position_ids=(attention.cumsum(-1) - 1).clamp_min(0),
        use_cache=False,
        logits_to_keep=actions.size(1),
    )
    return (inputs, actions, sampled_lp, valid, advantages, keep, {i: t.flatten(0, 1) for i, t in traces.items()})


def score_actions(model, inputs, actions):
    logits = model(**inputs).logits
    log_probs = (logits.float() / TEMPERATURE).log_softmax(-1)
    return log_probs.gather(-1, actions.to(logits.device).unsqueeze(-1)).squeeze(-1)


def update_policy(
    model,
    ctrl,
    optimizer,
    routers,
    lora_params,
    score,
    kind,
    traces,
    sampled,
    ref_lp,
    adv,
    effective,
    train_mask,
    beta,
    epochs,
):
    """Optimize a fixed sample. Callers control optimizer lifetime across windows."""
    model.train()
    metrics = []
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        if kind == "off":
            ctrl.set_mode("off")
        else:
            ctrl.set_mode(
                "replay",
                reference_indices=traces,
                token_mask=train_mask,
                anchor_simplex=beta > 0,
            )
        actor = score()
        device = actor.device
        loss, stats = compute_grpo_dapo_loss(
            actor_log_probs=actor,
            rollout_log_probs=sampled.to(device),
            ref_log_probs=ref_lp.to(device),
            advantages=adv.to(device),
            action_mask=effective.float().to(device),
            clip_eps_low=0.20,
            clip_eps_high=0.28,
            kl_beta=0.015,
            loss_agg_mode="token-mean",
        )
        if beta:
            if len(ctrl.router_kl_terms) != len(routers):
                raise RuntimeError("Missing trainable router anchors")
            loss = loss + beta * ctrl.total_router_kl(device)
        if not math.isfinite(loss.item()):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(lora_params + routers, 1.0, error_if_nonfinite=True)
        optimizer.step()
        metrics.append(
            {
                "epoch": epoch + 1,
                "grad_norm": norm.item(),
                "loss": loss.item(),
                "clip_fraction": stats["clip_fraction"],
                "kl": stats["kl_div"],
                **logprob_errors(actor, sampled, effective),
            }
        )
        del actor, loss
    ctrl.set_mode("off")
    return metrics


def run_window(args, model, tokenizer, ctrl, adapters, seed, rows):
    loras, routers, initial = adapters

    def reset():
        ctrl.set_mode("off")
        model.zero_grad(set_to_none=True)
        reset_trainable_state(model, 16, loras, initial, seed=seed)

    reset()
    ctrl.refresh_anchor_weights()
    inputs, actions, sampled, valid, adv, keep, r3 = sample(
        model, tokenizer, ctrl, rows, args.group_size, args.max_new_tokens
    )
    width = inputs["input_ids"].size(1) - actions.size(1) + 1
    score_mask = predictor_mask(width, valid).cpu()
    effective = valid & keep[:, None].bool().to(valid.device)
    train_mask = predictor_mask(width, effective)
    result = {
        "seed": seed,
        "actions_sha256": hashlib.sha256(actions.cpu().numpy().tobytes()).hexdigest(),
        "valid_tokens": int(valid.sum()),
        "training_tokens": int(effective.sum()),
        "kept_groups": int(keep.sum()) // args.group_size,
        "generated_width": actions.size(1),
        "prompt_width": width,
        "before": {},
        "arms": [],
    }

    def score():
        return score_actions(model, inputs, actions)

    def record():
        ctrl.set_mode("record")
        lp = score().detach()
        return lp, ctrl.snapshot_recorded()

    with torch.no_grad():
        ref_lp, r2 = record()
    result["before"]["r2_vs_r3_flip_pct"] = flip_pct(r2, r3, score_mask)
    result["before"]["eval"] = logprob_errors(ref_lp, sampled, valid)
    for train, grad in [(False, True), (True, False), (True, True)]:
        model.train(train)
        with torch.set_grad_enabled(grad):
            scores, routes = record()
        result["before"][f"train_{train}_grad_{grad}"] = {
            "vs_r2_flip_pct": flip_pct(routes, r2, score_mask),
            "vs_r3_flip_pct": flip_pct(routes, r3, score_mask),
            **logprob_errors(scores, sampled, valid),
        }
    model.eval()
    with torch.no_grad():
        for kind, traces in [("r2", r2), ("r3", r3)]:
            ctrl.set_mode("replay", reference_indices=traces)
            result["before"][kind] = logprob_errors(score(), sampled, valid)
    print(f"seed={seed} kept={result['kept_groups']} baseline={result['before']}", flush=True)
    if not effective.any():
        return result

    lora_params = [p for lm in loras for p in lm.parameters() if p.requires_grad]
    for kind, scale, beta in ARMS:
        reset()
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": LR}, {"params": routers, "lr": LR * scale}], weight_decay=0.01
        )
        arm = {"mode": kind, "lr_scale": scale, "beta": beta}
        arm["epochs"] = update_policy(
            model,
            ctrl,
            optimizer,
            routers,
            lora_params,
            score,
            kind,
            r2 if kind == "r2" else r3,
            sampled,
            ref_lp,
            adv,
            effective,
            train_mask,
            beta,
            args.epochs,
        )
        # All arms use natural routing here. Forced zero flip is not a stability measurement.
        model.eval()
        with torch.no_grad():
            scores, routes = record()
        arm["after"] = {
            "vs_r2_flip_pct": flip_pct(routes, r2, score_mask),
            "vs_r3_flip_pct": flip_pct(routes, r3, score_mask),
            **logprob_errors(scores, sampled, valid),
        }
        result["arms"].append(arm)
        print(f"seed={seed} {kind} scale={scale} beta={beta} after={arm['after']}", flush=True)
        del optimizer
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--reduction", choices=REDUCTIONS, default="ordered_fp32")
    parser.add_argument("--row-offset", type=int, default=0)
    parser.add_argument("--disjoint", action="store_true", help="Use a fresh block of prompts for each seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.row_offset < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use nonnegative row offsets and distinct seeds")
    if args.output.exists() or min(args.prompts, args.epochs, args.max_new_tokens) <= 0 or args.group_size < 2:
        parser.error("Need a new output path and positive counts with group-size >= 2")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="balanced"
    )
    patched = patch_hf_moe_grouped_gemm(model, reduction=args.reduction)
    ctrl = HFRouterReplayController(model)
    adapters = attach_upper_moe_adapters(model, 16, 16)
    if patched != 40 or len(ctrl.routers) != 40 or len(adapters[1]) != 16:
        raise RuntimeError("Expected 40 Qwen3.5 MoE layers and 16 trainable routers")
    train = load_dataset("openai/gsm8k", "main", split="train")
    row_count = args.prompts * (len(args.seeds) if args.disjoint else 1)
    if args.row_offset + row_count > len(train):
        parser.error("Requested rows exceed the training set")
    output = {
        "model": "Qwen3.5-35B-A3B",
        "reduction": args.reduction,
        "precision": "bf16",
        "layers": patched,
        "upper_layers": 16,
        "lora_rank": 16,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "data": "openai/gsm8k main train",
        "row_indices": list(range(args.row_offset, args.row_offset + row_count)),
        "disjoint": args.disjoint,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "group_size": args.group_size,
        "max_new_tokens": args.max_new_tokens,
        "lr": LR,
        "temperature": TEMPERATURE,
        "top_k": 0,
        "top_p": 1.0,
        "windows": [],
    }
    print(f"Loaded {patched} layers, {len(adapters[0])} adapters", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index, seed in enumerate(args.seeds):
        start = args.row_offset + (index * args.prompts if args.disjoint else 0)
        row_ids = list(range(start, start + args.prompts))
        window = run_window(args, model, tokenizer, ctrl, adapters, seed, [train[i] for i in row_ids])
        window["row_indices"] = row_ids
        output["windows"].append(window)
        temp = args.output.with_suffix(".partial")
        temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)


if __name__ == "__main__":
    main()
