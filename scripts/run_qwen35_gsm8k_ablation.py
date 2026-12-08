"""35B-A3B (256-Expert) MoE RLVR Ablation on GSM8K: Standard GRPO vs DAPO vs DAPO + Router Replay (R3)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.rl.grpo_dapo import compute_group_advantages, compute_grpo_dapo_loss
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, patch_hf_moe_grouped_gemm

SYSTEM_PROMPT = (
    "Solve the math word problem concisely in 2 to 4 short arithmetic steps. "
    "Always end your final line with #### followed by the exact number (for example: #### 72)."
)

NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
HASH_ANS_RE = re.compile(r"####\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)")
BOXED_RE = re.compile(r"\\boxed\{([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\}")


def normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    try:
        val = float(cleaned)
        if math.isfinite(val) and abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return cleaned


def extract_gold_gsm8k(answer_text: str) -> str:
    m = HASH_ANS_RE.search(answer_text)
    if m:
        return normalize_number(m.group(1))
    nums = NUM_RE.findall(answer_text)
    return normalize_number(nums[-1]) if nums else ""


def extract_pred_gsm8k(text: str) -> tuple[str, bool]:
    """Return `(normalized_pred_number, has_strict_hash_tag)`."""
    m = HASH_ANS_RE.search(text)
    if m:
        return normalize_number(m.group(1)), True
    b = BOXED_RE.search(text)
    if b:
        return normalize_number(b.group(1)), False
    nums = NUM_RE.findall(text)
    if nums:
        return normalize_number(nums[-1]), False
    return "", False


def score_gsm8k_completion(pred_text: str, gold_num: str) -> tuple[float, bool, bool]:
    pred_num, has_hash = extract_pred_gsm8k(pred_text)
    exact = bool(pred_num != "" and pred_num == gold_num)
    if exact and has_hash:
        return 1.0, True, True
    if exact:
        return 0.82, True, False
    if has_hash:
        return 0.10, False, True
    return 0.0, False, False


class LoRALinear(nn.Module):
    """Lightweight rank-r adapter wrapping a frozen `nn.Linear` on its native device/dtype."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.enabled = True
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.lora_b.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(base_out.dtype)


def attach_upper_moe_adapters(
    model: nn.Module, num_upper_layers: int = 16, lora_rank: int = 16
) -> tuple[list[LoRALinear], list[nn.Parameter], dict[int, torch.Tensor]]:
    """Attach LoRA adapters and unfreeze 256-expert TopKRouter weights on the upper `num_upper_layers`."""
    for p in model.parameters():
        p.requires_grad_(False)

    moe_layers = [
        m
        for m in model.modules()
        if hasattr(m, "mlp") and hasattr(getattr(m, "mlp"), "gate") and hasattr(getattr(m, "mlp"), "experts")
    ]
    target_layers = moe_layers[-num_upper_layers:]
    lora_modules: list[LoRALinear] = []
    router_params: list[nn.Parameter] = []
    init_router_weights: dict[int, torch.Tensor] = {}

    target_proj_names = ("q_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
    for idx, layer in enumerate(target_layers):
        gate = layer.mlp.gate
        if hasattr(gate, "weight") and isinstance(gate.weight, nn.Parameter):
            init_router_weights[idx] = gate.weight.detach().cpu().clone()
            gate.weight.requires_grad_(True)
            router_params.append(gate.weight)

        for parent_name, parent_mod in list(layer.named_modules()):
            if "mlp" in parent_name:
                continue
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, nn.Linear) and any(k in child_name for k in target_proj_names):
                    wrapped = LoRALinear(child_mod, rank=lora_rank, alpha=float(2 * lora_rank))
                    setattr(parent_mod, child_name, wrapped)
                    lora_modules.append(wrapped)

    return lora_modules, router_params, init_router_weights


def reset_trainable_state(
    model: nn.Module,
    num_upper_layers: int,
    lora_modules: list[LoRALinear],
    init_router_weights: dict[int, torch.Tensor],
    seed: int = 42,
) -> None:
    set_global_seed(seed)
    for lm in lora_modules:
        lm.reset_lora()
    moe_layers = [
        m
        for m in model.modules()
        if hasattr(m, "mlp") and hasattr(getattr(m, "mlp"), "gate") and hasattr(getattr(m, "mlp"), "experts")
    ]
    target_layers = moe_layers[-num_upper_layers:]
    with torch.no_grad():
        for idx, layer in enumerate(target_layers):
            if idx in init_router_weights:
                layer.mlp.gate.weight.copy_(init_router_weights[idx].to(layer.mlp.gate.weight.device))


@contextlib.contextmanager
def frozen_reference_context(
    model: nn.Module,
    num_upper_layers: int,
    lora_modules: list[LoRALinear],
    init_router_weights: dict[int, torch.Tensor],
):
    """Evaluate exact initial frozen reference policy pi_ref with zero extra model memory."""
    moe_layers = [
        m
        for m in model.modules()
        if hasattr(m, "mlp") and hasattr(getattr(m, "mlp"), "gate") and hasattr(getattr(m, "mlp"), "experts")
    ]
    target_layers = moe_layers[-num_upper_layers:]
    saved_routers: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for lm in lora_modules:
            lm.enabled = False
        for idx, layer in enumerate(target_layers):
            if idx in init_router_weights:
                w = layer.mlp.gate.weight
                saved_routers[idx] = w.detach().clone()
                w.copy_(init_router_weights[idx].to(w.device))
    try:
        yield
    finally:
        with torch.no_grad():
            for lm in lora_modules:
                lm.enabled = True
            for idx, layer in enumerate(target_layers):
                if idx in saved_routers:
                    layer.mlp.gate.weight.copy_(saved_routers[idx])


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def compute_sequence_logprobs(
    model: nn.Module,
    sequences: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    temperature: float,
    fp32_temp: bool = True,
) -> torch.Tensor:
    """Compute next-token log-probabilities over completion slice `[prompt_len - 1 : -1]`."""
    pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    out = model(input_ids=sequences, attention_mask=attention_mask, position_ids=pos_ids, use_cache=False)
    logits_slice = out.logits[:, prompt_len - 1 : -1, :]
    targets = sequences[:, prompt_len:].to(logits_slice.device).unsqueeze(-1)

    if fp32_temp:
        scaled = logits_slice.float() / float(temperature)
        lps = F.log_softmax(scaled, dim=-1)
    else:
        t_bf16 = torch.tensor(temperature, device=logits_slice.device, dtype=torch.bfloat16)
        scaled_bf16 = logits_slice.to(torch.bfloat16) / t_bf16
        lps = F.log_softmax(scaled_bf16.float(), dim=-1)

    return torch.gather(lps, dim=-1, index=targets).squeeze(-1)


@torch.no_grad()
def measure_bf16_temperature_drift(
    model: nn.Module,
    tokenizer,
    questions: list[str],
    input_device: torch.device,
) -> list[dict]:
    """Quantify BF16 vs FP32 temperature-division log-prob & importance-ratio drift on real GSM8K sequences."""
    model.eval()
    prompts = [format_gsm8k_prompt(tokenizer, q) for q in questions[:8]]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(input_device)
    p_len = enc.input_ids.shape[1]
    gen = model.generate(
        input_ids=enc.input_ids,
        attention_mask=enc.attention_mask,
        max_new_tokens=96,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    comp = gen[:, p_len:]
    eos_id = tokenizer.eos_token_id
    comp_valid = torch.ones_like(comp, dtype=torch.long)
    for b in range(comp.shape[0]):
        eos_pos = (comp[b] == eos_id).nonzero(as_tuple=False)
        if eos_pos.numel() > 0:
            first_eos = int(eos_pos[0].item())
            if first_eos + 1 < comp.shape[1]:
                comp_valid[b, first_eos + 1 :] = 0
    full_mask = torch.cat([enc.attention_mask, comp_valid], dim=1)

    results = []
    for temp in (0.6, 0.7, 0.85, 1.0):
        lp_fp32 = compute_sequence_logprobs(model, gen, full_mask, p_len, temperature=temp, fp32_temp=True)
        lp_bf16 = compute_sequence_logprobs(model, gen, full_mask, p_len, temperature=temp, fp32_temp=False)
        valid_f = comp_valid.to(lp_fp32.device).bool()
        diff = (lp_fp32 - lp_bf16).abs()[valid_f]
        spurious_ratio_err = (torch.exp(lp_fp32 - lp_bf16) - 1.0).abs()[valid_f]
        rec = {
            "temperature": temp,
            "mean_abs_logprob_drift": round(float(diff.mean().item()), 6),
            "p99_abs_logprob_drift": round(float(torch.quantile(diff, 0.99).item()), 6),
            "max_abs_logprob_drift": round(float(diff.max().item()), 6),
            "max_spurious_ratio_pct": round(float(spurious_ratio_err.max().item() * 100.0), 3),
        }
        results.append(rec)
        print(
            f"[BF16 vs FP32 Temp Drift] T={temp:.2f} | Mean |dLogP|={rec['mean_abs_logprob_drift']:.5f} | "
            f"Max |dLogP|={rec['max_abs_logprob_drift']:.5f} | "
            f"Max Spurious Ratio Err={rec['max_spurious_ratio_pct']:.2f}%"
        )
    return results


@torch.no_grad()
def evaluate_gsm8k(
    model: nn.Module,
    controller: HFRouterReplayController,
    tokenizer,
    eval_items: list[dict],
    input_device: torch.device,
    batch_size: int = 25,
    max_new_tokens: int = 128,
) -> dict[str, float]:
    """Greedy Pass@1 Exact-Match evaluation on held-out GSM8K test problems."""
    controller.set_mode("off")
    model.eval()
    exact_hits = 0
    strict_hash_hits = 0

    for start in range(0, len(eval_items), batch_size):
        batch = eval_items[start : start + batch_size]
        prompts = [format_gsm8k_prompt(tokenizer, row["question"]) for row in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(input_device)
        p_len = enc.input_ids.shape[1]
        gen = model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        decoded = tokenizer.batch_decode(gen[:, p_len:], skip_special_tokens=True)
        for text, row in zip(decoded, batch):
            gold = extract_gold_gsm8k(row["answer"])
            _, is_exact, has_hash = score_gsm8k_completion(text, gold)
            exact_hits += int(is_exact)
            strict_hash_hits += int(is_exact and has_hash)

    n = max(len(eval_items), 1)
    return {
        "pass_at_1_acc": round(exact_hits / n * 100.0, 2),
        "strict_format_acc": round(strict_hash_hits / n * 100.0, 2),
        "num_eval": n,
    }


def run_ablation_arm(
    arm_name: str,
    model: nn.Module,
    controller: HFRouterReplayController,
    tokenizer,
    train_items: list[dict],
    eval_items: list[dict],
    lora_modules: list[LoRALinear],
    router_params: list[nn.Parameter],
    init_router_weights: dict[int, torch.Tensor],
    num_upper_layers: int,
    input_device: torch.device,
    rl_steps: int,
    prompts_per_step: int,
    group_size: int,
    ppo_epochs: int,
    clip_low: float,
    clip_high: float,
    dynamic_filter: bool,
    loss_agg_mode: str,
    use_router_replay: bool,
    anchor_router_simplex: bool,
    router_lr_scale: float,
    router_kl_beta: float,
    lr: float,
    eval_every: int,
    base_eval: dict[str, float],
) -> dict:
    """Execute one controlled multi-epoch RLVR training arm starting from identical initial weights."""
    reset_trainable_state(model, num_upper_layers, lora_modules, init_router_weights, seed=42)
    controller.refresh_anchor_weights()
    trainable_params = [p for lm in lora_modules for p in lm.parameters()] + router_params
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for lm in lora_modules for p in lm.parameters()], "lr": lr},
            {"params": router_params, "lr": lr * router_lr_scale},
        ],
        weight_decay=0.01,
    )

    step_logs = []
    eval_logs = [{"step": 0, **base_eval}]
    temperature = 0.8
    max_new_tokens = 128
    mini_batch_size = 8

    print(
        f"\n=== Running Arm: {arm_name} | clip=[{1 - clip_low:.2f}, {1 + clip_high:.2f}] | "
        f"filter={dynamic_filter} | agg={loss_agg_mode} | R3={use_router_replay} ==="
    )

    for step in range(1, rl_steps + 1):
        t_step = time.perf_counter()
        idx_start = ((step - 1) * prompts_per_step) % (len(train_items) - prompts_per_step)
        batch_rows = train_items[idx_start : idx_start + prompts_per_step]

        expanded_prompts = []
        expanded_golds = []
        for row in batch_rows:
            fmt_p = format_gsm8k_prompt(tokenizer, row["question"])
            gold = extract_gold_gsm8k(row["answer"])
            for _ in range(group_size):
                expanded_prompts.append(fmt_p)
                expanded_golds.append(gold)

        enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(input_device)
        p_len = enc.input_ids.shape[1]

        controller.set_mode("off")
        model.eval()
        with torch.no_grad():
            sequences = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )

        comp_ids = sequences[:, p_len:]
        c_len = comp_ids.shape[1]
        eos_id = tokenizer.eos_token_id
        action_mask = torch.ones((sequences.shape[0], c_len), dtype=torch.float32, device=input_device)
        for b in range(sequences.shape[0]):
            eos_pos = (comp_ids[b] == eos_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                first_eos = int(eos_pos[0].item())
                if first_eos + 1 < c_len:
                    action_mask[b, first_eos + 1 :] = 0.0
        full_attn_mask = torch.cat([enc.attention_mask.float(), action_mask], dim=1).long()

        decoded = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
        raw_rewards = []
        rollout_exact = []
        for text, gold in zip(decoded, expanded_golds):
            r_val, is_ex, _ = score_gsm8k_completion(text, gold)
            raw_rewards.append(r_val)
            rollout_exact.append(float(is_ex))

        rewards_t = torch.tensor(raw_rewards, dtype=torch.float32, device=input_device)
        advantages, group_keep = compute_group_advantages(
            rewards_t,
            group_size=group_size,
            normalize_by_std=True,
            dynamic_filter_zero_var=dynamic_filter,
        )
        kept_ratio = float(group_keep.mean().item())
        effective_mask = action_mask * group_keep.unsqueeze(-1)

        # Record rollout logprobs & exact 40-layer 256-expert R3 indices per minibatch, plus frozen reference logprobs
        total_seqs = sequences.shape[0]
        mb_rollout_lps: list[torch.Tensor] = []
        mb_ref_lps: list[torch.Tensor] = []
        mb_traces: list[dict[int, torch.Tensor]] = []

        with torch.no_grad():
            for mb_s in range(0, total_seqs, mini_batch_size):
                mb_e = min(mb_s + mini_batch_size, total_seqs)
                seq_mb = sequences[mb_s:mb_e]
                mask_mb = full_attn_mask[mb_s:mb_e]

                controller.set_mode("record")
                rlp = compute_sequence_logprobs(model, seq_mb, mask_mb, p_len, temperature=temperature, fp32_temp=True)
                mb_rollout_lps.append(rlp.detach())
                mb_traces.append(controller.snapshot_recorded())

                with frozen_reference_context(model, num_upper_layers, lora_modules, init_router_weights):
                    if use_router_replay:
                        controller.set_mode("replay", reference_indices=mb_traces[-1])
                    else:
                        controller.set_mode("off")
                    ref_lp = compute_sequence_logprobs(
                        model, seq_mb, mask_mb, p_len, temperature=temperature, fp32_temp=True
                    )
                    mb_ref_lps.append(ref_lp.detach())

        epoch_flips: list[float] = []
        epoch_ratio_p95: list[float] = []
        epoch_kls: list[float] = []
        epoch_clips: list[float] = []

        if float(effective_mask.sum().item()) > 0:
            model.train()
            for ep in range(ppo_epochs):
                optimizer.zero_grad()
                ep_flip_vals = []
                ep_ratios = []
                ep_kl_vals = []
                ep_clip_vals = []
                num_mbs = len(mb_rollout_lps)

                for mb_idx, mb_s in enumerate(range(0, total_seqs, mini_batch_size)):
                    mb_e = min(mb_s + mini_batch_size, total_seqs)
                    seq_mb = sequences[mb_s:mb_e]
                    mask_mb = full_attn_mask[mb_s:mb_e]
                    eff_mb = effective_mask[mb_s:mb_e]
                    adv_mb = advantages[mb_s:mb_e]

                    # Build flat token mask over full sequence selecting only active completion tokens for flip rate
                    comp_token_mask_full = torch.zeros_like(seq_mb, dtype=torch.float32)
                    comp_token_mask_full[:, p_len:] = action_mask[mb_s:mb_e]

                    if use_router_replay:
                        controller.set_mode(
                            "replay",
                            reference_indices=mb_traces[mb_idx],
                            token_mask=comp_token_mask_full,
                            anchor_simplex=anchor_router_simplex,
                        )
                    else:
                        controller.set_mode(
                            "measure", reference_indices=mb_traces[mb_idx], token_mask=comp_token_mask_full
                        )

                    actor_lp = compute_sequence_logprobs(
                        model, seq_mb, mask_mb, p_len, temperature=temperature, fp32_temp=True
                    )
                    out_dev = actor_lp.device
                    loss, stats = compute_grpo_dapo_loss(
                        actor_log_probs=actor_lp,
                        rollout_log_probs=mb_rollout_lps[mb_idx].to(out_dev),
                        ref_log_probs=mb_ref_lps[mb_idx].to(out_dev),
                        advantages=adv_mb.to(out_dev),
                        action_mask=eff_mb.to(out_dev),
                        clip_eps_low=clip_low,
                        clip_eps_high=clip_high,
                        kl_beta=0.015,
                        loss_agg_mode=loss_agg_mode,  # type: ignore[arg-type]
                    )
                    if use_router_replay and anchor_router_simplex and router_kl_beta > 0.0:
                        loss = loss + router_kl_beta * controller.total_router_kl(out_dev)
                    (loss / float(num_mbs)).backward()

                    with torch.no_grad():
                        valid_tok = action_mask[mb_s:mb_e].to(out_dev) > 0.5
                        ratios = torch.exp((actor_lp - mb_rollout_lps[mb_idx].to(out_dev)).clamp(-10.0, 10.0))
                        if bool(valid_tok.any()):
                            dev_abs = (ratios - 1.0).abs()[valid_tok]
                            ep_ratios.append(float(torch.quantile(dev_abs, 0.95).item()))
                        ep_flip_vals.append(controller.mean_flip_rate())
                        ep_kl_vals.append(stats["kl_div"])
                        ep_clip_vals.append(stats["clip_fraction"])

                nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                epoch_flips.append(sum(ep_flip_vals) / max(len(ep_flip_vals), 1))
                epoch_ratio_p95.append(sum(ep_ratios) / max(len(ep_ratios), 1) if ep_ratios else 0.0)
                epoch_kls.append(sum(ep_kl_vals) / max(len(ep_kl_vals), 1))
                epoch_clips.append(sum(ep_clip_vals) / max(len(ep_clip_vals), 1))
        else:
            epoch_flips = [0.0] * ppo_epochs
            epoch_ratio_p95 = [0.0] * ppo_epochs
            epoch_kls = [0.0] * ppo_epochs
            epoch_clips = [0.0] * ppo_epochs

        controller.set_mode("off")
        step_rec = {
            "step": step,
            "rollout_mean_reward": round(float(rewards_t.mean().item()), 4),
            "rollout_exact_acc": round(sum(rollout_exact) / len(rollout_exact) * 100.0, 2),
            "kept_group_ratio": round(kept_ratio, 3),
            "epoch_flip_rates_pct": [round(x * 100.0, 3) for x in epoch_flips],
            "final_epoch_flip_pct": round(epoch_flips[-1] * 100.0, 3),
            "final_epoch_ratio_p95": round(epoch_ratio_p95[-1], 4),
            "final_epoch_kl": round(epoch_kls[-1], 5),
            "final_epoch_clip_frac": round(epoch_clips[-1], 4),
            "step_sec": round(time.perf_counter() - t_step, 2),
        }
        step_logs.append(step_rec)
        print(
            f"  [{arm_name} Step {step:02d}/{rl_steps:02d}] "
            f"Rew={step_rec['rollout_mean_reward']:.3f} | RollAcc={step_rec['rollout_exact_acc']:.1f}% | "
            f"Ep4Flip={step_rec['final_epoch_flip_pct']:.2f}% | Ep4|r-1|_p95={step_rec['final_epoch_ratio_p95']:.3f} | "
            f"KL={step_rec['final_epoch_kl']:.4f} | {step_rec['step_sec']:.1f}s"
        )

        if step % eval_every == 0 or step == rl_steps:
            ev = evaluate_gsm8k(model, controller, tokenizer, eval_items, input_device)
            eval_logs.append({"step": step, **ev})
            print(
                f"  >>> [{arm_name} Eval @ Step {step:02d}] "
                f"GSM8K Pass@1={ev['pass_at_1_acc']:.2f}% | Strict ####={ev['strict_format_acc']:.2f}%"
            )

    mean_ep4_flip = sum(s["final_epoch_flip_pct"] for s in step_logs) / max(len(step_logs), 1)
    mean_ep4_ratio_p95 = sum(s["final_epoch_ratio_p95"] for s in step_logs) / max(len(step_logs), 1)
    mean_ep4_kl = sum(s["final_epoch_kl"] for s in step_logs) / max(len(step_logs), 1)
    return {
        "arm": arm_name,
        "use_router_replay": use_router_replay,
        "anchor_router_simplex": anchor_router_simplex,
        "router_lr_scale": router_lr_scale,
        "router_kl_beta": router_kl_beta,
        "clip_range": [round(1.0 - clip_low, 2), round(1.0 + clip_high, 2)],
        "dynamic_filter": dynamic_filter,
        "loss_agg_mode": loss_agg_mode,
        "mean_ep4_flip_pct": round(mean_ep4_flip, 3),
        "mean_ep4_ratio_p95": round(mean_ep4_ratio_p95, 4),
        "mean_ep4_kl": round(mean_ep4_kl, 5),
        "initial_pass_at_1": eval_logs[0]["pass_at_1_acc"],
        "final_pass_at_1": eval_logs[-1]["pass_at_1_acc"],
        "final_strict_format_acc": eval_logs[-1]["strict_format_acc"],
        "eval_trajectory": eval_logs,
        "step_logs": step_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 35B 256-Expert MoE GSM8K RLVR Ablation on 4xA100.")
    parser.add_argument("--model-path", type=str, default="/data/models/Qwen3.5-35B-A3B")
    parser.add_argument("--rl-steps", type=int, default=15)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--num-eval", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--upper-layers", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--append-anchored-arm", action="store_true")
    parser.add_argument("--output", type=str, default="results/qwen35_35b_gsm8k_ablation.json")
    args = parser.parse_args()

    set_global_seed(42)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    patched_layers = patch_hf_moe_grouped_gemm(model)
    controller = HFRouterReplayController(model)
    lora_modules, router_params, init_router_weights = attach_upper_moe_adapters(
        model, num_upper_layers=args.upper_layers, lora_rank=args.lora_rank
    )
    input_device = torch.device("cuda:0")
    trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Loaded {args.model_path} in {time.perf_counter() - t0:.1f}s] "
        f"Patched Fused GroupedGEMM Layers={patched_layers} | Hooked MoE Routers={len(controller.routers)} | "
        f"Trainable Adapter+Router Params={trainable_cnt / 1e6:.2f}M"
    )

    ds = load_dataset("openai/gsm8k", "main")
    train_items = list(ds["train"])
    eval_items = list(ds["test"])[: args.num_eval]
    out_path = Path(args.output)

    if args.append_anchored_arm and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        base_eval = existing["base_eval"]
        drift_table = existing["bf16_vs_fp32_temperature_drift"]
        arms_results = []
        for arm_entry in existing["ablation_arms"]:
            if arm_entry["arm"] == "LiteMoE-RL (DAPO + R3)" and not arm_entry.get("anchor_router_simplex", False):
                arm_entry["arm"] = "DAPO + Unanchored R3"
            if arm_entry["arm"] != "LiteMoE-RL (DAPO + Simplex-Anchored R3)":
                arms_results.append(arm_entry)
        arm_specs = [
            ("LiteMoE-RL (DAPO + Simplex-Anchored R3)", 0.20, 0.28, True, "token-mean", True, True, 0.05, 0.10),
        ]
    else:
        drift_table = measure_bf16_temperature_drift(
            model, tokenizer, [r["question"] for r in eval_items], input_device
        )

        print(f"\nEvaluating Base Checkpoint on GSM8K Test Subset (N={len(eval_items)})...")
        base_eval = evaluate_gsm8k(model, controller, tokenizer, eval_items, input_device)
        print(
            f"[Base Checkpoint GSM8K] Pass@1={base_eval['pass_at_1_acc']:.2f}% | "
            f"Strict ####={base_eval['strict_format_acc']:.2f}%"
        )

        arms_results = []
        arm_specs = [
            ("Standard GRPO (w/o R3)", 0.20, 0.20, False, "seq-mean", False, False, 1.5, 0.0),
            ("DAPO (w/o R3)", 0.20, 0.28, True, "token-mean", False, False, 1.5, 0.0),
            ("DAPO + Unanchored R3", 0.20, 0.28, True, "token-mean", True, False, 1.5, 0.0),
            ("LiteMoE-RL (DAPO + Simplex-Anchored R3)", 0.20, 0.28, True, "token-mean", True, True, 0.05, 0.10),
        ]

    for name, c_low, c_high, dyn_filt, agg, use_r3, anch_s, r_lr_s, r_kl_b in arm_specs:
        res = run_ablation_arm(
            arm_name=name,
            model=model,
            controller=controller,
            tokenizer=tokenizer,
            train_items=train_items,
            eval_items=eval_items,
            lora_modules=lora_modules,
            router_params=router_params,
            init_router_weights=init_router_weights,
            num_upper_layers=args.upper_layers,
            input_device=input_device,
            rl_steps=args.rl_steps,
            prompts_per_step=args.prompts_per_step,
            group_size=args.group_size,
            ppo_epochs=args.ppo_epochs,
            clip_low=c_low,
            clip_high=c_high,
            dynamic_filter=dyn_filt,
            loss_agg_mode=agg,
            use_router_replay=use_r3,
            anchor_router_simplex=anch_s,
            router_lr_scale=r_lr_s,
            router_kl_beta=r_kl_b,
            lr=args.lr,
            eval_every=args.eval_every,
            base_eval=base_eval,
        )
        arms_results.append(res)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "Qwen3.5-35B-A3B",
        "num_moe_layers": len(controller.routers),
        "num_experts_per_layer": 256,
        "top_k": 8,
        "patched_grouped_gemm_layers": patched_layers,
        "num_gpus": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gsm8k_eval_size": len(eval_items),
        "rl_steps": args.rl_steps,
        "ppo_epochs": args.ppo_epochs,
        "group_size": args.group_size,
        "bf16_vs_fp32_temperature_drift": drift_table,
        "base_eval": base_eval,
        "ablation_arms": arms_results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete 35B-A3B GSM8K ablation results to {out_path}")


if __name__ == "__main__":
    main()
