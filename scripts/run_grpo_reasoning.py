"""End-to-end Verifiable Reasoning RLVR (GRPO/DAPO + MoE Router Replay) demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from litemoe_rl.distributed.backend import AcceleratorBackend, set_global_seed
from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.transformer import MoECausalLM
from litemoe_rl.rl.grpo_dapo import GRPODAPOConfig, GRPODAPOTrainer

# Compact verifiable symbolic vocabulary:
# Tokens 0..3 represent integers 0..3; 16 = '+', 17 = 'mod4=', 18 = '<cot>', 19 = '<ans>', 20 = '<eos>'
MOD_BASE = 4
TOK_PLUS = 16
TOK_EQ = 17
TOK_COT = 18
TOK_ANS = 19
TOK_EOS = 20


def sample_math_prompts(batch_size: int, device: torch.device) -> torch.Tensor:
    """Create prompts `[a, '+', b, 'mod16=']` asking for `[TOK_COT, (a+b)//2, TOK_ANS, (a+b)%16]`."""
    a = torch.randint(0, MOD_BASE, (batch_size, 1), device=device)
    b = torch.randint(0, MOD_BASE, (batch_size, 1), device=device)
    plus = torch.full((batch_size, 1), TOK_PLUS, device=device, dtype=torch.long)
    eq = torch.full((batch_size, 1), TOK_EQ, device=device, dtype=torch.long)
    return torch.cat([a, plus, b, eq], dim=-1)


def verifiable_math_reward(prompts: torch.Tensor, completions: torch.Tensor) -> torch.Tensor:
    """Rule-based verifiable reward: format compliance (+0.25) + intermediate step (+0.25) + exact answer (+1.0)."""
    a = prompts[:, 0]
    b = prompts[:, 2]
    expected_mid = (a + b) // 2
    expected_ans = (a + b) % MOD_BASE

    rewards = torch.zeros(prompts.shape[0], dtype=torch.float32, device=prompts.device)
    if completions.shape[1] >= 1:
        rewards = rewards + 0.15 * (completions[:, 0] == TOK_COT).float()
    if completions.shape[1] >= 2:
        rewards = rewards + 0.20 * (completions[:, 1] == expected_mid).float()
    if completions.shape[1] >= 3:
        rewards = rewards + 0.15 * (completions[:, 2] == TOK_ANS).float()
    if completions.shape[1] >= 4:
        rewards = rewards + 1.00 * (completions[:, 3] == expected_ans).float()
    return rewards


@torch.no_grad()
def evaluate_accuracy(model: MoECausalLM, device: torch.device, num_samples: int = 128) -> tuple[float, float]:
    model.eval()
    prompts = sample_math_prompts(num_samples, device)
    seq = prompts.clone()
    for _ in range(4):
        logits = model(seq).logits[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=-1)
    completions = seq[:, prompts.shape[1] :]
    expected_ans = (prompts[:, 0] + prompts[:, 2]) % MOD_BASE
    exact_acc = float((completions[:, 3] == expected_ans).float().mean().item())
    avg_rew = float(verifiable_math_reward(prompts, completions).mean().item())
    return exact_acc, avg_rew


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MoE SFT warm-up + GRPO/DAPO Router-Replay RLVR training.")
    parser.add_argument("--rl-config", type=str, default="configs/grpo_dapo_moe.yaml")
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--rl-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    backend = AcceleratorBackend.auto_detect()

    moe_cfg = MoEConfig(
        vocab_size=32,
        hidden_size=96,
        intermediate_size=192,
        moe_intermediate_size=64,
        num_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_seq_len=32,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        first_k_dense_replace=1,
        use_aux_loss_free=True,
        bias_update_speed=0.005,
        use_sandwich_norm=True,
    )
    model = MoECausalLM(moe_cfg).to(backend.device)

    # Brief cold-start SFT warm-up on format + noisy reasoning traces (simulating base/SFT checkpoint prior to RLVR)
    sft_opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(args.warmup_steps):
        p = sample_math_prompts(32, backend.device)
        a, b = p[:, 0], p[:, 2]
        cot = torch.full((32, 1), TOK_COT, device=backend.device, dtype=torch.long)
        mid = ((a + b) // 2).unsqueeze(-1)
        ans_tok = torch.full((32, 1), TOK_ANS, device=backend.device, dtype=torch.long)
        # Corrupt 55% of SFT answers so SFT learns syntax + partial reasoning (~50% acc) prior to RLVR
        true_ans = ((a + b) % MOD_BASE).unsqueeze(-1)
        rand_ans = torch.randint(0, MOD_BASE, (32, 1), device=backend.device)
        corrupt_mask = torch.rand((32, 1), device=backend.device) < 0.55
        noisy_ans = torch.where(corrupt_mask, rand_ans, true_ans)
        full_seq = torch.cat([p, cot, mid, ans_tok, noisy_ans], dim=-1)
        labels = full_seq.clone()
        labels[:, : p.shape[1]] = -100
        out = model(full_seq, labels=labels, update_router_bias=True)
        assert out.loss is not None
        sft_opt.zero_grad()
        out.loss.backward()
        sft_opt.step()

    pre_acc, pre_rew = evaluate_accuracy(model, backend.device)
    print(f"[After Cold-Start SFT] Greedy Exact-Match Acc={pre_acc * 100:.1f}% | Mean Verifiable Reward={pre_rew:.3f}")

    with open(Path(args.rl_config), "r", encoding="utf-8") as f:
        rl_dict = yaml.safe_load(f) or {}
    rl_cfg = GRPODAPOConfig(**rl_dict)
    trainer = GRPODAPOTrainer(policy_model=model, config=rl_cfg, reward_fn=verifiable_math_reward)

    for step in range(1, args.rl_steps + 1):
        prompts = sample_math_prompts(16, backend.device)
        metrics = trainer.step(prompts)
        if step == 1 or step % 10 == 0 or step == args.rl_steps:
            acc, _ = evaluate_accuracy(model, backend.device)
            print(
                f"[GRPO/DAPO+R3 Step {step:02d}/{args.rl_steps:02d}] "
                f"RolloutReward={metrics.mean_reward:.3f} | EvalAcc={acc * 100:.1f}% | "
                f"KL={metrics.kl_div:.4f} | ClipFrac={metrics.clip_fraction:.3f} | "
                f"KeptGroups={metrics.kept_group_ratio * 100:.0f}%"
            )

    post_acc, post_rew = evaluate_accuracy(model, backend.device)
    print(
        f"[Final RLVR Summary] Exact-Match Acc: {pre_acc * 100:.1f}% -> {post_acc * 100:.1f}% "
        f"| Verifiable Reward: {pre_rew:.3f} -> {post_rew:.3f}"
    )


if __name__ == "__main__":
    main()
