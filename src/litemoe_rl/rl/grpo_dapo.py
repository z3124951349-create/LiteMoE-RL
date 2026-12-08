"""GRPO & DAPO Verifiable Reinforcement Learning Post-Training with MoE Router Replay (R3)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from litemoe_rl.models.transformer import MoECausalLM


@dataclass
class GRPODAPOConfig:
    """Configuration for GRPO / DAPO post-training on Fine-Grained MoE models."""

    group_size: int = 4
    max_new_tokens: int = 16
    temperature: float = 1.0
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    ppo_epochs: int = 2

    # DAPO asymmetric clipping (Decoupled Clip-Higher prevents entropy collapse)
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28

    # KL & advantage normalization
    kl_beta: float = 0.01
    normalize_by_std: bool = True
    loss_agg_mode: Literal["token-mean", "seq-mean"] = "token-mean"

    # DAPO & MoE stabilization features
    dynamic_filter_zero_var_groups: bool = True
    mask_truncated_completions: bool = True
    enable_router_replay: bool = True


@dataclass
class RLStepMetrics:
    """Diagnostics emitted after one GRPO/DAPO update step."""

    loss: float
    policy_loss: float
    kl_div: float
    mean_reward: float
    reward_std: float
    clip_fraction: float
    kept_group_ratio: float


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    normalize_by_std: bool = True,
    dynamic_filter_zero_var: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute group-relative advantages and a group-keep mask for DAPO dynamic sampling.

    Args:
        rewards: Shape [num_prompts * group_size] float tensor.
        group_size: Number of sampled completions G per prompt.
        normalize_by_std: Divide centered rewards by group std (GRPO) or keep centered only (Dr.GRPO).
        dynamic_filter_zero_var: Mask out prompt groups whose reward variance is ~0.

    Returns:
        advantages: Shape [B] float32 tensor.
        valid_group_mask: Shape [B] float32 mask (1.0 for active groups, 0.0 for zero-variance groups).
    """
    if rewards.numel() % group_size != 0:
        raise ValueError(f"Batch size ({rewards.numel()}) must be divisible by group_size ({group_size})")

    grouped = rewards.float().view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, keepdim=True, unbiased=False)

    centered = grouped - mean
    if normalize_by_std:
        adv = centered / (std + eps)
    else:
        adv = centered

    if dynamic_filter_zero_var:
        group_keep = (std > 1e-5).float().expand_as(grouped)
    else:
        group_keep = torch.ones_like(grouped)

    return adv.reshape(-1), group_keep.reshape(-1)


def compute_grpo_dapo_loss(
    actor_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None,
    advantages: torch.Tensor,
    action_mask: torch.Tensor,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.01,
    loss_agg_mode: Literal["token-mean", "seq-mean"] = "token-mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-level or sequence-mean GRPO/DAPO policy loss with asymmetric Clip-Higher and K3 KL."""
    log_ratio = (actor_log_probs - rollout_log_probs).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    adv_expanded = advantages.unsqueeze(-1)  # [B, 1]
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * adv_expanded
    surr2 = clipped_ratio * adv_expanded
    per_token_pg_loss = -torch.minimum(surr1, surr2)

    if ref_log_probs is not None and kl_beta > 0.0:
        # Unbiased K3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0
        delta_ref = (ref_log_probs - actor_log_probs).clamp(min=-20.0, max=20.0)
        per_token_kl = torch.exp(delta_ref) - delta_ref - 1.0
    else:
        per_token_kl = torch.zeros_like(actor_log_probs)

    per_token_total = per_token_pg_loss + kl_beta * per_token_kl
    mask = action_mask.float()
    total_active_tokens = mask.sum().clamp_min(1.0)

    if loss_agg_mode == "token-mean":
        # DAPO token-level normalization eliminates length bias across long vs short CoT responses
        loss = (per_token_total * mask).sum() / total_active_tokens
        pg_val = float(((per_token_pg_loss * mask).sum() / total_active_tokens).detach().item())
        kl_val = float(((per_token_kl * mask).sum() / total_active_tokens).detach().item())
    else:
        seq_lens = mask.sum(dim=-1).clamp_min(1.0)
        active_seqs = (mask.sum(dim=-1) > 0).float()
        num_seqs = active_seqs.sum().clamp_min(1.0)
        loss = (((per_token_total * mask).sum(dim=-1) / seq_lens) * active_seqs).sum() / num_seqs
        pg_val = float(((((per_token_pg_loss * mask).sum(dim=-1) / seq_lens) * active_seqs).sum() / num_seqs).item())
        kl_val = float(((((per_token_kl * mask).sum(dim=-1) / seq_lens) * active_seqs).sum() / num_seqs).item())

    is_clipped = ((ratio < (1.0 - clip_eps_low)) | (ratio > (1.0 + clip_eps_high))).float() * mask
    clip_frac = float((is_clipped.sum() / total_active_tokens).detach().item())

    return loss, {
        "loss": float(loss.detach().item()),
        "policy_loss": pg_val,
        "kl_div": kl_val,
        "clip_fraction": clip_frac,
    }


class GRPODAPOTrainer:
    """End-to-end Verifiable RL Trainer for MoECausalLM with Router Replay (R3)."""

    def __init__(
        self,
        policy_model: MoECausalLM,
        config: GRPODAPOConfig,
        reward_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        eos_token_id: int | None = None,
    ) -> None:
        self.policy = policy_model
        self.config = config
        self.reward_fn = reward_fn
        self.eos_token_id = eos_token_id

        if config.kl_beta > 0.0:
            self.ref_model: MoECausalLM | None = copy.deepcopy(policy_model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        else:
            self.ref_model = None

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    def step(self, prompt_ids: torch.Tensor) -> RLStepMetrics:
        """Run one rollout + multi-epoch GRPO/DAPO optimization step."""
        device = next(self.policy.parameters()).device
        prompt_ids = prompt_ids.to(device)
        prompt_len = prompt_ids.shape[1]

        # Expand each prompt G times for group-relative rollout
        repeated_prompts = prompt_ids.repeat_interleave(self.config.group_size, dim=0)

        sequences, action_mask, rollout_lps, truncated, router_trace = self.policy.generate_with_rollout_traces(
            repeated_prompts,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            eos_token_id=self.eos_token_id,
        )
        completion_ids = sequences[:, prompt_len:]
        rewards = self.reward_fn(repeated_prompts, completion_ids).to(device)

        advantages, group_keep = compute_group_advantages(
            rewards,
            group_size=self.config.group_size,
            normalize_by_std=self.config.normalize_by_std,
            dynamic_filter_zero_var=self.config.dynamic_filter_zero_var_groups,
        )
        kept_ratio = float(group_keep.mean().item())

        effective_mask = action_mask * group_keep.unsqueeze(-1)
        if self.config.mask_truncated_completions:
            not_trunc = (~truncated).float().unsqueeze(-1)
            # Only apply truncation mask if at least one non-truncated sample remains
            if float((effective_mask * not_trunc).sum().item()) > 0:
                effective_mask = effective_mask * not_trunc

        replay_map = router_trace if self.config.enable_router_replay else None

        ref_action_lps: torch.Tensor | None = None
        if self.ref_model is not None:
            with torch.no_grad():
                ref_full_lps, _ = self.ref_model.compute_per_token_logprobs(
                    sequences,
                    temperature=self.config.temperature,
                    router_replay=replay_map,
                )
                ref_action_lps = ref_full_lps[:, prompt_len - 1 :]

        last_stats = {"loss": 0.0, "policy_loss": 0.0, "kl_div": 0.0, "clip_fraction": 0.0}
        if float(effective_mask.sum().item()) > 0:
            self.policy.train()
            for _ in range(self.config.ppo_epochs):
                actor_full_lps, _ = self.policy.compute_per_token_logprobs(
                    sequences,
                    temperature=self.config.temperature,
                    router_replay=replay_map,
                )
                actor_action_lps = actor_full_lps[:, prompt_len - 1 :]

                loss, last_stats = compute_grpo_dapo_loss(
                    actor_log_probs=actor_action_lps,
                    rollout_log_probs=rollout_lps,
                    ref_log_probs=ref_action_lps,
                    advantages=advantages,
                    action_mask=effective_mask,
                    clip_eps_low=self.config.clip_eps_low,
                    clip_eps_high=self.config.clip_eps_high,
                    kl_beta=self.config.kl_beta,
                    loss_agg_mode=self.config.loss_agg_mode,
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

        return RLStepMetrics(
            loss=last_stats["loss"],
            policy_loss=last_stats["policy_loss"],
            kl_div=last_stats["kl_div"],
            mean_reward=float(rewards.float().mean().item()),
            reward_std=float(rewards.float().std(unbiased=False).item()),
            clip_fraction=last_stats["clip_fraction"],
            kept_group_ratio=kept_ratio,
        )
