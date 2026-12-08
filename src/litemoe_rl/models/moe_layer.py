"""Fine-Grained Shared + Routed MoE Layer with Aux-Loss-Free Balancing and RL Router Replay (R3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from litemoe_rl.models.config import MoEConfig


class SwiGLUFFN(nn.Module):
    """Standard SwiGLU Feed-Forward Expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


@dataclass
class MoERoutingOutput:
    """Telemetry and differentiable auxiliary terms returned by an MoE layer."""

    hidden_states: torch.Tensor
    selected_experts: torch.Tensor  # [B, T, K] int64 for Router Replay (R3)
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    expert_counts: torch.Tensor  # [E] float32 token counts
    max_load_violation: float


class FineGrainedMoELayer(nn.Module):
    """Fine-grained MoE combining always-active shared experts with top-k routed experts.

    Supports:
    1. Auxiliary-Loss-Free Load Balancing via dynamic per-expert routing bias updates:
       selection uses `scores + expert_bias`, while gating weights use unbiased `scores`.
    2. Sequence-wise balance loss & router Z-loss for stability comparisons.
    3. Router Replay (R3): accepts `routed_experts_override` during RL actor updates so
       off-policy discrete top-k jumps do not destabilize importance sampling ratios.
    """

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config
        self.num_experts = config.num_routed_experts
        self.top_k = config.top_k
        self.scoring_func = config.scoring_func
        self.routed_scaling_factor = config.routed_scaling_factor
        self.use_aux_loss_free = config.use_aux_loss_free
        self.bias_update_speed = config.bias_update_speed

        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUFFN(config.hidden_size, config.moe_intermediate_size) for _ in range(self.num_experts)]
        )

        if config.num_shared_experts > 0:
            shared_dim = config.moe_intermediate_size * config.num_shared_experts
            self.shared_experts: nn.Module | None = SwiGLUFFN(config.hidden_size, shared_dim)
        else:
            self.shared_experts = None

        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))

    def _compute_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        logits_fp32 = router_logits.float()
        if self.scoring_func == "sigmoid":
            return torch.sigmoid(logits_fp32)
        return F.softmax(logits_fp32, dim=-1)

    @torch.no_grad()
    def update_expert_bias(self, expert_counts: torch.Tensor) -> None:
        """Update routing bias without gradients to equalize expert load (Aux-Loss-Free balancing)."""
        if not self.use_aux_loss_free:
            return
        total = expert_counts.sum()
        if total <= 0:
            return
        avg_load = total / float(self.num_experts)
        load_error = avg_load - expert_counts.float()
        self.expert_bias.add_(self.bias_update_speed * torch.sign(load_error))

    @staticmethod
    def compute_max_vio(expert_counts: torch.Tensor) -> float:
        """Compute MaxVio = max_i(load_i - avg_load) / avg_load."""
        total = float(expert_counts.sum().item())
        if total <= 0:
            return 0.0
        avg = total / expert_counts.numel()
        return float(((expert_counts.float().max().item()) - avg) / max(avg, 1e-8))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        routed_experts_override: torch.Tensor | None = None,
        update_bias: bool = False,
    ) -> MoERoutingOutput:
        bsz, seq_len, hidden_dim = hidden_states.shape
        router_logits = self.router(hidden_states)  # [B, T, E]
        scores = self._compute_scores(router_logits)  # [B, T, E] in fp32

        # Router Z-loss penalizes overly large router logits to avoid FP16/BF16 overflow spikes
        z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2)
        if attention_mask is not None:
            mask_f = attention_mask.float()
            z_loss = (z_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        else:
            z_loss = z_loss.mean()

        if routed_experts_override is not None:
            # Router Replay (R3): replay exact rollout expert indices while differentiating actor gate scores
            selected_experts = routed_experts_override.long()
        else:
            selection_scores = scores + self.expert_bias.view(1, 1, -1) if self.use_aux_loss_free else scores
            _, selected_experts = torch.topk(selection_scores, k=self.top_k, dim=-1)

        # Gather unbiased scores for the chosen top-k experts and normalize across top-k
        top_scores = torch.gather(scores, dim=-1, index=selected_experts)  # [B, T, K]
        gate_weights = top_scores / top_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        gate_weights = (gate_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        # Token-to-expert counts (respecting attention mask when provided)
        one_hot = F.one_hot(selected_experts, num_classes=self.num_experts).float()  # [B, T, K, E]
        if attention_mask is not None:
            valid = attention_mask.float().unsqueeze(-1).unsqueeze(-1)
            one_hot = one_hot * valid
            active_tokens = attention_mask.float().sum().clamp_min(1.0)
        else:
            active_tokens = float(bsz * seq_len)

        expert_counts = one_hot.sum(dim=(0, 1, 2))  # [E]

        # Sequence-wise / batch-wise Switch auxiliary balance loss
        probs_norm = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        if attention_mask is not None:
            mean_prob = (probs_norm * attention_mask.float().unsqueeze(-1)).sum(dim=(0, 1)) / active_tokens
        else:
            mean_prob = probs_norm.mean(dim=(0, 1))
        frac_routed = expert_counts / (active_tokens * float(self.top_k))
        aux_loss = float(self.num_experts) * torch.sum(mean_prob * frac_routed)

        if update_bias and self.training and routed_experts_override is None:
            self.update_expert_bias(expert_counts.detach())

        # Dispatch tokens across experts
        flat_x = hidden_states.reshape(-1, hidden_dim)
        flat_experts = selected_experts.reshape(-1, self.top_k)
        flat_weights = gate_weights.reshape(-1, self.top_k)
        routed_out = torch.zeros_like(flat_x)

        for expert_idx, expert_module in enumerate(self.experts):
            token_idx, slot_idx = torch.where(flat_experts == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_input = flat_x.index_select(0, token_idx)
            expert_output = expert_module(expert_input)
            slot_weight = flat_weights[token_idx, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_idx, expert_output * slot_weight)

        routed_out = routed_out.view(bsz, seq_len, hidden_dim)
        if self.shared_experts is not None:
            routed_out = routed_out + self.shared_experts(hidden_states)

        return MoERoutingOutput(
            hidden_states=routed_out,
            selected_experts=selected_experts,
            aux_loss=aux_loss,
            z_loss=z_loss,
            expert_counts=expert_counts.detach(),
            max_load_violation=self.compute_max_vio(expert_counts.detach()),
        )
