"""Fine-Grained Shared + Routed MoE Layer with Grouped GEMM, Aux-Loss-Free Balancing, and Router Replay."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.grouped_gemm import (
    can_use_grouped_mm,
    fused_grouped_swiglu_moe,
    loop_swiglu_moe,
)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network used for dense layers and shared experts."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


@dataclass
class MoERoutingOutput:
    """Routing telemetry and auxiliary terms returned by an MoE layer."""

    hidden_states: torch.Tensor
    selected_experts: torch.Tensor  # [B, T, K] int64 for Router Replay (R3)
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    expert_counts: torch.Tensor  # [E] float32 token counts
    max_load_violation: float


class FineGrainedMoELayer(nn.Module):
    """Fine-grained MoE combining shared SwiGLU experts with top-k routed experts.

    Supports:
    1. Fused CUTLASS `torch._grouped_mm` dispatch on packed 3D expert tensors (`[E, 2*I, D]`, `[E, D, I]`)
       with automatic fallback to loop dispatch on CPU or unaligned dimensions.
    2. Auxiliary-Loss-Free Load Balancing with cross-rank `all_reduce` count synchronization under DDP.
    3. Router Replay (`R3`) via `routed_experts_override` during multi-epoch RL policy updates.
    """

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config
        self.num_experts = config.num_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.top_k = config.top_k
        self.scoring_func = config.scoring_func
        self.routed_scaling_factor = config.routed_scaling_factor
        self.use_aux_loss_free = config.use_aux_loss_free
        self.bias_update_speed = config.bias_update_speed
        self.dispatch_mode = config.dispatch_mode

        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_size, self.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.intermediate_size))

        if config.num_shared_experts > 0:
            shared_dim = config.moe_intermediate_size * config.num_shared_experts
            self.shared_experts: nn.Module | None = SwiGLUFFN(config.hidden_size, shared_dim)
        else:
            self.shared_experts = None

        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self.reset_expert_parameters()

    def reset_expert_parameters(self) -> None:
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)
        nn.init.normal_(self.down_proj, mean=0.0, std=0.02)

    def _compute_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        logits_fp32 = router_logits.float()
        if self.scoring_func == "sigmoid":
            return torch.sigmoid(logits_fp32)
        return F.softmax(logits_fp32, dim=-1)

    @torch.no_grad()
    def update_expert_bias(self, expert_counts: torch.Tensor) -> None:
        """Update routing bias outside the gradient graph (synchronized across DP ranks if distributed)."""
        if not self.use_aux_loss_free:
            return
        global_counts = expert_counts.detach().float().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        total = global_counts.sum()
        if total <= 0:
            return
        avg_load = total / float(self.num_experts)
        load_error = avg_load - global_counts
        self.expert_bias.add_(self.bias_update_speed * torch.sign(load_error))

    @staticmethod
    def compute_max_vio(expert_counts: torch.Tensor) -> float:
        """Compute MaxVio = max_i(load_i - avg_load) / avg_load."""
        total = float(expert_counts.sum().item())
        if total <= 0:
            return 0.0
        avg = total / expert_counts.numel()
        return float(((expert_counts.float().max().item()) - avg) / max(avg, 1e-8))

    def _should_use_grouped_mm(self, flat_x: torch.Tensor) -> bool:
        if self.dispatch_mode == "loop":
            return False
        if self.dispatch_mode == "grouped_mm":
            return can_use_grouped_mm(flat_x, self.gate_up_proj, self.down_proj)
        return can_use_grouped_mm(flat_x, self.gate_up_proj, self.down_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        routed_experts_override: torch.Tensor | None = None,
        update_bias: bool = False,
    ) -> MoERoutingOutput:
        bsz, seq_len, hidden_dim = hidden_states.shape
        router_logits = self.router(hidden_states)
        scores = self._compute_scores(router_logits)

        z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2)
        if attention_mask is not None:
            mask_f = attention_mask.float()
            z_loss = (z_loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        else:
            z_loss = z_loss.mean()

        if routed_experts_override is not None:
            selected_experts = routed_experts_override.long()
        else:
            selection_scores = scores + self.expert_bias.view(1, 1, -1) if self.use_aux_loss_free else scores
            _, selected_experts = torch.topk(selection_scores, k=self.top_k, dim=-1)

        top_scores = torch.gather(scores, dim=-1, index=selected_experts)
        gate_weights = top_scores / top_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        gate_weights = (gate_weights * self.routed_scaling_factor).to(hidden_states.dtype)

        one_hot = F.one_hot(selected_experts, num_classes=self.num_experts).float()
        if attention_mask is not None:
            valid = attention_mask.float().unsqueeze(-1).unsqueeze(-1)
            one_hot = one_hot * valid
            active_tokens = attention_mask.float().sum().clamp_min(1.0)
        else:
            active_tokens = float(bsz * seq_len)

        expert_counts = one_hot.sum(dim=(0, 1, 2))

        probs_norm = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        if attention_mask is not None:
            mean_prob = (probs_norm * attention_mask.float().unsqueeze(-1)).sum(dim=(0, 1)) / active_tokens
        else:
            mean_prob = probs_norm.mean(dim=(0, 1))
        frac_routed = expert_counts / (active_tokens * float(self.top_k))
        aux_loss = float(self.num_experts) * torch.sum(mean_prob * frac_routed)

        if update_bias and self.training and routed_experts_override is None:
            self.update_expert_bias(expert_counts)

        flat_x = hidden_states.reshape(-1, hidden_dim)
        flat_experts = selected_experts.reshape(-1, self.top_k)
        flat_weights = gate_weights.reshape(-1, self.top_k)

        if self._should_use_grouped_mm(flat_x):
            routed_flat = fused_grouped_swiglu_moe(
                flat_x, self.gate_up_proj, self.down_proj, flat_experts, flat_weights
            )
        else:
            routed_flat = loop_swiglu_moe(flat_x, self.gate_up_proj, self.down_proj, flat_experts, flat_weights)

        routed_out = routed_flat.view(bsz, seq_len, hidden_dim)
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
