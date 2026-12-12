"""Token-permuted fused Grouped GEMM kernels for fine-grained SwiGLU MoE layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F

REDUCTIONS = ("atomic_bf16", "ordered_bf16", "atomic_fp32", "ordered_fp32")


class GroupedLinearFn(torch.autograd.Function):
    """Differentiable grouped linear projection backed by CUTLASS `torch._grouped_mm`.

    Args:
        x: Contiguous 2D BF16 tensor of shape `[M_total, in_features]` sorted by expert id.
        weight: 3D BF16 tensor of shape `[num_experts, out_features, in_features]`.
        offs: 1D int32 cumulative token counts of shape `[num_experts]`.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        out = torch._grouped_mm(x_c, weight.transpose(-1, -2), offs=offs)
        ctx.save_for_backward(x_c, weight, offs)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, weight, offs = ctx.saved_tensors
        go = grad_out.contiguous()
        grad_x = torch._grouped_mm(go, weight, offs=offs) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return grad_x, None, None
        # Keep x_c.transpose(0, 1) in column-major stride (1, K) so leading stride K remains 16-byte aligned
        # even when dynamic routed token total M_total is not divisible by 8.
        grad_w_t = torch._grouped_mm(x_c.transpose(0, 1), go, offs=offs)
        return grad_x, grad_w_t.transpose(-1, -2).contiguous(), None


def can_use_grouped_mm(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    """Return True when tensor device, dtype, and shapes satisfy CUTLASS `_grouped_mm` constraints."""
    if not hasattr(torch, "_grouped_mm"):
        return False
    if not (hidden_states.is_cuda and gate_up_weight.is_cuda and down_weight.is_cuda):
        return False
    if any(x.dtype != torch.bfloat16 for x in (hidden_states, gate_up_weight, down_weight)):
        return False
    _, two_inter, hidden_dim = gate_up_weight.shape
    inter_dim = two_inter // 2
    return (hidden_dim % 8 == 0) and (inter_dim % 8 == 0) and (two_inter % 8 == 0)


def reduce_expert_outputs(
    weighted_down: torch.Tensor,
    perm: torch.Tensor,
    token_indices: torch.Tensor,
    top_k: int,
    reduction: str,
) -> torch.Tensor:
    """Reduce pre-weighted rows in expert order to one output per token.

    perm maps each sorted row to its unique (token, slot) flat address.
    Atomic accumulation may reorder contributions to the same token on CUDA.
    Ordered modes invert the permutation before reducing the slot dimension.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"Unsupported reduction: {reduction}")
    rows, width = weighted_down.shape
    dtype = torch.float32 if reduction.endswith("_fp32") else weighted_down.dtype
    if reduction.startswith("atomic_"):
        out = weighted_down.new_zeros((rows // top_k, width), dtype=dtype)
        out.index_add_(0, token_indices, weighted_down.to(dtype))
    else:
        inverse = torch.empty_like(perm)
        inverse.scatter_(0, perm, torch.arange(rows, device=perm.device))
        slots = weighted_down.index_select(0, inverse).view(-1, top_k, width)
        if reduction == "ordered_bf16":
            # A diagnostic control. Round after each addition just like BF16 atomic addition.
            out = slots[:, 0]
            for slot in range(1, top_k):
                out = out + slots[:, slot]
        else:
            out = slots.sum(dim=1, dtype=dtype)
    return out.to(weighted_down.dtype)


def fused_grouped_swiglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    reduction: str = "atomic_bf16",
) -> torch.Tensor:
    """Execute top-k SwiGLU experts via token permutation and two fused `_grouped_mm` calls.

    Args:
        hidden_states: `[N_tokens, hidden_dim]` BF16 tensor.
        gate_up_weight: `[num_experts, 2 * intermediate_dim, hidden_dim]` BF16 tensor.
        down_weight: `[num_experts, hidden_dim, intermediate_dim]` BF16 tensor.
        top_k_index: `[N_tokens, top_k]` int64 expert indices.
        top_k_weights: `[N_tokens, top_k]` gating weights.
    """
    num_tokens, hidden_dim = hidden_states.shape
    if num_tokens == 0:
        return torch.zeros_like(hidden_states)

    num_experts = gate_up_weight.shape[0]
    top_k = top_k_index.shape[1]

    flat_experts = top_k_index.reshape(-1)
    perm = torch.argsort(flat_experts)
    sorted_experts = flat_experts.index_select(0, perm)
    token_indices = torch.div(perm, top_k, rounding_mode="floor")

    sorted_x = hidden_states.index_select(0, token_indices)
    sorted_weights = top_k_weights.reshape(-1).index_select(0, perm).to(hidden_states.dtype).unsqueeze(-1)

    counts = torch.bincount(sorted_experts, minlength=num_experts).to(torch.int32)
    offs = counts.cumsum(0).to(torch.int32)

    gate_up = GroupedLinearFn.apply(sorted_x, gate_up_weight, offs)
    gate, up = gate_up.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    down = GroupedLinearFn.apply(activated, down_weight, offs)

    weighted_down = down * sorted_weights
    return reduce_expert_outputs(weighted_down, perm, token_indices, top_k, reduction)


def loop_swiglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Reference device-agnostic SwiGLU expert dispatch used on CPU / FP32 / unaligned dims."""
    out = torch.zeros_like(hidden_states)
    num_experts = gate_up_weight.shape[0]
    flat_experts = top_k_index
    weights_cast = top_k_weights.to(hidden_states.dtype)

    for expert_idx in range(num_experts):
        token_idx, slot_idx = torch.where(flat_experts == expert_idx)
        if token_idx.numel() == 0:
            continue
        cur_x = hidden_states.index_select(0, token_idx)
        gate, up = F.linear(cur_x, gate_up_weight[expert_idx]).chunk(2, dim=-1)
        act = F.silu(gate) * up
        proj = F.linear(act, down_weight[expert_idx])
        slot_w = weights_cast[token_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, token_idx, proj * slot_w)
    return out
