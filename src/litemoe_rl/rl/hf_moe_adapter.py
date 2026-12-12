"""Grouped expert dispatch, scoring-pass replay (R2) and cached rollout replay (R3)."""

from __future__ import annotations

import types
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from litemoe_rl.models.grouped_gemm import REDUCTIONS, can_use_grouped_mm, fused_grouped_swiglu_moe


def patch_hf_moe_grouped_gemm(model: nn.Module, reduction: str = "atomic_bf16") -> int:
    """Replace Python-loop 3D SwiGLU expert dispatch in HuggingFace MoE blocks with `_grouped_mm`.

    Targets modules exposing 3D `gate_up_proj: [E, 2*I, D]` and `down_proj: [E, D, I]` parameters
    (such as `Qwen3_5MoeExperts`), preserving fallback to the original method when not on BF16 CUDA.
    Returns the number of patched expert modules.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"Unsupported reduction: {reduction}")
    patched = 0
    for module in model.modules():
        if not (hasattr(module, "gate_up_proj") and hasattr(module, "down_proj") and hasattr(module, "num_experts")):
            continue
        gup = getattr(module, "gate_up_proj")
        dn = getattr(module, "down_proj")
        if not (isinstance(gup, nn.Parameter) and isinstance(dn, nn.Parameter) and gup.ndim == 3 and dn.ndim == 3):
            continue
        module._litemoe_reduction = reduction
        if getattr(module, "_litemoe_grouped_patched", False):
            continue

        orig_forward = module.forward

        def _fast_forward(
            self_mod: nn.Module,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
            _orig=orig_forward,
        ) -> torch.Tensor:
            if can_use_grouped_mm(hidden_states, self_mod.gate_up_proj, self_mod.down_proj):
                return fused_grouped_swiglu_moe(
                    hidden_states,
                    self_mod.gate_up_proj,
                    self_mod.down_proj,
                    top_k_index.long(),
                    top_k_weights,
                    reduction=self_mod._litemoe_reduction,
                )
            return _orig(hidden_states, top_k_index, top_k_weights)

        module.forward = types.MethodType(_fast_forward, module)
        module._litemoe_grouped_patched = True
        patched += 1
    return patched


def compute_topk_flip_rate(
    current_indices: torch.Tensor,
    reference_indices: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> float:
    """Compute fraction of top-k expert assignments that differ between `current` and `reference`."""
    if current_indices.shape != reference_indices.shape:
        raise ValueError(f"Shape mismatch: {current_indices.shape} vs {reference_indices.shape}")
    top_k = current_indices.shape[-1]
    matches = (current_indices.unsqueeze(-1) == reference_indices.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
    flip_per_token = (1.0 - matches / float(top_k)).reshape(-1)
    if token_mask is not None:
        if token_mask.numel() != flip_per_token.numel():
            raise ValueError("Mask must cover all route positions")
        m = token_mask.reshape(-1).float().to(flip_per_token.device)
        denom = m.sum().clamp_min(1.0)
        return float(((flip_per_token * m).sum() / denom).item())
    return float(flip_per_token.mean().item())


class HFRouterReplayController:
    """Controller for recording, measuring and replaying Top-K expert routes across HF MoE layers.

    Includes optional Full-Simplex Router KL Anchoring (`anchor_simplex=True`) during `replay` mode:
    when Top-K router probabilities are renormalized over the replayed index subset `T^{R3}`, the full
    E-way softmax partition function `Z_E = sum_{m=1}^E exp(z_m)` algebraically cancels, leaving all
    `E - K` non-replayed expert logits in the RL policy gradient null space. Computing a full-simplex KL
    divergence against the reference router weights restores calibrated coupling across all `E` experts.
    """

    def __init__(self, model: nn.Module) -> None:
        self.routers: list[tuple[int, nn.Module]] = []
        self._orig_forwards: dict[int, callable] = {}
        self._anchor_weights_cpu: dict[int, torch.Tensor] = {}
        self.mode: Literal["off", "record", "measure", "replay", "capture"] = "off"
        self._chunks: dict[int, list[torch.Tensor]] = {}
        self._batch_size = 0
        self.anchor_simplex: bool = False
        self.recorded_indices: dict[int, torch.Tensor] = {}
        self.reference_indices: dict[int, torch.Tensor] = {}
        self.token_mask: torch.Tensor | None = None
        self.flip_rates_by_layer: dict[int, float] = {}
        self.router_kl_terms: list[torch.Tensor] = []

        layer_idx = 0
        for mod in model.modules():
            if hasattr(mod, "gate") and hasattr(mod, "experts"):
                gate = getattr(mod, "gate")
                if isinstance(gate, nn.Module) and hasattr(gate, "top_k") and hasattr(gate, "weight"):
                    self._anchor_weights_cpu[layer_idx] = gate.weight.detach().cpu().clone()
                    self.routers.append((layer_idx, gate))
                    self._install_hook(layer_idx, gate)
                    layer_idx += 1

    def refresh_anchor_weights(self) -> None:
        """Snapshot current router weights as the reference anchor distribution for simplex KL."""
        for layer_idx, gate in self.routers:
            self._anchor_weights_cpu[layer_idx] = gate.weight.detach().cpu().clone()

    def _install_hook(self, layer_idx: int, gate: nn.Module) -> None:
        orig_fwd = gate.forward
        self._orig_forwards[layer_idx] = orig_fwd

        def _wrapped_gate_forward(self_gate: nn.Module, hidden_states: torch.Tensor):
            if self.mode != "replay":
                # Observe the gate's actual indices, including its own precision
                # and tie-breaking policy. Never replace it while recording.
                result = orig_fwd(hidden_states)
                if self.mode == "off":
                    return result
                idx = result[2].detach()
                if self.mode == "capture":
                    if idx.ndim != 2 or idx.shape[0] % self._batch_size:
                        raise ValueError("Expected flattened [batch * positions, top_k] router indices")
                    self._chunks[layer_idx].append(idx.reshape(self._batch_size, -1, idx.size(-1)).clone())
                elif self.mode == "record":
                    self.recorded_indices[layer_idx] = idx.to(device="cpu", dtype=torch.int32, copy=True)
                elif self.mode == "measure":
                    ref = self._reference(layer_idx, idx.shape)
                    self.flip_rates_by_layer[layer_idx] = compute_topk_flip_rate(
                        idx, ref.to(idx.device), self.token_mask
                    )
                return result

            hs = hidden_states.reshape(-1, self_gate.hidden_dim)
            router_logits = F.linear(hs, self_gate.weight)
            router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)

            ref_cpu = self._reference(layer_idx, (hs.shape[0], self_gate.top_k))
            replay_idx = ref_cpu.to(device=hs.device, dtype=torch.long)
            top_vals = torch.gather(router_probs, dim=-1, index=replay_idx)
            top_vals = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(router_logits.dtype)
            self.flip_rates_by_layer[layer_idx] = 0.0

            if self.anchor_simplex and self_gate.weight.requires_grad:
                log_router_probs = F.log_softmax(router_logits, dtype=torch.float32, dim=-1)
                with torch.no_grad():
                    w_ref = self._anchor_weights_cpu[layer_idx].to(device=hs.device, dtype=self_gate.weight.dtype)
                    ref_logits = F.linear(hs.detach(), w_ref)
                    log_p_ref = F.log_softmax(ref_logits, dtype=torch.float32, dim=-1)
                    p_ref = log_p_ref.exp()
                per_tok_kl = (p_ref * (log_p_ref - log_router_probs)).sum(dim=-1)
                if self.token_mask is not None:
                    m = self.token_mask.reshape(-1).float().to(per_tok_kl.device)
                    kl_layer = (per_tok_kl * m).sum() / m.sum().clamp_min(1.0)
                else:
                    kl_layer = per_tok_kl.mean()
                self.router_kl_terms.append(kl_layer)

            return router_logits, top_vals, replay_idx

        gate.forward = types.MethodType(_wrapped_gate_forward, gate)

    def _reference(self, layer: int, expected: tuple[int, ...]) -> torch.Tensor:
        ref = self.reference_indices.get(layer)
        if ref is None or ref.shape != expected:
            got = None if ref is None else tuple(ref.shape)
            raise ValueError(f"Layer {layer}: expected route shape {tuple(expected)}, got {got}")
        return ref

    def start_capture(self, batch_size: int) -> None:
        """Start cached, single-beam generation. No token-wise device-to-host transfers."""
        if batch_size < 1 or not self.routers:
            raise ValueError("Route capture needs at least one prompt and a supported router")
        self.set_mode("off")
        self._batch_size = batch_size
        self._chunks = {layer: [] for layer, _ in self.routers}
        self.mode = "capture"

    def finish_capture(self, prompt_width: int, generated_width: int) -> dict[int, torch.Tensor]:
        """Return [batch, prompt_width + generated_width - 1, top_k] prediction routes.

        The last generated token was never forwarded. Validate the cache contract
        instead of silently replaying shifted or duplicated routes.
        """
        if self.mode != "capture":
            raise ValueError("No active route capture")
        if min(prompt_width, generated_width) < 1:
            self.set_mode("off")
            raise ValueError("Need an active capture and positive prompt and generation lengths")
        expected = [prompt_width] + [1] * (generated_width - 1)
        try:
            traces = {}
            for layer, chunks in self._chunks.items():
                widths = [chunk.size(1) for chunk in chunks]
                if widths != expected:
                    raise ValueError(f"Layer {layer}: expected cached widths {expected}, got {widths}")
                traces[layer] = torch.cat(chunks, dim=1).to("cpu", dtype=torch.int32)
            return traces
        finally:
            self.set_mode("off")

    def set_mode(
        self,
        mode: Literal["off", "record", "measure", "replay"],
        reference_indices: dict[int, torch.Tensor] | None = None,
        token_mask: torch.Tensor | None = None,
        anchor_simplex: bool = False,
    ) -> None:
        if mode in ("replay", "measure") and reference_indices is None:
            raise ValueError(f"{mode} requires explicit reference indices")
        self._chunks.clear()
        self.reference_indices = reference_indices if reference_indices is not None else {}
        self.mode = mode
        self.token_mask = token_mask
        self.anchor_simplex = anchor_simplex
        self.router_kl_terms = []
        if mode == "record":
            self.recorded_indices = {}
        elif mode in ("measure", "replay"):
            self.flip_rates_by_layer = {}

    def total_router_kl(self, target_device: torch.device) -> torch.Tensor:
        """Mean full-simplex router KL across active trainable MoE layers in the current forward pass."""
        if not self.router_kl_terms:
            return torch.zeros((), device=target_device, dtype=torch.float32)
        stacked = torch.stack([t.to(target_device, dtype=torch.float32) for t in self.router_kl_terms])
        return stacked.mean()

    def snapshot_recorded(self) -> dict[int, torch.Tensor]:
        return {k: v.clone() for k, v in self.recorded_indices.items()}

    def mean_flip_rate(self) -> float:
        if not self.flip_rates_by_layer:
            return 0.0
        return sum(self.flip_rates_by_layer.values()) / float(len(self.flip_rates_by_layer))
