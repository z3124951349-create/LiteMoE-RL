"""Causal Transformer Backbone with RoPE, GQA, Depth-Scaled Sandwich Norm, and Fine-Grained MoE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from litemoe_rl.models.config import MoEConfig
from litemoe_rl.models.moe_layer import FineGrainedMoELayer, SwiGLUFFN


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in FP32 for numerical stability."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin_u = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with Rotary Positional Embeddings."""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            causal = torch.tril(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool))
            key_valid = attention_mask[:, None, None, :].bool()
            combined_mask = causal.unsqueeze(0).unsqueeze(0) & key_valid
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=combined_mask, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class MoETransformerBlock(nn.Module):
    """Transformer Block supporting Dense warm-up layers, Fine-Grained MoE, and Depth-Scaled Sandwich Norm."""

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx >= config.first_k_dense_replace
        self.use_sandwich_norm = config.use_sandwich_norm
        self.depth_scale = 1.0 / math.sqrt(layer_idx + 1.0) if config.use_sandwich_norm else 1.0

        self.input_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.post_attn_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps) if config.use_sandwich_norm else nn.Identity()
        )

        self.pre_ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.is_moe:
            self.ffn: nn.Module = FineGrainedMoELayer(config)
        else:
            self.ffn = SwiGLUFFN(config.hidden_size, config.intermediate_size)
        self.post_ffn_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps) if config.use_sandwich_norm else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        routed_experts_override: torch.Tensor | None = None,
        update_bias: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float]:
        attn_delta = self.post_attn_norm(self.attn(self.input_norm(x), cos, sin, attention_mask))
        x = x + self.depth_scale * attn_delta

        normed_x = self.pre_ffn_norm(x)
        if self.is_moe:
            assert isinstance(self.ffn, FineGrainedMoELayer)
            moe_out = self.ffn(
                normed_x,
                attention_mask=attention_mask,
                routed_experts_override=routed_experts_override,
                update_bias=update_bias,
            )
            x = x + self.depth_scale * self.post_ffn_norm(moe_out.hidden_states)
            return x, moe_out.selected_experts, moe_out.aux_loss, moe_out.z_loss, moe_out.max_load_violation

        dense_out = self.post_ffn_norm(self.ffn(normed_x))
        x = x + self.depth_scale * dense_out
        zero = torch.zeros((), device=x.device, dtype=torch.float32)
        return x, None, zero, zero, 0.0


@dataclass
class CausalLMOutput:
    """Structured forward output of MoECausalLM."""

    logits: torch.Tensor
    loss: torch.Tensor | None
    lm_loss: torch.Tensor | None
    aux_loss: torch.Tensor
    z_loss: torch.Tensor
    mean_max_vio: float
    routed_experts_by_layer: dict[int, torch.Tensor]


class MoECausalLM(nn.Module):
    """Fine-Grained MoE Causal Language Model for Pre-training & Verifiable RL Post-Training."""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([MoETransformerBlock(config, idx) for idx in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # Weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, FineGrainedMoELayer):
            module.reset_expert_parameters()

    @property
    def moe_layer_indices(self) -> list[int]:
        return [idx for idx, block in enumerate(self.layers) if block.is_moe]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        router_replay: dict[int, torch.Tensor] | None = None,
        update_router_bias: bool = False,
    ) -> CausalLMOutput:
        _, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = precompute_rope_cache(
            seq_len=seq_len,
            head_dim=self.config.head_dim,
            theta=self.config.rope_theta,
            device=input_ids.device,
        )

        total_aux = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        total_z = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        max_vios: list[float] = []
        routed_trace: dict[int, torch.Tensor] = {}

        for idx, block in enumerate(self.layers):
            override = router_replay.get(idx) if router_replay is not None else None
            x, selected, aux_l, z_l, max_vio = block(
                x,
                cos=cos,
                sin=sin,
                attention_mask=attention_mask,
                routed_experts_override=override,
                update_bias=update_router_bias,
            )
            if selected is not None:
                routed_trace[idx] = selected
                total_aux = total_aux + aux_l
                total_z = total_z + z_l
                max_vios.append(max_vio)

        num_moe = max(len(max_vios), 1)
        mean_aux = total_aux / float(num_moe)
        mean_z = total_z / float(num_moe)
        mean_vio = sum(max_vios) / float(len(max_vios)) if max_vios else 0.0

        logits = self.lm_head(self.final_norm(x))

        lm_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            aux_term = 0.0 if self.config.use_aux_loss_free else self.config.seq_aux_loss_coef * mean_aux
            total_loss = lm_loss + aux_term + self.config.router_z_loss_coef * mean_z

        return CausalLMOutput(
            logits=logits,
            loss=total_loss,
            lm_loss=lm_loss,
            aux_loss=mean_aux,
            z_loss=mean_z,
            mean_max_vio=mean_vio,
            routed_experts_by_layer=routed_trace,
        )

    def compute_per_token_logprobs(
        self,
        input_ids: torch.Tensor,
        temperature: float = 1.0,
        attention_mask: torch.Tensor | None = None,
        router_replay: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Compute per-token next-token log-probabilities with FP32 temperature scaling."""
        # A sampled sequence of length T never forwards its last token. Retain
        # compatibility with length-T traces captured by a full scoring pass.
        width = input_ids.size(1)
        if router_replay is not None:
            if set(router_replay) != set(self.moe_layer_indices):
                raise ValueError("Replay requires one trace for every MoE layer")
            lengths = {ids.size(1) for ids in router_replay.values()}
            if lengths == {width - 1}:
                width -= 1
            elif lengths and lengths != {width}:
                raise ValueError("Replay traces must all cover T-1 predictor positions or T scoring positions")
        out = self.forward(
            input_ids=input_ids[:, :width],
            attention_mask=None if attention_mask is None else attention_mask[:, :width],
            router_replay=router_replay,
            update_router_bias=False,
        )
        scaled_logits = out.logits[:, : input_ids.size(1) - 1, :].float() / float(temperature)
        log_probs_all = F.log_softmax(scaled_logits, dim=-1)
        target_tokens = input_ids[:, 1:].unsqueeze(-1)
        token_log_probs = torch.gather(log_probs_all, dim=-1, index=target_tokens).squeeze(-1)
        return token_log_probs, out.routed_experts_by_layer

    @torch.no_grad()
    def generate_with_rollout_traces(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Autoregressive rollout returning sequences, masks, rollout logprobs, truncation flags, and R3 traces."""
        if max_new_tokens < 1 or prompt_ids.shape[1] == 0 or temperature <= 0:
            raise ValueError("Positive temperature, prompt length and generation length required")
        was_training = self.training
        self.eval()

        bsz, prompt_len = prompt_ids.shape
        device = prompt_ids.device
        sequences = prompt_ids.clone()
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        rollout_lps: list[torch.Tensor] = []
        action_masks: list[torch.Tensor] = []
        traces: dict[int, list[torch.Tensor]] = {}

        for _ in range(max_new_tokens):
            out = self.forward(sequences, update_router_bias=False)
            # Keep prefill once and only the new prediction position on each
            # subsequent full-prefix pass. No post-generation rerouting.
            for layer, ids in out.routed_experts_by_layer.items():
                traces.setdefault(layer, []).append(ids.detach().clone() if not rollout_lps else ids[:, -1:].clone())
            next_logits = out.logits[:, -1, :].float() / max(float(temperature), 1e-6)
            log_probs = F.log_softmax(next_logits, dim=-1)
            probs = log_probs.exp()
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            if eos_token_id is not None:
                next_token = torch.where(finished, torch.full_like(next_token, eos_token_id), next_token)

            chosen_lp = torch.gather(log_probs, dim=-1, index=next_token.unsqueeze(-1)).squeeze(-1)
            active_step = (~finished).float()
            rollout_lps.append(chosen_lp * active_step)
            action_masks.append(active_step)

            sequences = torch.cat([sequences, next_token.unsqueeze(-1)], dim=-1)
            if eos_token_id is not None:
                finished = finished | (next_token == eos_token_id)
                if bool(finished.all()):
                    break

        full_router_trace = {layer: torch.cat(parts, dim=1) for layer, parts in traces.items()}

        rollout_log_probs = torch.stack(rollout_lps, dim=1)  # [B, C]
        action_mask = torch.stack(action_masks, dim=1)  # [B, C]
        truncated = ~finished if eos_token_id is not None else torch.zeros(bsz, dtype=torch.bool, device=device)

        if was_training:
            self.train()
        return sequences, action_mask, rollout_log_probs, truncated, full_router_trace
