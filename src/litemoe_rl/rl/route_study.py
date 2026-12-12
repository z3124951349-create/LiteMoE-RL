"""Token alignment and diagnostics for cached MoE generation."""

import torch


@torch.no_grad()
def restore_trainable_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Validate the full adapter/router state before changing any trainable tensors."""
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not parameters or parameters.keys() != state.keys():
        raise ValueError("Adapter checkpoint keys do not match trainable parameters")
    for name, param in parameters.items():
        tensor = state[name]
        if tensor.shape != param.shape or tensor.dtype != param.dtype or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid adapter tensor for {name}")
    for name, param in parameters.items():
        param.copy_(state[name])


def completion_mask(tokens: torch.Tensor, eos_ids: int | list[int]) -> torch.Tensor:
    """Include the first EOS, exclude padding and subsequent EOS tokens."""
    stops = torch.isin(tokens, torch.as_tensor(eos_ids, device=tokens.device)).long()
    return stops.cumsum(dim=1) - stops == 0


def predictor_mask(prompt_width: int, actions: torch.Tensor) -> torch.Tensor:
    """Map each action to the position whose logits were used to sample it."""
    if prompt_width <= 0 or actions.ndim != 2:
        raise ValueError("Expected a positive prompt width and [batch, completion] actions")
    return torch.nn.functional.pad(actions, (prompt_width - 1, 0), value=0)


def logprob_errors(scores: torch.Tensor, sampled: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Per-action absolute error against the actual sampling distribution, in nats."""
    if scores.shape != sampled.shape or mask.shape != scores.shape or not mask.any():
        raise ValueError("Expected matching shapes with at least one action")
    errors = (scores.detach() - sampled.to(scores.device)).abs()[mask.to(scores.device).bool()]
    if not torch.isfinite(errors).all():
        raise ValueError("Non-finite log-probability discrepancy")
    return {"mae": errors.mean().item(), "p95": torch.quantile(errors.float(), 0.95).item()}
