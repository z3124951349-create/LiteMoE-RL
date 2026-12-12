"""Model-only action positions for multi-turn reinforcement learning."""

from dataclasses import dataclass

import torch


@dataclass
class ActionTrace:
    ids: torch.Tensor
    positions: list[int]
    actions: torch.Tensor
    active: torch.Tensor
    log_probs: torch.Tensor | None
    routes: dict[int, torch.Tensor]

    def validate(self, require_sampled: bool = True):
        b, width = self.ids.shape
        if (
            self.positions != sorted(set(self.positions))
            or not self.positions
            or self.positions[0] < 0
            or self.positions[-1] != width - 1
        ):
            raise ValueError("Invalid predictor positions")
        if self.actions.shape != (b, len(self.positions)) or self.active.shape != self.actions.shape:
            raise ValueError("Each action needs a predictor and an activity flag")
        if not self.active[:, 0].all() or (self.active[:, 1:] & ~self.active[:, :-1]).any():
            raise ValueError("Invalid action after termination")
        if self.log_probs is None:
            if require_sampled:
                raise ValueError("Missing sampled log probabilities")
        elif self.log_probs.shape != self.active.shape or not torch.isfinite(self.log_probs[self.active]).all():
            raise ValueError("Missing or nonfinite active log probability")
        if any(t.ndim != 2 or t.size(0) != b * width for t in self.routes.values()):
            raise ValueError("Routes must cover the unmodified predictor sequence")

    def mask(self):
        result = torch.zeros_like(self.ids, dtype=torch.bool)
        result[:, self.positions] = self.active
        return result

    def final_action(self):
        """Select the booking or the action exhausting the interaction budget."""
        index = self.active.long().sum(dim=1, keepdim=True) - 1
        return torch.zeros_like(self.active).scatter_(1, index, True)


def checked_sample_log_probs(scores: torch.Tensor, actions: torch.Tensor, active: torch.Tensor):
    """Fail on absent probabilities. A true selected log probability of zero is legal."""
    if scores is None or scores.shape[:-1] != actions.shape or actions.shape != active.shape:
        raise ValueError("Need aligned engine scores for every sampled action")
    selected = scores.float().log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(selected[active]).all():
        raise ValueError("Nonfinite log probability of an active action")
    return selected.masked_fill(~active, 0.0)
