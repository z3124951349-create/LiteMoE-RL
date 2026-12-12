"""Regression coverage for cached generation, numerical controls and reporting."""

import pytest
import torch

from litemoe_rl.models.grouped_gemm import REDUCTIONS, reduce_expert_outputs
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, compute_topk_flip_rate
from litemoe_rl.rl.metrics import FINAL_METRICS, summarize_updates
from litemoe_rl.rl.route_study import completion_mask, logprob_errors, predictor_mask, restore_trainable_state


class Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 4
        self.top_k = 2
        self.weight = torch.nn.Parameter(torch.eye(4))

    def forward(self, x):
        # Deliberately choose the bottom two so recomputing top-k would fail this test.
        logits = torch.nn.functional.linear(x.reshape(-1, 4), self.weight)
        values, indices = torch.topk(logits, 2, largest=False)
        return logits, values.softmax(-1), indices


def make_model():
    blocks = torch.nn.ModuleList()
    for _ in range(2):
        block = torch.nn.Module()
        block.gate, block.experts = Gate(), torch.nn.Identity()
        blocks.append(block)
    return blocks, HFRouterReplayController(blocks)


def test_capture_prefill_decode_order_and_replay_gradient():
    blocks, ctrl = make_model()
    ctrl.start_capture(2)
    expected = {0: [], 1: []}
    for width in (3, 1, 1):
        for layer, block in enumerate(blocks):
            _, _, chosen = block.gate(torch.randn(2, width, 4))
            expected[layer].append(chosen.view(2, width, 2))
    traces = ctrl.finish_capture(3, 3)
    assert ctrl.mode == "off"
    assert set(traces) == {0, 1}
    ctrl.set_mode("replay", {i: t.flatten(0, 1) for i, t in traces.items()})
    for layer, block in enumerate(blocks):
        trace = traces[layer]
        assert trace.device.type == "cpu" and trace.dtype == torch.int32
        assert torch.equal(trace, torch.cat(expected[layer], dim=1))
        _, weights, idx = block.gate(torch.randn(2, 5, 4))
        assert torch.equal(idx, trace.flatten(0, 1))
        torch.testing.assert_close(weights.sum(-1), torch.ones(10))
        weights[:, 0].sum().backward()
        assert block.gate.weight.grad.abs().sum() > 0


def test_capture_rejects_uncached_or_missing_layers_and_stale_references():
    blocks, ctrl = make_model()
    for widths in [(3, 4), (3, 1)]:
        ctrl.start_capture(2)
        for width in widths:
            blocks[0].gate(torch.randn(2, width, 4))
        with pytest.raises(ValueError, match="cached widths"):
            ctrl.finish_capture(3, 2)
        assert ctrl.mode == "off"
    with pytest.raises(ValueError, match="requires explicit"):
        ctrl.set_mode("measure")
    for refs in ({}, {0: torch.zeros(1, 2)}):
        ctrl.set_mode("replay", refs)
        with pytest.raises(ValueError, match="route shape"):
            blocks[0].gate(torch.randn(2, 3, 4))


def test_eos_and_next_token_alignment():
    valid = completion_mask(torch.tensor([[1, 8, 2, 0], [9, 9, 0, 0], [0, 2, 3, 4]]), [8, 9])
    assert valid.tolist() == [[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]]
    assert predictor_mask(3, valid)[0].tolist() == [0, 0, 1, 1, 0, 0]
    scores = (~valid).float() * 1e5
    assert logprob_errors(scores, torch.zeros_like(scores), valid) == {"mae": 0.0, "p95": 0.0}
    with pytest.raises(ValueError):
        logprob_errors(scores, scores, valid & False)


def test_masked_slot_overlap_ignores_permutation_and_padding():
    ref = torch.tensor([[[1, 2], [2, 3]], [[1, 2], [2, 3]]])
    new = torch.tensor([[[2, 1], [9, 8]], [[1, 4], [1, 4]]])
    mask = torch.tensor([[True, False], [True, False]])
    assert compute_topk_flip_rate(new, ref, mask) == 0.25
    with pytest.raises(ValueError, match="Mask"):
        compute_topk_flip_rate(new, ref, mask[:1])


@pytest.mark.parametrize("method", REDUCTIONS)
def test_permutation_reduction_output_and_gradients(method):
    original = torch.randn(15, 7, requires_grad=True)
    perm = torch.randperm(15)
    out = reduce_expert_outputs(original[perm], perm, perm // 3, 3, method)
    torch.testing.assert_close(out, original.view(5, 3, 7).sum(1))
    upstream = torch.randn_like(out)
    out.backward(upstream)
    torch.testing.assert_close(original.grad, upstream.repeat_interleave(3, dim=0))


def test_update_summary_uses_activity_not_nonzero_kl():
    zero = dict.fromkeys(FINAL_METRICS, 0.0)
    rows = [
        {**zero, "kept_group_ratio": 0},
        {**zero, "kept_group_ratio": 0.5},
        {**zero, "final_epoch_kl": 0.6, "kept_group_ratio": 1},
    ]
    result = summarize_updates(rows)
    assert result["updated_rounds"] == 2
    assert result["optimizer_steps"] is None
    assert result["updated_only"]["final_epoch_kl"] == 0.3
    assert result["all_rounds_including_placeholders"]["final_epoch_kl"] == 0.2
    assert summarize_updates(rows[:1])["updated_only"]["final_epoch_kl"] is None
    assert summarize_updates([])["rounds"] == 0
    explicit = summarize_updates([{**rows[0], "optimizer_steps": 4}, {**rows[2], "optimizer_steps": 0}])
    assert explicit["optimizer_steps"] == 4
    assert explicit["updated_only"]["final_epoch_kl"] == 0.0


def test_adapter_restore_checks_all_weights_before_mutation():
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
    model[0].requires_grad_(False)
    frozen = model[0].weight.clone()
    original = model[1].weight.clone()
    state = {"1.weight": torch.ones_like(original), "1.bias": torch.tensor([float("nan")])}
    with pytest.raises(ValueError, match="Invalid adapter"):
        restore_trainable_state(model, state)
    assert torch.equal(original, model[1].weight)
    with pytest.raises(ValueError, match="keys"):
        restore_trainable_state(model, model.state_dict())
    state["1.bias"] = torch.zeros_like(model[1].bias)
    restore_trainable_state(model, state)
    assert torch.equal(frozen, model[0].weight)
    assert torch.equal(state["1.weight"], model[1].weight)
