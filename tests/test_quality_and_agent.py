"""Holdout, multi-turn alignment, reward and importance-sampling regression tests."""

import pytest
import torch

from litemoe_rl.quality import layer_metrics, route_counts, split_documents
from litemoe_rl.rl.action_trace import ActionTrace, checked_sample_log_probs
from litemoe_rl.rl.grpo_dapo import compute_grpo_dapo_loss
from litemoe_rl.rl.ticket_env import Episode, TicketTask, evaluation, task_pairs


def test_holdout_deduplicates_before_split():
    rows = [{"question": f"Which line {i}?", "answer": str(i)} for i in range(200)]
    rows.append({"question": " WHICH    LINE 7? ", "answer": "must not appear"})
    train, dev = split_documents(rows)
    assert train and dev and not set(train).intersection(dev)
    assert len(train) + len(dev) == 200
    assert all("must not appear" not in x for x in train + dev)
    assert split_documents(rows) == (train, dev)


def test_pooled_routing_counts_do_not_depend_on_last_microbatch():
    # Three vs one active token. Averaging normalized microbatches would falsely imply perfect balance.
    a = route_counts({2: torch.tensor([[[0], [0], [0]]])}, 2)
    b = route_counts({2: torch.tensor([[[1], [0], [0]]])}, 2, torch.tensor([[True, False, False]]))
    assert layer_metrics(a + b) == layer_metrics(b + a)
    assert layer_metrics(a + b)[0]["maxvio"] == 0.5
    assert layer_metrics(a + b)[0]["assignments"] == 4
    assert layer_metrics(a + b)[0]["entropy_normalized"] == pytest.approx(0.811278)
    assert layer_metrics(torch.ones(2, 3))[0]["maxvio"] == 0.0
    with pytest.raises(ValueError):
        layer_metrics(torch.zeros(1, 4))
    with pytest.raises(ValueError):
        route_counts({0: torch.tensor([[[1], [1]]])}, 2, torch.tensor([[1]]))


def test_feedback_changes_correct_action_with_identical_prompt():
    cases = task_pairs(3303, 256)
    changed = 0
    for x, y in zip(cases[::2], cases[1::2], strict=True):
        if x.visible:
            continue
        assert x.prompt(True) == y.prompt(True)
        assert x.answer != y.answer and x.observation(x.answer) != y.observation(x.answer)
        changed += 1
    assert changed == 96
    reference = evaluation(cases, [task.expert() for task in cases])
    assert reference["hits"] == 256 and reference["both_correct"] == 96
    assert reference["visible_no_call"] == 64
    guess = evaluation(cases, [[3] for _ in cases])
    assert guess["both_correct"] == 0


def test_no_reward_for_repeated_tools_or_invalid_booking():
    task = TicketTask((10, 20, 30), (1, 3, 5), 3, False)
    assert task.answer == 1
    ep = Episode(task)
    with pytest.raises(ValueError):
        _ = ep.reward
    for _ in range(4):
        ep.step(0)
    assert ep.done and ep.repeats == 3 and ep.reward == 0
    with pytest.raises(ValueError):
        ep.step(4)
    booking = Episode(task)
    booking.step(3)
    assert booking.done and not booking.correct


def test_rotation_preserves_the_offer_not_its_label():
    for task in task_pairs(293, 32):
        views = [task.rotate(k) for k in range(3)]
        assert {x.answer for x in views} == {0, 1, 2}
        assert all((x.answer + k) % 3 == task.answer for k, x in enumerate(views))
        assert all(x.prices[x.answer] == task.prices[task.answer] for x in views)
        assert task.rotate(3) == task


def test_trace_drops_tool_positions_and_post_terminal_actions():
    trace = ActionTrace(
        torch.tensor([[2, 1, 6, 7, 8], [3, 2, 6, 7, 9]]),
        [1, 4],
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([[True, True], [True, False]]),
        None,
        {},
    )
    with pytest.raises(ValueError, match="Missing sampled"):
        trace.validate()
    trace.validate(require_sampled=False)
    assert trace.final_action().tolist() == [[0, 1], [1, 0]]
    assert trace.mask().tolist() == [[0, 1, 0, 0, 1], [0, 1, 0, 0, 0]]
    logits = torch.zeros((2, 5, 3), requires_grad=True)
    lp = checked_sample_log_probs(logits[:, trace.positions], trace.actions, trace.active)
    trace.log_probs = lp.detach().clone()
    trace.validate()
    loss, stats = compute_grpo_dapo_loss(
        lp, trace.log_probs, None, torch.tensor([1.0, -1.0]), trace.active.float(), kl_beta=0
    )
    assert stats["clip_fraction"] == 0
    loss.backward()
    assert torch.equal(logits.grad.abs().sum(-1) > 0, trace.mask())
    trace.log_probs[1, 0] = torch.nan
    with pytest.raises(ValueError):
        trace.validate()


def test_missing_engine_scores_are_not_replaced_with_zero():
    action = torch.tensor([0])
    valid = torch.tensor([True])
    with pytest.raises(ValueError):
        checked_sample_log_probs(None, action, valid)
    with pytest.raises(ValueError):
        checked_sample_log_probs(torch.tensor([[-torch.inf, 0.0]]), action, valid)
    certain = checked_sample_log_probs(torch.tensor([[0.0, -torch.inf]]), action, valid)
    assert certain.item() == 0.0
    uniform = checked_sample_log_probs(torch.zeros(1, 6), action, valid)
    assert uniform.exp().item() == pytest.approx(1 / 6)
