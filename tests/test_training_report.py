"""Replay published decisions and audit paired results offline."""

import json
import runpy
from pathlib import Path

import pytest

from litemoe_rl.rl.ticket_env import task_pairs

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = runpy.run_path(str(ROOT / "scripts/report_training.py"))


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_decisions_and_denominators_rebuild_from_raw_logs():
    summary = REPORT["report"](RESULTS)
    assert summary == read("training_report.json")
    assert all(v["seeds"] == [42, 43, 44] for v in summary["pretraining"].values())
    for probe in summary["feedback"].values():
        assert probe["matched_trajectories"] == 256 and probe["unchanged_visible_trajectories"] == 64
        assert probe["outside_clip_unchanged"] == 0
    assert summary["credit"]["first_batch_identical"]
    assert summary["order"]["tasks"] == 128
    assert summary["matched"]["optimizer_steps"] == summary["agent"]["training"]["r3"]["optimizer_steps"]
    for policy in summary["order"]["policies"].values():
        assert 0 <= policy["all_correct"] <= policy["consistent_choices"] <= 128
        assert sum(policy["per_rotation"]) == policy["total_hits"]


def test_reject_modified_results():
    run = read("balance_quality.json")
    run["runs"][0]["eval"][-1]["layers"][0]["assignments"] += 1
    with pytest.raises(ValueError, match="Assignment"):
        REPORT["quality"](run)
    agent = read("ticket.json")
    agent["sft"]["hits"] += 1
    with pytest.raises(ValueError, match="Trajectory"):
        REPORT["analyze_ticket"](agent)


def test_no_task_overlap_even_if_external_slots_are_reordered():
    sets = [(1101, 640), (2202, 96), (3303, 256), (4404, 64), (5505, 256), (6606, 128)]
    previous = set()
    for seed, count in sets:
        current = {(tuple(sorted(zip(t.prices, t.seats, strict=True))), t.need) for t in task_pairs(seed, count)}
        assert not previous.intersection(current)
        previous.update(current)
