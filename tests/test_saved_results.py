"""Offline data integrity checks for the published experiments."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_audit_of_archived_rounds():
    audit = runpy.run_path(str(ROOT / "scripts/audit_ablation.py"))["audit"]
    original = RESULTS / "qwen35_35b_gsm8k_ablation.json"
    derived = audit(original)
    assert derived == load_json("qwen35_35b_update_audit.json")
    assert [a["updated_rounds"] for a in derived["arms"]] == [12, 8, 10, 7]
    for arm in load_json(original.name)["ablation_arms"]:
        last = arm["eval_trajectory"][-1]
        assert last["num_eval"] == 1319
        assert round(100 * last["exact_hits"] / last["num_eval"], 2) == arm["final_pass_at_1"]


def test_study_summary_rebuilds_from_raw_records():
    scripts = runpy.run_path(str(ROOT / "scripts/summarize_studies.py"))
    summary = scripts["build_report"](RESULTS)
    assert summary == load_json("study_summary.json")
    assert len(summary["ddp"]["pairs"]) == 3
    assert len(summary["fixed_input"]) == 4
    assert all(mode["comparisons"] == 12 for mode in summary["fixed_input"].values())
    for method in ("atomic_bf16", "ordered_fp32", "disjoint"):
        assert len(summary[method]["post_update_natural_routing"]) == 9
        assert summary[method]["updates_per_arm"] == 4 * len(summary[method]["trained_seeds"])


def test_continuous_training_and_reloaded_decisions():
    run = load_json("qwen_r3_continuous.json")
    check = load_json("qwen_r3_reload.json")
    assert len(run["windows"]) == run["rounds"] == 6
    assert sum(w["optimizer_steps"] for w in run["windows"]) == run["optimizer_steps"] == 16
    for window in run["windows"]:
        expected = run["epochs"] if window["kept_groups"] else 0
        assert window["optimizer_steps"] == len(window["epochs"]) == expected
    assert check["trainable_params"] == run["trainable_params"]
    assert run["test_indices"] == check["test_indices"] == list(range(32))
    assert run["final_flags"] == check["flags"]
    assert run["final"]["strict_hits"] == check["metrics"]["strict_hits"]
    for key in ("base", "final"):
        assert sum(run[key + "_flags"]) == run[key]["exact_hits"]
