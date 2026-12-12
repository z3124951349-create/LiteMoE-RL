"""Audit raw study files offline. Never select a checkpoint by evaluation performance."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from litemoe_rl.rl.ticket_env import ACTIONS, evaluation, task_pairs


def mean(xs):
    return round(fmean(xs), 7)


def quality(run):
    methods = {}
    seeds = {}
    for arm in run["runs"]:
        curve = arm["eval"]
        row = curve[-1]
        if row["step"] != run["steps"] or not all(x["predictions"] == row["predictions"] for x in curve):
            raise ValueError("Missing final checkpoint or inconsistent holdout")
        if any(x["assignments"] != row["predictions"] // (run["width"] - 1) * run["width"] * 4 for x in row["layers"]):
            raise ValueError("Assignment count does not match Top-4 routing")
        label = arm["method"]
        group = seeds.setdefault(arm["seed"], {})
        if label in group:
            raise ValueError("Duplicate arm")
        group[label] = row
        methods.setdefault(label, []).append(row)
    expected = {"none", "aux", "bias"}
    if len(seeds) < 2 or any(set(s) != expected for s in seeds.values()):
        raise ValueError("Unpaired seeds")
    return {
        name: {
            "seeds": sorted(seeds),
            "nll": mean(x["nll"] for x in rows),
            "nll_sd": round(stdev(x["nll"] for x in rows), 7),
            "paired_nll_delta_vs_none": [
                round(seeds[k][name]["nll"] - seeds[k]["none"]["nll"], 7) for k in sorted(seeds)
            ],
            "maxvio": mean(x["maxvio"] for x in rows),
            "entropy_normalized": mean(x["entropy_normalized"] for x in rows),
        }
        for name, rows in sorted(methods.items())
    }


def paired(a, b, tasks):
    """Percentage-point difference b-a, stratified paired bootstrap over table pairs."""
    rng = Random(2027)
    delta = [int(y) - int(x) for x, y in zip(a, b, strict=True)]
    by_visibility = {True: [], False: []}
    for i in range(0, len(tasks), 2):
        by_visibility[tasks[i].visible].append(delta[i] + delta[i + 1])
    draws = []
    for _ in range(4000):
        total = sum(sum(rng.choices(xs, k=len(xs))) for xs in by_visibility.values() if xs)
        draws.append(100 * total / len(tasks))
    draws.sort()
    return {
        "gain": delta.count(1),
        "loss": delta.count(-1),
        "delta_pp": 100 * sum(delta) / len(tasks),
        "bootstrap_95_pp": [draws[99], draws[3899]],
    }


def check_eval(data, tasks):
    trajectories = [[ACTIONS.index(a) for a in row] for row in data["actions"]]
    if evaluation(tasks, trajectories) != data:
        raise ValueError("Trajectory replay disagrees with logged counts")
    return [seq[-1] == t.answer + 3 for seq, t in zip(trajectories, tasks, strict=True)]


def analyze_ticket(run):
    settings = run["settings"]
    cases = task_pairs(run["task_seeds"][2], settings["num_eval"])
    sets = {"base": run["base"], "sft": run["sft"]}
    updates = {}
    if set(run["arms"]) != {"r2", "r3"}:
        raise ValueError("Missing RL arm")
    for name, arm in run["arms"].items():
        sets[name] = arm["eval"]
        rows = arm["rounds"]
        if [r["round"] for r in rows] != list(range(1, settings["rounds"] + 1)):
            raise ValueError("Incomplete training run")
        if any(len(r["epochs"]) != (settings["epochs"] if r["kept_groups"] else 0) for r in rows):
            raise ValueError("Skip accounting mismatch")
        diags = [r["diagnostics"] for r in rows]
        updates[name] = {
            "retained_groups": sum(r["kept_groups"] for r in rows),
            "effective_actions": sum(r["effective_actions"] for r in rows),
            "optimizer_steps": sum(len(r["epochs"]) for r in rows),
            "skips": sum(r["kept_groups"] == 0 for r in rows),
            "mean_flip_pct": mean(d["action_slot_flip_pct"] for d in diags),
            "mean_action_mae": {k: mean(d[k]["mae"] for d in diags) for k in ("free", "r2", "r3")},
        }
    flags = {name: check_eval(v, cases) for name, v in sets.items()}
    comparisons = [("base", "sft"), ("sft", "r2"), ("sft", "r3"), ("r2", "r3")]
    return {
        "evaluation": {name: {k: x for k, x in data.items() if k != "actions"} for name, data in sets.items()},
        "training": updates,
        "paired": {f"{a}_to_{b}": paired(flags[a], flags[b], cases) for a, b in comparisons},
    }


def feedback(run, probe):
    tasks = task_pairs(run["task_seeds"][2], run["settings"]["num_eval"])
    results = {}
    if set(probe) != {"sft", "r2", "r3"}:
        raise ValueError("Probe incomplete")
    for name, data in probe.items():
        observed, masked = data["reload"], data["redacted"]
        ref = run["sft"] if name == "sft" else run["arms"][name]["eval"]
        matched = sum(x == y for x, y in zip(observed["actions"], ref["actions"], strict=True))
        if matched != data["reload_matching_trajectories"]:
            raise ValueError("Incorrect reload count")
        check_eval(observed, tasks)
        check_eval(masked, tasks)
        z = data["zero_fill"]
        results[name] = {
            "matched_trajectories": matched,
            "hidden_hits": observed["hidden_hits"],
            "redacted_hidden_hits": masked["hidden_hits"],
            "hidden_pairs_solved": observed["both_correct"],
            "redacted_pairs_solved": masked["both_correct"],
            "unchanged_visible_trajectories": sum(
                x == y for x, y, t in zip(observed["actions"], masked["actions"], tasks, strict=True) if t.visible
            ),
            "zero_fill_actions": z["actions"],
            "outside_clip_unchanged": z["recorded"]["outside_clip"],
            "outside_clip_zero_fill": z["zero_filled"]["outside_clip"],
        }
    return results


def errors(tasks, trajectories):
    """Partition failures into mutually exclusive business-rule violations."""
    counts = {"timeout": 0, "insufficient_seats": 0, "more_expensive": 0, "correct": 0}
    for task, actions in zip(tasks, trajectories, strict=True):
        chosen = ACTIONS.index(actions[-1]) - 3
        if chosen < 0:
            label = "timeout"
        elif task.seats[chosen] < task.need:
            label = "insufficient_seats"
        elif chosen != task.answer:
            label = "more_expensive"
        else:
            label = "correct"
        counts[label] += 1
    return counts


def credit_assignment(original, credit):
    states = credit["evaluation"]
    cases = task_pairs(credit["task_seed"], credit["num_eval"])
    flags = {key: check_eval(row, cases) for key, row in states.items()}
    rounds = credit["terminal_rounds"]
    full = original["arms"]["r3"]["rounds"]
    if len(rounds) != len(full) or credit["task_seed"] in original["task_seeds"]:
        raise ValueError("Expected the same rollout budget and a new evaluation seed")
    if not all(r["credited_actions"] == 4 * r["kept_groups"] for r in rounds):
        raise ValueError("Each retained trajectory must contribute one terminal action")
    if credit["first_batch_identical"] != (full[0]["trace_sha256"] == rounds[0]["trace_sha256"]):
        raise ValueError("Invalid initial trajectory comparison")
    return {
        "first_batch_identical": credit["first_batch_identical"],
        "optimizer_steps": sum(len(r["epochs"]) for r in rounds),
        "credited_actions": sum(r["credited_actions"] for r in rounds),
        "errors": {key: errors(cases, row["actions"]) for key, row in states.items()},
        "r3_to_terminal": paired(flags["r3"], flags["terminal"], cases),
        "sft_to_terminal": paired(flags["sft"], flags["terminal"], cases),
    }


def compare_order(run, matched):
    tasks = task_pairs(run["task_seed"], run["distinct_tasks"])
    if set(run["evaluation"]) != {"sft", "r3", "rotated"}:
        raise ValueError("Need all three policies")
    out = {}
    pair_scores = {}
    if matched["task_seed"] != run["task_seed"]:
        raise ValueError("Evaluation tasks differ")
    views = {**run["evaluation"], "matched": matched["evaluation"]}
    for key, variants in views.items():
        if len(variants) != 3:
            raise ValueError("Expected all cyclic rotations")
        flags = [check_eval(row, [t.rotate(k) for t in tasks]) for k, row in enumerate(variants)]
        hits = [sum(x) for x in flags]
        all_correct = 0
        consistent = 0
        slot_counts = [0, 0, 0]
        for i, task in enumerate(tasks):
            guessed = [ACTIONS.index(row["actions"][i][-1]) - 3 for row in variants]
            if not task.visible:
                for slot in guessed:
                    if slot >= 0:
                        slot_counts[slot] += 1
            recovered = [(x + k) % 3 if x >= 0 else None for k, x in enumerate(guessed)]
            consistent += int(None not in recovered and len(set(recovered)) == 1)
            all_correct += int(all(x == task.answer for x in recovered))
        out[key] = {
            "total_hits": sum(hits),
            "per_rotation": hits,
            "all_correct": all_correct,
            "consistent_choices": consistent,
            "hidden_bookings_abc": slot_counts,
        }
        pair_scores[key] = [sum(int(row[i]) + int(row[i + 1]) for row in flags) for i in range(0, len(tasks), 2)]
    comparisons = {}
    for baseline, treatment in (("sft", "rotated"), ("r3", "rotated"), ("sft", "matched"), ("r3", "matched")):
        # Resample the original counterfactual unit including its six correlated evaluations.
        rng = Random(2027)
        strata = {True: [], False: []}
        for i, (x, y) in enumerate(zip(pair_scores[baseline], pair_scores[treatment], strict=True)):
            strata[tasks[2 * i].visible].append(y - x)
        draws = sorted(
            100 * sum(sum(rng.choices(v, k=len(v))) for v in strata.values() if v) / (3 * len(tasks))
            for _ in range(4000)
        )
        comparisons[baseline + "_to_" + treatment] = {
            "delta_pp": round(100 * (out[treatment]["total_hits"] - out[baseline]["total_hits"]) / (3 * len(tasks)), 6),
            "bootstrap_95_pp": [round(draws[99], 6), round(draws[3899], 6)],
        }
    return {
        "tasks": len(tasks),
        "updated_steps": sum(len(r["epochs"]) for r in run["rounds"]),
        "retained_groups": sum(r["kept_groups"] for r in run["rounds"]),
        "policies": out,
        "comparisons": comparisons,
    }


def report(folder):
    def read(file):
        return json.loads((folder / file).read_text(encoding="utf-8"))

    run = read("ticket.json")
    order = read("ticket_order.json")
    matched = read("ticket_matched.json")
    steps = sum(len(r["epochs"]) for r in matched["rounds"])
    if steps != matched["target_updates"] or steps != sum(len(r["epochs"]) for r in run["arms"]["r3"]["rounds"]):
        raise ValueError("Mismatched optimizer step count")
    hashes = sum(r["trace_sha256"] == order["rounds"][i]["trace_sha256"] for i, r in enumerate(matched["rounds"]))
    if hashes != matched["matching_trajectory_hashes"]:
        raise ValueError("Incorrect repeated-prefix count")
    return {
        "pretraining": quality(read("balance_quality.json")),
        "agent": analyze_ticket(run),
        "feedback": feedback(run, read("ticket_feedback.json")),
        "decision_errors": {
            k: errors(task_pairs(run["task_seeds"][2], run["settings"]["num_eval"]), data["actions"])
            for k, data in (
                ("base", run["base"]),
                ("sft", run["sft"]),
                ("r2", run["arms"]["r2"]["eval"]),
                ("r3", run["arms"]["r3"]["eval"]),
            )
        },
        "credit": credit_assignment(run, read("ticket_credit.json")),
        "order": compare_order(order, matched),
        "matched": {"optimizer_steps": steps, "rounds": len(matched["rounds"]), "matching_hashes": hashes},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(report(args.results), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text + "\n")
    else:
        print(text)
