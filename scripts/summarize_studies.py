"""Summarize paired A100 experiments from saved JSON without a CUDA environment."""

import argparse
import json
from pathlib import Path
from statistics import fmean, stdev


def avg(values):
    return round(fmean(values), 8)


def summarize_ddp(runs):
    """Each seed contributes one 10-point mean per condition."""
    seeds = []
    for run in runs:
        on, off = run["aux_loss_free"], run["unbalanced_no_bias"]
        for key in ("seed", "world_size", "timed_tokens", "data", "micro_batch_size", "seq_len", "total_params"):
            if on[key] != off[key]:
                raise ValueError(f"Unpaired DDP configuration: {key}")
        row = {"seed": on["seed"]}
        if on["seed"] in [s["seed"] for s in seeds]:
            raise ValueError("Duplicate seed")
        for mode, arm in (("balanced", on), ("unbalanced", off)):
            tail = arm["history"][-10:]
            if [r["step"] for r in tail] != list(range(910, 1001, 10)) or arm["steps"] != 1000:
                raise ValueError("Expected samples at steps 910, 920, ..., 1000")
            row[mode] = {
                "tail_maxvio": avg(r["max_vio"] for r in tail),
                "tail_train_loss": avg(r["lm_loss"] for r in tail),
                "tokens_per_sec": arm["steady_tok_per_sec"],
            }
        seeds.append(row)
    result = {"pairs": seeds}
    for mode in ("balanced", "unbalanced"):
        result[mode] = {k: avg(s[mode][k] for s in seeds) for k in seeds[0][mode]}
        result[mode]["tail_maxvio_sample_sd"] = round(stdev(s[mode]["tail_maxvio"] for s in seeds), 8)
    result["reduction_pct"] = round(
        100 * (1 - result["balanced"]["tail_maxvio"] / result["unbalanced"]["tail_maxvio"]), 5
    )
    return result


def summarize_reduction(data):
    """Use a baseline local to the same batch and mode. No cross-mode differences here."""
    methods = {}
    for batch in data["batches"]:
        for mode in batch["modes"]:
            if len(mode["trials"]) != data["repeats"]:
                raise ValueError("Incomplete repeated forwards")
            methods.setdefault(mode["method"], []).append(mode)
    output = {}
    for name, modes in methods.items():
        trials = [trial for mode in modes for trial in mode["trials"]]
        output[name] = {
            "comparisons": len(trials),
            "changed": sum(t["flip_pct"] > 0 for t in trials),
            "mean_flip_pct": avg(t["flip_pct"] for t in trials),
            "max_abs_logprob_error": max(t["max_abs_logprob_error"] for t in trials),
            "mean_forward_ms": avg(m["timed_forward_ms"] for m in modes),
        }
    return output


def summarize_routes(run):
    windows = run["windows"]
    if [w["seed"] for w in windows] != run["seeds"]:
        raise ValueError("Incomplete route study")
    retained = [w for w in windows if w["training_tokens"] > 0]
    arms = {}
    for window in windows:
        if bool(window["arms"]) != bool(window["training_tokens"]):
            raise ValueError("Training activity does not match the effective mask")
        seen = set()
        for arm in window["arms"]:
            key = f"{arm['mode']}_lr{arm['lr_scale']}_kl{arm['beta']}"
            if key in seen or len(arm["epochs"]) != run["epochs"]:
                raise ValueError("Duplicate or incomplete arm")
            seen.add(key)
            arms.setdefault(key, []).append(arm)
    if any(len(rows) != len(retained) for rows in arms.values()):
        raise ValueError("Unpaired route study")
    before = [w["before"] for w in windows]
    return {
        "seeds": run["seeds"],
        "trained_seeds": [w["seed"] for w in retained],
        "valid_tokens": sum(w["valid_tokens"] for w in windows),
        "training_tokens_per_arm": sum(w["training_tokens"] for w in retained),
        "updates_per_arm": len(retained) * run["epochs"],
        "before_r2_vs_r3_flip_pct": avg(b["r2_vs_r3_flip_pct"] for b in before),
        "before_mae": {k: avg(b[k]["mae"] for b in before) for k in ("eval", "r2", "r3")},
        "before_p95": {k: avg(b[k]["p95"] for b in before) for k in ("eval", "r2", "r3")},
        "post_update_natural_routing": {
            name: {k: avg(a["after"][k] for a in rows) for k in ("vs_r2_flip_pct", "vs_r3_flip_pct", "mae")}
            for name, rows in arms.items()
        },
    }


def build_report(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    return {
        "ddp": summarize_ddp([read(f"ddp_2gpu_1000_seed{seed}.json") for seed in (42, 43, 44)]),
        "fixed_input": summarize_reduction(read("reduction.json")),
        "atomic_bf16": summarize_routes(read("qwen_routes_atomic_bf16.json")),
        "ordered_fp32": summarize_routes(read("qwen_routes_ordered_fp32.json")),
        "disjoint": summarize_routes(read("qwen_routes_disjoint.json")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(build_report(args.results), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(text + "\n")
    else:
        print(text)
