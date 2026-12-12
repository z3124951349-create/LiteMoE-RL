"""Sensitivity check at the original R3 update count, keeping the same ordered prompt stream."""

import argparse
import json
import random
from pathlib import Path

import torch
from train_ticket_agent import Policy, evaluate, reinforce

from litemoe_rl.rl.route_study import restore_trainable_state
from litemoe_rl.rl.ticket_env import task_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--order", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    source = json.loads(args.run.read_text(encoding="utf-8"))
    order = json.loads(args.order.read_text(encoding="utf-8"))
    target = sum(len(r["epochs"]) for r in source["arms"]["r3"]["rounds"])
    cfg = argparse.Namespace(**source["settings"])
    prompts = task_pairs(2202, cfg.rounds * 4)
    random.Random(321).shuffle(prompts)
    if target < 1 or target % cfg.epochs:
        raise ValueError("Need whole PPO windows")
    policy = Policy(args.model_path, cfg.seed, cfg.upper)
    state = torch.load(args.save_dir / "sft.pt", weights_only=True, map_location="cpu")
    restore_trainable_state(policy.model, state)
    logs = reinforce(policy, prompts, "r3", cfg, rotate=True, max_updates=target)
    if sum(len(r["epochs"]) for r in logs) != target:
        raise RuntimeError("Insufficient active groups for a matched budget")
    test = task_pairs(order["task_seed"], order["distinct_tasks"])
    result = {
        "target_updates": target,
        "rounds": logs,
        "task_seed": order["task_seed"],
        "matching_trajectory_hashes": sum(
            a["trace_sha256"] == b["trace_sha256"] for a, b in zip(logs, order["rounds"][: len(logs)], strict=True)
        ),
        "evaluation": [evaluate(policy, [t.rotate(i) for t in test], cfg.batch) for i in range(3)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
