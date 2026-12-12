"""Isolate final-action credit with the same SFT checkpoint, schedule and a new task split."""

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
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-terminal", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.save_terminal and args.save_terminal.exists()):
        parser.error("Choose fresh output paths")
    original = json.loads(args.run.read_text(encoding="utf-8"))
    cfg = argparse.Namespace(**original["settings"])
    prompts = task_pairs(2202, cfg.rounds * 4)
    test = task_pairs(5505, cfg.num_eval)
    seen = prompts + task_pairs(1101, cfg.sft_steps * cfg.batch) + task_pairs(3303, cfg.num_eval) + task_pairs(4404, 64)
    if {(t.prices, t.seats, t.need) for t in seen} & {(t.prices, t.seats, t.need) for t in test}:
        raise ValueError("Held-out task overlap")
    random.Random(321).shuffle(prompts)
    policy = Policy(args.model_path, cfg.seed, cfg.upper)

    def restore(name):
        state = torch.load(args.save_dir / (name + ".pt"), weights_only=True, map_location="cpu")
        restore_trainable_state(policy.model, state)

    restore("sft")
    logs = reinforce(policy, prompts, "r3", cfg, terminal_only=True)
    if args.save_terminal:
        with args.save_terminal.open("xb") as stream:
            torch.save(policy.state(), stream)
    original_logs = original["arms"]["r3"]["rounds"]
    result = {
        "task_seed": 5505,
        "num_eval": cfg.num_eval,
        "first_batch_identical": logs[0]["trace_sha256"] == original_logs[0]["trace_sha256"],
        "terminal_rounds": logs,
        "evaluation": {"terminal": evaluate(policy, test, cfg.batch)},
    }
    for method in ("sft", "r2", "r3"):
        restore(method)
        print(method, flush=True)
        result["evaluation"][method] = evaluate(policy, test, cfg.batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
