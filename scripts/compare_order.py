"""Follow-up on option-order bias. Hold out fresh tasks and evaluate all three cyclic rotations."""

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
    parser.add_argument("--save-rotated", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.save_rotated and args.save_rotated.exists()):
        parser.error("Choose fresh output paths")
    cfg = argparse.Namespace(**json.loads(args.run.read_text(encoding="utf-8"))["settings"])
    prompts = task_pairs(2202, cfg.rounds * 4)
    held_out = task_pairs(6606, 128)
    seen = prompts + task_pairs(1101, cfg.sft_steps * cfg.batch) + task_pairs(3303, cfg.num_eval)
    seen += task_pairs(4404, 64) + task_pairs(5505, cfg.num_eval)

    def signature(t):
        return tuple(sorted(zip(t.prices, t.seats, strict=True))), t.need

    if {signature(t) for t in seen} & {signature(t) for t in held_out}:
        raise ValueError("Test overlap under an offer permutation")
    random.Random(321).shuffle(prompts)
    policy = Policy(args.model_path, cfg.seed, cfg.upper)

    def restore(name):
        params = torch.load(args.save_dir / (name + ".pt"), weights_only=True, map_location="cpu")
        restore_trainable_state(policy.model, params)

    restore("sft")
    logs = reinforce(policy, prompts, "r3", cfg, rotate=True)
    if args.save_rotated:
        with args.save_rotated.open("xb") as stream:
            torch.save(policy.state(), stream)
    result = {"task_seed": 6606, "distinct_tasks": len(held_out), "rounds": logs, "evaluation": {}}
    for method in ("rotated", "r3", "sft"):
        if method != "rotated":
            restore(method)
        print(method, flush=True)
        result["evaluation"][method] = [evaluate(policy, [t.rotate(i) for t in held_out], cfg.batch) for i in range(3)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".partial")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)


if __name__ == "__main__":
    main()
