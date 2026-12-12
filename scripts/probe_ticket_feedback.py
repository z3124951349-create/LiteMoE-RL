"""Re-evaluate saved policies and intervene on observation values and recorded log probabilities."""

import argparse
import json
from pathlib import Path

import torch
from train_ticket_agent import Policy, evaluate

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.rl.route_study import restore_trainable_state
from litemoe_rl.rl.ticket_env import TicketTask, task_pairs


class RedactedTask(TicketTask):
    def observation(self, index):
        # Keep the queried identifier and all delimiters. Mask the two hidden fields only.
        if self.visible:
            return super().observation(index)
        return f"\nTool {'ABC'[index]}: price 00, seats 0.\nAction:"


@torch.no_grad()
def zero_fill_probe(policy, batch):
    """Counterfactual bookkeeping error at identical policy weights, before any update."""
    set_global_seed(7701)
    prompts = task_pairs(4404, 64)
    all_lp = []
    for start in range(0, len(prompts), batch):
        trace, _, _ = policy.interact(prompts[start : start + batch], "sample", variant=True)
        all_lp.append(trace.log_probs[trace.active].cpu())
    selected = torch.cat(all_lp)
    if not torch.isfinite(selected).all():
        raise ValueError("Sampled probabilities missing")
    report = {"actions": selected.numel(), "task_seed": 4404, "sampling_seed": 7701}
    for name, old in [("recorded", selected), ("zero_filled", torch.zeros_like(selected))]:
        ratio = (selected - old).exp()
        report[name] = {
            "mean_ratio": ratio.mean().item(),
            "outside_clip": int(((ratio < 0.80) | (ratio > 1.28)).sum()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new result file")
    data = json.loads(args.run.read_text(encoding="utf-8"))
    config = data["settings"]
    policy = Policy(args.model_path, config["seed"], config["upper"])
    tasks = task_pairs(data["task_seeds"][-1], config["num_eval"])
    redacted = [RedactedTask(t.prices, t.seats, t.need, t.visible) for t in tasks]
    results = {}
    for name in ("sft", "r2", "r3"):
        state = torch.load(args.save_dir / (name + ".pt"), weights_only=True, map_location="cpu")
        restore_trainable_state(policy.model, state)
        expected = data["sft"] if name == "sft" else data["arms"][name]["eval"]
        print(name, "unmodified", flush=True)
        replay = evaluate(policy, tasks, config["batch"])
        print(name, "redacted", flush=True)
        blind = evaluate(policy, redacted, config["batch"])
        results[name] = {
            "reload_matching_trajectories": sum(
                x == y for x, y in zip(expected["actions"], replay["actions"], strict=True)
            ),
            "reload": replay,
            "redacted": blind,
            "zero_fill": zero_fill_probe(policy, config["batch"]),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".partial")
        temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)


if __name__ == "__main__":
    main()
