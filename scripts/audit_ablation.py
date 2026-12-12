"""Read existing per-round logs without modifying the original ablation."""

import argparse
import json
from pathlib import Path

from litemoe_rl.rl.metrics import summarize_updates


def audit(source: Path) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    arms = []
    for arm in data["ablation_arms"]:
        rows = arm["step_logs"]
        if [r["step"] for r in rows] != list(range(1, data["rl_steps"] + 1)):
            raise ValueError("Expected complete, ordered step logs for every arm")
        arms.append(
            {
                "archived_label": arm["arm"],
                "replay_source": "old_policy_rescore" if arm["use_router_replay"] else None,
                "router_lr_scale": arm["router_lr_scale"],
                "router_kl_beta": arm["router_kl_beta"],
                "final_pass_at_1": arm["final_pass_at_1"],
                **summarize_updates(rows),
            }
        )
    return {"source": source.name, "arms": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.source), indent=2, allow_nan=False)
    if args.output:
        if args.source.resolve() == args.output.resolve():
            parser.error("Choose a separate output file")
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
