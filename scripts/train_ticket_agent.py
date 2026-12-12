"""Constrained multi-turn tool RL with online observations and exact generation traces."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import fmean

import torch
import transformers
from run_qwen35_gsm8k_ablation import attach_upper_moe_adapters, reset_trainable_state
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

from litemoe_rl.distributed.backend import set_global_seed
from litemoe_rl.rl.action_trace import ActionTrace, checked_sample_log_probs
from litemoe_rl.rl.grpo_dapo import compute_group_advantages, compute_grpo_dapo_loss
from litemoe_rl.rl.hf_moe_adapter import HFRouterReplayController, compute_topk_flip_rate, patch_hf_moe_grouped_gemm
from litemoe_rl.rl.route_study import logprob_errors, restore_trainable_state
from litemoe_rl.rl.ticket_env import ACTIONS, HORIZON, Episode, evaluation, task_pairs


class Policy:
    def __init__(self, path, seed, upper):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map="balanced"
        )
        if patch_hf_moe_grouped_gemm(self.model, reduction="ordered_fp32") != 40:
            raise RuntimeError("Expected 40 Qwen3.5 MoE layers")
        self.ctrl = HFRouterReplayController(self.model)
        loras, self.routers, init = attach_upper_moe_adapters(self.model, upper, 16)
        reset_trainable_state(self.model, upper, loras, init, seed=seed)
        self.adapters = [p for lm in loras for p in lm.parameters() if p.requires_grad]
        self.device = self.model.get_input_embeddings().weight.device
        symbols = [self.tokenizer.encode(" " + x, add_special_tokens=False) for x in ACTIONS]
        if any(len(x) != 1 for x in symbols) or len({x[0] for x in symbols}) != len(ACTIONS):
            raise ValueError("This experiment requires six distinct single-token actions")
        self.symbols = torch.tensor([x[0] for x in symbols], device=self.device)
        head = self.model.lm_head.weight
        self.head = head.detach().index_select(0, self.symbols.to(head.device))

    def encode(self, texts):
        rows = self.tokenizer(texts, add_special_tokens=False).input_ids
        if len({len(x) for x in rows}) != 1:
            raise ValueError("Use fixed-width tool messages. Padding would change predictor positions")
        return torch.tensor(rows, device=self.device)

    def scores(self, ids, positions, cached=False, past=None):
        result = self.model.model(input_ids=ids, use_cache=cached, past_key_values=past)
        hidden = result.last_hidden_state[:, positions].to(self.head.device)
        # This defines a six-action categorical policy. Use the identical projection for training.
        z = torch.nn.functional.linear(hidden, self.head).float().to(self.device)
        return z, result.past_key_values

    def full(self, trace):
        return self.scores(trace.ids, trace.positions)[0]

    def optimizer(self, lr):
        return torch.optim.AdamW(
            [{"params": self.adapters, "lr": lr}, {"params": self.routers, "lr": lr * 0.05}], weight_decay=0.01
        )

    def step(self, loss, opt):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite optimization loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.adapters + self.routers, 1.0, error_if_nonfinite=True)
        opt.step()

    def state(self):
        return {k: p.detach().to("cpu", copy=True) for k, p in self.model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def interact(self, tasks, mode, variant=False):
        if mode not in ("demo", "sample", "greedy"):
            raise ValueError("Unknown rollout mode")
        self.model.eval()
        self.ctrl.set_mode("off")
        episodes = [Episode(t) for t in tasks]
        chunks, actions, active, recorded, pos = [], [], [], [], []
        traces = {}
        histories = [[] for _ in tasks]
        past = None
        chunk = self.encode([t.prompt(variant) for t in tasks])
        for turn in range(HORIZON):
            chunks.append(chunk)
            pos.append(sum(x.size(1) for x in chunks) - 1)
            mask = torch.tensor([not ep.done for ep in episodes], device=self.device)
            active.append(mask)
            if mode == "demo":
                act = torch.tensor([0 if ep.done else ep.task.expert()[turn] for ep in episodes], device=self.device)
            else:
                if mode == "sample":
                    self.ctrl.start_capture(len(tasks))
                scores, past = self.scores(chunk, [-1], cached=True, past=past)
                if past is None:
                    raise RuntimeError("Rollout requires an incremental KV cache")
                scores = scores[:, 0]
                if mode == "sample":
                    block = self.ctrl.finish_capture(chunk.size(1), 1)
                    if len(block) != 40:
                        raise RuntimeError("Missing generation routes")
                    for i, indices in block.items():
                        traces.setdefault(i, []).append(indices)
                    act = torch.multinomial(scores.softmax(-1), 1).squeeze(-1)
                    recorded.append(checked_sample_log_probs(scores, act, mask))
                else:
                    act = scores.argmax(-1)
            actions.append(act)
            messages = []
            for ep, a, hist in zip(episodes, act.tolist(), histories, strict=True):
                obs = None
                if not ep.done:
                    hist.append(a)
                    obs = ep.step(a)
                # Inactive rows are absorbing. No further action contributes to loss or metrics.
                messages.append(obs or "\nTool A: price 00, seats 0.\nAction:")
            if all(ep.done for ep in episodes):
                break
            chunk = torch.cat([self.symbols[act, None], self.encode(messages)], dim=1)
        trace = ActionTrace(
            ids=torch.cat(chunks, dim=1),
            positions=pos,
            actions=torch.stack(actions, dim=1),
            active=torch.stack(active, dim=1),
            log_probs=torch.stack(recorded, dim=1) if recorded else None,
            routes={i: torch.cat(parts, 1).flatten(0, 1) for i, parts in traces.items()},
        )
        trace.validate(require_sampled=mode == "sample")
        reward = torch.tensor([ep.reward for ep in episodes], device=self.device)
        return trace, reward, histories


def evaluate(policy, tasks, batch):
    actions = []
    for i in range(0, len(tasks), batch):
        actions.extend(policy.interact(tasks[i : i + batch], "greedy", variant=True)[2])
    stats = evaluation(tasks, actions)
    print("held out", {k: v for k, v in stats.items() if k != "actions"}, flush=True)
    return stats


def supervise(policy, demos, batch):
    opt = policy.optimizer(1.2e-4)
    log = []
    for i in range(0, len(demos), batch):
        trace, _, _ = policy.interact(demos[i : i + batch], "demo")
        policy.model.train()
        z = policy.full(trace)
        loss = torch.nn.functional.cross_entropy(z[trace.active], trace.actions[trace.active])
        policy.step(loss, opt)
        log.append(round(loss.item(), 6))
        if len(log) % 8 == 0:
            print("SFT", len(log), log[-1], flush=True)
    return log


@torch.no_grad()
def compare_routes(policy, trace):
    policy.model.eval()
    policy.ctrl.set_mode("record")
    natural = policy.full(trace)
    old = policy.ctrl.snapshot_recorded()
    mask = trace.mask().cpu()
    if old.keys() != trace.routes.keys():
        raise RuntimeError("Inconsistent layer coverage")
    flips = [compute_topk_flip_rate(old[i], ref, mask) for i, ref in trace.routes.items()]
    metrics = {"action_slot_flip_pct": 100 * fmean(flips)}
    for method, reference in [("free", None), ("r2", old), ("r3", trace.routes)]:
        policy.ctrl.set_mode("off" if reference is None else "replay", reference_indices=reference)
        z = natural if reference is None else policy.full(trace)
        lp = checked_sample_log_probs(z, trace.actions, trace.active)
        metrics[method] = logprob_errors(lp, trace.log_probs, trace.active)
        metrics[method]["per_turn_mae"] = [
            (lp[:, t] - trace.log_probs[:, t]).abs()[m].mean().item() for t, m in enumerate(trace.active.unbind(1))
        ]
    policy.ctrl.set_mode("off")
    return old, metrics


def reinforce(policy, prompts, method, args, *, terminal_only=False, rotate=False, max_updates=None):
    opt = policy.optimizer(3e-5)
    logs = []
    for i in range(args.rounds):
        set_global_seed(args.seed + 100 + i)
        group = prompts[i * 4 : (i + 1) * 4]
        # Four rollouts per underlying table. Rotate the duplicated offset across the 96 groups.
        expanded = [
            task.rotate((i * 4 + j + draw) % 3) if rotate else task for j, task in enumerate(group) for draw in range(4)
        ]
        trace, reward, _ = policy.interact(expanded, "sample")
        old, metrics = compare_routes(policy, trace)
        adv, keep = compute_group_advantages(reward, 4)
        active = trace.active & keep.bool()[:, None]
        credit = active & trace.final_action() if terminal_only else active
        row = {
            "round": i + 1,
            "kept_groups": int(keep.sum()) // 4,
            "successes": int(reward.sum()),
            "actions": int(trace.active.sum()),
            "effective_actions": int(active.sum()),
            "trace_sha256": hashlib.sha256(
                trace.ids.cpu().numpy().tobytes() + trace.actions.cpu().numpy().tobytes()
            ).hexdigest(),
            "diagnostics": metrics,
            "epochs": [],
        }
        if terminal_only:
            row["credited_actions"] = int(credit.sum())
        if active.any():
            policy.model.train()
            for _ in range(args.epochs):
                policy.ctrl.set_mode("replay", reference_indices=old if method == "r2" else trace.routes)
                lp = checked_sample_log_probs(policy.full(trace), trace.actions, trace.active)
                loss, stats = compute_grpo_dapo_loss(
                    actor_log_probs=lp,
                    rollout_log_probs=trace.log_probs,
                    ref_log_probs=None,
                    advantages=adv,
                    action_mask=credit.float(),
                    clip_eps_low=0.20,
                    clip_eps_high=0.28,
                    kl_beta=0.0,
                    loss_agg_mode="token-mean",
                )
                if terminal_only:
                    # Preserve the full action denominator so final decisions have the same weight.
                    loss = loss * (credit.sum() / active.sum())
                policy.step(loss, opt)
                row["epochs"].append({"loss": loss.item(), "clip_fraction": stats["clip_fraction"]})
            policy.ctrl.set_mode("off")
        logs.append(row)
        print(method, i + 1, "kept", row["kept_groups"], "hits", row["successes"], flush=True)
        if max_updates is not None and sum(len(r["epochs"]) for r in logs) >= max_updates:
            break
    return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-steps", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--num-eval", type=int, default=256)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--upper", type=int, default=8)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists() or min(args.sft_steps, args.rounds, args.epochs, args.batch, args.num_eval) <= 0:
        parser.error("Choose positive counts and a new output path")
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    demos = task_pairs(1101, args.sft_steps * args.batch)
    prompts = task_pairs(2202, args.rounds * 4)
    test = task_pairs(3303, args.num_eval)
    all_tasks = demos + prompts + test
    if len({(t.prices, t.seats, t.need) for t in all_tasks}) != len(all_tasks):
        raise RuntimeError("Duplicate table across tasks")
    random.Random(123).shuffle(demos)
    random.Random(321).shuffle(prompts)
    set_global_seed(args.seed)
    policy = Policy(args.model_path, args.seed, args.upper)
    output = {
        "model": "Qwen3.5-35B-A3B",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "trainable": sum(p.numel() for p in policy.model.parameters() if p.requires_grad),
        "settings": {k: v for k, v in vars(args).items() if k not in ("model_path", "output", "save_dir")},
        "task_seeds": [1101, 2202, 3303],
        "arms": {},
    }

    def persist():
        path = args.output.with_suffix(".partial")
        path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(args.output)

    def save(name, state):
        if args.save_dir:
            with (args.save_dir / (name + ".pt")).open("xb") as stream:
                torch.save(state, stream)

    print("base", output["trainable"], flush=True)
    output["base"] = evaluate(policy, test, args.batch)
    persist()
    output["sft_losses"] = supervise(policy, demos, args.batch)
    output["sft"] = evaluate(policy, test, args.batch)
    init = policy.state()
    save("sft", init)
    persist()
    for method in ("r2", "r3"):
        restore_trainable_state(policy.model, init)
        logs = reinforce(policy, prompts, method, args)
        output["arms"][method] = {"rounds": logs, "eval": evaluate(policy, test, args.batch)}
        save(method, policy.state())
        persist()


if __name__ == "__main__":
    main()
