"""Distinguish sampled rounds, rounds with updates, and optimizer steps."""

from statistics import fmean

FINAL_METRICS = ("final_epoch_kl", "final_epoch_ratio_p95", "final_epoch_flip_pct", "final_epoch_clip_frac")


def summarize_updates(rows: list[dict]) -> dict:
    """Aggregate final-epoch diagnostics, never infer a skip from a zero metric."""

    def active(row):
        if "optimizer_steps" in row:
            return row["optimizer_steps"] > 0
        # Archived DAPO logs have no step count. At least one group was kept.
        return row["kept_group_ratio"] > 0

    updated = [row for row in rows if active(row)]
    explicit = all("optimizer_steps" in row for row in rows)

    def means(subset):
        return {k: round(fmean(row[k] for row in subset), 7) if subset else None for k in FINAL_METRICS}

    return {
        "rounds": len(rows),
        "updated_rounds": len(updated),
        "skipped_rounds": len(rows) - len(updated),
        "optimizer_steps": sum(r["optimizer_steps"] for r in rows) if explicit else None,
        "selection": "optimizer_steps" if explicit else "kept_group_ratio_proxy_for_legacy_rows",
        "updated_only": means(updated),
        "all_rounds_including_placeholders": means(rows),
    }
