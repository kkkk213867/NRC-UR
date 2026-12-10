"""Numerical aggregation shared with the archived experiment reports."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA = 0.10
ACTION_COSTS = {"frozen":0.0,"latest_release":0.25,"sliding_window":0.5,"cumulative_active":1.0}

def paired_stats(
    predictions: pd.DataFrame,
    proposed: str,
    competitor: str,
    draws: int = 20000,
    seed: int = 20261202,
) -> dict[str, object]:
    keys = ["seed", "episode_id", "target_id"]
    left = predictions[predictions["method"].eq(proposed)][keys + ["policy_value"]]
    right = predictions[predictions["method"].eq(competitor)][keys + ["policy_value"]]
    paired = left.merge(right, on=keys, suffixes=("_proposed", "_competitor"))
    paired["gain"] = paired["policy_value_competitor"] - paired["policy_value_proposed"]
    clusters = paired.groupby("target_id")["gain"].mean()
    values = clusters.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.asarray(
        [rng.choice(values, size=len(values), replace=True).mean() for _ in range(draws)],
        dtype=float,
    )
    tolerance = 1e-12
    return {
        "proposed": proposed,
        "competitor": competitor,
        "target_clusters": int(len(values)),
        "paired_gain": float(values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "win": int((clusters > tolerance).sum()),
        "tie": int((clusters.abs() <= tolerance).sum()),
        "loss": int((clusters < -tolerance).sum()),
    }


def method_group(method: str) -> str:
    if method.startswith("fixed_") or method == "fallback_only":
        return "fixed update policy"
    if method.startswith("baseline_raw_probe"):
        return "direct probe competitor"
    if method == "baseline_raw_gain_model_recent":
        return "learned gain competitor"
    if method.startswith("ablation_"):
        return "NRC-UR ablation"
    return "proposed"


def compact_table(summary: pd.DataFrame, proposed: str) -> pd.DataFrame:
    output = summary.copy()
    output["group"] = output["method"].map(method_group)
    output["role"] = np.where(output["method"].eq(proposed), "proposed", "rerun baseline/ablation")
    keep = [
        "group",
        "method",
        "role",
        "regret_reduction_mean",
        "regret_reduction_std",
        "policy_value_mean",
        "gain_vs_fallback_mean",
        "max_negative_folds",
        "max_negative_targets",
        "worst_fold_gain_mean",
        "active_rate_mean",
        "executed_active_rate_mean",
    ]
    return output[keep].sort_values(
        ["max_negative_folds", "max_negative_targets", "regret_reduction_mean"],
        ascending=[True, True, False],
    )


def cost_accounting(predictions: pd.DataFrame, proposed: str) -> pd.DataFrame:
    """Convert shared evaluator logs into method-specific deployment costs."""
    work = predictions.copy()
    work["uses_probe"] = ~(
        work["method"].eq("fallback_only") | work["method"].str.startswith("fixed_")
    )
    work["operational_probe_seconds"] = np.where(
        work["uses_probe"], work["probe_cost_seconds"], 0.0
    )
    work["operational_probe_labels"] = np.where(
        work["uses_probe"], work["probe_label_count"], 0.0
    )
    selected_cost = work["predicted_action"].map(ACTION_COSTS).astype(float)
    fallback_cost = float(ACTION_COSTS["cumulative_active"])
    work["abstract_update_cost"] = (
        work["action_executed_rate"] * selected_cost
        + (1.0 - work["action_executed_rate"]) * fallback_cost
    )
    work["prediction_loss"] = work["policy_value"] - LAMBDA * work["abstract_update_cost"]
    work["operational_total_seconds"] = (
        work["operational_probe_seconds"] + work["update_seconds"]
    )
    table = (
        work.groupby("method", as_index=False)
        .agg(
            prediction_loss_mean=("prediction_loss", "mean"),
            abstract_update_cost_mean=("abstract_update_cost", "mean"),
            probe_seconds_mean=("operational_probe_seconds", "mean"),
            probe_labels_mean=("operational_probe_labels", "mean"),
            update_seconds_mean=("update_seconds", "mean"),
            update_samples_mean=("update_samples", "mean"),
            total_seconds_mean=("operational_total_seconds", "mean"),
            policy_value_mean=("policy_value", "mean"),
        )
    )
    table["group"] = table["method"].map(method_group)
    table["role"] = np.where(table["method"].eq(proposed), "proposed", "rerun baseline/ablation")
    columns = ["group", "method", "role"] + [
        column for column in table.columns if column not in {"group", "method", "role"}
    ]
    return table[columns].sort_values(["group", "method"])
