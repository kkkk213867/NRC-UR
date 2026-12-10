#!/usr/bin/env python3
"""Action-conditioned selective update router with target-group calibration.

Development mode performs target-disjoint, rolling-origin evaluation and may
select a locked configuration. Confirmation mode trains only on development
targets and evaluates that frozen configuration on a separate target cohort.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor

from strict_router import (
    ACTIONS,
    ROOT,
    build_episodes,
    paired_cluster_bootstrap,
    stable_target_fold,
    summarize,
)


FALLBACK = "cumulative_active"
ACTIVE_ACTIONS = [action for action in ACTIONS if action != FALLBACK]
POLICY_VARIANTS: dict[str, tuple[str, list[str]]] = {
    "mean_all": ("mean", ACTIVE_ACTIONS),
    "q10_all": ("q10", ACTIVE_ACTIONS),
    "q25_all": ("q25", ACTIVE_ACTIONS),
    "q40_all": ("q40", ACTIVE_ACTIONS),
    "probability_all": ("probability", ACTIVE_ACTIONS),
    "probe_mean_all": ("probe_mean", ACTIVE_ACTIONS),
    "probe_min_all": ("probe_min", ACTIVE_ACTIONS),
    "probe_last_all": ("probe_last", ACTIVE_ACTIONS),
    "mean_recent": ("mean", ["latest_release", "sliding_window"]),
    "q40_recent": ("q40", ["latest_release", "sliding_window"]),
    "probe_mean_recent": ("probe_mean", ["latest_release", "sliding_window"]),
    "probe_last_recent": ("probe_last", ["latest_release", "sliding_window"]),
    "probe_last_sliding": ("probe_last", ["sliding_window"]),
    "probe_last_latest": ("probe_last", ["latest_release"]),
    "probe_consensus_recent": ("probe_consensus", ["latest_release", "sliding_window"]),
    "probe_durable_recent": ("probe_durable", ["latest_release", "sliding_window"]),
    "probe_durable_sliding": ("probe_durable", ["sliding_window"]),
    "probe_durable_latest": ("probe_durable", ["latest_release"]),
}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_ints(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(value.strip()) for value in text.split(",") if value.strip()]


def stack_actions(episodes: pd.DataFrame, include_labels: bool = True) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for episode_index, episode in episodes.iterrows():
        fallback_mean = float(episode[f"feature_{FALLBACK}_probe_mean"])
        fallback_std = float(episode[f"feature_{FALLBACK}_probe_std"])
        fallback_last = float(episode[f"feature_{FALLBACK}_probe_last"])
        fallback_slope = float(episode[f"feature_{FALLBACK}_probe_slope"])
        for action in ACTIVE_ACTIONS:
            prefix = f"feature_{action}_probe"
            gain_prefix = f"feature_{action}_vs_{FALLBACK}_probe_gain"
            action_mean = float(episode[f"{prefix}_mean"])
            action_std = float(episode[f"{prefix}_std"])
            action_last = float(episode[f"{prefix}_last"])
            row: dict[str, object] = {
                "episode_index": int(episode_index),
                "episode_id": str(episode["episode_id"]),
                "target_id": str(episode["target_id"]),
                "action": action,
                "feature_decision_position": float(episode["feature_decision_position"]),
                "feature_probe_span": float(episode["feature_probe_span"]),
                "feature_action_mean": action_mean,
                "feature_action_std": action_std,
                "feature_action_last": action_last,
                "feature_action_slope": float(episode[f"{prefix}_slope"]),
                "feature_action_availability": float(episode[f"{prefix}_availability"]),
                "feature_action_n_train": float(episode[f"{prefix}_n_train_mean"]),
                "feature_fallback_mean": fallback_mean,
                "feature_fallback_std": fallback_std,
                "feature_fallback_last": fallback_last,
                "feature_fallback_slope": fallback_slope,
                "feature_gain_mean": float(episode[f"{gain_prefix}_mean"]),
                "feature_gain_min": float(episode[f"{gain_prefix}_min"]),
                "feature_gain_last": float(episode[f"{gain_prefix}_last"]),
                "feature_gain_positive_rate": float(episode[f"{gain_prefix}_positive_rate"]),
                "feature_loss_scale": max(abs(fallback_mean), 1e-6),
                "feature_gain_to_scale": float(episode[f"{gain_prefix}_mean"]) / max(abs(fallback_mean), 1e-6),
                "feature_last_to_scale": float(episode[f"{gain_prefix}_last"]) / max(abs(fallback_last), 1e-6),
                "feature_uncertainty_ratio": action_std / max(abs(action_mean), 1e-6),
            }
            for candidate in ACTIVE_ACTIONS:
                row[f"feature_action_is_{candidate}"] = float(action == candidate)
            if include_labels:
                row["gain"] = float(episode[f"{FALLBACK}_value"] - episode[f"{action}_value"])
                row["positive_gain"] = int(row["gain"] > 1e-12)
            rows.append(row)
    return pd.DataFrame(rows)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return sorted(column for column in frame.columns if column.startswith("feature_"))


def make_regressor(seed: int, objective: str = "regression", alpha: float | None = None) -> LGBMRegressor:
    kwargs: dict[str, object] = {
        "objective": objective,
        "n_estimators": 140,
        "learning_rate": 0.035,
        "num_leaves": 11,
        "max_depth": 5,
        "min_child_samples": 18,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "reg_lambda": 4.0,
        "reg_alpha": 0.2,
        "n_jobs": 1,
        "random_state": seed,
        "verbosity": -1,
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    return LGBMRegressor(**kwargs)


def fit_score_bundle(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> pd.DataFrame:
    features = feature_columns(train)
    medians = train[features].median(axis=0).fillna(0.0)
    train_x = train[features].fillna(medians).to_numpy(dtype=float)
    test_x = test[features].fillna(medians).to_numpy(dtype=float)
    train_y = train["gain"].to_numpy(dtype=float)
    output = test[["episode_index", "episode_id", "target_id", "action"]].copy()
    output["probe_mean"] = test["feature_gain_mean"].to_numpy(dtype=float)
    output["probe_min"] = test["feature_gain_min"].to_numpy(dtype=float)
    output["probe_last"] = test["feature_gain_last"].to_numpy(dtype=float)
    probe_mean = output["probe_mean"].to_numpy(dtype=float)
    probe_min = output["probe_min"].to_numpy(dtype=float)
    probe_last = output["probe_last"].to_numpy(dtype=float)
    availability = test["feature_action_availability"].to_numpy(dtype=float)
    output["probe_consensus"] = np.where(
        (probe_mean > 0.0) & (probe_last > 0.0) & (availability >= 1.0),
        np.minimum(probe_mean, probe_last),
        -np.inf,
    )
    output["probe_durable"] = np.where(
        (probe_min > 0.0) & (availability >= 1.0),
        np.minimum(probe_mean, probe_last),
        -np.inf,
    )

    mean_model = make_regressor(seed)
    mean_model.fit(train_x, train_y)
    output["mean"] = mean_model.predict(test_x)
    for offset, quantile in enumerate([0.10, 0.25, 0.40], start=1):
        model = make_regressor(seed + offset * 101, objective="quantile", alpha=quantile)
        model.fit(train_x, train_y)
        output[f"q{int(quantile * 100):02d}"] = model.predict(test_x)

    labels = train["positive_gain"].to_numpy(dtype=int)
    if len(np.unique(labels)) < 2:
        output["probability"] = float(labels[0]) if len(labels) else 0.0
    else:
        classifier = LGBMClassifier(
            objective="binary",
            n_estimators=140,
            learning_rate=0.035,
            num_leaves=11,
            max_depth=5,
            min_child_samples=18,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_lambda=4.0,
            reg_alpha=0.2,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed + 911,
            verbosity=-1,
        )
        classifier.fit(train_x, labels)
        output["probability"] = classifier.predict_proba(test_x)[:, 1]
    return output


def crossfit_scores(
    history: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    inner_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    history_stacked = stack_actions(history)
    test_stacked = stack_actions(test, include_labels=False)
    targets = sorted(history_stacked["target_id"].astype(str).unique())
    fold_map = {target: stable_target_fold(target, seed, inner_folds) for target in targets}
    parts: list[pd.DataFrame] = []
    for fold in range(inner_folds):
        valid_targets = {target for target, assigned in fold_map.items() if assigned == fold}
        valid = history_stacked[history_stacked["target_id"].isin(valid_targets)]
        fit = history_stacked[~history_stacked["target_id"].isin(valid_targets)]
        if valid.empty or fit["target_id"].nunique() < 4:
            continue
        predicted = fit_score_bundle(fit, valid, seed + fold * 1009)
        predicted["gain"] = valid["gain"].to_numpy(dtype=float)
        parts.append(predicted)
    if not parts:
        raise RuntimeError("cross-fitting produced no action scores")
    oof = pd.concat(parts, ignore_index=True)
    test_scores = fit_score_bundle(history_stacked, test_stacked, seed + 99991)
    return oof, test_scores


def candidate_rows(
    scores: pd.DataFrame,
    score_name: str,
    allowed_actions: list[str],
) -> pd.DataFrame:
    eligible = scores[scores["action"].isin(allowed_actions)].copy()
    ordered = eligible.sort_values(
        ["episode_index", score_name, "action"], ascending=[True, False, True]
    )
    candidates = ordered.groupby("episode_index", as_index=False).first()
    return candidates.rename(columns={score_name: "candidate_score"})


def calibrate_gate(
    calibration_scores: pd.DataFrame,
    score_name: str,
    allowed_actions: list[str],
    max_negative_target_rate: float,
    min_active_rate: float,
    lcb_z: float,
) -> dict[str, float]:
    candidates = candidate_rows(calibration_scores, score_name, allowed_actions)
    finite = np.sort(candidates.loc[np.isfinite(candidates["candidate_score"]), "candidate_score"].unique())
    if len(finite) > 160:
        finite = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, 161)))
    thresholds = np.concatenate(([-np.inf], finite, [np.inf]))
    best: dict[str, float] | None = None
    for threshold in thresholds:
        accepted = candidates["candidate_score"] > max(float(threshold), 0.0)
        gains = candidates["gain"].where(accepted, 0.0)
        target_gain = gains.groupby(candidates["target_id"].astype(str)).mean()
        negative_rate = float((target_gain < -1e-12).mean())
        active_rate = float(accepted.mean())
        mean_gain = float(target_gain.mean())
        standard_error = float(target_gain.std(ddof=1) / math.sqrt(len(target_gain))) if len(target_gain) > 1 else math.inf
        lcb = mean_gain - lcb_z * standard_error
        if negative_rate > max_negative_target_rate + 1e-12:
            continue
        if active_rate + 1e-12 < min_active_rate:
            continue
        if lcb <= 0.0:
            continue
        candidate = {
            "threshold": float(threshold),
            "calibration_negative_target_rate": negative_rate,
            "calibration_active_rate": active_rate,
            "calibration_mean_gain": mean_gain,
            "calibration_lcb": lcb,
        }
        if best is None or (candidate["calibration_lcb"], active_rate, threshold) > (
            best["calibration_lcb"],
            best["calibration_active_rate"],
            best["threshold"],
        ):
            best = candidate
    return best or {
        "threshold": float("inf"),
        "calibration_negative_target_rate": 0.0,
        "calibration_active_rate": 0.0,
        "calibration_mean_gain": 0.0,
        "calibration_lcb": 0.0,
    }


def apply_gate(
    test_scores: pd.DataFrame,
    score_name: str,
    allowed_actions: list[str],
    threshold: float,
) -> dict[int, str]:
    candidates = candidate_rows(test_scores, score_name, allowed_actions)
    return {
        int(row.episode_index): (
            str(row.action) if float(row.candidate_score) > max(float(threshold), 0.0) else FALLBACK
        )
        for row in candidates.itertuples(index=False)
    }


def calibrate_action_gates(
    calibration_scores: pd.DataFrame,
    score_name: str,
    allowed_actions: list[str],
    max_negative_target_rate: float,
    min_active_rate: float,
    lcb_z: float,
) -> dict[str, object]:
    per_action: dict[str, dict[str, float]] = {}
    for action in allowed_actions:
        per_action[action] = calibrate_gate(
            calibration_scores,
            score_name,
            [action],
            max_negative_target_rate,
            min_active_rate / max(len(allowed_actions), 1),
            lcb_z,
        )
    return {
        "gate_mode": "action_specific",
        "score_name": score_name,
        "allowed_actions": allowed_actions,
        "per_action": per_action,
    }


def apply_action_gates(
    test_scores: pd.DataFrame,
    score_name: str,
    allowed_actions: list[str],
    audit: dict[str, object],
) -> dict[int, str]:
    thresholds = {
        action: float(audit["per_action"][action]["threshold"])
        for action in allowed_actions
    }
    selected: dict[int, str] = {}
    for episode_index, group in test_scores[test_scores["action"].isin(allowed_actions)].groupby("episode_index"):
        accepted = group[
            group.apply(
                lambda row: float(row[score_name]) > max(thresholds[str(row["action"])], 0.0),
                axis=1,
            )
        ]
        if accepted.empty:
            selected[int(episode_index)] = FALLBACK
        else:
            best = accepted.sort_values([score_name, "action"], ascending=[False, True]).iloc[0]
            selected[int(episode_index)] = str(best["action"])
    return selected


def prediction_row(
    episode: pd.Series,
    action: str,
    method: str,
    seed: int,
    outer_fold: int,
    history: pd.DataFrame,
    audit: dict[str, float],
) -> dict[str, object]:
    fallback_value = float(episode[f"{FALLBACK}_value"])
    policy_value = float(episode[f"{action}_value"])
    return {
        "seed": seed,
        "outer_fold": outer_fold,
        "method": method,
        "episode_id": episode["episode_id"],
        "endpoint": episode["endpoint"],
        "target_id": episode["target_id"],
        "decision_position": int(episode["decision_position"]),
        "evaluation_end_position": int(episode["evaluation_end_position"]),
        "history_episodes": int(len(history)),
        "history_targets": int(history["target_id"].nunique()),
        "history_max_evaluation_end": int(history["evaluation_end_position"].max()),
        "fallback_action": FALLBACK,
        "predicted_action": action,
        "action_executed_rate": float(episode[f"{action}_executed_rate"]),
        "policy_value": policy_value,
        "fallback_value": fallback_value,
        "oracle_value": float(episode["oracle_value"]),
        "gain_vs_fallback": fallback_value - policy_value,
        "negative_decision": bool(policy_value > fallback_value + 1e-12),
        "probe_cost_seconds": float(episode["probe_cost_seconds"]),
        "probe_label_count": float(episode["probe_label_count"]),
        "update_seconds": float(episode[f"{action}_update_seconds"]),
        "update_samples": float(episode[f"{action}_update_samples"]),
        "calibration_quantiles": json.dumps(audit, sort_keys=True),
    }


def evaluate_development(
    episodes: pd.DataFrame,
    seeds: list[int],
    outer_folds: int,
    inner_folds: int,
    risk_budgets: list[float],
    min_active_rates: list[float],
    min_history_episodes: int,
    min_history_targets: int,
    jobs: int,
    lcb_z: float,
) -> pd.DataFrame:
    decisions = sorted(episodes["decision_position"].astype(int).unique())

    def run_fold(seed: int, fold: int) -> list[dict[str, object]]:
        fold_map = {
            target: stable_target_fold(target, seed, outer_folds)
            for target in sorted(episodes["target_id"].astype(str).unique())
        }
        test_targets = {target for target, assigned in fold_map.items() if assigned == fold}
        rows: list[dict[str, object]] = []
        for decision in decisions:
            test = episodes[
                episodes["target_id"].astype(str).isin(test_targets)
                & episodes["decision_position"].eq(decision)
            ].copy()
            history = episodes[
                ~episodes["target_id"].astype(str).isin(test_targets)
                & (episodes["evaluation_end_position"] < decision)
            ].copy()
            if test.empty or len(history) < min_history_episodes or history["target_id"].nunique() < min_history_targets:
                continue
            if int(history["evaluation_end_position"].max()) >= decision:
                raise AssertionError("future router-label leakage")
            calibration_scores, test_scores = crossfit_scores(
                history, test, seed * 100003 + fold * 1009 + decision * 17, inner_folds
            )
            methods: dict[str, tuple[dict[int, str], dict[str, float]]] = {
                "fallback_only": ({int(index): FALLBACK for index in test.index}, {})
            }
            for variant, (score_name, allowed_actions) in POLICY_VARIANTS.items():
                raw_threshold = 0.50 if score_name == "probability" else 0.0
                methods[f"raw_{variant}"] = (
                    apply_gate(test_scores, score_name, allowed_actions, raw_threshold),
                    {
                        "threshold": raw_threshold,
                        "gate": "uncalibrated diagnostic",
                        "allowed_actions": allowed_actions,
                    },
                )
                for risk_budget in risk_budgets:
                    for min_active_rate in min_active_rates:
                        audit = calibrate_gate(
                            calibration_scores,
                            score_name,
                            allowed_actions,
                            risk_budget,
                            min_active_rate,
                            lcb_z,
                        )
                        audit["allowed_actions"] = allowed_actions
                        name = f"psr_{variant}_r{risk_budget:.2f}_a{min_active_rate:.2f}"
                        methods[name] = (
                            apply_gate(test_scores, score_name, allowed_actions, audit["threshold"]),
                            audit,
                        )
                        action_audit = calibrate_action_gates(
                            calibration_scores,
                            score_name,
                            allowed_actions,
                            risk_budget,
                            min_active_rate,
                            lcb_z,
                        )
                        action_name = f"asr_{variant}_r{risk_budget:.2f}_a{min_active_rate:.2f}"
                        methods[action_name] = (
                            apply_action_gates(test_scores, score_name, allowed_actions, action_audit),
                            action_audit,
                        )
            for method, (actions, audit) in methods.items():
                for episode_index, episode in test.iterrows():
                    rows.append(
                        prediction_row(
                            episode,
                            actions.get(int(episode_index), FALLBACK),
                            method,
                            seed,
                            fold,
                            history,
                            audit,
                        )
                    )
        return rows

    tasks = [(seed, fold) for seed in seeds for fold in range(outer_folds)]
    parts = Parallel(n_jobs=jobs, backend="loky", verbose=10)(
        delayed(run_fold)(seed, fold) for seed, fold in tasks
    )
    return pd.DataFrame([row for part in parts for row in part])


def evaluate_confirmation(
    development: pd.DataFrame,
    confirmation: pd.DataFrame,
    locked: dict[str, object],
    seeds: list[int],
    inner_folds: int,
    min_history_episodes: int,
    min_history_targets: int,
    jobs: int,
    lcb_z: float,
) -> pd.DataFrame:
    decisions = sorted(confirmation["decision_position"].astype(int).unique())
    variant = str(locked["policy_variant"])
    score_name, allowed_actions = POLICY_VARIANTS[variant]
    risk_budget = float(locked["risk_budget"])
    min_active_rate = float(locked["min_active_rate"])
    method = str(locked["method"])
    gate_mode = str(locked.get("gate_mode", "joint"))

    def run_seed(seed: int) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for decision in decisions:
            test = confirmation[confirmation["decision_position"].eq(decision)].copy()
            history = development[development["evaluation_end_position"] < decision].copy()
            if test.empty or len(history) < min_history_episodes or history["target_id"].nunique() < min_history_targets:
                continue
            if not set(history["target_id"].astype(str)).isdisjoint(set(test["target_id"].astype(str))):
                raise AssertionError("development/confirmation target leakage")
            calibration_scores, test_scores = crossfit_scores(
                history, test, seed * 100003 + decision * 17, inner_folds
            )
            if gate_mode == "action_specific":
                audit = calibrate_action_gates(
                    calibration_scores,
                    score_name,
                    allowed_actions,
                    risk_budget,
                    min_active_rate,
                    lcb_z,
                )
                actions = apply_action_gates(test_scores, score_name, allowed_actions, audit)
            else:
                audit = calibrate_gate(
                    calibration_scores,
                    score_name,
                    allowed_actions,
                    risk_budget,
                    min_active_rate,
                    lcb_z,
                )
                audit["allowed_actions"] = allowed_actions
                actions = apply_gate(test_scores, score_name, allowed_actions, audit["threshold"])
            baseline_actions: dict[str, tuple[dict[int, str], dict[str, object]]] = {
                "fallback_only": ({int(index): FALLBACK for index in test.index}, {}),
                **{
                    f"fixed_{action}": ({int(index): action for index in test.index}, {})
                    for action in ACTIVE_ACTIONS
                },
                "baseline_raw_probe_mean_recent": (
                    apply_gate(
                        test_scores,
                        "probe_mean",
                        ["latest_release", "sliding_window"],
                        0.0,
                    ),
                    {"threshold": 0.0, "allowed_actions": ["latest_release", "sliding_window"]},
                ),
                "baseline_raw_probe_last_recent": (
                    apply_gate(
                        test_scores,
                        "probe_last",
                        ["latest_release", "sliding_window"],
                        0.0,
                    ),
                    {"threshold": 0.0, "allowed_actions": ["latest_release", "sliding_window"]},
                ),
                "baseline_raw_gain_model_recent": (
                    apply_gate(
                        test_scores,
                        "mean",
                        ["latest_release", "sliding_window"],
                        0.0,
                    ),
                    {"threshold": 0.0, "allowed_actions": ["latest_release", "sliding_window"]},
                ),
            }
            ablation_specs = {
                "ablation_all_actions": ("probe_mean", ACTIVE_ACTIONS),
                "ablation_last_probe": ("probe_last", ["latest_release", "sliding_window"]),
                "ablation_sliding_only": ("probe_mean", ["sliding_window"]),
                "ablation_latest_only": ("probe_mean", ["latest_release"]),
            }
            for ablation_name, (ablation_score, ablation_actions) in ablation_specs.items():
                ablation_audit = calibrate_gate(
                    calibration_scores,
                    ablation_score,
                    ablation_actions,
                    risk_budget,
                    min_active_rate,
                    lcb_z,
                )
                ablation_audit["allowed_actions"] = ablation_actions
                baseline_actions[ablation_name] = (
                    apply_gate(
                        test_scores,
                        ablation_score,
                        ablation_actions,
                        ablation_audit["threshold"],
                    ),
                    ablation_audit,
                )
            baseline_actions[method] = (actions, audit)
            for episode_index, episode in test.iterrows():
                fold = stable_target_fold(str(episode["target_id"]), seed, 5)
                for evaluated_method, (evaluated_actions, evaluated_audit) in baseline_actions.items():
                    rows.append(
                        prediction_row(
                            episode,
                            evaluated_actions.get(int(episode_index), FALLBACK),
                            evaluated_method,
                            seed,
                            fold,
                            history,
                            evaluated_audit,
                        )
                    )
        return rows

    parts = Parallel(n_jobs=min(jobs, len(seeds)), backend="loky", verbose=10)(
        delayed(run_seed)(seed) for seed in seeds
    )
    return pd.DataFrame([row for part in parts for row in part])


def parse_method(method: str) -> dict[str, object]:
    match = re.fullmatch(r"(psr|asr)_(.+)_r([0-9.]+)_a([0-9.]+)", method)
    if match is None:
        raise ValueError(f"cannot parse calibrated method name: {method}")
    return {
        "method": method,
        "gate_mode": "action_specific" if match.group(1) == "asr" else "joint",
        "policy_variant": match.group(2),
        "risk_budget": float(match.group(3)),
        "min_active_rate": float(match.group(4)),
        "fallback": FALLBACK,
    }


def select_locked_config(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    min_final_active: float,
    max_final_negative_folds: int,
    bootstrap_draws: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    records: list[dict[str, object]] = []
    for row in summary.itertuples(index=False):
        if row.method == "fallback_only":
            continue
        record = row._asdict()
        needs_ci = (
            bool(re.match(r"^(psr|asr)_", str(row.method)))
            and int(row.max_negative_folds) <= max_final_negative_folds
            and float(row.active_rate_mean) >= min_final_active
            and float(row.gain_vs_fallback_mean) > 0.0
        )
        if needs_ci:
            ci = paired_cluster_bootstrap(
                predictions,
                row.method,
                "fallback_only",
                bootstrap_draws,
                20261202,
            )
            record.update({"ci95_low": ci["ci95_low"], "ci95_high": ci["ci95_high"]})
        else:
            record.update({"ci95_low": float("nan"), "ci95_high": float("nan")})
        records.append(record)
    ranking = pd.DataFrame(records).sort_values(
        ["ci95_low", "gain_vs_fallback_mean", "active_rate_mean"], ascending=False
    )
    eligible = ranking[
        ranking["method"].astype(str).str.match(r"^(psr|asr)_")
        & (ranking["max_negative_folds"] <= max_final_negative_folds)
        & (ranking["ci95_low"] > 0.0)
        & (ranking["active_rate_mean"] >= min_final_active)
    ]
    if eligible.empty:
        return {
            "status": "NO_DEVELOPMENT_CANDIDATE",
            "selection_rule": "bounded negative outer folds, paired target-cluster CI lower > 0, active rate >= threshold",
            "min_final_active": min_final_active,
            "max_final_negative_folds": max_final_negative_folds,
        }, ranking
    selected = eligible.iloc[0]
    locked = parse_method(str(selected["method"]))
    locked.update(
        {
            "status": "LOCKED",
            "selected_on": "development target-disjoint rolling-origin CV only",
            "development_ci95_low": float(selected["ci95_low"]),
            "development_ci95_high": float(selected["ci95_high"]),
            "development_active_rate": float(selected["active_rate_mean"]),
            "development_gain": float(selected["gain_vs_fallback_mean"]),
            "development_max_negative_folds": int(selected["max_negative_folds"]),
            "selection_rule": "bounded negative outer folds, paired target-cluster CI lower > 0, active rate >= threshold",
        }
    )
    return locked, ranking


def write_frame(frame: pd.DataFrame, out_dir: Path, name: str, ts: str) -> None:
    dated = out_dir / f"{name}_{ts}.csv"
    frame.to_csv(dated, index=False)
    shutil.copyfile(dated, out_dir / f"{name}.csv")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-batches-csv", type=Path, required=True)
    parser.add_argument("--confirmation-batches-csv", type=Path)
    parser.add_argument("--locked-config", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe-horizon", type=int, default=3)
    parser.add_argument("--evaluation-horizon", type=int, default=1)
    parser.add_argument("--lambda", dest="lam", type=float, default=0.10)
    parser.add_argument("--seeds", default="41,42,43,44,45")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--risk-budgets", default="0.00,0.02,0.05,0.10")
    parser.add_argument("--min-active-rates", default="0.00,0.03,0.05,0.10")
    parser.add_argument("--min-final-active", type=float, default=0.05)
    parser.add_argument("--max-final-negative-folds", type=int, default=1)
    parser.add_argument("--min-history-episodes", type=int, default=40)
    parser.add_argument("--min-history-targets", type=int, default=20)
    parser.add_argument("--lcb-z", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()

    costs = {"frozen": 0.0, "latest_release": 0.25, "sliding_window": 0.5, "cumulative_active": 1.0}
    development_batches = pd.read_csv(args.development_batches_csv)
    development = build_episodes(
        development_batches,
        args.probe_horizon,
        args.evaluation_horizon,
        args.lam,
        costs,
        FALLBACK,
    )
    seeds = parse_ints(args.seeds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp()

    if args.confirmation_batches_csv is None:
        predictions = evaluate_development(
            development,
            seeds,
            args.outer_folds,
            args.inner_folds,
            parse_floats(args.risk_budgets),
            parse_floats(args.min_active_rates),
            args.min_history_episodes,
            args.min_history_targets,
            args.jobs,
            args.lcb_z,
        )
        by_seed, summary, targets = summarize(predictions)
        locked, ranking = select_locked_config(
            predictions,
            summary,
            args.min_final_active,
            args.max_final_negative_folds,
            args.bootstrap_draws,
        )
        (args.out_dir / "locked_config.json").write_text(
            json.dumps(locked, indent=2, sort_keys=True), encoding="utf-8"
        )
        write_frame(ranking, args.out_dir, "development_candidate_ranking", ts)
        mode = "development"
        confirmation = None
    else:
        if args.locked_config is None:
            raise ValueError("--locked-config is required for confirmation mode")
        locked = json.loads(args.locked_config.read_text(encoding="utf-8"))
        if locked.get("status") != "LOCKED":
            raise RuntimeError("confirmation refused because development produced no locked candidate")
        confirmation_batches = pd.read_csv(args.confirmation_batches_csv)
        confirmation = build_episodes(
            confirmation_batches,
            args.probe_horizon,
            args.evaluation_horizon,
            args.lam,
            costs,
            FALLBACK,
        )
        predictions = evaluate_confirmation(
            development,
            confirmation,
            locked,
            seeds,
            args.inner_folds,
            args.min_history_episodes,
            args.min_history_targets,
            args.jobs,
            args.lcb_z,
        )
        by_seed, summary, targets = summarize(predictions)
        method = str(locked["method"])
        ci = paired_cluster_bootstrap(predictions, method, "fallback_only", args.bootstrap_draws, 20261202)
        (args.out_dir / "confirmation_paired_bootstrap.json").write_text(
            json.dumps(ci, indent=2, sort_keys=True), encoding="utf-8"
        )
        ranking = pd.DataFrame()
        mode = "confirmation"

    write_frame(development, args.out_dir, "development_episodes", ts)
    if confirmation is not None:
        write_frame(confirmation, args.out_dir, "confirmation_episodes", ts)
    write_frame(predictions, args.out_dir, "pooled_selective_predictions", ts)
    write_frame(by_seed, args.out_dir, "pooled_selective_by_seed", ts)
    write_frame(summary, args.out_dir, "pooled_selective_summary", ts)
    write_frame(targets, args.out_dir, "pooled_selective_target_gains", ts)
    manifest = {
        "mode": mode,
        "created_at": ts,
        "development_batches_csv": str(args.development_batches_csv),
        "confirmation_batches_csv": str(args.confirmation_batches_csv) if args.confirmation_batches_csv else None,
        "development_targets": int(development["target_id"].nunique()),
        "confirmation_targets": int(confirmation["target_id"].nunique()) if confirmation is not None else None,
        "probe_horizon": args.probe_horizon,
        "evaluation_horizon": args.evaluation_horizon,
        "lambda": args.lam,
        "fallback": FALLBACK,
        "seeds": seeds,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "risk_budgets": parse_floats(args.risk_budgets),
        "min_active_rates": parse_floats(args.min_active_rates),
        "lcb_z": args.lcb_z,
        "max_final_negative_folds": args.max_final_negative_folds,
        "locked_config": locked,
        "leakage_controls": [
            "development and confirmation target IDs are disjoint",
            "router labels satisfy evaluation_end_position < decision_position",
            "all gates use target-disjoint out-of-fold development predictions",
            "confirmation outcomes never select the score model or gate constraints",
        ],
    }
    (args.out_dir / "pooled_selective_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
