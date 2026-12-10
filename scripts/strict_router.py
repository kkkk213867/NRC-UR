#!/usr/bin/env python3
"""Strict rolling-origin evaluation for risk-calibrated update routing.

The protocol is deliberately stricter than the legacy endpoint-level benchmark:

* probe and evaluation releases never overlap;
* target IDs, rather than endpoint/type pairs, define outer folds;
* every router is trained only on episodes whose evaluation ended before the
  current decision release;
* fit and calibration target groups are disjoint; and
* unavailable candidate actions execute a declared base fallback instead of
  silently changing the evaluation population.

The calibrated lower bounds are finite-sample split-conformal bounds only under
target-group exchangeability.  Under temporal drift they are reported as
empirical risk calibration, not as an unconditional safety guarantee.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover - optional locally, required for paper run.
    LGBMRegressor = None


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ["frozen", "latest_release", "sliding_window", "cumulative_active"]
DEFAULT_COSTS = {
    "frozen": 0.0,
    "latest_release": 0.25,
    "sliding_window": 0.50,
    "cumulative_active": 1.0,
}
DEFAULT_ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.40]
META_COLUMNS = {
    "episode_id",
    "endpoint",
    "target_id",
    "target_pref_name",
    "decision_position",
    "evaluation_end_position",
    "probe_positions",
    "evaluation_positions",
    "probe_horizon",
    "evaluation_horizon",
}


@dataclass(frozen=True)
class SplitData:
    fit: pd.DataFrame
    calibration: pd.DataFrame


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_ints(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def slope(values: pd.Series) -> float:
    y = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(y) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(y), dtype=float), y, 1)[0])


def target_id(endpoint: str) -> str:
    return str(endpoint).split("|", 1)[0]


def stable_target_fold(target: str, seed: int, folds: int) -> int:
    # Python's hash is process-randomized; this arithmetic hash is reproducible.
    state = np.random.SeedSequence([seed, *str(target).encode("utf-8")])
    return int(state.generate_state(1, dtype=np.uint32)[0] % folds)


def action_at_position(group: pd.DataFrame, action: str, position: int) -> pd.Series | None:
    rows = group[(group["strategy"] == action) & (group["release_position"] == position)]
    if rows.empty:
        return None
    ok = rows[rows["status"].eq("OK")]
    return (ok.iloc[0] if not ok.empty else rows.iloc[0]).copy()


def build_episodes(
    batches: pd.DataFrame,
    probe_horizon: int,
    evaluation_horizon: int,
    lam: float,
    costs: dict[str, float],
    base_fallback: str,
) -> pd.DataFrame:
    """Construct rolling episodes from each endpoint's observed fallback releases."""
    required = {"endpoint", "strategy", "status", "release_position", "mse_norm"}
    missing = required.difference(batches.columns)
    if missing:
        raise ValueError(f"batch file is missing columns: {sorted(missing)}")

    work = batches.copy()
    work["release_position"] = pd.to_numeric(work["release_position"], errors="coerce")
    work = work.dropna(subset=["endpoint", "strategy", "release_position"])
    work["release_position"] = work["release_position"].astype(int)
    rows: list[dict[str, object]] = []

    for endpoint, group in work.groupby("endpoint", sort=True):
        fallback_ok = group[(group["strategy"] == base_fallback) & group["status"].eq("OK")].copy()
        fallback_ok["mse_norm"] = pd.to_numeric(fallback_ok["mse_norm"], errors="coerce")
        fallback_ok = fallback_ok.dropna(subset=["mse_norm"])
        positions = sorted(fallback_ok["release_position"].unique().tolist())
        if len(positions) < probe_horizon + evaluation_horizon:
            continue

        for index in range(probe_horizon - 1, len(positions) - evaluation_horizon):
            probe_positions = positions[index - probe_horizon + 1 : index + 1]
            evaluation_positions = positions[index + 1 : index + 1 + evaluation_horizon]
            decision = int(probe_positions[-1])
            evaluation_end = int(evaluation_positions[-1])
            if set(probe_positions).intersection(evaluation_positions):
                raise AssertionError("probe and evaluation positions overlap")
            if min(evaluation_positions) <= decision:
                raise AssertionError("evaluation must occur strictly after the decision")
            row: dict[str, object] = {
                "episode_id": f"{endpoint}@{decision}",
                "endpoint": str(endpoint),
                "target_id": target_id(str(endpoint)),
                "target_pref_name": (
                    str(group["target_pref_name"].dropna().iloc[0])
                    if "target_pref_name" in group and group["target_pref_name"].notna().any()
                    else ""
                ),
                "decision_position": decision,
                "evaluation_end_position": evaluation_end,
                "probe_positions": ",".join(map(str, probe_positions)),
                "evaluation_positions": ",".join(map(str, evaluation_positions)),
                "probe_horizon": probe_horizon,
                "evaluation_horizon": evaluation_horizon,
                "feature_decision_position": float(decision),
                "feature_probe_span": float(decision - probe_positions[0]),
            }

            fallback_eval: dict[int, pd.Series] = {}
            valid_episode = True
            for position in evaluation_positions:
                candidate = action_at_position(group, base_fallback, int(position))
                if candidate is None or candidate.get("status") != "OK" or finite_float(candidate.get("mse_norm")) is None:
                    valid_episode = False
                    break
                fallback_eval[int(position)] = candidate
            if not valid_episode:
                continue

            probe_cost_seconds = 0.0
            probe_labels = 0.0
            probe_loss_series: dict[str, list[float]] = {}
            for position in probe_positions:
                label_row = action_at_position(group, base_fallback, int(position))
                if label_row is not None:
                    probe_labels += finite_float(label_row.get("n_test")) or 0.0
            for action in ACTIONS:
                probe_losses: list[float] = []
                probe_n_train: list[float] = []
                probe_seconds: list[float] = []
                probe_available: list[float] = []
                for position in probe_positions:
                    candidate = action_at_position(group, action, int(position))
                    fallback = action_at_position(group, base_fallback, int(position))
                    candidate_ok = (
                        candidate is not None
                        and candidate.get("status") == "OK"
                        and finite_float(candidate.get("mse_norm")) is not None
                    )
                    fallback_ok_row = (
                        fallback is not None
                        and fallback.get("status") == "OK"
                        and finite_float(fallback.get("mse_norm")) is not None
                    )
                    if candidate_ok:
                        used = candidate
                        probe_available.append(1.0)
                    elif fallback_ok_row:
                        used = fallback
                        probe_available.append(0.0)
                    else:
                        continue
                    probe_losses.append(float(used["mse_norm"]) + lam * costs[action if candidate_ok else base_fallback])
                    n_train = finite_float(used.get("n_train"))
                    seconds = finite_float(used.get("seconds"))
                    if n_train is not None:
                        probe_n_train.append(n_train)
                    if seconds is not None:
                        probe_seconds.append(seconds)
                        probe_cost_seconds += seconds
                prefix = f"feature_{action}_probe"
                row[f"{prefix}_mean"] = float(np.mean(probe_losses)) if probe_losses else np.nan
                row[f"{prefix}_std"] = float(np.std(probe_losses)) if probe_losses else np.nan
                row[f"{prefix}_last"] = float(probe_losses[-1]) if probe_losses else np.nan
                row[f"{prefix}_slope"] = slope(pd.Series(probe_losses))
                row[f"{prefix}_availability"] = float(np.mean(probe_available)) if probe_available else 0.0
                row[f"{prefix}_n_train_mean"] = float(np.mean(probe_n_train)) if probe_n_train else 0.0
                row[f"{prefix}_seconds"] = float(np.sum(probe_seconds)) if probe_seconds else 0.0
                probe_loss_series[action] = probe_losses

                evaluation_values: list[float] = []
                executed: list[float] = []
                update_seconds: list[float] = []
                update_samples: list[float] = []
                for position in evaluation_positions:
                    candidate = action_at_position(group, action, int(position))
                    candidate_ok = (
                        candidate is not None
                        and candidate.get("status") == "OK"
                        and finite_float(candidate.get("mse_norm")) is not None
                    )
                    used = candidate if candidate_ok else fallback_eval[int(position)]
                    used_action = action if candidate_ok else base_fallback
                    evaluation_values.append(float(used["mse_norm"]) + lam * costs[used_action])
                    executed.append(float(candidate_ok))
                    update_seconds.append(finite_float(used.get("seconds")) or 0.0)
                    update_samples.append(finite_float(used.get("n_train")) or 0.0)
                row[f"{action}_value"] = float(np.mean(evaluation_values))
                row[f"{action}_executed_rate"] = float(np.mean(executed))
                row[f"{action}_update_seconds"] = float(np.sum(update_seconds))
                row[f"{action}_update_samples"] = float(np.sum(update_samples))

            for action in ACTIONS:
                for reference in ACTIONS:
                    if action == reference:
                        continue
                    action_probe = probe_loss_series.get(action, [])
                    reference_probe = probe_loss_series.get(reference, [])
                    paired = np.asarray(reference_probe, dtype=float) - np.asarray(action_probe, dtype=float)
                    prefix = f"feature_{action}_vs_{reference}_probe_gain"
                    row[f"{prefix}_mean"] = float(np.mean(paired))
                    row[f"{prefix}_min"] = float(np.min(paired))
                    row[f"{prefix}_last"] = float(paired[-1])
                    row[f"{prefix}_positive_rate"] = float((paired > 0.0).mean())

            row["probe_cost_seconds"] = probe_cost_seconds
            row["probe_label_count"] = probe_labels
            values = {action: float(row[f"{action}_value"]) for action in ACTIONS}
            row["oracle_action"] = min(values, key=values.get)
            row["oracle_value"] = values[str(row["oracle_action"])]
            rows.append(row)

    episodes = pd.DataFrame(rows)
    if episodes.empty:
        raise RuntimeError("no strict rolling episodes could be constructed")
    return episodes.sort_values(["decision_position", "target_id", "endpoint"]).reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return sorted(column for column in frame.columns if column.startswith("feature_"))


def numeric_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame[columns].apply(pd.to_numeric, errors="coerce")


def split_fit_calibration(train: pd.DataFrame, seed: int, calibration_fraction: float) -> SplitData:
    targets = sorted(train["target_id"].astype(str).unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(targets)
    n_calibration = max(2, int(math.ceil(len(targets) * calibration_fraction)))
    n_calibration = min(n_calibration, max(2, len(targets) - 2))
    calibration_targets = set(targets[:n_calibration])
    calibration = train[train["target_id"].astype(str).isin(calibration_targets)].copy()
    fit = train[~train["target_id"].astype(str).isin(calibration_targets)].copy()
    return SplitData(fit=fit, calibration=calibration)


def make_model(name: str, seed: int):
    if name == "ridge":
        return Ridge(alpha=10.0)
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=4,
            max_features=0.8,
            n_jobs=1,
            random_state=seed,
        )
    if name == "lgbm":
        if LGBMRegressor is None:
            raise ImportError("lightgbm is required for --models containing lgbm")
        return LGBMRegressor(
            objective="regression",
            n_estimators=160,
            learning_rate=0.035,
            num_leaves=15,
            max_depth=6,
            min_child_samples=12,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            n_jobs=1,
            random_state=seed,
            verbosity=-1,
        )
    raise ValueError(f"unknown model: {name}")


def fit_gain_models(
    model_name: str,
    split: SplitData,
    test: pd.DataFrame,
    fallback: str,
    features: list[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fit_values = numeric_features(split.fit, features)
    medians = fit_values.median(axis=0).fillna(0.0)
    fit_x = fit_values.fillna(medians).to_numpy(dtype=float)
    calibration_x = numeric_features(split.calibration, features).fillna(medians).to_numpy(dtype=float)
    test_x = numeric_features(test, features).fillna(medians).to_numpy(dtype=float)
    fit_pred = pd.DataFrame(index=split.fit.index)
    calibration_pred = pd.DataFrame(index=split.calibration.index)
    test_pred = pd.DataFrame(index=test.index)

    scaler: StandardScaler | None = None
    if model_name == "ridge":
        scaler = StandardScaler().fit(fit_x)
        fit_x = scaler.transform(fit_x)
        calibration_x = scaler.transform(calibration_x)
        test_x = scaler.transform(test_x)

    for action_idx, action in enumerate(ACTIONS):
        if action == fallback:
            fit_pred[action] = 0.0
            calibration_pred[action] = 0.0
            test_pred[action] = 0.0
            continue
        fit_y = (
            pd.to_numeric(split.fit[f"{fallback}_value"], errors="coerce")
            - pd.to_numeric(split.fit[f"{action}_value"], errors="coerce")
        ).to_numpy(dtype=float)
        model = make_model(model_name, seed + action_idx * 101)
        model.fit(fit_x, fit_y)
        fit_pred[action] = model.predict(fit_x)
        calibration_pred[action] = model.predict(calibration_x)
        test_pred[action] = model.predict(test_x)
    return fit_pred, calibration_pred, test_pred


def crossfit_gain_models(
    model_name: str,
    history: pd.DataFrame,
    test: pd.DataFrame,
    fallback: str,
    features: list[str],
    seed: int,
    inner_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    targets = sorted(history["target_id"].astype(str).unique())
    fold_map = {target: stable_target_fold(target, seed, inner_folds) for target in targets}
    oof = pd.DataFrame(index=history.index, columns=ACTIONS, dtype=float)
    for fold in range(inner_folds):
        valid_targets = {target for target, assigned in fold_map.items() if assigned == fold}
        valid = history[history["target_id"].astype(str).isin(valid_targets)]
        fit = history[~history["target_id"].astype(str).isin(valid_targets)]
        if valid.empty or fit["target_id"].nunique() < 3:
            continue
        _, valid_predicted, _ = fit_gain_models(
            model_name,
            SplitData(fit=fit, calibration=valid),
            valid,
            fallback,
            features,
            seed + fold * 1009,
        )
        oof.loc[valid.index, ACTIONS] = valid_predicted[ACTIONS]
    valid_oof = oof[ACTIONS].notna().all(axis=1)
    if not valid_oof.all():
        oof = oof.loc[valid_oof]

    placeholder = history.iloc[:1].copy()
    _, _, test_predicted = fit_gain_models(
        model_name,
        SplitData(fit=history, calibration=placeholder),
        test,
        fallback,
        features,
        seed + 99991,
    )
    return oof, test_predicted


def cluster_quantile(
    calibration: pd.DataFrame,
    predicted_gain: pd.Series,
    action: str,
    fallback: str,
    alpha: float,
    candidate_count: int,
    calibration_unit: str,
    multiple_action_correction: str,
) -> float:
    true_gain = (
        pd.to_numeric(calibration[f"{fallback}_value"], errors="coerce")
        - pd.to_numeric(calibration[f"{action}_value"], errors="coerce")
    )
    residual = pd.to_numeric(predicted_gain, errors="coerce") - true_gain
    if calibration_unit == "episode":
        calibration_residuals = residual.dropna().to_numpy(dtype=float)
    elif calibration_unit == "target_mean":
        calibration_residuals = residual.groupby(calibration["target_id"].astype(str)).mean().dropna().to_numpy(dtype=float)
    elif calibration_unit == "target_max":
        calibration_residuals = residual.groupby(calibration["target_id"].astype(str)).max().dropna().to_numpy(dtype=float)
    else:
        raise ValueError(f"unknown calibration unit: {calibration_unit}")
    if len(calibration_residuals) == 0:
        return float("inf")
    corrected_alpha = (
        alpha / max(candidate_count, 1)
        if multiple_action_correction == "bonferroni"
        else alpha
    )
    rank = int(math.ceil((len(calibration_residuals) + 1) * (1.0 - corrected_alpha)))
    rank = min(max(rank, 1), len(calibration_residuals))
    # Non-negative clipping is conservative when the gain model under-predicts.
    return max(0.0, float(np.sort(calibration_residuals)[rank - 1]))


def choose_actions(
    test: pd.DataFrame,
    predicted: pd.DataFrame,
    calibration: pd.DataFrame,
    calibration_predicted: pd.DataFrame,
    fallback: str,
    alpha: float,
    calibrated: bool,
    calibration_unit: str,
    multiple_action_correction: str,
) -> tuple[list[str], dict[str, float]]:
    candidates = [action for action in ACTIONS if action != fallback]
    quantiles = {fallback: 0.0}
    for action in candidates:
        quantiles[action] = (
            cluster_quantile(
                calibration,
                calibration_predicted[action],
                action,
                fallback,
                alpha,
                len(candidates),
                calibration_unit,
                multiple_action_correction,
            )
            if calibrated
            else 0.0
        )

    chosen: list[str] = []
    for index in test.index:
        lower = {action: float(predicted.loc[index, action]) - quantiles[action] for action in ACTIONS}
        best = max(lower, key=lower.get)
        chosen.append(best if best != fallback and lower[best] > 0.0 else fallback)
    return chosen, quantiles


def probe_greedy_actions(test: pd.DataFrame, fallback: str) -> list[str]:
    result: list[str] = []
    for _, row in test.iterrows():
        scores = {}
        for action in ACTIONS:
            value = finite_float(row.get(f"feature_{action}_probe_mean"))
            if value is not None:
                scores[action] = value
        candidate = min(scores, key=scores.get) if scores else fallback
        result.append(candidate)
    return result


def probe_gain_predictions(frame: pd.DataFrame, fallback: str, score: str = "mean") -> pd.DataFrame:
    predicted = pd.DataFrame(index=frame.index, columns=ACTIONS, dtype=float)
    for action in ACTIONS:
        if action == fallback:
            predicted[action] = 0.0
        else:
            column = f"feature_{action}_vs_{fallback}_probe_gain_{score}"
            predicted[action] = pd.to_numeric(frame[column], errors="coerce").fillna(-np.inf)
    return predicted


def risk_budget_actions(
    calibration: pd.DataFrame,
    calibration_predicted: pd.DataFrame,
    test_predicted: pd.DataFrame,
    fallback: str,
    max_negative_target_rate: float,
) -> tuple[list[str], dict[str, float]]:
    """Calibrate an acceptance score under an empirical target-level risk budget."""
    candidate_actions = calibration_predicted.idxmax(axis=1).astype(str)
    candidate_scores = calibration_predicted.max(axis=1).astype(float)
    calibration_work = calibration[["target_id", *[f"{action}_value" for action in ACTIONS]]].copy()
    calibration_work["candidate_action"] = candidate_actions
    calibration_work["candidate_score"] = candidate_scores
    calibration_work["candidate_gain"] = [
        float(row[f"{fallback}_value"] - row[f"{action}_value"])
        for (_, row), action in zip(calibration_work.iterrows(), candidate_actions)
    ]

    finite_scores = np.sort(candidate_scores[np.isfinite(candidate_scores)].unique())
    if len(finite_scores) > 200:
        finite_scores = np.unique(np.quantile(finite_scores, np.linspace(0.0, 1.0, 201)))
    thresholds = np.concatenate(([-np.inf], finite_scores, [np.inf]))
    best_threshold = float("inf")
    best_key: tuple[float, float, float] | None = None
    best_negative_rate = 0.0
    best_mean_gain = 0.0
    best_active_rate = 0.0
    for threshold in thresholds:
        accepted = (
            (calibration_work["candidate_action"] != fallback)
            & (calibration_work["candidate_score"] > max(float(threshold), 0.0))
        )
        gains = calibration_work["candidate_gain"].where(accepted, 0.0)
        target_gain = gains.groupby(calibration_work["target_id"].astype(str)).mean()
        negative_rate = float((target_gain < -1e-12).mean())
        if negative_rate > max_negative_target_rate + 1e-12:
            continue
        mean_gain = float(target_gain.mean())
        active_rate = float(accepted.mean())
        # Prefer gain, then non-trivial action, then the more conservative gate.
        key = (mean_gain, active_rate, float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_negative_rate = negative_rate
            best_mean_gain = mean_gain
            best_active_rate = active_rate

    test_candidates = test_predicted.idxmax(axis=1).astype(str)
    test_scores = test_predicted.max(axis=1).astype(float)
    actions = [
        action if action != fallback and score > max(best_threshold, 0.0) else fallback
        for action, score in zip(test_candidates, test_scores)
    ]
    audit = {
        "risk_budget_threshold": best_threshold,
        "calibration_negative_target_rate": best_negative_rate,
        "calibration_mean_gain": best_mean_gain,
        "calibration_active_rate": best_active_rate,
        "max_negative_target_rate": max_negative_target_rate,
    }
    return actions, audit


def evaluate(
    episodes: pd.DataFrame,
    seeds: list[int],
    folds: int,
    models: list[str],
    alphas: list[float],
    calibration_fraction: float,
    min_history_episodes: int,
    min_history_targets: int,
    jobs: int,
    calibration_mode: str,
    calibration_unit: str,
    multiple_action_correction: str,
    inner_folds: int,
) -> pd.DataFrame:
    features = feature_columns(episodes)
    decisions = sorted(episodes["decision_position"].astype(int).unique())

    def evaluate_seed_fold(seed: int, fold: int) -> list[dict[str, object]]:
        predictions: list[dict[str, object]] = []
        fold_map = {
            target: stable_target_fold(target, seed, folds)
            for target in sorted(episodes["target_id"].astype(str).unique())
        }
        test_targets = {target for target, assigned in fold_map.items() if assigned == fold}
        for decision in decisions:
            test = episodes[
                episodes["target_id"].astype(str).isin(test_targets)
                & episodes["decision_position"].eq(decision)
            ].copy()
            if test.empty:
                continue
            history = episodes[
                ~episodes["target_id"].astype(str).isin(test_targets)
                & (episodes["evaluation_end_position"] < decision)
            ].copy()
            if not set(history["target_id"].astype(str)).isdisjoint(test_targets):
                raise AssertionError("outer target leakage detected")
            if not history.empty and int(history["evaluation_end_position"].max()) >= decision:
                raise AssertionError("future router-label leakage detected")
            if len(history) < min_history_episodes or history["target_id"].nunique() < min_history_targets:
                continue
            if calibration_mode == "split":
                split = split_fit_calibration(history, seed * 1009 + fold * 97 + decision, calibration_fraction)
                if split.fit["target_id"].nunique() < 4 or split.calibration["target_id"].nunique() < 2:
                    continue
            else:
                split = SplitData(fit=history, calibration=history)
            fallback = min(
                ACTIONS,
                key=lambda action: float(pd.to_numeric(history[f"{action}_value"], errors="coerce").mean()),
            )

            method_actions: dict[str, tuple[list[str], dict[str, float]]] = {
                "fallback_only": ([fallback] * len(test), {fallback: 0.0}),
                "probe_greedy": (probe_greedy_actions(test, fallback), {}),
            }
            for probe_score in ["mean", "min"]:
                history_probe_pred = probe_gain_predictions(history, fallback, probe_score)
                test_probe_pred = probe_gain_predictions(test, fallback, probe_score)
                for risk_budget in [0.0, 0.05, 0.10]:
                    probe_actions, probe_audit = risk_budget_actions(
                        history,
                        history_probe_pred,
                        test_probe_pred,
                        fallback,
                        risk_budget,
                    )
                    method_actions[f"rc_probe_{probe_score}_risk{risk_budget:.2f}"] = (
                        probe_actions,
                        probe_audit,
                    )
            for model_index, model_name in enumerate(models):
                model_seed = seed * 100003 + fold * 1009 + decision * 17 + model_index
                if calibration_mode == "crossfit":
                    calibration_pred, test_pred = crossfit_gain_models(
                        model_name,
                        history,
                        test,
                        fallback,
                        features,
                        model_seed,
                        inner_folds,
                    )
                    calibration_frame = history.loc[calibration_pred.index]
                else:
                    _, calibration_pred, test_pred = fit_gain_models(
                        model_name,
                        split,
                        test,
                        fallback,
                        features,
                        model_seed,
                    )
                    calibration_frame = split.calibration
                raw_actions, raw_q = choose_actions(
                    test,
                    test_pred,
                    calibration_frame,
                    calibration_pred,
                    fallback,
                    alpha=1.0,
                    calibrated=False,
                    calibration_unit=calibration_unit,
                    multiple_action_correction=multiple_action_correction,
                )
                method_actions[f"{model_name}_mean"] = (raw_actions, raw_q)
                for risk_budget in [0.0, 0.05, 0.10]:
                    budget_actions, budget_audit = risk_budget_actions(
                        calibration_frame,
                        calibration_pred,
                        test_pred,
                        fallback,
                        risk_budget,
                    )
                    method_actions[f"rc_csur_{model_name}_risk{risk_budget:.2f}"] = (
                        budget_actions,
                        budget_audit,
                    )
                for alpha in alphas:
                    actions, quantiles = choose_actions(
                        test,
                        test_pred,
                        calibration_frame,
                        calibration_pred,
                        fallback,
                        alpha=alpha,
                        calibrated=True,
                        calibration_unit=calibration_unit,
                        multiple_action_correction=multiple_action_correction,
                    )
                    method_actions[f"rc_csur_{model_name}_a{alpha:.2f}"] = (actions, quantiles)

            for method, (actions, quantiles) in method_actions.items():
                for (_, episode), action in zip(test.iterrows(), actions):
                    fallback_value = float(episode[f"{fallback}_value"])
                    policy_value = float(episode[f"{action}_value"])
                    predictions.append(
                        {
                            "seed": seed,
                            "outer_fold": fold,
                            "method": method,
                            "episode_id": episode["episode_id"],
                            "endpoint": episode["endpoint"],
                            "target_id": episode["target_id"],
                            "decision_position": decision,
                            "evaluation_end_position": int(episode["evaluation_end_position"]),
                            "history_episodes": int(len(history)),
                            "history_targets": int(history["target_id"].nunique()),
                            "history_max_evaluation_end": int(history["evaluation_end_position"].max()),
                            "fit_targets": int(split.fit["target_id"].nunique()),
                            "calibration_targets": int(split.calibration["target_id"].nunique()),
                            "fallback_action": fallback,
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
                            "calibration_quantiles": json.dumps(quantiles, sort_keys=True),
                        }
                    )
        return predictions

    tasks = [(seed, fold) for seed in seeds for fold in range(folds)]
    if jobs > 1:
        parts = Parallel(n_jobs=jobs, backend="loky", verbose=10)(
            delayed(evaluate_seed_fold)(seed, fold) for seed, fold in tasks
        )
    else:
        parts = [evaluate_seed_fold(seed, fold) for seed, fold in tasks]
    predictions = [row for part in parts for row in part]
    if not predictions:
        raise RuntimeError("no evaluation predictions were produced; relax only pre-registered history-size constraints")
    return pd.DataFrame(predictions)


def summarize(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    for (seed, method), group in predictions.groupby(["seed", "method"], sort=True):
        target_gain = group.groupby("target_id")["gain_vs_fallback"].mean()
        outer_fold_gain = group.groupby("outer_fold")["gain_vs_fallback"].mean()
        fallback = float(group["fallback_value"].mean())
        policy = float(group["policy_value"].mean())
        oracle = float(group["oracle_value"].mean())
        denominator = fallback - oracle
        seed_rows.append(
            {
                "seed": int(seed),
                "method": method,
                "episodes": int(len(group)),
                "targets": int(group["target_id"].nunique()),
                "policy_value": policy,
                "fallback_value": fallback,
                "oracle_value": oracle,
                "gain_vs_fallback": fallback - policy,
                "regret_reduction": (fallback - policy) / denominator if denominator > 1e-12 else 0.0,
                "negative_decisions": int(group["negative_decision"].sum()),
                "negative_folds": int((outer_fold_gain < -1e-12).sum()),
                "worst_fold_gain": float(outer_fold_gain.min()),
                "negative_targets": int((target_gain < -1e-12).sum()),
                "worst_target_gain": float(target_gain.min()),
                "active_rate": float((group["predicted_action"] != group["fallback_action"]).mean()),
                "executed_active_rate": float(
                    ((group["predicted_action"] != group["fallback_action"]) * group["action_executed_rate"]).mean()
                ),
                "probe_cost_seconds": float(group["probe_cost_seconds"].mean()),
                "update_seconds": float(group["update_seconds"].mean()),
                "update_samples": float(group["update_samples"].mean()),
            }
        )
        for target, gain in target_gain.items():
            target_rows.append({"seed": int(seed), "method": method, "target_id": target, "mean_gain": float(gain)})

    by_seed = pd.DataFrame(seed_rows)
    aggregate_rows = []
    metrics = [
        "policy_value",
        "gain_vs_fallback",
        "regret_reduction",
        "negative_folds",
        "worst_fold_gain",
        "negative_targets",
        "worst_target_gain",
        "active_rate",
        "executed_active_rate",
        "probe_cost_seconds",
        "update_seconds",
        "update_samples",
    ]
    for method, group in by_seed.groupby("method", sort=True):
        row: dict[str, object] = {
            "method": method,
            "seeds": int(group["seed"].nunique()),
            "episodes_per_seed": int(round(group["episodes"].mean())),
            "targets_per_seed": int(round(group["targets"].mean())),
            "max_negative_folds": int(group["negative_folds"].max()),
            "max_negative_targets": int(group["negative_targets"].max()),
        }
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows).sort_values(
        ["max_negative_folds", "regret_reduction_mean", "gain_vs_fallback_mean"],
        ascending=[True, False, False],
    )
    return by_seed, aggregate, pd.DataFrame(target_rows)


def paired_cluster_bootstrap(
    predictions: pd.DataFrame,
    proposed: str,
    competitor: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    proposed_frame = predictions[predictions["method"].eq(proposed)]
    competitor_frame = predictions[predictions["method"].eq(competitor)]
    keys = ["seed", "episode_id", "target_id"]
    paired = proposed_frame[keys + ["policy_value"]].merge(
        competitor_frame[keys + ["policy_value"]],
        on=keys,
        suffixes=("_proposed", "_competitor"),
    )
    paired["difference"] = paired["policy_value_competitor"] - paired["policy_value_proposed"]
    clusters = paired.groupby("target_id")["difference"].mean()
    rng = np.random.default_rng(seed)
    values = clusters.to_numpy(dtype=float)
    draws_array = np.empty(draws, dtype=float)
    for index in range(draws):
        draws_array[index] = float(rng.choice(values, size=len(values), replace=True).mean())
    return {
        "proposed": proposed,
        "competitor": competitor,
        "paired_episodes": int(len(paired)),
        "target_clusters": int(len(values)),
        "mean_policy_value_improvement": float(values.mean()),
        "ci95_low": float(np.quantile(draws_array, 0.025)),
        "ci95_high": float(np.quantile(draws_array, 0.975)),
        "probability_improvement_gt_zero": float((draws_array > 0).mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="chembl")
    parser.add_argument("--probe-horizon", type=int, default=3)
    parser.add_argument("--evaluation-horizon", type=int, default=1)
    parser.add_argument("--lambda-value", type=float, default=0.10)
    parser.add_argument("--base-fallback", choices=ACTIONS, default="cumulative_active")
    parser.add_argument("--seeds", default="41,42,43,44,45")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--models", default="ridge,rf,lgbm")
    parser.add_argument("--alphas", default="0.01,0.05,0.10,0.20,0.40")
    parser.add_argument("--calibration-fraction", type=float, default=0.30)
    parser.add_argument("--calibration-mode", choices=["split", "crossfit"], default="crossfit")
    parser.add_argument("--calibration-unit", choices=["episode", "target_mean", "target_max"], default="target_mean")
    parser.add_argument("--multiple-action-correction", choices=["none", "bonferroni"], default="none")
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--min-history-episodes", type=int, default=20)
    parser.add_argument("--min-history-targets", type=int, default=12)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--jobs", type=int, default=1)
    for action, default in DEFAULT_COSTS.items():
        parser.add_argument(f"--cost-{action.replace('_', '-')}", type=float, default=default)
    args = parser.parse_args()

    costs = {
        "frozen": args.cost_frozen,
        "latest_release": args.cost_latest_release,
        "sliding_window": args.cost_sliding_window,
        "cumulative_active": args.cost_cumulative_active,
    }
    seeds = parse_ints(args.seeds)
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    alphas = parse_floats(args.alphas)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    batches = pd.read_csv(args.batches_csv)
    episodes = build_episodes(
        batches,
        args.probe_horizon,
        args.evaluation_horizon,
        args.lambda_value,
        costs,
        args.base_fallback,
    )
    predictions = evaluate(
        episodes,
        seeds,
        args.outer_folds,
        models,
        alphas,
        args.calibration_fraction,
        args.min_history_episodes,
        args.min_history_targets,
        args.jobs,
        args.calibration_mode,
        args.calibration_unit,
        args.multiple_action_correction,
        args.inner_folds,
    )
    by_seed, aggregate, target_folds = summarize(predictions)

    proposed = (
        "rc_csur_lgbm_risk0.00"
        if "lgbm" in models
        else f"rc_csur_{models[-1]}_risk0.00"
    )
    safe = aggregate[aggregate["max_negative_folds"].eq(0) & ~aggregate["method"].eq("fallback_only")]
    competitor = (
        safe.sort_values("regret_reduction_mean", ascending=False).iloc[0]["method"]
        if not safe.empty
        else aggregate[~aggregate["method"].eq(proposed)].iloc[0]["method"]
    )
    if competitor == proposed:
        alternatives = aggregate[~aggregate["method"].isin([proposed, "fallback_only"])]
        competitor = alternatives.iloc[0]["method"] if not alternatives.empty else "fallback_only"
    paired = paired_cluster_bootstrap(predictions, proposed, str(competitor), args.bootstrap_draws, seeds[0])

    ts = timestamp()
    outputs = {
        "episodes": episodes,
        "predictions": predictions,
        "by_seed": by_seed,
        "summary": aggregate,
        "target_folds": target_folds,
    }
    for name, frame in outputs.items():
        dated = args.out_dir / f"strict_rc_csur_{name}_{ts}.csv"
        frame.to_csv(dated, index=False)
        shutil.copyfile(dated, args.out_dir / f"strict_rc_csur_{name}.csv")
    (args.out_dir / "strict_rc_csur_paired_bootstrap.json").write_text(
        json.dumps(paired, indent=2, sort_keys=True), encoding="utf-8"
    )
    manifest = {
        "dataset": args.dataset_name,
        "batches_csv": str(args.batches_csv),
        "protocol_locked_before_test": True,
        "probe_horizon": args.probe_horizon,
        "evaluation_horizon": args.evaluation_horizon,
        "probe_evaluation_overlap": False,
        "outer_group": "target_id",
        "outer_folds": args.outer_folds,
        "temporal_rule": "training episode evaluation_end_position < test decision_position",
        "fit_calibration_target_disjoint": True,
        "calibration_fraction": args.calibration_fraction,
        "calibration": (
            f"{args.calibration_mode} action-specific one-sided residual; "
            f"unit={args.calibration_unit}; multiple_action_correction={args.multiple_action_correction}"
        ),
        "guarantee_scope": "finite-sample only under target-group exchangeability; empirical under temporal drift",
        "inner_folds": args.inner_folds,
        "base_fallback_for_unavailable_actions": args.base_fallback,
        "fallback_selection": "lowest historical policy value inside each legal outer-time training set",
        "costs": costs,
        "lambda": args.lambda_value,
        "seeds": seeds,
        "models": models,
        "alphas": alphas,
        "jobs": args.jobs,
        "main_method": proposed,
        "paired_competitor": competitor,
        "episodes_constructed": int(len(episodes)),
        "targets_constructed": int(episodes["target_id"].nunique()),
        "evaluated_episodes_per_method_seed": int(round(by_seed["episodes"].mean())),
    }
    (args.out_dir / "strict_rc_csur_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(aggregate.to_string(index=False))
    print(json.dumps({"manifest": manifest, "paired": paired}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
