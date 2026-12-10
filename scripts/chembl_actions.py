#!/usr/bin/env python3
"""CPU prequential baselines for strict ChEMBL release-ingestion streams."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from tqdm import tqdm

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover - optional strong tabular predictor.
    LGBMRegressor = None


ROOT = Path(__file__).resolve().parents[1]
RDLogger.DisableLog("rdApp.*")
RELEASE_ALIASES = {"24_1": 24.1}
MEASUREMENT_COLUMNS = [
    "stable_key",
    "activity_id",
    "canonical_smiles",
    "target_chembl_id",
    "target_pref_name",
    "standard_type",
    "standard_relation",
    "standard_value",
    "pchembl_value",
    "document_year",
    "event_type",
    "release",
    "release_batch",
]


@dataclass(frozen=True)
class TrainSpec:
    strategy: str
    train: pd.DataFrame


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def release_sort_key(release: str) -> tuple[int, int]:
    if release == "24_1":
        return (24, 1)
    return (int(str(release).split("_")[0]), 0)


def finite_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def parse_max_features(value: str) -> str | float | None:
    text = str(value).strip().lower()
    if text in {"none", "null"}:
        return None
    if text in {"sqrt", "log2"}:
        return text
    return float(text)


def lineage_parts(lineage_dir: Path) -> list[Path]:
    parts = sorted(lineage_dir.glob("release=*/*.parquet"), key=lambda path: release_sort_key(path.parent.name.split("=", 1)[1]))
    if not parts:
        raise FileNotFoundError(f"no lineage parquet parts under {lineage_dir}")
    return parts


def load_lineage_measurements(lineage_dir: Path, include_censored: bool) -> pd.DataFrame:
    frames = []
    for part in tqdm(lineage_parts(lineage_dir), desc="read lineage parts"):
        frame = pd.read_parquet(part, columns=MEASUREMENT_COLUMNS)
        rel = part.parent.name.split("=", 1)[1]
        frame["release"] = frame["release"].fillna(rel).astype(str)
        frames.append(frame)
    events = pd.concat(frames, ignore_index=True)
    events = events[events["event_type"].isin(["first_seen", "revised"])].copy()
    if not include_censored:
        events = events[events["standard_relation"] == "="].copy()
    standard_value = pd.to_numeric(events["standard_value"], errors="coerce")
    pchembl = pd.to_numeric(events["pchembl_value"], errors="coerce")
    computed = -np.log10(standard_value * 1e-9)
    events["pactivity"] = pchembl.where(pchembl.notna(), computed)
    events["endpoint"] = events["target_chembl_id"].astype(str) + "|" + events["standard_type"].astype(str)
    events = events.dropna(subset=["stable_key", "canonical_smiles", "pactivity", "endpoint", "release"])
    events["release"] = events["release"].astype(str)
    events["release_index"] = events["release"].map(lambda value: release_sort_key(value)[0] + release_sort_key(value)[1] / 10)
    return events


def load_deleted_keys(lineage_dir: Path) -> dict[str, set[str]]:
    deleted: dict[str, set[str]] = {}
    for part in lineage_parts(lineage_dir):
        rel = part.parent.name.split("=", 1)[1]
        frame = pd.read_parquet(part, columns=["stable_key", "event_type"])
        gone = frame.loc[frame["event_type"] == "deleted", "stable_key"].dropna().astype(str)
        if len(gone):
            deleted.setdefault(rel, set()).update(gone.tolist())
    return deleted


def stable_sample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    sort_cols = [col for col in ["release", "activity_id", "stable_key"] if col in df.columns]
    return df.sample(n=max_rows, random_state=seed).sort_values(sort_cols)


def fp_array(smiles: str, n_bits: int, radius: int, cache: dict[str, np.ndarray]) -> np.ndarray:
    cached = cache.get(smiles)
    if cached is not None:
        return cached
    arr = np.zeros((n_bits,), dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, arr)
    cache[smiles] = arr
    return arr


def featurize(smiles: pd.Series, n_bits: int, radius: int, cache: dict[str, np.ndarray]) -> np.ndarray:
    return np.vstack([fp_array(str(value), n_bits, radius, cache) for value in smiles]).astype(np.float32, copy=False)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 3 or np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return None
    val = spearmanr(y_true, y_pred, nan_policy="omit").statistic
    return finite_float(val)


def evaluate_prediction(y_true: np.ndarray, y_pred: np.ndarray, mean_baseline: float) -> dict[str, float | None]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    baseline_mse = float(np.mean((mean_baseline - y_true) ** 2))
    return {
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "spearman": safe_spearman(y_true, y_pred),
        "baseline_mse": baseline_mse,
        "mse_norm": finite_float(mse / baseline_mse) if baseline_mse > 0 else None,
    }


class TorchMLPRegressor:
    """Small sklearn-like PyTorch regressor for repeated prequential fits."""

    def __init__(self, args: argparse.Namespace, seed: int):
        self.args = args
        self.seed = seed
        self.model = None
        self.device = None
        self.y_mean = 0.0
        self.y_std = 1.0

    def _resolve_device(self):
        import torch

        if self.args.torch_device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.args.torch_device)

    def _build_model(self, input_dim: int):
        import torch
        from torch import nn

        layers: list[nn.Module] = []
        width = self.args.torch_hidden_dim
        in_dim = input_dim
        for _ in range(self.args.torch_layers):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            if self.args.torch_dropout > 0:
                layers.append(nn.Dropout(self.args.torch_dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = self._resolve_device()
        x = torch.as_tensor(x_train, dtype=torch.float32)
        y = torch.as_tensor(y_train, dtype=torch.float32).view(-1, 1)
        self.y_mean = float(y.mean().item())
        self.y_std = float(y.std(unbiased=False).item())
        if self.y_std < 1e-6:
            self.y_std = 1.0
        y = (y - self.y_mean) / self.y_std
        self.model = self._build_model(x.shape[1]).to(self.device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.torch_lr,
            weight_decay=self.args.torch_weight_decay,
        )
        loss_fn = nn.MSELoss()
        batch_size = min(self.args.torch_batch_size, len(x_train))
        loader = DataLoader(
            TensorDataset(x, y),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        self.model.train()
        for _ in range(self.args.torch_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        import torch

        if self.model is None or self.device is None:
            raise RuntimeError("TorchMLPRegressor must be fit before predict")
        self.model.eval()
        preds = []
        batch_size = max(1, self.args.torch_eval_batch_size)
        with torch.no_grad():
            for start in range(0, len(x_test), batch_size):
                xb = torch.as_tensor(x_test[start : start + batch_size], dtype=torch.float32, device=self.device)
                pred = self.model(xb).detach().cpu().numpy().reshape(-1)
                preds.append(pred)
        out = np.concatenate(preds).astype(np.float32, copy=False)
        return out * self.y_std + self.y_mean


def make_predictor(args: argparse.Namespace, seed: int):
    if args.predictor_model == "ridge":
        return Ridge(alpha=args.alpha, solver=args.ridge_solver, tol=args.tol)
    if args.predictor_model == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=args.tree_estimators,
            max_depth=args.tree_max_depth if args.tree_max_depth > 0 else None,
            min_samples_leaf=args.tree_min_samples_leaf,
            max_features=parse_max_features(args.tree_max_features),
            n_jobs=args.tree_n_jobs,
            random_state=seed,
        )
    if args.predictor_model == "random_forest":
        return RandomForestRegressor(
            n_estimators=args.tree_estimators,
            max_depth=args.tree_max_depth if args.tree_max_depth > 0 else None,
            min_samples_leaf=args.tree_min_samples_leaf,
            max_features=parse_max_features(args.tree_max_features),
            n_jobs=args.tree_n_jobs,
            random_state=seed,
        )
    if args.predictor_model == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=args.hgb_max_iter,
            learning_rate=args.hgb_learning_rate,
            max_leaf_nodes=args.hgb_max_leaf_nodes,
            l2_regularization=args.hgb_l2_regularization,
            early_stopping=True,
            random_state=seed,
        )
    if args.predictor_model == "lightgbm":
        if LGBMRegressor is None:
            raise ImportError("lightgbm is required for --predictor-model lightgbm")
        return LGBMRegressor(
            objective="regression",
            n_estimators=args.lgbm_estimators,
            learning_rate=args.lgbm_learning_rate,
            num_leaves=args.lgbm_num_leaves,
            max_depth=args.lgbm_max_depth,
            min_child_samples=args.lgbm_min_child_samples,
            subsample=args.lgbm_subsample,
            colsample_bytree=args.lgbm_colsample_bytree,
            reg_lambda=args.lgbm_reg_lambda,
            n_jobs=args.tree_n_jobs,
            random_state=seed,
            verbosity=-1,
        )
    if args.predictor_model == "torch_mlp":
        return TorchMLPRegressor(args, seed)
    raise ValueError(f"unknown predictor model: {args.predictor_model}")


def predictor_config(args: argparse.Namespace) -> dict[str, object]:
    if args.predictor_model == "ridge":
        return {
            "predictor_model": args.predictor_model,
            "alpha": args.alpha,
            "ridge_solver": args.ridge_solver,
            "tol": args.tol,
        }
    if args.predictor_model in {"extra_trees", "random_forest"}:
        return {
            "predictor_model": args.predictor_model,
            "tree_estimators": args.tree_estimators,
            "tree_max_depth": args.tree_max_depth,
            "tree_min_samples_leaf": args.tree_min_samples_leaf,
            "tree_max_features": args.tree_max_features,
            "tree_n_jobs": args.tree_n_jobs,
        }
    if args.predictor_model == "lightgbm":
        return {
            "predictor_model": args.predictor_model,
            "lgbm_estimators": args.lgbm_estimators,
            "lgbm_learning_rate": args.lgbm_learning_rate,
            "lgbm_num_leaves": args.lgbm_num_leaves,
            "lgbm_max_depth": args.lgbm_max_depth,
            "lgbm_min_child_samples": args.lgbm_min_child_samples,
            "lgbm_subsample": args.lgbm_subsample,
            "lgbm_colsample_bytree": args.lgbm_colsample_bytree,
            "lgbm_reg_lambda": args.lgbm_reg_lambda,
            "tree_n_jobs": args.tree_n_jobs,
        }
    if args.predictor_model == "torch_mlp":
        return {
            "predictor_model": args.predictor_model,
            "torch_hidden_dim": args.torch_hidden_dim,
            "torch_layers": args.torch_layers,
            "torch_dropout": args.torch_dropout,
            "torch_epochs": args.torch_epochs,
            "torch_batch_size": args.torch_batch_size,
            "torch_lr": args.torch_lr,
            "torch_weight_decay": args.torch_weight_decay,
            "torch_device": args.torch_device,
        }
    return {
        "predictor_model": args.predictor_model,
        "hgb_max_iter": args.hgb_max_iter,
        "hgb_learning_rate": args.hgb_learning_rate,
        "hgb_max_leaf_nodes": args.hgb_max_leaf_nodes,
        "hgb_l2_regularization": args.hgb_l2_regularization,
    }


def fit_score(spec: TrainSpec, test: pd.DataFrame, args: argparse.Namespace, cache: dict[str, np.ndarray], seed: int) -> dict[str, object]:
    train = stable_sample(spec.train, args.max_train_rows, seed)
    test_eval = stable_sample(test, args.max_test_rows, seed + 17)
    if len(train) < args.min_train_rows or len(test_eval) < args.min_test_rows:
        return {
            "strategy": spec.strategy,
            "status": "SKIP_TOO_SMALL",
            "n_train": int(len(train)),
            "n_test": int(len(test_eval)),
        }
    y_train = train["pactivity"].to_numpy(dtype=np.float32)
    y_test = test_eval["pactivity"].to_numpy(dtype=np.float32)
    mean_baseline = float(np.mean(y_train))
    start = time.perf_counter()
    x_train = featurize(train["canonical_smiles"], args.n_bits, args.radius, cache)
    x_test = featurize(test_eval["canonical_smiles"], args.n_bits, args.radius, cache)
    model = make_predictor(args, seed)
    model.fit(x_train, y_train)
    pred = model.predict(x_test).astype(np.float32, copy=False)
    metrics = evaluate_prediction(y_test, pred, mean_baseline)
    metrics.update(
        {
            "strategy": spec.strategy,
            "status": "OK",
            "n_train": int(len(train)),
            "n_test": int(len(test_eval)),
            "predictor_model": args.predictor_model,
            "seconds": float(time.perf_counter() - start),
        }
    )
    return metrics


def selected_endpoints(events: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    grouped = (
        events.groupby("endpoint")
        .agg(records=("stable_key", "count"), releases=("release", "nunique"))
        .reset_index()
    )
    grouped = grouped[grouped["releases"] >= args.min_release_batches]
    if args.endpoint_include_file is not None:
        included = {
            line.strip()
            for line in args.endpoint_include_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        grouped = grouped[grouped["endpoint"].astype(str).isin(included)]
    if args.endpoint_order == "records":
        grouped = grouped.sort_values(["records", "releases", "endpoint"], ascending=[False, False, True])
    elif args.endpoint_order == "releases":
        grouped = grouped.sort_values(["releases", "records", "endpoint"], ascending=[False, False, True])
    elif args.endpoint_order == "random":
        grouped = grouped.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    else:
        raise ValueError(f"unknown endpoint order: {args.endpoint_order}")
    return grouped["endpoint"].astype(str).head(args.max_streams).tolist()


def summarize(batch: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    ok = batch[batch["status"] == "OK"].copy()
    stream_rows = []
    for endpoint, group in ok.groupby("endpoint"):
        frozen = group[group["strategy"] == "frozen"].sort_values("release_index")
        finite = frozen[pd.notna(frozen["mse_norm"])]
        ratio = None
        degraded = False
        if len(finite) >= 4:
            split = len(finite) // 2
            early = float(finite.iloc[:split]["mse_norm"].mean())
            late = float(finite.iloc[split:]["mse_norm"].mean())
            if early > 0:
                ratio = late / early
                degraded = ratio >= args.degradation_ratio
        per_strategy = (
            group.groupby("strategy")
            .agg(mean_mse=("mse", "mean"), mean_mse_norm=("mse_norm", "mean"), mean_spearman=("spearman", "mean"))
            .reset_index()
        )
        row = {
            "endpoint": endpoint,
            "target_pref_name": group["target_pref_name"].dropna().iloc[0] if group["target_pref_name"].notna().any() else "",
            "batches_scored_any_strategy": int(group["release"].nunique()),
            "batches_scored_frozen": int(frozen["release"].nunique()),
            "frozen_late_over_early_norm_mse": finite_float(ratio) if ratio is not None else None,
            "frozen_curve_available": bool(len(finite) >= 4),
            "frozen_degraded": bool(degraded),
        }
        for strategy in ["frozen", "latest_release", "sliding_window", "cumulative_active"]:
            match = per_strategy[per_strategy["strategy"] == strategy]
            row[f"{strategy}_mean_mse_norm"] = finite_float(match["mean_mse_norm"].iloc[0]) if len(match) else None
            row[f"{strategy}_mean_mse"] = finite_float(match["mean_mse"].iloc[0]) if len(match) else None
        values = {strategy: row.get(f"{strategy}_mean_mse_norm") for strategy in ["frozen", "latest_release", "sliding_window", "cumulative_active"]}
        finite_values = {key: value for key, value in values.items() if value is not None}
        row["best_mean_norm_mse_strategy"] = min(finite_values, key=finite_values.get) if finite_values else None
        stream_rows.append(row)
    per_stream = pd.DataFrame(stream_rows)
    frozen_available = per_stream[per_stream["frozen_curve_available"].astype(bool)] if len(per_stream) else per_stream
    degraded_count = int(frozen_available["frozen_degraded"].sum()) if len(frozen_available) else 0
    frozen_streams = int(len(frozen_available))
    degraded_fraction = degraded_count / frozen_streams if frozen_streams else 0.0
    summary = {
        "streams_evaluated": int(len(per_stream)),
        "streams_with_frozen_curve": frozen_streams,
        "batches_scored": int(ok[["endpoint", "release"]].drop_duplicates().shape[0]) if len(ok) else 0,
        "frozen_degraded_streams": degraded_count,
        "frozen_degraded_fraction": degraded_fraction,
        "degradation_ratio_threshold": args.degradation_ratio,
        "gate_pass_60pct_frozen_degradation": bool(degraded_fraction >= 0.60),
        "strategy_mean_mse": {str(k): finite_float(v) for k, v in ok.groupby("strategy")["mse"].mean().to_dict().items()},
        "strategy_mean_norm_mse": {str(k): finite_float(v) for k, v in ok.groupby("strategy")["mse_norm"].mean().to_dict().items()},
    }
    return per_stream, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineage-dir", type=Path, default=ROOT / "data" / "processed_ingestion_strict" / "ingestion_lineage.parquet")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "ingestion_prequential_smoke")
    parser.add_argument("--max-streams", type=int, default=20)
    parser.add_argument("--min-release-batches", type=int, default=8)
    parser.add_argument("--endpoint-include-file", type=Path)
    parser.add_argument("--endpoint-order", choices=["records", "releases", "random"], default="records")
    parser.add_argument("--warmup-releases", type=int, default=3)
    parser.add_argument("--window-releases", type=int, default=3)
    parser.add_argument("--min-train-rows", type=int, default=128)
    parser.add_argument("--min-test-rows", type=int, default=64)
    parser.add_argument("--max-train-rows", type=int, default=8_000)
    parser.add_argument("--max-test-rows", type=int, default=2_000)
    parser.add_argument("--n-bits", type=int, default=512)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument(
        "--predictor-model",
        choices=["ridge", "extra_trees", "random_forest", "hist_gradient_boosting", "lightgbm", "torch_mlp"],
        default="ridge",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ridge-solver", default="lsqr")
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--tree-estimators", type=int, default=96)
    parser.add_argument("--tree-max-depth", type=int, default=16)
    parser.add_argument("--tree-min-samples-leaf", type=int, default=3)
    parser.add_argument("--tree-max-features", default="sqrt")
    parser.add_argument("--tree-n-jobs", type=int, default=8)
    parser.add_argument("--hgb-max-iter", type=int, default=120)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=15)
    parser.add_argument("--hgb-l2-regularization", type=float, default=1.0)
    parser.add_argument("--lgbm-estimators", type=int, default=160)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.04)
    parser.add_argument("--lgbm-num-leaves", type=int, default=31)
    parser.add_argument("--lgbm-max-depth", type=int, default=8)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=20)
    parser.add_argument("--lgbm-subsample", type=float, default=0.9)
    parser.add_argument("--lgbm-colsample-bytree", type=float, default=0.8)
    parser.add_argument("--lgbm-reg-lambda", type=float, default=1.0)
    parser.add_argument("--torch-hidden-dim", type=int, default=256)
    parser.add_argument("--torch-layers", type=int, default=2)
    parser.add_argument("--torch-dropout", type=float, default=0.1)
    parser.add_argument("--torch-epochs", type=int, default=40)
    parser.add_argument("--torch-batch-size", type=int, default=256)
    parser.add_argument("--torch-eval-batch-size", type=int, default=4096)
    parser.add_argument("--torch-lr", type=float, default=1e-3)
    parser.add_argument("--torch-weight-decay", type=float, default=1e-4)
    parser.add_argument("--torch-device", default="auto")
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--degradation-ratio", type=float, default=1.10)
    parser.add_argument("--include-censored", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    events = load_lineage_measurements(args.lineage_dir, include_censored=args.include_censored)
    deleted_by_release = load_deleted_keys(args.lineage_dir)
    releases = sorted(events["release"].unique(), key=release_sort_key)
    endpoints = selected_endpoints(events, args)
    if not endpoints:
        raise SystemExit("GATE_FAIL no endpoints satisfy ingestion stream selection constraints")
    endpoint_set = set(endpoints)

    active: pd.DataFrame | None = None
    frozen_active: pd.DataFrame | None = None
    recent_release_frames: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    cache: dict[str, np.ndarray] = {}

    for rel_index, release in enumerate(tqdm(releases, desc="releases")):
        current = events[(events["release"] == release) & (events["endpoint"].isin(endpoint_set))].copy()
        testable = current[current["event_type"].isin(["first_seen", "revised"])].copy()
        if rel_index >= args.warmup_releases and frozen_active is not None:
            previous_release = recent_release_frames[-1] if recent_release_frames else pd.DataFrame(columns=events.columns)
            sliding = pd.concat(recent_release_frames[-args.window_releases :], ignore_index=True) if recent_release_frames else previous_release
            for endpoint in endpoints:
                test = testable[testable["endpoint"] == endpoint]
                if len(test) < args.min_test_rows:
                    continue
                specs = [
                    TrainSpec("frozen", frozen_active[frozen_active["endpoint"] == endpoint]),
                    TrainSpec("latest_release", previous_release[previous_release["endpoint"] == endpoint]),
                    TrainSpec("sliding_window", sliding[sliding["endpoint"] == endpoint]),
                    TrainSpec("cumulative_active", active[active["endpoint"] == endpoint] if active is not None else pd.DataFrame(columns=events.columns)),
                ]
                for offset, spec in enumerate(specs):
                    metrics = fit_score(spec, test, args, cache, args.seed + rel_index * 17 + offset)
                    metrics.update(
                        {
                            "endpoint": endpoint,
                            "target_pref_name": test["target_pref_name"].dropna().iloc[0] if test["target_pref_name"].notna().any() else "",
                            "release": release,
                            "release_index": release_sort_key(release)[0] + release_sort_key(release)[1] / 10,
                            "release_position": rel_index,
                            "warmup_releases": ",".join(releases[: args.warmup_releases]),
                        }
                    )
                    rows.append(metrics)

        if len(current):
            active = current.copy() if active is None else pd.concat([active, current], ignore_index=True)
            active = active.drop_duplicates(subset=["stable_key"], keep="last")
        deleted = deleted_by_release.get(release, set())
        if deleted and active is not None and len(active):
            active = active[~active["stable_key"].astype(str).isin(deleted)].copy()
        if active is not None:
            active = active[active["endpoint"].isin(endpoint_set)].copy()
        recent_release_frames.append(current)
        if rel_index + 1 == args.warmup_releases:
            frozen_active = active.copy() if active is not None else pd.DataFrame(columns=events.columns)

    batch = pd.DataFrame(rows)
    if batch.empty:
        raise SystemExit("GATE_FAIL no endpoint-release batches were scored")
    per_stream, summary = summarize(batch, args)
    summary.update(
        {
            "lineage_dir": str(args.lineage_dir),
            "releases_seen": len(releases),
            "selected_endpoints": len(endpoints),
            "endpoint_order": args.endpoint_order,
            "include_censored": args.include_censored,
            "predictor": predictor_config(args),
            "strategies": ["frozen", "latest_release", "sliding_window", "cumulative_active"],
        }
    )

    ts = timestamp()
    batch_path = args.out_dir / f"ingestion_prequential_batches_{ts}.csv"
    stream_path = args.out_dir / f"ingestion_prequential_streams_{ts}.csv"
    summary_path = args.out_dir / f"ingestion_prequential_summary_{ts}.json"
    batch.to_csv(batch_path, index=False)
    per_stream.to_csv(stream_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    shutil.copyfile(batch_path, args.out_dir / "ingestion_prequential_batches.csv")
    shutil.copyfile(stream_path, args.out_dir / "ingestion_prequential_streams.csv")
    shutil.copyfile(summary_path, args.out_dir / "ingestion_prequential_summary.json")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
