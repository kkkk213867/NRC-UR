#!/usr/bin/env python3
"""Build a real non-molecular update-routing benchmark from UCI electricity load.

Clients are selected using the 2011 warm-up period only.  Quarterly update
strategies are then evaluated from 2012 through 2014 with a shared Ridge
forecaster and identical feature/information budgets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import ssl
import time
import urllib.request
import urllib.error
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
UCI_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
HF_MIRROR_URL = (
    "https://hf-mirror.com/datasets/sxj1024/electricity_load_2011_2014/resolve/main/"
    "data/train-00000-of-00001.parquet?download=true"
)
HF_PARQUET_SHA256 = "429cb0ad776f136b8f21fa8eb320ce826c233fe2f25ad95225a8497b2d57c7ba"
ACTIONS = ["frozen", "latest_release", "sliding_window", "cumulative_active"]
FEATURES = ["lag1", "lag7", "mean7", "mean28", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    response = urllib.request.urlopen(url, timeout=120)
    with response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_source(data_dir: Path) -> Path:
    parquet_path = data_dir / "electricity_hf.parquet"
    if parquet_path.exists():
        if sha256(parquet_path) != HF_PARQUET_SHA256:
            raise RuntimeError("cached electricity Parquet failed the repository SHA-256 check")
        return parquet_path
    try:
        download_file(HF_MIRROR_URL, parquet_path)
        if sha256(parquet_path) != HF_PARQUET_SHA256:
            raise RuntimeError("downloaded electricity Parquet failed the repository SHA-256 check")
        return parquet_path
    except Exception:
        parquet_path.unlink(missing_ok=True)

    text_path = data_dir / "LD2011_2014.txt"
    if text_path.exists():
        return text_path
    archive = data_dir / "electricityloaddiagrams20112014.zip"
    if not archive.exists():
        download_file(UCI_URL, archive)
    with zipfile.ZipFile(archive) as zipped:
        corrupt_member = zipped.testzip()
        if corrupt_member is not None:
            raise RuntimeError(f"downloaded UCI archive failed ZIP CRC at {corrupt_member}")
        member = next(name for name in zipped.namelist() if name.endswith("LD2011_2014.txt") and "__MACOSX" not in name)
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipped.open(member) as source, text_path.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    return text_path


def load_daily(source_path: Path, cache_path: Path) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    if source_path.suffix == ".parquet":
        raw = pd.read_parquet(source_path)
        raw.index = pd.to_datetime(raw.pop("datetime"), errors="raise")
    else:
        raw = pd.read_csv(source_path, sep=";", decimal=",", index_col=0, low_memory=False)
        raw.index = pd.to_datetime(raw.index, errors="raise")
    raw = raw.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    daily = raw.resample("D").sum(min_count=1).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(cache_path)
    return daily


def select_clients(daily: pd.DataFrame, min_warmup_nonzero_days: int, max_clients: int) -> list[str]:
    warmup = daily.loc[(daily.index >= "2011-01-01") & (daily.index < "2012-01-01")]
    eligible = sorted(
        column
        for column in daily.columns
        if int((pd.to_numeric(warmup[column], errors="coerce").fillna(0.0) > 0).sum()) >= min_warmup_nonzero_days
    )
    return eligible[:max_clients] if max_clients > 0 else eligible


def select_clients_relative(daily: pd.DataFrame, min_warmup_nonzero_days: int, max_clients: int) -> list[str]:
    eligible: list[str] = []
    for column in daily.columns:
        series = pd.to_numeric(daily[column], errors="coerce").fillna(0.0)
        active = series[series > 0.0]
        if active.empty:
            continue
        start = active.index.min()
        first_year = series.loc[(series.index >= start) & (series.index < start + pd.Timedelta(days=365))]
        if int((first_year > 0.0).sum()) >= min_warmup_nonzero_days:
            eligible.append(str(column))
    eligible.sort()
    return eligible[:max_clients] if max_clients > 0 else eligible


def client_frame(series: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"y": pd.to_numeric(series, errors="coerce")}).sort_index()
    frame["lag1"] = frame["y"].shift(1)
    frame["lag7"] = frame["y"].shift(7)
    frame["mean7"] = frame["y"].shift(1).rolling(7, min_periods=7).mean()
    frame["mean28"] = frame["y"].shift(1).rolling(28, min_periods=28).mean()
    day_of_week = frame.index.dayofweek.to_numpy(dtype=float)
    day_of_year = frame.index.dayofyear.to_numpy(dtype=float)
    frame["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    frame["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    frame["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    frame["period"] = frame.index.to_period("Q")
    return frame.dropna(subset=["y", *FEATURES])


def fit_score(train: pd.DataFrame, test: pd.DataFrame, alpha: float, normalizer_mse: float) -> dict[str, object]:
    if len(train) < 30 or len(test) < 30:
        return {"status": "SKIP_TOO_SMALL", "n_train": int(len(train)), "n_test": int(len(test))}
    start = time.perf_counter()
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[FEATURES].to_numpy(dtype=float), train["y"].to_numpy(dtype=float))
    prediction = model.predict(test[FEATURES].to_numpy(dtype=float))
    truth = test["y"].to_numpy(dtype=float)
    mse = float(np.mean((prediction - truth) ** 2))
    seasonal = test["lag7"].to_numpy(dtype=float)
    baseline_mse = float(np.mean((seasonal - truth) ** 2))
    return {
        "status": "OK",
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(np.mean(np.abs(prediction - truth))),
        "bias": float(np.mean(prediction - truth)),
        "spearman": float(pd.Series(prediction).corr(pd.Series(truth), method="spearman")),
        "baseline_mse": baseline_mse,
        "normalizer_mse": normalizer_mse,
        "mse_norm": mse / normalizer_mse,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "seconds": float(time.perf_counter() - start),
        "predictor_model": "standardized_ridge",
    }


def warmup_residual_scale(
    frame: pd.DataFrame,
    periods: list[pd.Period],
    warmup_quarters: int,
    alpha: float,
) -> float:
    """Estimate the prediction-loss scale using rolling warm-up residuals only."""
    squared_errors: list[np.ndarray] = []
    warmup = periods[:warmup_quarters]
    for position in range(1, len(warmup)):
        train = frame[frame["period"].isin(warmup[:position])]
        valid = frame[frame["period"].eq(warmup[position])]
        if len(train) < 30 or len(valid) < 30:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[FEATURES].to_numpy(dtype=float), train["y"].to_numpy(dtype=float))
        prediction = model.predict(valid[FEATURES].to_numpy(dtype=float))
        truth = valid["y"].to_numpy(dtype=float)
        squared_errors.append((prediction - truth) ** 2)
    if not squared_errors:
        warmup_frame = frame[frame["period"].isin(warmup)]
        return max(float(np.var(warmup_frame["y"].to_numpy(dtype=float))), 1e-6)
    return max(float(np.mean(np.concatenate(squared_errors))), 1e-6)


def evaluate_client(
    client: str,
    series: pd.Series,
    warmup_quarters: int,
    window_quarters: int,
    alpha: float,
    client_relative_warmup: bool = False,
) -> list[dict[str, object]]:
    if client_relative_warmup:
        numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
        active = numeric[numeric > 0.0]
        if active.empty:
            return []
        series = series.loc[active.index.min() :]
    frame = client_frame(series)
    periods = sorted(frame["period"].unique())
    rows: list[dict[str, object]] = []
    if len(periods) <= warmup_quarters:
        return rows
    frozen_periods = set(periods[:warmup_quarters])
    frozen = frame[frame["period"].isin(frozen_periods)]
    normalizer_mse = warmup_residual_scale(frame, periods, warmup_quarters, alpha)
    for position in range(warmup_quarters, len(periods)):
        period = periods[position]
        test = frame[frame["period"].eq(period)]
        previous = periods[position - 1]
        recent = set(periods[max(0, position - window_quarters) : position])
        prior = set(periods[:position])
        trains = {
            "frozen": frozen,
            "latest_release": frame[frame["period"].eq(previous)],
            "sliding_window": frame[frame["period"].isin(recent)],
            "cumulative_active": frame[frame["period"].isin(prior)],
        }
        for action, train in trains.items():
            metrics = fit_score(train, test, alpha, normalizer_mse)
            metrics.update(
                {
                    "strategy": action,
                    "endpoint": f"{client}|load",
                    "target_pref_name": client,
                    "release": str(period),
                    "release_index": int(position),
                    "release_position": int(position),
                    "warmup_releases": ",".join(map(str, periods[:warmup_quarters])),
                }
            )
            rows.append(metrics)
    return rows


def summarize_streams(batches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = batches[batches["status"].eq("OK")]
    for endpoint, group in ok.groupby("endpoint", sort=True):
        row: dict[str, object] = {
            "endpoint": endpoint,
            "target_pref_name": group["target_pref_name"].iloc[0],
            "batches_scored_any_strategy": int(group["release_position"].nunique()),
        }
        for action in ACTIONS:
            action_rows = group[group["strategy"].eq(action)]
            row[f"{action}_mean_mse_norm"] = float(action_rows["mse_norm"].mean())
            row[f"{action}_mean_mse"] = float(action_rows["mse"].mean())
        row["best_mean_norm_mse_strategy"] = min(ACTIONS, key=lambda action: row[f"{action}_mean_mse_norm"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "electricity_uci")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "electricity_update_benchmark")
    parser.add_argument("--max-clients", type=int, default=180)
    parser.add_argument("--min-warmup-nonzero-days", type=int, default=180)
    parser.add_argument(
        "--eligibility-mode",
        choices=["calendar_2011", "client_relative"],
        default="calendar_2011",
    )
    parser.add_argument("--warmup-quarters", type=int, default=4)
    parser.add_argument("--window-quarters", type=int, default=4)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cached_daily = args.data_dir / "electricity_daily.parquet"
    source_path = cached_daily if cached_daily.exists() else ensure_source(args.data_dir)
    daily = load_daily(source_path, cached_daily)
    clients = (
        select_clients_relative(daily, args.min_warmup_nonzero_days, args.max_clients)
        if args.eligibility_mode == "client_relative"
        else select_clients(daily, args.min_warmup_nonzero_days, args.max_clients)
    )
    if not clients:
        raise RuntimeError("no clients meet the warm-up-only eligibility rule")
    evaluated = Parallel(n_jobs=args.jobs, backend="loky", verbose=10)(
        delayed(evaluate_client)(
            client,
            daily[client],
            args.warmup_quarters,
            args.window_quarters,
            args.ridge_alpha,
            args.eligibility_mode == "client_relative",
        )
        for client in clients
    )
    batches = pd.DataFrame([row for client_rows in evaluated for row in client_rows])
    streams = summarize_streams(batches)
    ts = timestamp()
    for name, frame in {"batches": batches, "streams": streams}.items():
        dated = args.out_dir / f"electricity_prequential_{name}_{ts}.csv"
        frame.to_csv(dated, index=False)
        shutil.copyfile(dated, args.out_dir / f"electricity_prequential_{name}.csv")
    manifest = {
        "source": UCI_URL,
        "download_source": str(source_path),
        "china_mirror": HF_MIRROR_URL if source_path.suffix == ".parquet" else None,
        "source_sha256": sha256(source_path),
        "citation": "Trindade, A. (2015). ElectricityLoadDiagrams20112014. UCI ML Repository. DOI:10.24432/C58C86",
        "license": "CC BY 4.0",
        "clients_total": int(daily.shape[1]),
        "clients_selected": int(len(clients)),
        "selection_rule": (
            f"lexicographically first {args.max_clients} clients with at least "
            f"{args.min_warmup_nonzero_days} nonzero days in "
            f"{'their first 365 observed days' if args.eligibility_mode == 'client_relative' else '2011'}; "
            "no post-warm-up outcome used"
        ),
        "eligibility_mode": args.eligibility_mode,
        "frequency_raw": "15-minute",
        "frequency_model": "daily",
        "update_period": "quarterly",
        "warmup_quarters": args.warmup_quarters,
        "window_quarters": args.window_quarters,
        "actions": ACTIONS,
        "predictor": "StandardScaler + Ridge",
        "features": FEATURES,
        "normalization": (
            "NMSE = MSE divided by client-specific rolling-origin prediction MSE "
            "estimated entirely within the client-specific warm-up"
        ),
        "seasonal_baseline": "lag-7 MSE is exported separately as baseline_mse and is not the normalization denominator",
        "jobs": args.jobs,
        "batches": int(len(batches)),
        "streams": int(len(streams)),
    }
    (args.out_dir / "electricity_prequential_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
