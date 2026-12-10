#!/usr/bin/env python3
"""Freeze development and confirmation cohorts using warm-up data only."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from chembl_actions import (
    ROOT,
    load_lineage_measurements,
    release_sort_key,
)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def stable_uniform(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lineage-dir",
        type=Path,
        default=ROOT / "data" / "processed_ingestion_strict" / "ingestion_lineage.parquet",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "chembl_cohort",
    )
    parser.add_argument("--warmup-releases", type=int, default=3)
    parser.add_argument("--min-warmup-records", type=int, default=128)
    parser.add_argument("--min-warmup-releases", type=int, default=2)
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--confirmation-fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--exclude-target-csv", type=Path)
    args = parser.parse_args()

    if not 0.0 < args.confirmation_fraction < 1.0:
        raise ValueError("confirmation-fraction must be in (0, 1)")

    events = load_lineage_measurements(args.lineage_dir, include_censored=False)
    releases = sorted(events["release"].astype(str).unique(), key=release_sort_key)
    warmup = releases[: args.warmup_releases]
    observed = events[events["release"].astype(str).isin(warmup)].copy()
    endpoint_stats = (
        observed.groupby("endpoint", as_index=False)
        .agg(
            target_id=("target_chembl_id", "first"),
            target_pref_name=("target_pref_name", "first"),
            warmup_records=("stable_key", "count"),
            warmup_releases=("release", "nunique"),
        )
    )
    endpoint_stats = endpoint_stats[
        (endpoint_stats["warmup_records"] >= args.min_warmup_records)
        & (endpoint_stats["warmup_releases"] >= args.min_warmup_releases)
    ].copy()
    if endpoint_stats.empty:
        raise RuntimeError("no endpoint satisfies the warm-up-only eligibility rule")

    target_stats = (
        endpoint_stats.groupby("target_id", as_index=False)
        .agg(
            target_pref_name=("target_pref_name", "first"),
            endpoints=("endpoint", "nunique"),
            warmup_records=("warmup_records", "sum"),
            warmup_releases=("warmup_releases", "max"),
        )
        .sort_values(["warmup_records", "target_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    excluded_targets: set[str] = set()
    if args.exclude_target_csv is not None:
        excluded = pd.read_csv(args.exclude_target_csv)
        excluded_targets = set(excluded["target_id"].astype(str))
        target_stats = target_stats[~target_stats["target_id"].astype(str).isin(excluded_targets)].copy()
        if target_stats.empty:
            raise RuntimeError("all warm-up-eligible targets were excluded")
    if args.max_targets > 0:
        target_stats = target_stats.head(args.max_targets).copy()
    target_stats["split_score"] = target_stats["target_id"].astype(str).map(
        lambda value: stable_uniform(value, args.seed)
    )
    target_stats["split"] = target_stats["split_score"].map(
        lambda value: "confirmation" if value < args.confirmation_fraction else "development"
    )
    if target_stats["split"].nunique() != 2:
        raise RuntimeError("deterministic split did not produce both cohorts")

    endpoint_stats = endpoint_stats.merge(target_stats[["target_id", "split"]], on="target_id", how="inner")
    endpoint_stats = endpoint_stats.sort_values(["split", "target_id", "endpoint"]).reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp()
    target_path = args.out_dir / "causal_target_split.csv"
    endpoint_path = args.out_dir / "causal_endpoint_split.csv"
    target_stats.to_csv(target_path, index=False)
    endpoint_stats.to_csv(endpoint_path, index=False)

    list_paths: dict[str, Path] = {}
    for split in ["development", "confirmation"]:
        path = args.out_dir / f"{split}_endpoints.txt"
        endpoints = endpoint_stats.loc[endpoint_stats["split"].eq(split), "endpoint"].astype(str)
        path.write_text("\n".join(endpoints) + "\n", encoding="utf-8")
        list_paths[split] = path

    manifest = {
        "created_at": ts,
        "lineage_dir": str(args.lineage_dir),
        "eligibility_information": "first warm-up releases only; no later outcome or completeness information",
        "warmup_releases": warmup,
        "min_warmup_records": args.min_warmup_records,
        "min_warmup_releases": args.min_warmup_releases,
        "max_targets": args.max_targets,
        "exclude_target_csv": str(args.exclude_target_csv) if args.exclude_target_csv else None,
        "excluded_targets": len(excluded_targets),
        "seed": args.seed,
        "confirmation_fraction": args.confirmation_fraction,
        "targets": target_stats.groupby("split")["target_id"].nunique().astype(int).to_dict(),
        "endpoints": endpoint_stats.groupby("split")["endpoint"].nunique().astype(int).to_dict(),
        "frozen_files": {
            target_path.name: sha256(target_path),
            endpoint_path.name: sha256(endpoint_path),
            **{path.name: sha256(path) for path in list_paths.values()},
        },
    }
    manifest_path = args.out_dir / "causal_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
