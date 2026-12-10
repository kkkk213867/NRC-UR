#!/usr/bin/env python3
"""Build the ChEMBL37 publication-year stream and target eligibility table."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

from nrcur.chembl_sql import chembl_core_sql, find_sqlite_files


ROOT = Path(__file__).resolve().parents[1]


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaf or ""


def load_filtered(
    db_path: Path,
    chunksize: int,
    *,
    require_direct_relationship: bool = True,
    require_literature_source: bool = True,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    with sqlite3.connect(db_path) as conn:
        sql = chembl_core_sql(
            conn,
            require_direct_relationship=require_direct_relationship,
            require_literature_source=require_literature_source,
        )
        for chunk in tqdm(pd.read_sql_query(sql, conn, chunksize=chunksize), desc="query ChEMBL37"):
            pchembl = pd.to_numeric(chunk["pchembl_value"], errors="coerce")
            standard_value = pd.to_numeric(chunk["standard_value"], errors="coerce")
            computed = -np.log10(standard_value * 1e-9)
            chunk["pactivity"] = pchembl.where(pchembl.notna(), computed)
            chunk["endpoint"] = chunk["target_chembl_id"].astype(str) + "|" + chunk["standard_type"].astype(str)
            frames.append(chunk)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def eligibility(events: pd.DataFrame, top_k: int) -> pd.DataFrame:
    exact = events[events["standard_relation"] == "="].copy()
    per_year_exact = (
        exact.groupby(["endpoint", "document_year"])["parent_molregno"]
        .nunique()
        .rename("exact_compounds")
        .reset_index()
    )
    year_ge100 = per_year_exact[per_year_exact["exact_compounds"] >= 100].groupby("endpoint").size()
    grouped = events.groupby("endpoint").agg(
        target_chembl_id=("target_chembl_id", "first"),
        standard_type=("standard_type", "first"),
        target_pref_name=("target_pref_name", "first"),
        unique_parent_compounds=("parent_molregno", "nunique"),
        years=("document_year", "nunique"),
        assays=("assay_chembl_id", "nunique"),
        total_records=("activity_id", "count"),
    )
    exact_counts = exact.groupby("endpoint")["parent_molregno"].nunique().rename("exact_parent_compounds")
    grouped = grouped.join(exact_counts, how="left").join(year_ge100.rename("years_exact_ge100"), how="left")
    grouped = grouped.fillna({"exact_parent_compounds": 0, "years_exact_ge100": 0})
    grouped["eligible"] = (
        (grouped["unique_parent_compounds"] >= 5000)
        & (grouped["years"] >= 12)
        & (grouped["assays"] >= 8)
        & (grouped["years_exact_ge100"] >= 6)
    )
    grouped = grouped.sort_values(["eligible", "exact_parent_compounds", "total_records"], ascending=[False, False, False])
    grouped["selected_final"] = False
    selected = grouped[grouped["eligible"]].head(top_k).index
    grouped.loc[selected, "selected_final"] = True
    return grouped.reset_index()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", type=Path, default=ROOT / "data" / "chembl" / "releases" / "37")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--scaffold", action="store_true", help="Compute Murcko scaffold now; slower but needed for final stream.")
    parser.add_argument("--allow-any-source", action="store_true", help="Auxiliary sensitivity: do not require ChEMBL src_id=1.")
    parser.add_argument(
        "--allow-any-relationship",
        action="store_true",
        help="Auxiliary sensitivity: do not require assay relationship_type='D'.",
    )
    args = parser.parse_args()

    sqlite_files = find_sqlite_files(args.release_dir)
    if not sqlite_files:
        raise FileNotFoundError(f"No SQLite files under {args.release_dir}")
    db_path = sqlite_files[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    events = load_filtered(
        db_path,
        args.chunksize,
        require_direct_relationship=not args.allow_any_relationship,
        require_literature_source=not args.allow_any_source,
    )
    if events.empty:
        raise RuntimeError("No events passed ChEMBL scientific-time filters")

    elig = eligibility(events, args.top_k)
    selected = set(elig.loc[elig["selected_final"], "endpoint"])
    events = events[events["endpoint"].isin(selected)].copy()
    events["batch_year"] = events["document_year"].astype(int)
    if args.scaffold:
        tqdm.pandas(desc="Murcko scaffold")
        events["murcko_scaffold"] = events["canonical_smiles"].progress_apply(scaffold)
    else:
        events["murcko_scaffold"] = ""

    events.to_parquet(args.out_dir / "scientific_time_events.parquet", index=False)
    elig.to_csv(args.out_dir / "target_eligibility.csv", index=False)
    summary = {
        "eligible_endpoints": int(elig["eligible"].sum()),
        "selected_endpoints": int(elig["selected_final"].sum()),
        "events": int(len(events)),
        "years_min": int(events["batch_year"].min()),
        "years_max": int(events["batch_year"].max()),
        "require_literature_source": not args.allow_any_source,
        "require_direct_relationship": not args.allow_any_relationship,
    }
    pd.Series(summary).to_json(args.out_dir / "scientific_time_summary.json", indent=2)
    print(summary)
    if summary["eligible_endpoints"] < 20:
        raise SystemExit("GATE_FAIL fewer than 20 eligible target-endpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
