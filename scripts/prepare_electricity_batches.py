"""Apply the frozen entity roles to newly refitted Electricity actions."""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--assignment", type=Path, default=ROOT / "data/electricity/target_assignment.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/electricity_batches")
    args = parser.parse_args()
    batches = pd.read_csv(args.batches)
    assignment = pd.read_csv(args.assignment)
    if assignment.target_id.duplicated().any():
        raise ValueError("An entity must have exactly one frozen role")
    batches["target_id"] = batches.endpoint.astype(str).str.split("|").str[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for role in ["development", "confirmation"]:
        ids = set(assignment.loc[assignment.split.eq(role), "target_id"].astype(str))
        subset = batches[batches.target_id.isin(ids)].drop(columns="target_id")
        subset.to_csv(args.out_dir / (role + "_batches.csv"), index=False)
        print(f"{role}: {subset.endpoint.nunique()} entities, {len(subset)} action rows")


if __name__ == "__main__":
    main()
