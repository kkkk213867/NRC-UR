#!/usr/bin/env python3
"""Build ChEMBL release first-seen/revision lineage events."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import xxhash
from tqdm import tqdm

from nrcur.chembl_sql import chembl_core_sql, find_sqlite_files


ROOT = Path(__file__).resolve().parents[1]
KEY_FIELDS = [
    "activity_id",
    "molecule_chembl_id",
    "assay_chembl_id",
    "document_chembl_id",
    "standard_type",
    "record_id",
]
VALUE_FIELDS = [
    "target_chembl_id",
    "canonical_smiles",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "document_year",
]
EVENT_META_COLUMNS = ["stable_key", "value_hash", "event_type", "release", "release_batch"]


def joined_fields(frame: pd.DataFrame, fields: list[str]) -> pd.Series:
    pieces = []
    for field in fields:
        if field in frame:
            piece = frame[field].astype("string").fillna("")
        else:
            piece = pd.Series("", index=frame.index, dtype="string")
        pieces.append(piece)
    joined = pieces[0]
    for piece in pieces[1:]:
        joined = joined.str.cat(piece, sep="\x1f")
    return joined


def hash_fields(frame: pd.DataFrame, fields: list[str]) -> list[str]:
    return [
        xxhash.xxh3_128_hexdigest(value.encode("utf-8"))
        for value in joined_fields(frame, fields).to_numpy(dtype=str)
    ]


def release_dirs(root: Path) -> list[tuple[str, Path]]:
    dirs = []
    for child in root.iterdir():
        if child.is_dir():
            rel = child.name
            sort_key = tuple(int(x) for x in rel.split("_"))
            dirs.append((rel, child, sort_key))
    return [(rel, path) for rel, path, _ in sorted(dirs, key=lambda x: x[2])]


def write_events(events: pd.DataFrame, lineage_dir: Path, rel: str, part_idx: int, output_columns: list[str]) -> int:
    if events.empty:
        return 0
    part_dir = lineage_dir / f"release={rel}"
    part_dir.mkdir(parents=True, exist_ok=True)
    out = part_dir / f"part-{part_idx:05d}.parquet"
    events.reindex(columns=output_columns).to_parquet(out, index=False)
    return len(events)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, default=ROOT / "data" / "chembl" / "releases")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--allow-any-source", action="store_true", help="include non-literature ChEMBL sources")
    parser.add_argument("--allow-any-relationship", action="store_true", help="include non-direct assay relationships")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing ingestion_lineage.parquet dataset")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lineage_dir = args.out_dir / "ingestion_lineage.parquet"
    if lineage_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{lineage_dir} already exists; pass --overwrite to replace it")
        if lineage_dir.resolve().parent != args.out_dir.resolve():
            raise RuntimeError(f"refusing to delete unexpected path: {lineage_dir}")
        shutil.rmtree(lineage_dir)
    lineage_dir.mkdir(parents=True, exist_ok=True)

    seen: dict[str, str] = {}
    release_summaries = []
    output_columns: list[str] | None = None
    total_events = 0
    total_parts = 0

    for rel, rel_dir in release_dirs(args.release_root):
        sqlite_files = find_sqlite_files(rel_dir)
        if not sqlite_files:
            print(f"WARN no sqlite for release {rel}")
            continue
        db_path = sqlite_files[0]
        active_before = set(seen)
        current_keys: set[str] = set()
        added = revised = deleted = rows = parts = 0
        with sqlite3.connect(db_path) as conn:
            sql = chembl_core_sql(
                conn,
                require_direct_relationship=not args.allow_any_relationship,
                require_literature_source=not args.allow_any_source,
            )
            for chunk in tqdm(pd.read_sql_query(sql, conn, chunksize=args.chunksize), desc=f"release {rel}"):
                if output_columns is None:
                    output_columns = list(chunk.columns) + EVENT_META_COLUMNS
                chunk["stable_key"] = hash_fields(chunk, KEY_FIELDS)
                chunk["value_hash"] = hash_fields(chunk, VALUE_FIELDS)
                statuses = []
                keep = []
                for key, vh in zip(chunk["stable_key"], chunk["value_hash"]):
                    current_keys.add(key)
                    prev = seen.get(key)
                    if prev is None:
                        statuses.append("first_seen")
                        seen[key] = vh
                        keep.append(True)
                        added += 1
                    elif prev != vh:
                        statuses.append("revised")
                        seen[key] = vh
                        keep.append(True)
                        revised += 1
                    else:
                        statuses.append("unchanged")
                        keep.append(False)
                chunk["event_type"] = statuses
                events = chunk.loc[keep].copy()
                events["release"] = rel
                events["release_batch"] = rel
                wrote = write_events(events, lineage_dir, rel, parts, output_columns)
                if wrote:
                    total_events += wrote
                    total_parts += 1
                    parts += 1
                rows += len(chunk)
        deleted_keys = sorted(active_before - current_keys)
        if deleted_keys:
            if output_columns is None:
                output_columns = EVENT_META_COLUMNS
            tombstones = pd.DataFrame({column: pd.NA for column in output_columns}, index=range(len(deleted_keys)))
            tombstones["stable_key"] = deleted_keys
            tombstones["value_hash"] = [seen[key] for key in deleted_keys]
            tombstones["event_type"] = "deleted"
            tombstones["release"] = rel
            tombstones["release_batch"] = rel
            wrote = write_events(tombstones, lineage_dir, rel, parts, output_columns)
            total_events += wrote
            total_parts += 1
            parts += 1
            deleted = len(deleted_keys)
            for key in deleted_keys:
                del seen[key]
        release_summaries.append(
            {
                "release": rel,
                "rows_scanned": rows,
                "first_seen": added,
                "revised": revised,
                "deleted": deleted,
                "event_parts": parts,
            }
        )
        pd.DataFrame(release_summaries).to_csv(args.out_dir / "ingestion_lineage_release_summary.csv", index=False)

    if not total_events:
        raise RuntimeError("No ingestion events built")
    manifest = {
        "lineage_dataset": str(lineage_dir),
        "events": total_events,
        "parts": total_parts,
        "releases": len(release_summaries),
        "require_literature_source": not args.allow_any_source,
        "require_direct_relationship": not args.allow_any_relationship,
        "chunksize": args.chunksize,
    }
    (args.out_dir / "ingestion_lineage_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"WROTE lineage events={total_events} parts={total_parts} releases={len(release_summaries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
