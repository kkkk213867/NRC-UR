"""Portable entry points for recorded verification and actual router refitting."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from reporting import compact_table, cost_accounting, paired_stats
from strict_router import ACTIONS, DEFAULT_COSTS, build_episodes, summarize


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["chembl", "electricity"]


def load_reference(domain):
    path = ROOT / "results/reference" / domain
    return pd.read_csv(path / "predictions.csv.gz")


def compare_frames(actual, expected, keys):
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    for column in ["probe_positions", "evaluation_positions"]:
        if column in actual and column in expected:
            actual[column] = actual[column].astype(str)
            expected[column] = expected[column].astype(str)
    pd.testing.assert_frame_equal(actual[expected.columns], expected,
                                  check_dtype=False, rtol=1e-9, atol=1e-10)


def verify_domain(domain):
    base = ROOT / "data" / domain
    dev = pd.read_csv(base / "development_episodes.csv.gz")
    con = pd.read_csv(base / "confirmation_episodes.csv.gz")
    assert set(dev.target_id).isdisjoint(set(con.target_id))
    for role, expected in [("development", dev), ("confirmation", con)]:
        batches = pd.read_csv(base / (role + "_batches.csv.gz"))
        rebuilt = build_episodes(batches, 3, 1, 0.1, DEFAULT_COSTS, "cumulative_active")
        compare_frames(rebuilt, expected, ["episode_id"])
        for row in expected.itertuples():
            probe = {int(n) for n in str(row.probe_positions).split(",")}
            future = {int(n) for n in str(row.evaluation_positions).split(",")}
            assert probe.isdisjoint(future) and min(future) > row.decision_position
    pred = load_reference(domain)
    assert (pred.history_max_evaluation_end < pred.decision_position).all()
    assert set(pred.seed) == set(range(41, 46))
    assert pred.method.nunique() == 12
    assert not pred.duplicated(["seed", "episode_id", "method"]).any()
    by_seed, summary, target = summarize(pred)
    reference = ROOT / "results/reference" / domain
    compare_frames(by_seed, pd.read_csv(reference / "by_seed.csv.gz"), ["seed", "method"])
    compare_frames(summary, pd.read_csv(reference / "summary.csv.gz"), ["method"])
    compare_frames(target, pd.read_csv(reference / "target_gains.csv.gz"), ["seed", "method", "target_id"])
    wanted_episodes, wanted_entities = (113, 48) if domain == "chembl" else (350, 122)
    assert pred.episode_id.nunique() == wanted_episodes
    assert pred.target_id.nunique() == wanted_entities
    if domain == "electricity":
        quarter_maps = {}
        for role in ["development", "confirmation"]:
            batches = pd.read_csv(base / (role + "_batches.csv.gz"))
            mapping = batches[["endpoint", "release_position", "release"]].drop_duplicates()
            assert not mapping.duplicated(["endpoint", "release_position"]).any()
            quarter_maps[role] = {(r.endpoint, r.release_position):pd.Period(r.release, freq="Q") for r in mapping.itertuples()}
        for decision, test in con.groupby("decision_position"):
            history = dev[dev.evaluation_end_position < decision]
            if history.empty:
                continue
            latest = max(quarter_maps["development"][(r.endpoint, r.evaluation_end_position)] for r in history.itertuples())
            earliest = min(quarter_maps["confirmation"][(r.endpoint, r.decision_position)] for r in test.itertuples())
            assert latest < earliest
    return {"policies":12,"seeds":5,"evaluated_episodes":wanted_episodes,"entities":wanted_entities}


def verify():
    lines = (ROOT / "CHECKSUMS.sha256").read_text().splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    result = {domain:verify_domain(domain) for domain in DOMAINS}
    print(json.dumps({"status":"PASS","checked_files":len(lines),"domains":result},indent=2))


def report(domain, output):
    pred = load_reference(domain)
    locked = json.loads((ROOT / "configs" / (domain + ".json")).read_text())
    proposed = locked["method"]
    _, summary, _ = summarize(pred)
    tables = {
        "confirmation_main":compact_table(summary, proposed),
        "cost_accounting":cost_accounting(pred, proposed),
        "paired_statistics":pd.DataFrame([paired_stats(pred,proposed,c) for c in sorted(pred.method.unique()) if c != proposed]).sort_values("paired_gain",ascending=False),
    }
    output.mkdir(parents=True,exist_ok=True)
    for name, table in tables.items():
        expected = pd.read_csv(ROOT / "results/reference/tables" / (domain + "_" + name + ".csv"))
        compare_frames(table,expected,["competitor"] if name=="paired_statistics" else ["method"])
        table.to_csv(output / (domain + "_" + name + ".csv"),index=False)
    print(f"{domain}: all three tables match the reference, including 20,000-draw paired intervals")


def refit(args):
    settings = json.loads((ROOT / "configs" / (args.domain + "_development.json")).read_text())
    output = args.output or ROOT / "outputs" / args.mode / args.domain
    command = [sys.executable,str(ROOT / "scripts/router.py"),
               "--development-batches-csv",str(ROOT / "data" / args.domain / "development_batches.csv.gz"),
               "--out-dir",str(output),"--jobs",str(args.jobs),"--lcb-z","0",
               "--probe-horizon","3","--evaluation-horizon","1","--lambda","0.10",
               "--inner-folds","5","--outer-folds","5","--bootstrap-draws","20000",
               "--min-history-episodes","40","--min-history-targets","20"]
    if args.mode == "confirmation":
        command += ["--confirmation-batches-csv",str(ROOT / "data" / args.domain / "confirmation_batches.csv.gz"),
                    "--locked-config",str(ROOT / "configs" / (args.domain + ".json")),
                    "--seeds",args.seeds or "41,42,43,44,45"]
    else:
        command += ["--seeds",args.seeds or ",".join(map(str,settings["seeds"])),
                    "--risk-budgets",",".join(map(str,settings["risk_budgets"])),
                    "--min-active-rates",",".join(map(str,settings["min_active_rates"]))]
    env = os.environ.copy()
    for name in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        env[name] = "1"
    subprocess.run(command,check=True,cwd=ROOT,env=env)
    if args.mode == "confirmation":
        actual = pd.read_csv(output / "pooled_selective_predictions.csv")
        expected = load_reference(args.domain)
        seeds = {int(s) for s in (args.seeds or "41,42,43,44,45").split(",")}
        expected = expected[expected.seed.isin(seeds)]
        compare_frames(actual,expected,["seed","method","episode_id"])
        print("Refitted decisions, thresholds and metrics match the archived predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["verify","report","confirmation","development"])
    parser.add_argument("--domain",choices=DOMAINS)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--seeds",help="Override seeds for a smoke run; omit for the full reference run")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.mode == "verify":
        verify()
    elif args.mode == "report":
        for domain in [args.domain] if args.domain else DOMAINS:
            report(domain,args.output or ROOT / "results/generated/tables")
    else:
        if args.domain is None:
            parser.error("--domain is required for refitting")
        refit(args)


if __name__ == "__main__":
    main()
