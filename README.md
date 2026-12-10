# NRC-UR

**Nested Risk-Calibrated Update Routing for Evolving Data Streams**

NRC-UR ranks model-update histories from an early labeled probe, then calibrates
whether to accept the leading candidate against a cumulative-active fallback.
Calibration uses completed development episodes and entity-disjoint cross-fitted
scores. Future labels evaluate the fixed request; they are not selection inputs.

## Install

Python 3.10 is the reference runtime. Create a fresh environment, then run:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

For downloads within China, append
`--index-url https://mirrors.aliyun.com/pypi/simple/` to the installation command.
`environment.json` records the source-runtime versions without device information.
`pip install -e .` also supports compatible dependency versions; numerical
comparisons should use the reference versions where available.

## Reproduce

Run all commands from the repository root. No GPU is required.

```bash
# Verify file integrity, episode isolation and all recorded summaries.
python scripts/reproduce.py verify

# Recompute both domains' result, paired-bootstrap and cost tables.
python scripts/reproduce.py report

# Refit and recalibrate the router on the supplied action evaluations.
python scripts/reproduce.py confirmation --domain electricity --jobs 2
python scripts/reproduce.py confirmation --domain chembl --jobs 2

# Rerun outer/inner development selection; much slower than confirmation.
python scripts/reproduce.py development --domain electricity --jobs 2
python scripts/reproduce.py development --domain chembl --jobs 2

python -m unittest discover -s tests -v
```

The confirmation commands use seeds 41-45, five entity-disjoint inner folds,
probe horizon 3, evaluation horizon 1, lambda 0.10, and the archived locked
configuration. They produce all 12 fixed, direct-probe, learned and calibrated
policies. `report` uses 20,000 entity-cluster bootstrap draws. Defaults use one
worker; raise `--jobs` only within the resources available to the process.

`report` reaggregates the archived per-episode predictions; `confirmation`
actually refits the routing score models and recalibrates thresholds. Neither
command refits the underlying Ridge action predictors. The separate raw-data
route below does that. Outputs are written outside the immutable reference
results, under `results/generated/` or `outputs/`.

## Reference outcomes

| Dataset / policy | RR (%) | Maximum negative folds | Maximum harmed entities |
|:---|:---:|:---:|:---:|
| Electricity / locked NRC-UR | 24.65 | 0 | 14 |
| Electricity / mean probe, all actions | 48.76 | 0 | 8 |
| ChEMBL / locked NRC-UR, archived diagnostic | 11.60 | 1 | 3 |

Electricity contains 350 evaluated episodes from 122 independent clients.
The ChEMBL diagnostic contains 113 evaluated episodes from 48 independent targets.
RR is pooled regret reduction relative to cumulative-active, not a percentage
improvement in raw prediction error. Negative-fold and harmed-entity counts are
maxima across seeds. The mean-probe/all-actions comparison is retained alongside
the locked policy, including its stronger Electricity result.

**ChEMBL metric status:** the archived action errors use action-dependent
normalization denominators. They reproduce the recorded diagnostic and should
not be interpreted as a common-scale cross-action confirmation. The repository
does not silently alter these errors or replace the recorded outcomes. See
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact distinction.

## Contents

| Directory | Contents |
|:---|:---|
| `scripts/router.py` | Ranking, cross-fitting, acceptance and confirmation |
| `scripts/strict_router.py` | Episode construction, grouped metrics and utilities |
| `scripts/electricity_benchmark.py` | Daily features and four Ridge action histories |
| `scripts/chembl_*.py`, `src/nrcur/` | ChEMBL extraction, release lineage and action evaluation |
| `configs/` | Locked rules and archived development search settings |
| `data/` | Compressed action/episode tables, entity splits and daily Electricity data |
| `results/reference/` | Five-seed predictions, aggregates and original numerical tables |
| `results/development/` | Search rankings, per-seed summaries and entity gains |
| `tests/` | Timing, grouping, acceptance and metric checks |

CSV compression is lossless. Full databases, environments, fitted-model caches,
repeated timestamped outputs and exploratory logs are not included. Checksums
and source hashes make the retained records verifiable without machine paths.

## Rebuild action predictions

The compact daily Electricity table avoids a large raw download:

```bash
python scripts/electricity_benchmark.py --data-dir data/electricity \
  --out-dir outputs/electricity_actions --max-clients 370 \
  --eligibility-mode client_relative --jobs 2
python scripts/prepare_electricity_batches.py \
  --batches outputs/electricity_actions/electricity_prequential_batches.csv
```

For a fresh source download, use an empty `--data-dir`; the loader tries the
checksummed mirror, then UCI. Wall times are machine-dependent and will not
match the archived timings. The ChEMBL raw-data workflow is documented in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md); its release archives are intentionally
not bundled.

## Licenses

Code: [MIT](LICENSE). Data retain their own licenses and source attribution:
[DATA_LICENSES.md](DATA_LICENSES.md).
