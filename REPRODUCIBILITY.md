# Reproduction details

## Three distinct levels

1. **Recorded-result verification.** `reproduce.py verify` checks the published
   checksums, target/client isolation, probe/future separation, historical label
   timing, row counts and all five-seed summaries from archived predictions.
2. **Router refitting.** `reproduce.py confirmation` rebuilds episodes from action
   batches, fits learned scores, calibrates gates and evaluates 12 policies. The
   archived action losses and logged times are inputs, not newly measured runs.
3. **Action-predictor refitting.** Rebuild the daily Electricity actions or the
   ChEMBL release-lineage actions, then rerun the router. Regenerating recorded
   wall times is not expected on different machines.

Large development prediction dumps are omitted. The input batches, complete
candidate rankings, by-seed aggregates, entity gains and development settings
are retained. `reproduce.py development` regenerates the full search. It does
not replace the archived locks used for confirmation.

## Cohorts and timing

ChEMBL target assignment uses only releases 24.1, 25 and 26, at least 64 records
and two observed warm-up releases, with a deterministic ID hash and seed 20261202.
There are 622 development and 286 confirmation targets before episode admission;
120/51 form strict episodes, and 48 confirmation targets reach paired evaluation.

Electricity contains 105 development clients and a separately assigned
152-client confirmation pool; 127 form strict episodes and 122 reach evaluation.
`data/electricity/target_assignment.csv` uses the final experiment roles. It is
not a fresh random split. Refitted raw-data actions are joined to these frozen
IDs by `prepare_electricity_batches.py`.

For each decision, eligible development labels satisfy
`evaluation_end_position < decision_position`. The supplied Electricity streams
use relative quarter positions; verification also maps positions back to actual
calendar quarters and checks label availability against those dates. No current
confirmation outcome enters development history or gate calibration.

Action batches have four training histories: frozen, latest-release,
sliding-window and cumulative-active. Missing candidates execute fallback.
Episodes have three probe positions and one disjoint future position. There
must be at least 40 completed history episodes and 20 development entities.

## Locked settings

| Setting | ChEMBL diagnostic | Electricity |
|:---|:---:|:---:|
| Scoring rule | Mean probe gain | Positive-gain probability |
| Candidates | Latest, sliding | Frozen, latest, sliding |
| Historical harm budget | 0.10 | 0.05 |
| Minimum non-fallback request fraction | 0.03 | 0.00 |
| Mean-gain standard-error coefficient | 0 | 0 |
| Fallback | Cumulative-active | Cumulative-active |
| Seeds | 41-45 | 41-45 |
| Inner / development outer folds | 5 / 5 | 5 / 5 |

The historical harm constraint is empirical. A zero negative outer-fold count
does not imply that every client gained. Locked configuration files describe
the recorded selection; file timestamps are not evidence of external
preregistration.

Development searches use the exact budgets and seed sets in
`configs/*_development.json`. In particular, the retained Electricity search
uses seed 41; confirmation uses all five seeds. Numerical thresholds are
recalibrated from legally completed development history at each decision.

## Metrics and cost

For an episode, `J = prediction loss + 0.10 * update budget`. Action budgets are
0, 0.25, 0.50 and 1.00 for frozen, latest, sliding and cumulative-active.
Gain is `J(fallback) - J(policy)`. RR divides the mean policy gain by the
mean fallback-minus-hindsight-oracle gap on the same eligible episodes.

Harmed entities have negative mean episode gain. Fold counts aggregate gains
within held-out entity groups. RR pools episodes; paired inference instead
averages differences over episodes and seeds within each entity, then resamples
whole entities. These weighting schemes answer different questions. Bootstrap
uses 20,000 draws with seed 20261202, and the 2.5/97.5 percentiles form the CI.

Operational cost includes recorded candidate-probe action evaluations even on
fallback decisions. Fixed strategies have zero operational probe cost. Logged
probe labels count uses, not necessarily unique observations. The reported
total is candidate-probe time plus selected-action evaluation time. It excludes
router-score training, loading and serving; it is not end-to-end latency.
ChEMBL timing includes fingerprint construction and prediction, while Electricity
timing includes fitting and prediction. Probe expense is reported separately
from the abstract update-budget objective.

## ChEMBL archived metric

`chembl_actions.py` preserves the original action-dependent normalization:
each action's MSE is divided by its own training-mean predictor's squared error
on the evaluation batch. This is not a common denominator across actions.
Consequently the archived 11.60% RR is a diagnostic of that recorded metric,
not final evidence of common-scale cross-action superiority.

A corrected evaluation requires a shared decision-time loss scale, rebuilding
probe and future values, repeating development selection and using an
unobserved confirmation cohort. This release does not substitute a post-hoc
rescaling for that rerun. Electricity already uses a shared client-specific
scale estimated from warm-up Ridge residuals.

## ChEMBL raw-data route

Install `requirements-chembl.txt` and the editable package. Obtain SQLite release
archives 24.1 and 25-37 from the [official release archive](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/).
Extract each database into `data/raw/chembl/<release>/`, using `24_1` for 24.1.
Do not substitute the current release for historical snapshots. These downloads
are large and are not initiated by any quick verification command.

```bash
python scripts/chembl_lineage.py --release-root data/raw/chembl \
  --out-dir data/processed
python scripts/chembl_split.py --lineage-dir data/processed/ingestion_lineage.parquet \
  --out-dir outputs/chembl_cohort --min-warmup-records 64 \
  --min-warmup-releases 2 --seed 20261202
```

To reproduce each archived action cohort, run the following once with
`ROLE=development` and once with `ROLE=confirmation`, replacing the placeholder
with that literal role in a shell appropriate to your system:

```bash
python scripts/chembl_actions.py \
  --lineage-dir data/processed/ingestion_lineage.parquet \
  --endpoint-include-file data/chembl/split/ROLE_endpoints.txt \
  --out-dir outputs/chembl_ROLE_actions --max-streams 1000000 \
  --min-release-batches 0 --warmup-releases 3 --window-releases 3 \
  --min-train-rows 64 --min-test-rows 32 --max-train-rows 8000 \
  --max-test-rows 2000 --n-bits 512 --radius 2 --seed 20260824
```

The distributed action tables are the reference inputs for exact router replay.
`SOURCE_PROVENANCE.json` records original source hashes and lossless compression.
`CHECKSUMS.sha256` identifies the public snapshot. Routine source adaptations
rename modules, make default paths portable, remove a machine-specific TLS
exception and reduce worker defaults; selection and metric functions are kept.
