# Release validation

The following checks were executed on the packaged code and data, not inferred
from the presence of result files:

| Check | Outcome |
|:---|:---|
| Source transfer | All 67 allowlisted input files matched their source SHA-256 hashes |
| Core routing implementation | All 42 non-entry-point functions in the two routing modules have unchanged syntax trees |
| Installation | Editable installation and dependency consistency check passed |
| Command-line interfaces | All nine executable entry points accepted `--help` |
| Unit tests | Nine passed, including a Ridge action refit from actual daily Electricity data |
| Recorded-result verification | Episode reconstruction, entity isolation, future windows, history timing and all seed summaries passed |
| Numerical reporting | All six result, paired-statistics and cost tables matched the archived tables |
| Bootstrap | The reporting check recomputed 20,000 whole-entity draws for each paired comparison |
| ChEMBL confirmation rerun | All five seeds matched the complete archived prediction frame |
| Electricity confirmation rerun | All five seeds matched the complete archived prediction frame |

Prediction-frame comparisons include actions, calibration information and
metrics, keyed by seed, method and episode. The complete frames contain
6,780 ChEMBL and 21,000 Electricity policy records. CSV compression is lossless.

The full historical ChEMBL databases were not downloaded again for this release
check. The complete development search was not rerun during packaging; its
inputs, search settings and archived selection records are included. These
checks establish reproducibility of the retained computations, not a correction
of the ChEMBL normalization issue described in REPRODUCIBILITY.md.

No original version-control history, execution logs, environment directory,
machine identifiers or credential files are part of the release. Code and data
licenses are separated in LICENSE and DATA_LICENSES.md.
