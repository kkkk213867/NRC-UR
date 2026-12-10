# Data licenses and attribution

The MIT code license does not replace the following data licenses. Included
tables are derived evaluations, not a redistribution of the original databases.

## Electricity

ElectricityLoadDiagrams20112014 was contributed by Artur Trindade (2015),
UCI Machine Learning Repository, DOI [10.24432/C58C86](https://doi.org/10.24432/C58C86).
The [official dataset](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`data/electricity/electricity_daily.parquet` is a daily aggregation of the
original 15-minute client series. Other Electricity tables contain derived
action errors, episodes, routing outcomes and entity assignments. They are
distributed with the same attribution under CC BY 4.0. The aggregation sums
the recorded values; the forecasting objective uses a shared warm-up residual
scale, so multiplying every reading by the same unit-conversion factor does
not change the normalized errors.

The optional compressed Parquet download is a mirror of the source readings.
Its SHA-256 is checked in `scripts/electricity_benchmark.py`; the official UCI
archive is the alternative source. No dataset uploader is a project author.

## ChEMBL

ChEMBL data are provided by EMBL-EBI. The derived diagnostic tables use releases
24.1 and 25 through 37. Source: [ChEMBL](https://www.ebi.ac.uk/chembl/).
Data license: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
as described by the [ChEMBL licensing documentation](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions).

ChEMBL-derived files under `data/chembl/`, `results/reference/chembl/`,
`results/development/chembl/`, and the ChEMBL tables under
`results/reference/tables/` are distributed under CC BY-SA 3.0. Adaptations
must preserve attribution and the applicable share-alike terms.

Database reference: Zdrazil et al. (2024). The ChEMBL Database in 2023:
a drug discovery platform spanning multiple bioactivity data types and time
periods. *Nucleic Acids Research* 52(D1), D1180-D1192.
[DOI:10.1093/nar/gkad1004](https://doi.org/10.1093/nar/gkad1004).

These data have been transformed into action-level errors and routing records.
Original ChEMBL identifiers are retained for reproducible grouping. No original
SQLite archive or commercial calculated-property collection is bundled.
