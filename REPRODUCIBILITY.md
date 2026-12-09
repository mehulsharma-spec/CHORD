# Reproducing the CHORD results

Environment: Python 3.12.3 with the versions in `requirements_evaluation.txt`.
Data: `data/Final_data.csv` (EpiClim, https://doi.org/10.5281/zenodo.14580510). `train_model.py` downloads it automatically.

```bash
pip install -r requirements_evaluation.txt
python train_model.py                  # deployed models + outputs/processed_epiclim.csv
python evaluate_deployed.py            # Table 14 (needs the files written by train_model.py)
python evaluate_rolling_origin.py      # Tables 3, 7-13, pooled sensitivity/specificity, Supplementary S1-S2
```

Runtime is about 2 minutes per script on a single machine. All random forests use `random_state=42`.
The outputs of the run documented here are in `reproduction_outputs/`.

## Check against the manuscript

| Item | Manuscript | Reproduced |
|---|---|---|
| Modelling rows / imputed LAI / imputed precipitation | 6,027 / 1,516 / 98 | 6,027 / 1,516 / 98 |
| Consecutive-record pairs; median gap (Table 3) | 7,164; 89.0 days | 7,164; 89.0 days (all percentiles identical) |
| Predictor-to-target interval, modelling rows | median 75 d (IQR 13-340) | median 75 d (IQR 13-340) |
| Rolling-origin test sizes | 469, 363, 362, 81, 190, 51 | identical |
| Tables 7, 7b, 7c, 8, 10, 10b (all folds) | as published | identical to the printed precision (one value, classifier Medium precision 2017, differs in the third decimal: 0.288 vs 0.287) |
| Table 9 (single split), Table 11, Table 12 | as published | identical |
| Table 14 (deployed pipeline, 312 records) | as published | identical |
| Table 7d (pooled sensitivity/specificity with Wilson 95% CI) | - | `pooled_sensitivity_specificity.csv` |
| Table 13 (hotspot weights) | rho vs original 0.845-0.975; vs outcome 0.132-0.344 | rho vs original 0.841-0.967; vs outcome 0.122-0.348 (reference row identical, 0.221) |

Table 13 is reproduced approximately, not exactly (differences of at most 0.022 in rho): the definition of the
record-count (data-support) term in the original analysis could not be recovered, and that term changes the
rankings slightly. The conclusions drawn from the table are unchanged.

## Application checks (app.py)

`app.py` was run headless (Streamlit `AppTest`, Streamlit installed from `requirements.txt`) without exceptions.
For five district-disease groups (two with a missing record-date temperature), the prediction card with live weather
switched off and the scenario month set to the record's month equals the direct prediction from the group's
latest-record row (`outputs/latest_records.csv`) once the card's month-to-ISO-week convention is applied.
The live Open-Meteo request could not be tested in the offline test environment; the application falls back to the
record values when the request fails.
