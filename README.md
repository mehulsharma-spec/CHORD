# CHORD — Next-Record Case-Burden Explorer

(Climate and Health Outbreak Research Dashboard. Earlier versions were titled "Outbreak Risk Detection"; the title and labels were changed because the study does not validate epidemiological outbreak-risk detection.)

This project is a prototype AIML dashboard for exploring historical outbreak records, climate variables and model-estimated next-record case burden across Indian districts.

## What changed in this version

1. **Hotspot heatmap added**
   - The India map now shows a heatmap instead of only simple dots.
   - Green = low hotspot, yellow = moderate, orange = high, red = severe.

2. **Disease-specific thresholds added**
   - Each disease gets its own Low/Medium/High thresholds from its historical case distribution.
   - q50 = Low/Medium boundary.
   - q80 = Medium/High boundary.
   - These are data-derived thresholds, not official public-health alert cutoffs.

3. **Case-burden category now uses predicted cases**
   - The regressor predicts case count.
   - The case-burden category (Low/Medium/High, relative to each disease) is then calculated from disease-specific thresholds. It is not an epidemiological risk level.
   - This is more explainable than relying only on the classifier.

4. **Precipitation issue fixed**
   - Current precipitation is often 0 because it only checks whether it is raining at that exact moment.
   - The dashboard now uses the **mean daily rainfall of the next 7 days** from Open-Meteo for selected-district prediction (same mm/day scale as the training feature).
   - Current precipitation is displayed separately.

5. **Hotspot score added**
   - Hotspot score is from 0 to 100.
   - It combines:
     - predicted case intensity
     - recent case growth
     - climate signal from rainfall/temperature
     - historical data support from available historical records

6. **Top hotspot table added**
   - Shows the highest-scoring districts for the current map filter.

7. **Historical data support added**
   - Low support: 1-2 historical records
   - Medium support: 3-5 historical records
   - High support: 6+ records
   - This reflects record count only, not statistical confidence.

## How to run

```bash
pip install -r requirements.txt
python train_model.py        # trains the models and writes outputs/processed_epiclim.csv and outputs/latest_records.csv
python -m streamlit run app.py
```

## Map and prediction card

The map, the top-hotspot table and the prediction card all start from the **latest record of each state-district-disease group** (`outputs/latest_records.csv`), whose next record is not in the data. They therefore predict the next, not-yet-observed record rather than reproducing in-sample fits. The hotspot score converts the daily precipitation to a 7-day equivalent (7 x daily, capped at 80 mm).

## Important limitation

EpiClim contains reported outbreak records, not complete district-week zero-case surveillance data. Therefore this dashboard estimates the **next recorded outbreak case burden (scenario estimate)**, not guaranteed exact next-week or next-month cases.

## Valid project claim

This is a prototype climate-health decision-support dashboard. It combines historical outbreak records, climate variables, live weather forecast inputs, model-based predicted cases, and hotspot visualization.

## What it should not claim

It should not claim to replace official public-health surveillance, medical diagnosis, or government alert systems.

## Reproducing the evaluation

See `REPRODUCIBILITY.md` for the commands, the pinned environment (`requirements_evaluation.txt`) and a check of the reproduced values against the manuscript tables. The scripts are `train_model.py`, `evaluate_deployed.py` and `evaluate_rolling_origin.py`.
