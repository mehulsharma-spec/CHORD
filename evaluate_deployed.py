"""Evaluation of the deployed pipeline (manuscript Section 4.9, Table 14).

Prerequisite: run `python train_model.py` first. It writes models/cases_regressor.pkl (500 trees,
district identifier included, repeated records removed, trained on records up to 2019),
models/risk_thresholds.pkl (full-dataset disease-specific thresholds, as used by the application)
and outputs/processed_epiclim.csv.

The held-out records (year > 2019) are scored with their own record-date inputs, as the map and
top-hotspot table do. The displayed category is obtained from the regressor's predicted count with
(a) the deployed full-dataset thresholds and (b) thresholds from the 2009-2019 training rows only.
"""
import os, joblib, warnings, numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             mean_absolute_error, r2_score)
warnings.filterwarnings("ignore")
LOW, MED, HIGH = "Low", "Medium", "High"; CLASSES = [LOW, MED, HIGH]
FEATURES = ["state_ut", "district", "Disease", "Latitude", "Longitude", "preci", "LAI", "Temp_C",
            "month", "week_number", "season", "cases_lag1", "cases_lag2", "cases_roll2", "cases_roll4", "deaths_lag1"]

def classify(v, d, th):
    t = th.get(d, th["__global__"]); q50, q80 = t["q50"], t["q80"]
    return LOW if v <= q50 else MED if v <= q80 else HIGH

def training_only_thresholds(train):
    g50, g80 = float(train.cases_next.quantile(.5)), float(train.cases_next.quantile(.8))
    th = {"__global__": {"q50": g50, "q80": g80}}
    for d, v in train.groupby("Disease")["cases_next"]:
        th[d] = {"q50": float(v.quantile(.5)), "q80": float(v.quantile(.8))} if len(v) >= 5 else {"q50": g50, "q80": g80}
    return th

def main():
    df = pd.read_csv("outputs/processed_epiclim.csv")
    reg = joblib.load("models/cases_regressor.pkl")
    dep_th = joblib.load("models/risk_thresholds.pkl")
    tr, te = df[df.year <= 2019], df[df.year > 2019]
    pred = np.maximum(0, reg.predict(te[FEATURES]))
    rows = [("Predicted count", "MAE", mean_absolute_error(te.cases_next, pred), np.nan),
            ("Predicted count", "R2", r2_score(te.cases_next, pred), np.nan)]
    res = {}
    for name, th in (("deployed", dep_th), ("train_only", training_only_thresholds(tr))):
        obs = np.array([classify(v, d, th) for v, d in zip(te.cases_next, te.Disease)])
        shown = np.array([classify(v, d, th) for v, d in zip(pred, te.Disease)])
        pr, rc, f1, sup = precision_recall_fscore_support(obs, shown, labels=CLASSES, zero_division=0)
        res[name] = dict(Accuracy=accuracy_score(obs, shown), Balanced_accuracy=float(np.mean(rc)),
                         Macro_F1=float(np.mean(f1)), Recall_Low=rc[0], Recall_Medium=rc[1], Recall_High=rc[2])
    out = pd.DataFrame(res); out.loc["MAE"] = [mean_absolute_error(te.cases_next, pred), np.nan]
    out.loc["R2"] = [r2_score(te.cases_next, pred), np.nan]
    os.makedirs("outputs", exist_ok=True); out.round(4).to_csv("outputs/deployed_pipeline_evaluation.csv")
    print(f"held-out records: {len(te)}"); print(out.round(3).to_string())

if __name__ == "__main__":
    main()
