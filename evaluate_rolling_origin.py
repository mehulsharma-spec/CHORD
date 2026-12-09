"""CHORD evaluation pipeline (manuscript Sections 3.2-3.7 and 4.1-4.6, Supplementary Tables S1-S2).

Usage:  python evaluate_rolling_origin.py        (expects data/Final_data.csv, the EpiClim file)
Outputs (folder outputs/): rolling_origin_summary.csv, rolling_origin_class_specific.csv,
  pooled_sensitivity_specificity.csv, single_split_results.txt, ablation_results.csv,
  hotspot_sensitivity.csv, supplementary_S1_diseases.csv, supplementary_S2_intervals.csv,
  reporting_interval_table3.csv

Design (as in the manuscript): 6,027 modelling rows (repeated records retained); training data through
year Y, test on year Y+1 for Y = 2016..2021; disease-specific q50/q80 thresholds from the training
partition only; evaluation models with 120 trees, random_state = 42, district identifier excluded;
the category displayed by the tool is obtained by thresholding the regressor's predicted count.
"""
import os, math, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr

RAW = "data/Final_data.csv"
LOW, MED, HIGH = "Low", "Medium", "High"
CLASSES = [LOW, MED, HIGH]
GROUP = ["state_ut", "district", "Disease"]

def season(m):
    if m in (12, 1, 2): return "Winter"
    if m in (3, 4, 5): return "Summer"
    if m in (6, 7, 8, 9): return "Monsoon"
    return "Post-Monsoon"

def prev_roll(s, w):
    return s.shift(1).rolling(window=w, min_periods=1).mean()

def load_modelling_rows(verbose=False):
    df = pd.read_csv(RAW)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = df.rename(columns={"mon": "mon"})
    for c in ["state_ut", "district", "Disease"]:
        df[c] = df[c].astype(str).str.strip()
    for c in ["Cases", "Deaths", "day", "mon", "year", "Latitude", "Longitude", "preci", "LAI", "Temp"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["state_ut", "district", "Disease", "Cases", "day", "mon", "year", "Latitude", "Longitude"])
    df = df[df["Cases"] >= 0]
    df["Deaths"] = df["Deaths"].fillna(0)
    bad = (df["Latitude"].abs() < 0.1) & (df["Longitude"].abs() < 0.1)
    df = df[~bad]
    df["date"] = pd.to_datetime(dict(year=df["year"].astype(int), month=df["mon"].astype(int), day=df["day"].astype(int)), errors="coerce")
    df = df.dropna(subset=["date"])
    df["Temp_C"] = df["Temp"] - 273.15 if df["Temp"].median() > 100 else df["Temp"]
    df["month"] = df["date"].dt.month
    df["week_number"] = df["date"].dt.isocalendar().week.astype(int)
    df["season"] = df["month"].apply(season)
    df = df.sort_values(GROUP + ["date"], kind="stable")
    g = df.groupby(GROUP)
    for k in (1, 2, 3, 4):
        df[f"cases_lag{k}"] = g["Cases"].shift(k)
    df["deaths_lag1"] = g["Deaths"].shift(1)
    df["cases_roll2"] = g["Cases"].transform(lambda s: prev_roll(s, 2))
    df["cases_roll4"] = g["Cases"].transform(lambda s: prev_roll(s, 4))
    df["cases_next"] = g["Cases"].shift(-1)
    df = df.dropna(subset=["cases_lag1", "cases_next"]).copy()
    df["cases_lag2"] = df["cases_lag2"].fillna(df["cases_lag1"])
    df["cases_lag3"] = df["cases_lag3"].fillna(df["cases_lag2"])
    df["cases_lag4"] = df["cases_lag4"].fillna(df["cases_lag3"])
    df["deaths_lag1"] = df["deaths_lag1"].fillna(0)
    n_lai, n_pr = int(df["LAI"].isna().sum()), int(df["preci"].isna().sum())
    med = df.groupby(["Disease", "season"])["LAI"].transform("median")
    df["LAI"] = df["LAI"].fillna(med).fillna(df["LAI"].median())
    df["preci"] = df["preci"].fillna(df["preci"].median())
    df = df.reset_index(drop=True)
    if verbose:
        print(f"raw rows {n0}; modelling rows {len(df)}; LAI imputed {n_lai}; preci imputed {n_pr}")
    return df

def thresholds(train):
    """Disease-specific q50/q80 of cases_next from the TRAINING partition only."""
    g50, g80 = train["cases_next"].quantile(.5), train["cases_next"].quantile(.8)
    th = {}
    for d, v in train.groupby("Disease")["cases_next"]:
        th[d] = (v.quantile(.5), v.quantile(.8)) if len(v) >= 5 else (g50, g80)
    th["__global__"] = (g50, g80)
    return th

def categorize(values, diseases, th):
    out = []
    for v, d in zip(values, diseases):
        q50, q80 = th.get(d, th["__global__"])
        out.append(LOW if v <= q50 else MED if v <= q80 else HIGH)
    return np.array(out)
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, mean_absolute_error, r2_score)
warnings.filterwarnings("ignore")
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
N_TREES, SEED = 120, 42

CAT = ["state_ut", "Disease", "season"]
NUM = ["Latitude", "Longitude", "preci", "LAI", "Temp_C", "month", "week_number",
       "cases_lag1", "cases_lag2", "cases_roll2", "cases_roll4", "deaths_lag1"]
CLIMATE = ["preci", "LAI", "Temp_C"]

def make_preprocessor(num, cat):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]), cat)])

def make_classifier(num=NUM, cat=CAT, n=N_TREES):
    return Pipeline([("pre", make_preprocessor(num, cat)),
                     ("model", RandomForestClassifier(n_estimators=n, random_state=SEED,
                               class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1))])

def make_regressor(num=NUM, cat=CAT, n=N_TREES):
    base = Pipeline([("pre", make_preprocessor(num, cat)),
                     ("model", RandomForestRegressor(n_estimators=n, random_state=SEED,
                               min_samples_leaf=2, n_jobs=-1))])
    return TransformedTargetRegressor(regressor=base, func=np.log1p, inverse_func=np.expm1, check_inverse=False)

def cls_metrics(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return dict(acc=accuracy_score(y, p), bal=float(np.mean(rc)),
                macro_f1=float(np.mean(f1)), prec=pr, rec=rc, f1=f1, n=sup)

def run_fold(df, Y, num=NUM, cat=CAT):
    tr, te = df[df.year <= Y], df[df.year == Y + 1]
    th = thresholds(tr)
    X = num + cat
    ytr_c = categorize(tr.cases_next, tr.Disease, th)
    yte_c = categorize(te.cases_next, te.Disease, th)
    clf = make_classifier(num, cat).fit(tr[X], ytr_c)
    reg = make_regressor(num, cat).fit(tr[X], tr.cases_next)
    p_clf = clf.predict(te[X])
    p_reg = np.maximum(0, reg.predict(te[X]))
    p_disp = categorize(p_reg, te.Disease, th)               # category displayed by the tool
    p_locf_c = categorize(te.cases_lag1, te.Disease, th)     # LOCF on the category
    p_major = np.array([LOW] * len(te))
    dmean = tr.groupby("Disease")["cases_next"].mean(); gmean = tr["cases_next"].mean()
    p_hist = te.Disease.map(dmean).fillna(gmean).values
    r = dict(year=Y + 1, n=len(te), n_train=len(tr))
    for name, p in [("rf", p_clf), ("disp", p_disp), ("locf", p_locf_c), ("major", p_major)]:
        r[name] = cls_metrics(yte_c, p)
    for name, p in [("rf", p_reg), ("locf", te.cases_lag1.values), ("hist", p_hist)]:
        r["mae_" + name] = mean_absolute_error(te.cases_next, p); r["r2_" + name] = r2_score(te.cases_next, p)
    r["support"] = {c: int((yte_c == c).sum()) for c in CLASSES}
    r["obs"], r["shown"] = yte_c, p_disp
    return r


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def pooled_sens_spec(df, folds):
    """Pooled one-versus-rest sensitivity/specificity of the displayed category (Table 7d)."""
    cm = {c: dict(tp=0, fn=0, fp=0, tn=0) for c in CLASSES}
    for f in folds:
        obs, shown = f["obs"], f["shown"]
        for c in CLASSES:
            o, s = obs == c, shown == c
            cm[c]["tp"] += int((o & s).sum()); cm[c]["fn"] += int((o & ~s).sum())
            cm[c]["fp"] += int((~o & s).sum()); cm[c]["tn"] += int((~o & ~s).sum())
    rows = []
    for c in CLASSES:
        a = cm[c]; P, N = a["tp"] + a["fn"], a["fp"] + a["tn"]
        lo1, hi1 = wilson(a["tp"], P); lo2, hi2 = wilson(a["tn"], N)
        rows.append(dict(cls=c, n_observed=P, sensitivity=a["tp"] / P, sens_lo=lo1, sens_hi=hi1,
                         specificity=a["tn"] / N, spec_lo=lo2, spec_hi=hi2, **a))
    return pd.DataFrame(rows)

def single_split(df):
    tr, te = df[df.year <= 2019], df[df.year > 2019]
    th = thresholds(tr); X = NUM + CAT
    yc_tr = categorize(tr.cases_next, tr.Disease, th); yc_te = categorize(te.cases_next, te.Disease, th)
    clf = make_classifier().fit(tr[X], yc_tr); reg = make_regressor().fit(tr[X], tr.cases_next)
    pc = clf.predict(te[X]); pr = np.maximum(0, reg.predict(te[X]))
    lines = [f"train <=2019 / test 2020-2022; n test = {len(te)}; support {dict(zip(CLASSES, [int((yc_te==c).sum()) for c in CLASSES]))}"]
    p, r, f, s = precision_recall_fscore_support(yc_te, pc, labels=CLASSES, zero_division=0)
    lines.append("Table 9 classifier: acc %.3f bal %.3f macro-F1 %.3f" % (accuracy_score(yc_te, pc), np.mean(r), np.mean(f)))
    for i, c in enumerate(CLASSES): lines.append(f"  {c}: P {p[i]:.3f} R {r[i]:.3f} F1 {f[i]:.3f} n {s[i]}")
    lines.append("Regressor MAE %.2f R2 %.3f" % (mean_absolute_error(te.cases_next, pr), r2_score(te.cases_next, pr)))
    lines.append("Table 11 (diseases with >=15 test records):")
    for d, g in te.groupby("Disease"):
        if len(g) < 15: continue
        m = (te.Disease == d).values
        lines.append("  %s n=%d acc %.3f macro-F1 %.3f MAE %.2f R2 %.3f" % (d, m.sum(), accuracy_score(yc_te[m], pc[m]),
                     f1_score(yc_te[m], pc[m], average="macro", labels=CLASSES, zero_division=0),
                     mean_absolute_error(te.cases_next[m], pr[m]), r2_score(te.cases_next[m], pr[m])))
    # Table 12: climate-feature ablation
    Xn = [c for c in NUM if c not in CLIMATE]
    clf2 = make_classifier(Xn, CAT).fit(tr[Xn + CAT], yc_tr); reg2 = make_regressor(Xn, CAT).fit(tr[Xn + CAT], tr.cases_next)
    pc2 = clf2.predict(te[Xn + CAT]); pr2 = np.maximum(0, reg2.predict(te[Xn + CAT]))
    abl = pd.DataFrame([
        ["Regressor", "MAE", mean_absolute_error(te.cases_next, pr), mean_absolute_error(te.cases_next, pr2)],
        ["Regressor", "R2", r2_score(te.cases_next, pr), r2_score(te.cases_next, pr2)],
        ["Classifier", "Accuracy", accuracy_score(yc_te, pc), accuracy_score(yc_te, pc2)],
        ["Classifier", "Macro-F1", f1_score(yc_te, pc, average="macro"), f1_score(yc_te, pc2, average="macro")]],
        columns=["model", "metric", "with_climate", "without_climate"])
    abl.round(4).to_csv(f"{OUT}/ablation_results.csv", index=False)
    lines.append("Table 12 ablation:\n" + abl.round(3).to_string(index=False))
    open(f"{OUT}/single_split_results.txt", "w").write("\n".join(lines)); print("\n".join(lines))
    return tr, te, th, pr

def hotspot_sensitivity(df, tr, te, th, pr):
    """Table 13: weighting sensitivity of the hotspot score on the 2020-2022 test partition.
    Components follow hotspot_score() as described in Section 3.8 / Table 5; the rainfall term uses the
    record-date daily precipitation (7 x daily, capped at 80 mm); missing temperature -> training median."""
    q80 = te.Disease.map(lambda d: max(th.get(d, th["__global__"])[1], 1.0)).values
    case = np.clip(pr / q80, 0, 2) / 2 * 100
    trend = np.clip((te.cases_lag1 + 1) / (te.cases_lag2 + 1), 0, 3) / 3 * 100
    rain = np.clip(7 * te.preci / 80, 0, 1) * 100
    temp = np.clip((te.Temp_C.fillna(tr.Temp_C.median()) - 18) / 18, 0, 1) * 100
    clim = .6 * rain + .4 * temp
    cnt = df.groupby(GROUP)["cases_next"].transform("size").loc[te.index].values
    supp = np.where(cnt <= 2, 35, np.where(cnt <= 5, 65, 100))
    schemes = {"Original (0.50/0.25/0.15/0.10)": (.5, .25, .15, .10), "Equal (0.25 each)": (.25,) * 4,
               "Case-dominant (0.70/0.10/0.10/0.10)": (.7, .1, .1, .1), "Climate-dominant (0.20/0.20/0.40/0.20)": (.2, .2, .4, .2),
               "No data-support term (0.55/0.28/0.17/0)": (.55, .28, .17, 0)}
    S = {k: w[0] * case + w[1] * trend + w[2] * clim + w[3] * supp for k, w in schemes.items()}
    ref = S["Original (0.50/0.25/0.15/0.10)"]
    out = pd.DataFrame([dict(scheme=k, rho_vs_original=(np.nan if i == 0 else spearmanr(v, ref)[0]),
                             rho_vs_next_cases=spearmanr(v, te.cases_next)[0]) for i, (k, v) in enumerate(S.items())])
    out.round(3).to_csv(f"{OUT}/hotspot_sensitivity.csv", index=False); print(out.round(3).to_string(index=False))

def descriptive_tables(df):
    raw = pd.read_csv(RAW); raw = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    for c in ["state_ut", "district", "Disease"]: raw[c] = raw[c].astype(str).str.strip()
    raw["Cases"] = pd.to_numeric(raw["Cases"], errors="coerce"); raw = raw.dropna(subset=["Cases"])
    raw["date"] = pd.to_datetime(dict(year=raw.year.astype(int), month=raw.mon.astype(int), day=raw.day.astype(int)))
    raw = raw.sort_values(GROUP + ["date"], kind="stable")
    gaps = raw.groupby(GROUP)["date"].diff().dt.days.dropna()
    t3 = gaps.describe(percentiles=[.1, .25, .5, .75, .9, .95, .99]).round(1)
    t3.to_csv(f"{OUT}/reporting_interval_table3.csv", header=["days"]); print("Table 3 (days between consecutive records, n=%d):" % len(gaps)); print(t3.to_string())
    nxt = raw.groupby(GROUP)["date"].shift(-1)
    iv = (nxt - raw["date"]).dt.days
    # modelling rows = records that have a previous and a next record in their group
    has_prev = raw.groupby(GROUP).cumcount() > 0
    m = has_prev & nxt.notna(); ivm = iv[m]
    print("Predictor-to-target interval, modelling rows: n=%d median %.0f IQR %.0f-%.0f" % (len(ivm), ivm.median(), ivm.quantile(.25), ivm.quantile(.75)))
    s1 = (raw.groupby("Disease").agg(records=("Cases", "size")).join(raw.groupby("Disease").apply(lambda g: g.groupby(["state_ut", "district"]).ngroups).rename("groups"))
          .join(raw.assign(y=raw.date.dt.year).pivot_table(index="Disease", columns="y", values="Cases", aggfunc="size", fill_value=0))
          .sort_values("records", ascending=False))
    s1.to_csv(f"{OUT}/supplementary_S1_diseases.csv")
    s2 = (pd.DataFrame({"Disease": raw.loc[m, "Disease"], "interval_days": ivm}).groupby("Disease")["interval_days"]
          .describe(percentiles=[.25, .5, .75]).round(1))
    s2.to_csv(f"{OUT}/supplementary_S2_intervals.csv")

def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_modelling_rows(verbose=True)
    folds = [run_fold(df, Y) for Y in range(2016, 2022)]
    rows = []
    for f in folds:
        rows.append(dict(test_year=f["year"], n_test=f["n"],
            rf_acc=f["rf"]["acc"], major_acc=f["major"]["acc"], locf_acc=f["locf"]["acc"],
            rf_f1=f["rf"]["macro_f1"], major_f1=f["major"]["macro_f1"], locf_f1=f["locf"]["macro_f1"],
            rf_bal=f["rf"]["bal"], major_bal=f["major"]["bal"],
            disp_acc=f["disp"]["acc"], disp_bal=f["disp"]["bal"], disp_f1=f["disp"]["macro_f1"],
            mae_rf=f["mae_rf"], r2_rf=f["r2_rf"], mae_locf=f["mae_locf"], r2_locf=f["r2_locf"],
            mae_hist=f["mae_hist"], r2_hist=f["r2_hist"]))
    T = pd.DataFrame(rows); T.round(4).to_csv(f"{OUT}/rolling_origin_summary.csv", index=False)
    cs = [dict(model=lab, test_year=f["year"], cls=c, precision=f[k]["prec"][i], recall=f[k]["rec"][i], f1=f[k]["f1"][i], n=int(f[k]["n"][i]))
          for f in folds for k, lab in (("rf", "classifier"), ("disp", "displayed")) for i, c in enumerate(CLASSES)]
    pd.DataFrame(cs).round(4).to_csv(f"{OUT}/rolling_origin_class_specific.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.round(3).to_string(index=False))
    print("\nMean:\n", T.drop(columns=["test_year", "n_test"]).mean().round(3).to_string())
    print("\nSD:\n", T.drop(columns=["test_year", "n_test"]).std(ddof=1).round(3).to_string())
    P = pooled_sens_spec(df, folds); P.round(4).to_csv(f"{OUT}/pooled_sensitivity_specificity.csv", index=False)
    print("\nPooled one-versus-rest sensitivity/specificity of the displayed category (Table 7d):"); print(P.round(3).to_string(index=False))
    tr, te, th, pr = single_split(df)
    print("\nTable 13 hotspot sensitivity:"); hotspot_sensitivity(df, tr, te, th, pr)
    descriptive_tables(df)

if __name__ == "__main__":
    main()
