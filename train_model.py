import os
import sys
import joblib
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore")

DATA_DIR   = "data"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_URLS = [
    "https://zenodo.org/records/14580510/files/Final_data.csv?download=1",
    "https://zenodo.org/record/14580510/files/Final_data.csv?download=1",
]
RAW_DATA_PATH  = os.path.join(DATA_DIR,   "Final_data.csv")
PROCESSED_PATH = os.path.join(OUTPUT_DIR, "processed_epiclim.csv")
LATEST_PATH    = os.path.join(OUTPUT_DIR, "latest_records.csv")


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_dataset():
    if os.path.exists(RAW_DATA_PATH):
        print(f"Dataset found: {RAW_DATA_PATH}")
        return
    print("Dataset not found. Trying automatic download from Zenodo...")
    for url in DATA_URLS:
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            if len(response.content) < 1000:
                continue
            with open(RAW_DATA_PATH, "wb") as f:
                f.write(response.content)
            print("Downloaded dataset successfully.")
            return
        except Exception as exc:
            print(f"Download attempt failed: {exc}")
    print("\nAutomatic download failed.")
    print("Manually download Final_data.csv from the EpiClim Zenodo page and place it in data/Final_data.csv")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_column(df, possible_names, required=True):
    lower_map = {c.lower().strip(): c for c in df.columns}
    for name in possible_names:
        if name.lower().strip() in lower_map:
            return lower_map[name.lower().strip()]
    if required:
        raise ValueError(
            f"Could not find any of these columns: {possible_names}\n"
            f"Available columns: {df.columns.tolist()}"
        )
    return None


def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Summer"
    if month in [6, 7, 8, 9]:
        return "Monsoon"
    return "Post-Monsoon"


def iso_week_from_date(date_series):
    """Return ISO week number from a datetime Series — same as what the model trains on."""
    return date_series.dt.isocalendar().week.astype(int)


def previous_rolling(series, window):
    return series.shift(1).rolling(window=window, min_periods=1).mean()


# ---------------------------------------------------------------------------
# Disease-specific risk thresholds  (q50 / q80 of historical cases_next)
# ---------------------------------------------------------------------------

def build_disease_specific_thresholds(df):
    """
    Data-derived thresholds — not official government alert cutoffs.
    Uses q50 (Low/Medium boundary) and q80 (Medium/High boundary) per disease.
    Falls back to global percentiles when fewer than 5 records exist for a disease.
    """
    thresholds = {}
    global_q50 = float(df["cases_next"].quantile(0.50))
    global_q80 = float(df["cases_next"].quantile(0.80))

    for disease in sorted(df["Disease"].dropna().unique()):
        vals = df.loc[df["Disease"] == disease, "cases_next"].dropna()
        if len(vals) >= 5:
            q50 = float(vals.quantile(0.50))
            q80 = float(vals.quantile(0.80))
        else:
            q50, q80 = global_q50, global_q80
        thresholds[disease] = {"q50": q50, "q80": q80, "n": int(len(vals))}

    thresholds["__global__"] = {"q50": global_q50, "q80": global_q80, "n": int(len(df))}
    return thresholds


def classify_by_threshold(cases, disease, thresholds):
    t = thresholds.get(disease, thresholds["__global__"])
    if cases <= t["q50"]:
        return "Low"
    if cases <= t["q80"]:
        return "Medium"
    return "High"


# ---------------------------------------------------------------------------
# LAI median lookup  (FIX: use disease+season median, not global median)
# ---------------------------------------------------------------------------

def build_lai_medians(df):
    """
    Returns a dict keyed by (disease, season) → median LAI.
    Falls back to global median when a combination has no data.
    Used at inference to fill missing LAI with an ecologically meaningful value
    instead of 0.0 (bare soil) or a single global median.
    """
    global_median = float(df["LAI"].median())
    medians = {}
    for (disease, season), grp in df.groupby(["Disease", "season"]):
        vals = grp["LAI"].dropna()
        medians[(disease, season)] = float(vals.median()) if len(vals) else global_median
    medians["__global__"] = global_median
    return medians


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_data():
    df = pd.read_csv(RAW_DATA_PATH)
    df.columns = df.columns.str.strip()

    print("Original shape:", df.shape)
    print("Columns:", df.columns.tolist())

    col_state   = find_column(df, ["state_ut", "state", "State", "STATE"])
    col_district= find_column(df, ["district", "District", "DISTRICT"])
    col_disease = find_column(df, ["Disease", "disease", "DISEASE"])
    col_cases   = find_column(df, ["Cases", "cases", "CASE", "case_count"])
    col_deaths  = find_column(df, ["Deaths", "deaths", "death", "Death"], required=False)
    col_day     = find_column(df, ["day", "Day", "DAY"])
    col_month   = find_column(df, ["mon", "month", "Month", "MON"])
    col_year    = find_column(df, ["year", "Year", "YEAR"])
    col_lat     = find_column(df, ["Latitude", "latitude", "lat", "LAT"])
    col_lon     = find_column(df, ["Longitude", "longitude", "lon", "lng", "LONG"])
    col_preci   = find_column(df, ["preci", "precipitation", "rainfall", "Precipitation", "Rainfall"])
    col_lai     = find_column(df, ["LAI", "lai", "leaf_area_index"], required=False)
    col_temp    = find_column(df, ["Temp", "temperature", "Temperature", "temp"])

    rename_map = {
        col_state:    "state_ut",
        col_district: "district",
        col_disease:  "Disease",
        col_cases:    "Cases",
        col_day:      "day",
        col_month:    "mon",
        col_year:     "year",
        col_lat:      "Latitude",
        col_lon:      "Longitude",
        col_preci:    "preci",
        col_temp:     "Temp",
    }
    if col_deaths:
        rename_map[col_deaths] = "Deaths"
    if col_lai:
        rename_map[col_lai] = "LAI"

    df = df.rename(columns=rename_map)

    if "Deaths" not in df.columns:
        df["Deaths"] = 0
    if "LAI" not in df.columns:
        df["LAI"] = np.nan

    keep = [
        "state_ut", "district", "Disease", "Cases", "Deaths",
        "day", "mon", "year", "Latitude", "Longitude", "preci", "LAI", "Temp"
    ]
    df = df[keep].copy()

    for col in ["state_ut", "district", "Disease"]:
        df[col] = df[col].astype(str).str.strip()

    numeric_cols = ["Cases", "Deaths", "day", "mon", "year",
                    "Latitude", "Longitude", "preci", "LAI", "Temp"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates()
    df = df.dropna(subset=["state_ut", "district", "Disease", "Cases",
                            "day", "mon", "year", "Latitude", "Longitude"])
    df = df[df["Cases"] >= 0]
    df["Deaths"] = df["Deaths"].fillna(0)

    # --- Sanity-check coordinates (flag suspicious (0,0) entries) ---
    bad_coords = ((df["Latitude"].abs() < 0.1) & (df["Longitude"].abs() < 0.1))
    if bad_coords.sum():
        print(f"WARNING: {bad_coords.sum()} rows have near-zero coordinates and are dropped.")
        df = df[~bad_coords]

    df["date"] = pd.to_datetime(
        dict(year=df["year"].astype(int),
             month=df["mon"].astype(int),
             day=df["day"].astype(int)),
        errors="coerce",
    )
    df = df.dropna(subset=["date"])

    # EpiClim temperature is stored in Kelvin. Convert only when values look Kelvin-like.
    if df["Temp"].median() > 100:
        df["Temp_C"] = df["Temp"] - 273.15
        print("Temperature detected as Kelvin — converted to Celsius.")
    else:
        df["Temp_C"] = df["Temp"]
        print("Temperature already in Celsius.")

    df["month"]       = df["date"].dt.month
    # FIX: use real ISO week numbers (same as what inference will use for current-month scenarios)
    df["week_number"] = iso_week_from_date(df["date"])
    df["season"]      = df["month"].apply(get_season)

    group_cols = ["state_ut", "district", "Disease"]
    df = df.sort_values(group_cols + ["date"])

    df["cases_lag1"]  = df.groupby(group_cols)["Cases"].shift(1)
    df["cases_lag2"]  = df.groupby(group_cols)["Cases"].shift(2)
    df["cases_lag3"]  = df.groupby(group_cols)["Cases"].shift(3)   # FIX: need lag3+lag4 for real roll4
    df["cases_lag4"]  = df.groupby(group_cols)["Cases"].shift(4)
    df["deaths_lag1"] = df.groupby(group_cols)["Deaths"].shift(1)
    df["cases_roll2"] = df.groupby(group_cols)["Cases"].transform(
        lambda s: previous_rolling(s, 2))
    df["cases_roll4"] = df.groupby(group_cols)["Cases"].transform(
        lambda s: previous_rolling(s, 4))

    # cases_next = the next recorded cases for that district-disease pair
    df["cases_next"] = df.groupby(group_cols)["Cases"].shift(-1)

    # Latest record of every group with at least two records. Its next record is not in the data
    # (cases_next is missing), so it is not a training row; the application uses it as the input row
    # for predicting the next, not-yet-observed record (manuscript Section 3.8).
    group_sizes = df.groupby(group_cols)["Cases"].transform("size")
    latest_mask = df["cases_next"].isna() & df["cases_lag1"].notna()
    latest_df = df[latest_mask].copy()
    latest_df["record_count"] = group_sizes[latest_mask].astype(int)

    df = df.dropna(subset=["cases_lag1", "cases_next"])
    df["cases_lag2"]  = df["cases_lag2"].fillna(df["cases_lag1"])
    df["cases_lag3"]  = df["cases_lag3"].fillna(df["cases_lag2"])
    df["cases_lag4"]  = df["cases_lag4"].fillna(df["cases_lag3"])
    df["deaths_lag1"] = df["deaths_lag1"].fillna(0)

    # FIX: fill LAI with disease+season median, not global median
    lai_medians = build_lai_medians(df)
    def fill_lai(row):
        if pd.isna(row["LAI"]):
            return lai_medians.get((row["Disease"], row["season"]),
                                   lai_medians["__global__"])
        return row["LAI"]
    df["LAI"] = df.apply(fill_lai, axis=1)

    df["preci"] = df["preci"].fillna(df["preci"].median())

    # Same imputations for the latest-record input rows (medians from the modelling rows above)
    latest_df["cases_lag2"]  = latest_df["cases_lag2"].fillna(latest_df["cases_lag1"])
    latest_df["cases_lag3"]  = latest_df["cases_lag3"].fillna(latest_df["cases_lag2"])
    latest_df["cases_lag4"]  = latest_df["cases_lag4"].fillna(latest_df["cases_lag3"])
    latest_df["deaths_lag1"] = latest_df["deaths_lag1"].fillna(0)
    latest_df["LAI"]   = latest_df.apply(fill_lai, axis=1)
    latest_df["preci"] = latest_df["preci"].fillna(df["preci"].median())
    latest_df.to_csv(LATEST_PATH, index=False)

    risk_thresholds = build_disease_specific_thresholds(df)
    df["risk_level_next"] = df.apply(
        lambda r: classify_by_threshold(r["cases_next"], r["Disease"], risk_thresholds),
        axis=1,
    )

    joblib.dump(risk_thresholds, os.path.join(MODEL_DIR, "risk_thresholds.pkl"))
    joblib.dump(lai_medians,     os.path.join(MODEL_DIR, "lai_medians.pkl"))
    df.to_csv(PROCESSED_PATH, index=False)

    print("Processed shape:", df.shape)
    print("Disease-specific thresholds saved.")
    print("LAI medians (disease+season) saved.")
    print("Case-burden category distribution:\n", df["risk_level_next"].value_counts())
    print(f"Saved processed data: {PROCESSED_PATH}")
    print(f"Saved latest-record input rows ({len(latest_df)} groups): {LATEST_PATH}")

    return df


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_models(df):
    features = [
        "state_ut", "district", "Disease",
        "Latitude", "Longitude",
        "preci", "LAI", "Temp_C",
        "month", "week_number", "season",
        "cases_lag1", "cases_lag2", "cases_roll2", "cases_roll4",
        "deaths_lag1",
    ]

    categorical_features = ["state_ut", "district", "Disease", "season"]
    numeric_features     = [c for c in features if c not in categorical_features]

    X       = df[features]
    y_class = df["risk_level_next"]
    y_reg   = df["cases_next"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer,     numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    classifier = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])

    base_regressor = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=500,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])
    # log1p target transform stabilises highly skewed outbreak counts
    regressor = TransformedTargetRegressor(
        regressor=base_regressor,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )

    # Realistic validation: train on older years, test on newer years where possible
    train_mask = df["year"] <= 2019
    test_mask  = df["year"] >  2019
    if (train_mask.sum() > 100 and test_mask.sum() > 50
            and df.loc[test_mask, "risk_level_next"].nunique() >= 2):
        X_train, X_test   = X[train_mask],        X[test_mask]
        yc_train, yc_test = y_class[train_mask],  y_class[test_mask]
        yr_train, yr_test = y_reg[train_mask],     y_reg[test_mask]
        split_note = "Time-based split: train ≤ 2019, test > 2019"
    else:
        X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
            X, y_class, y_reg,
            test_size=0.2, random_state=42, stratify=y_class,
        )
        split_note = "Stratified random split (time split not suitable for this dataset)"

    print("\n" + split_note)

    print("\nTraining case-burden category classifier...")
    classifier.fit(X_train, yc_train)
    yc_pred = classifier.predict(X_test)

    print("\nClassification report:")
    report = split_note + "\n\nNOTE: Metrics reflect in-distribution (EpiClim) performance only.\n"
    report += "Model is used at inference with Open-Meteo weather inputs — a domain not present in training.\n\n"
    report += classification_report(yc_test, yc_pred)
    print(report)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    labels = ["Low", "Medium", "High"]
    cm = confusion_matrix(yc_test, yc_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues")
    plt.title("Case-Burden Category Classification — Confusion Matrix\n(EpiClim in-distribution test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    print("\nTraining case count regressor...")
    regressor.fit(X_train, yr_train)
    yr_pred = np.maximum(0, regressor.predict(X_test))

    mae  = mean_absolute_error(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2   = r2_score(yr_test, yr_pred)

    reg_text  = f"{split_note}\n"
    reg_text += "NOTE: Metrics are in-distribution only (EpiClim dataset). "
    reg_text += "Open-Meteo weather at inference is out-of-distribution.\n"
    reg_text += f"MAE:      {mae:.4f}\nRMSE:     {rmse:.4f}\nR2 Score: {r2:.4f}\n"
    print("\nRegression results:")
    print(reg_text)
    with open(os.path.join(OUTPUT_DIR, "regression_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(reg_text)

    try:
        feature_names = classifier.named_steps["preprocessor"].get_feature_names_out()
        importances   = classifier.named_steps["model"].feature_importances_
        fi = pd.DataFrame({"feature": feature_names, "importance": importances})
        fi = fi.sort_values("importance", ascending=False)
        fi.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)
    except Exception as exc:
        print("Could not save feature importance:", exc)

    joblib.dump(classifier, os.path.join(MODEL_DIR, "outbreak_risk_classifier.pkl"))
    joblib.dump(regressor,  os.path.join(MODEL_DIR, "cases_regressor.pkl"))
    joblib.dump(features,   os.path.join(MODEL_DIR, "features.pkl"))

    print("\nSaved models:")
    print(os.path.join(MODEL_DIR, "outbreak_risk_classifier.pkl"))
    print(os.path.join(MODEL_DIR, "cases_regressor.pkl"))
    print("\nAll done.")


if __name__ == "__main__":
    download_dataset()
    processed = preprocess_data()
    train_models(processed)
