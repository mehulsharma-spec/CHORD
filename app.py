import os
import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium

st.set_page_config(
    page_title="CHORD — Next-Record Case-Burden Explorer",
    page_icon="🦠",
    layout="wide",
)

DATA_PATH             = "outputs/processed_epiclim.csv"
LATEST_PATH           = "outputs/latest_records.csv"
CLASSIFIER_PATH       = "models/outbreak_risk_classifier.pkl"
REGRESSOR_PATH        = "models/cases_regressor.pkl"
FEATURES_PATH         = "models/features.pkl"
THRESHOLDS_PATH       = "models/risk_thresholds.pkl"
LAI_MEDIANS_PATH      = "models/lai_medians.pkl"
FEATURE_IMPORTANCE_PATH = "outputs/feature_importance.csv"

RISK_COLORS = {"Low": "green", "Medium": "orange", "High": "red"}

HOTSPOT_LEVELS = [
    (80, "Severe hotspot",   "red"),
    (60, "High hotspot",     "orange"),
    (35, "Moderate hotspot", "gold"),
    (0,  "Low hotspot",      "green"),
]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def season_from_month(month: int) -> str:
    if month in [12, 1, 2]: return "Winter"
    if month in [3,  4, 5]: return "Summer"
    if month in [6,  7, 8, 9]: return "Monsoon"
    return "Post-Monsoon"


def iso_week_from_month(month: int) -> int:
    """
    FIX: Derive a representative ISO week from a scenario month.
    Uses the 15th of that month in the current year to get a real ISO week,
    instead of the old (month-1)*4.33+2 approximation that could produce
    inconsistent values near month/year boundaries.
    """
    import datetime
    year = pd.Timestamp.now().year
    d = datetime.date(year, month, 15)
    return int(d.isocalendar()[1])


def validate_coordinates(lat, lon):
    """Return True if coordinates are plausible for India."""
    return (6.0 <= lat <= 38.0) and (68.0 <= lon <= 98.0)


def threshold_for_disease(disease, thresholds):
    return thresholds.get(
        disease,
        thresholds.get("__global__", {"q50": 27.0, "q80": 61.0, "n": 0})
    )


def classify_from_predicted_cases(predicted_cases, disease, thresholds):
    t = threshold_for_disease(disease, thresholds)
    if predicted_cases <= t["q50"]: return "Low"
    if predicted_cases <= t["q80"]: return "Medium"
    return "High"


def confidence_from_records(record_count):
    if record_count <= 2:  return "Low",    35
    if record_count <= 5:  return "Medium",  65
    return "High", 100


def hotspot_level_from_score(score):
    for cutoff, label, color in HOTSPOT_LEVELS:
        if score >= cutoff:
            return label, color
    return "Low hotspot", "green"


def hotspot_score(
    predicted_cases, disease, thresholds,
    cases_lag1, cases_lag2,
    temp_c, daily_precip_mm,
    record_count,
):
    """
    Prototype decision-support score (0–100).
    Weights and climate thresholds are heuristic — NOT validated epidemiological cutoffs.
    See the methodology note in the dashboard expander for full disclosure.

    Components:
      50% — predicted case intensity relative to disease-specific q80
      25% — recent case trend (lag1 vs lag2 ratio)
      15% — climate signal (7 x daily precipitation + temperature suitability)
      10% — historical data support (record count)

    Climate sub-score rationale:
      - Rainfall cap 80mm: based on typical heavy-rain threshold in Indian monsoon
        literature for vector-borne disease risk (NCDC India guidelines reference range).
        It is illustrative, not derived from this dataset.
      - Temperature lower bound 18°C: approximate minimum for Aedes/Anopheles
        mosquito activity. Upper contribution saturates above 36°C.
    """
    t    = threshold_for_disease(disease, thresholds)
    q80  = max(float(t.get("q80", 1.0)), 1.0)

    # 1. Case intensity (0-100)
    case_ratio = min(max(predicted_cases / q80, 0), 2.0)
    case_score = (case_ratio / 2.0) * 100

    # 2. Recent trend (0-100)
    trend_ratio = min(max((cases_lag1 + 1) / (cases_lag2 + 1), 0), 3.0)
    trend_score = (trend_ratio / 3.0) * 100

    # 3. Climate signal (0-100)
    # daily precipitation (mm/day, the scale of the training feature) -> 7-day equivalent, capped at 80 mm
    rain_score  = min(max(7.0 * daily_precip_mm, 0) / 80.0,  1.0) * 100
    temp_score  = min(max((temp_c - 18.0) / 18.0, 0), 1.0) * 100
    climate_score = 0.60 * rain_score + 0.40 * temp_score

    # 4. Historical data support (0-100)
    _, conf_score = confidence_from_records(record_count)

    score = (0.50 * case_score
             + 0.25 * trend_score
             + 0.15 * climate_score
             + 0.10 * conf_score)
    return float(max(0.0, min(100.0, score)))


# ---------------------------------------------------------------------------
# LAI fill at inference
# ---------------------------------------------------------------------------

def get_lai_value(disease, season, lai_medians, raw_value=None):
    """
    FIX: Fill missing LAI with disease+season median (not 0 = bare soil).
    Falls back to global median when no disease+season combo exists.
    """
    if raw_value is not None and not pd.isna(raw_value):
        return float(raw_value)
    key = (disease, season)
    return lai_medians.get(key, lai_medians.get("__global__", 1.5))


# ---------------------------------------------------------------------------
# Data / model loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_processed_data():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["state_ut", "district", "Disease"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    return df


@st.cache_data
def load_latest_records():
    """Latest record of every state-district-disease group (written by train_model.py).
    These rows have no next record in the data and are the input rows for predicting the next,
    not-yet-observed record; the map, the top-hotspot table and the prediction card all start from them."""
    if not os.path.exists(LATEST_PATH):
        return None
    df = pd.read_csv(LATEST_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["state_ut", "district", "Disease"]:
        df[c] = df[c].astype(str).str.strip()
    return df


@st.cache_resource
def load_models():
    required = [CLASSIFIER_PATH, REGRESSOR_PATH, FEATURES_PATH, THRESHOLDS_PATH]
    missing  = [p for p in required if not os.path.exists(p)]
    if missing:
        return None, None, None, None, None, missing
    clf        = joblib.load(CLASSIFIER_PATH)
    reg        = joblib.load(REGRESSOR_PATH)
    features   = joblib.load(FEATURES_PATH)
    thresholds = joblib.load(THRESHOLDS_PATH)
    lai_medians = joblib.load(LAI_MEDIANS_PATH) if os.path.exists(LAI_MEDIANS_PATH) else {}
    return clf, reg, features, thresholds, lai_medians, []


# ---------------------------------------------------------------------------
# Open-Meteo weather fetch
# ---------------------------------------------------------------------------

@st.cache_data(ttl=1800)
def fetch_open_meteo_weather(lat, lon):
    """
    Fetches current weather and 7-day forecast from Open-Meteo.
    Uses the mean daily precipitation (mm/day) and the mean temperature over the next 7 days,
    so that both inputs keep the unit and daily scale of the training features preci and Temp_C.
    (current precipitation is often 0 when it is not raining at that exact moment).
    """
    url    = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":     float(lat),
        "longitude":    float(lon),
        "current":      "temperature_2m,relative_humidity_2m,precipitation",
        "daily":        "temperature_2m_mean,precipitation_sum",
        "forecast_days": 7,
        "timezone":     "auto",
    }
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data    = r.json()
        current = data.get("current", {})
        daily   = data.get("daily",   {})

        daily_precip = [x for x in daily.get("precipitation_sum",    []) if x is not None]
        daily_temp   = [x for x in daily.get("temperature_2m_mean",  []) if x is not None]

        mean_daily_rainfall = float(np.mean(daily_precip)) if daily_precip else 0.0
        seven_day_avg_temp = float(np.mean(daily_temp))   if daily_temp   else current.get("temperature_2m", 30.0)

        return {
            "current_temp":       current.get("temperature_2m"),
            "current_precip":     current.get("precipitation"),
            "humidity":           current.get("relative_humidity_2m"),
            "mean_daily_rainfall": mean_daily_rainfall,
            "seven_day_avg_temp": seven_day_avg_temp,
            "time":               current.get("time"),
            "source":             "Open-Meteo 7-day forecast + current weather",
            "ok":                 True,
        }
    except Exception as exc:
        return {
            "current_temp":       None,
            "current_precip":     None,
            "humidity":           None,
            "mean_daily_rainfall": None,
            "seven_day_avg_temp": None,
            "time":               None,
            "source":             f"Open-Meteo unavailable ({exc})",
            "ok":                 False,
        }


# ---------------------------------------------------------------------------
# Input-row builder
# ---------------------------------------------------------------------------

def make_input_row(base_row, temp_c, rainfall_value, month,
                   cases_lag1, cases_lag2, deaths_lag1,
                   lai_medians, disease):
    """
    FIX 1 — cases_roll4 uses real lag1..lag4 values, not lag1+lag2 averaged twice.
    FIX 2 — LAI filled with disease+season median, not 0.
    FIX 3 — week_number uses ISO-correct month→week mapping.
    """
    season      = season_from_month(month)
    week_number = iso_week_from_month(month)

    # Pull lag3 and lag4 from the historical row if available;
    # fall back gracefully so old CSVs without these columns still work.
    lag3 = float(base_row.get("cases_lag3", cases_lag2))
    lag4 = float(base_row.get("cases_lag4", lag3))

    unchanged = (
        "cases_roll2" in base_row and "cases_roll4" in base_row
        and np.isclose(cases_lag1, float(base_row.get("cases_lag1", np.nan)))
        and np.isclose(cases_lag2, float(base_row.get("cases_lag2", np.nan)))
    )
    if unchanged:
        # same stored rolling means as the map, so that unchanged inputs give identical outputs
        cases_roll2 = float(base_row["cases_roll2"])
        cases_roll4 = float(base_row["cases_roll4"])
    else:
        cases_roll2 = np.mean([cases_lag1, cases_lag2])
        cases_roll4 = np.mean([cases_lag1, cases_lag2, lag3, lag4])

    lai_val = get_lai_value(
        disease, season, lai_medians,
        raw_value=base_row.get("LAI", None)
    )

    return pd.DataFrame([{
        "state_ut":     base_row["state_ut"],
        "district":     base_row["district"],
        "Disease":      base_row["Disease"],
        "Latitude":     float(base_row["Latitude"]),
        "Longitude":    float(base_row["Longitude"]),
        "preci":        float(rainfall_value if rainfall_value is not None else base_row["preci"]),
        "LAI":          float(lai_val),
        "Temp_C":       float(temp_c if temp_c is not None else base_row["Temp_C"]),
        "month":        int(month),
        "week_number":  int(week_number),
        "season":       season,
        "cases_lag1":   float(cases_lag1),
        "cases_lag2":   float(cases_lag2),
        "cases_roll2":  float(cases_roll2),
        "cases_roll4":  float(cases_roll4),
        "deaths_lag1":  float(deaths_lag1),
    }])


def predict_cases(reg, row_df):
    return max(0.0, float(reg.predict(row_df)[0]))


# ---------------------------------------------------------------------------
# Map data helpers
# ---------------------------------------------------------------------------

def latest_rows_for_map(latest_df, disease_filter=None, state_filter=None):
    """Map rows = the latest record of each group (its next record is not in the data), so the map
    predicts the next, not-yet-observed record instead of reproducing in-sample fits."""
    temp = latest_df.copy()
    if disease_filter and disease_filter != "All diseases":
        temp = temp[temp["Disease"] == disease_filter]
    if state_filter and state_filter != "All states":
        temp = temp[temp["state_ut"] == state_filter]
    return temp


def add_predictions_to_map_df(map_df, reg, thresholds, lai_medians):
    """
    FIX: Hotspot score and regressor now both use the historical preci/Temp_C from EpiClim
    (correct for the map, since live weather is only available for the sidebar selection).
    Popup now clearly labels precipitation as 'Historical (dataset)' to avoid confusion.
    LAI is filled using disease+season median, not 0.
    """
    if map_df.empty:
        return map_df

    feature_cols = [
        "state_ut", "district", "Disease", "Latitude", "Longitude",
        "preci", "LAI", "Temp_C",
        "month", "week_number", "season",
        "cases_lag1", "cases_lag2", "cases_roll2", "cases_roll4",
        "deaths_lag1",
    ]

    use_df = map_df.copy()

    # Missing record-date temperatures are set to the median (the regressor imputes them in the same way)
    use_df["Temp_C"] = use_df["Temp_C"].fillna(float(processed_df["Temp_C"].median()))

    # FIX: Fill LAI with disease+season median (not 0) for map rows
    def fill_lai_row(row):
        return get_lai_value(
            row["Disease"],
            row.get("season", season_from_month(int(row.get("month", 6)))),
            lai_medians,
            raw_value=row["LAI"] if "LAI" in row and not pd.isna(row["LAI"]) else None,
        )
    use_df["LAI"] = use_df.apply(fill_lai_row, axis=1)

    use_df["predicted_cases"] = np.maximum(0, reg.predict(use_df[feature_cols]))

    use_df["risk_from_predicted_cases"] = use_df.apply(
        lambda r: classify_from_predicted_cases(r["predicted_cases"], r["Disease"], thresholds),
        axis=1,
    )

    # FIX: hotspot_score uses the same preci that was fed to the regressor (historical)
    # This keeps the score consistent with the prediction.
    use_df["hotspot_score"] = use_df.apply(
        lambda r: hotspot_score(
            r["predicted_cases"], r["Disease"], thresholds,
            float(r.get("cases_lag1", 0)),
            float(r.get("cases_lag2", 0)),
            float(r.get("Temp_C",    30)),
            float(r.get("preci",      0)),   # historical dataset precipitation
            int(r.get("record_count", 1)),
        ),
        axis=1,
    )

    hs = use_df["hotspot_score"].apply(lambda x: hotspot_level_from_score(x))
    use_df["hotspot_level"] = [x[0] for x in hs]
    use_df["hotspot_color"] = [x[1] for x in hs]
    return use_df


# ---------------------------------------------------------------------------
# Map renderer
# ---------------------------------------------------------------------------

def draw_hotspot_map(map_df):
    m = folium.Map(location=[22.9, 78.9], zoom_start=5, tiles="OpenStreetMap")

    legend_html = """
    <div style="position:fixed;bottom:35px;left:35px;z-index:9999;
                background:rgba(20,20,20,0.85);color:#eee;
                padding:10px 14px;border:1px solid #444;border-radius:8px;font-size:13px;
                box-shadow:0 2px 10px rgba(0,0,0,0.5);">
      <b>Hotspot intensity</b><br>
      <span style="color:#00cc44;">■</span> Low (0–34)<br>
      <span style="color:#ffee00;">■</span> Moderate (35–59)<br>
      <span style="color:#ff7700;">■</span> High (60–79)<br>
      <span style="color:#cc0000;">■</span> Severe (80–100)<br>
      <hr style="margin:5px 0;border-color:#444">
      <small style="color:#aaa">Click a hotspot to see district details.<br>
      Map uses historical EpiClim climate data.</small>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if map_df.empty:
        return m

    # ── Heatmap layer (blobs only, no dots) ──────────────────────────────────
    heat_data = []
    for _, row in map_df.dropna(subset=["Latitude", "Longitude", "hotspot_score"]).iterrows():
        score = float(row["hotspot_score"])
        if score >= 10:
            heat_data.append([
                float(row["Latitude"]),
                float(row["Longitude"]),
                score / 100.0,
            ])

    if heat_data:
        HeatMap(
            heat_data,
            # radius=18 gives a visible blob; blur=10 keeps edges soft but
            # tight so adjacent districts stay visually separate (disintegrated
            # look from the reference image). Dark basemap makes colors pop.
            radius=18,
            blur=10,
            min_opacity=0.55,
            max_zoom=18,
            gradient={
                0.0:  "transparent",
                0.20: "#004400",   # very dark green edge
                0.35: "#00cc44",   # green
                0.55: "#ffee00",   # yellow
                0.75: "#ff7700",   # orange
                1.00: "#cc0000",   # red core
            },
        ).add_to(m)

    # ── Invisible click markers for popups (no visible dot) ──────────────────
    for _, row in map_df.iterrows():
        conf_label, _ = confidence_from_records(int(row.get("record_count", 1)))
        popup_html = f"""
        <div style="font-family:sans-serif;font-size:13px;min-width:240px">
        <b style="font-size:14px">{row['district']}, {row['state_ut']}</b><br>
        <span style="color:#888">{row['Disease']}</span><br><br>
        <b>Predicted cases (next recorded outbreak):</b> {row.get('predicted_cases', float('nan')):.1f}<br>
        <b>Hotspot score:</b> {row.get('hotspot_score', float('nan')):.1f}/100
        <span style="color:#888;font-size:11px"> (prototype)</span><br>
        <b>Hotspot level:</b> {row.get('hotspot_level', '')}<br>
        <b>Case-burden category:</b> {row.get('risk_from_predicted_cases', '')}<br>
        <hr style="margin:5px 0">
        <b>Records:</b> {int(row.get('record_count', 1))} ({conf_label} historical data support)<br>
        <b>Last cases:</b> {row.get('Cases', 'N/A')} on {str(row.get('date', ''))[:10]}<br>
        <b>Temp (historical):</b> {row.get('Temp_C', float('nan')):.1f} °C<br>
        <b>Precip (historical):</b> {row.get('preci', float('nan')):.1f} mm
        </div>
        """
        # Fully transparent circle — only exists so the user can click to get popup
        folium.CircleMarker(
            location=[float(row["Latitude"]), float(row["Longitude"])],
            radius=14,
            color="rgba(0,0,0,0)",
            fill=True,
            fill_color="rgba(0,0,0,0)",
            fill_opacity=0.0,
            popup=folium.Popup(popup_html, max_width=340),
        ).add_to(m)

    return m


# ---------------------------------------------------------------------------
# UI — start
# ---------------------------------------------------------------------------

st.title("🦠 CHORD — Next-Record Case-Burden Explorer")
st.caption(
    "Historical EpiClim outbreak-climate data · Open-Meteo 7-day forecast · district-level hotspot mapping. "
    "Only locations and diseases with actual historical records are shown."
)

processed_df = load_processed_data()
latest_df    = load_latest_records()
clf, reg, features, risk_thresholds, lai_medians, missing_files = load_models()

if processed_df is None or latest_df is None or clf is None or reg is None:
    st.error("Model files, processed data or latest-record file not found. Run train_model.py first.")
    st.code("python train_model.py\npython -m streamlit run app.py")
    st.stop()

states   = sorted(latest_df["state_ut"].dropna().unique().tolist())
diseases = sorted(latest_df["Disease"].dropna().unique().tolist())

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Prediction Controls")
    st.caption("Select a location and disease with actual historical records.")

    selected_state    = st.selectbox("State/UT", states)
    state_df          = latest_df[latest_df["state_ut"] == selected_state]   # groups with >= 2 records

    district_options  = sorted(state_df["district"].dropna().unique().tolist())
    selected_district = st.selectbox("District", district_options)
    district_df       = state_df[state_df["district"] == selected_district]

    disease_options   = sorted(district_df["Disease"].dropna().unique().tolist())
    selected_disease  = st.selectbox("Available disease records", disease_options)

    hist_match   = district_df[district_df["Disease"] == selected_disease].sort_values("date")
    # input row = latest record of the group (next record not in the data), as on the map
    latest_match = latest_df[(latest_df["state_ut"] == selected_state)
                             & (latest_df["district"] == selected_district)
                             & (latest_df["Disease"] == selected_disease)]
    record_count = int(latest_match.iloc[0]["record_count"]) if len(latest_match) else len(hist_match)
    conf_label, conf_score = confidence_from_records(record_count)
    st.metric("Historical records", record_count)
    st.caption(f"Historical data support: **{conf_label}**")

    with st.expander("All diseases in this district"):
        st.write(", ".join(disease_options))

    month = st.slider("Prediction scenario month", 1, 12, int(pd.Timestamp.now().month))
    current_month = int(pd.Timestamp.now().month)
    st.info(
        f"Season: {season_from_month(month)} | ISO week ≈ {iso_week_from_month(month)}"
    )

    latest = latest_match.iloc[0] if len(latest_match) else hist_match.iloc[-1]

    # FIX: validate coordinates before fetching live weather
    lat_ok = validate_coordinates(float(latest["Latitude"]), float(latest["Longitude"]))

    use_live_weather = st.toggle("Use Open-Meteo 7-day forecast (daily means)", value=True and lat_ok)

    # FIX: warn when selected month ≠ current month (live weather is for today, not the scenario month)
    if use_live_weather and month != current_month:
        st.warning(
            f"⚠️ Live weather is fetched for **today** (month {current_month}), "
            f"but your scenario month is **{month}**. "
            "The temperature and rainfall shown reflect current conditions, not a seasonal forecast. "
            "For a different-month scenario, turn off live weather and enter values manually."
        )

    if use_live_weather and not lat_ok:
        st.error(
            f"Coordinates for {selected_district} ({latest['Latitude']:.2f}, {latest['Longitude']:.2f}) "
            "appear invalid for India. Live weather disabled."
        )
        use_live_weather = False

    if use_live_weather:
        weather = fetch_open_meteo_weather(float(latest["Latitude"]), float(latest["Longitude"]))
    else:
        weather = {
            "current_temp": None, "current_precip": None, "humidity": None,
            "mean_daily_rainfall": None, "seven_day_avg_temp": None,
            "time": None, "source": "Historical dataset / scenario values", "ok": False,
        }

    default_temp     = weather["seven_day_avg_temp"] if weather["seven_day_avg_temp"] is not None else float(latest["Temp_C"])
    if pd.isna(default_temp):   # record-date temperature missing in EpiClim -> median, as on the map
        default_temp = float(processed_df["Temp_C"].median())
    default_rainfall = weather["mean_daily_rainfall"] if weather["mean_daily_rainfall"] is not None else float(latest["preci"])

    if use_live_weather and weather["ok"]:
        st.caption(f"Current temp: {weather['current_temp']} °C")
        st.caption(f"Current precip: {weather['current_precip']} mm (snapshot — often 0)")
        st.caption(f"Humidity: {weather['humidity']}%")
        st.caption(f"Mean daily rainfall, next 7 days: {default_rainfall:.2f} mm/day ← used by model")
        st.caption(f"7-day avg temperature: {default_temp:.2f} °C ← used by model")
    elif use_live_weather and not weather["ok"]:
        st.caption(f"Weather source: {weather['source']}")

    temp_c        = st.number_input("Temperature used for model (°C)",
                                    value=float(round(default_temp, 2)))
    rainfall_value = st.number_input("Daily precipitation used for model (mm/day)",
                                     value=float(round(default_rainfall, 2)),
                                     min_value=0.0)

    auto_case = st.toggle("Auto-fill case values from latest historical record", value=True)
    if auto_case:
        default_lag1   = float(max(0, latest.get("cases_lag1",  latest["Cases"])))
        default_lag2   = float(max(0, latest.get("cases_lag2",  default_lag1)))
        default_deaths = float(max(0, latest.get("deaths_lag1", 0)))
    else:
        d_cases      = processed_df[processed_df["Disease"] == selected_disease]["cases_lag1"].dropna()
        default_lag1 = float(d_cases.median()) if len(d_cases) else 25.0
        default_lag2 = max(0.0, default_lag1 * 0.8)
        default_deaths = 0.0

    cases_lag1  = st.number_input("Previous recorded cases",  min_value=0.0, value=float(round(default_lag1,   2)))
    cases_lag2  = st.number_input("Cases before that",        min_value=0.0, value=float(round(default_lag2,   2)))
    deaths_lag1 = st.number_input("Previous recorded deaths", min_value=0.0, value=float(round(default_deaths, 2)))

    predict_btn = st.button("Calculate Hotspot Score", type="primary")

# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)
c1.metric("Processed records", f"{len(processed_df):,}")
c2.metric("States/UTs",        processed_df["state_ut"].nunique())
c3.metric("Districts",         processed_df["district"].nunique())
c4.metric("Diseases",          processed_df["Disease"].nunique())

st.divider()

left, right = st.columns([1.6, 1])

# ---------------------------------------------------------------------------
# Right panel — prediction card for selected district
# ---------------------------------------------------------------------------

with right:
    st.subheader("Selected district prediction")
    st.write(f"**State:** {selected_state}")
    st.write(f"**District:** {selected_district}")
    st.write(f"**Disease:** {selected_disease}")
    st.write(f"**Weather source:** {weather['source']}")
    if weather.get("time"):
        st.write(f"**Weather time:** {weather['time']}")

    input_row = make_input_row(
        latest, temp_c, rainfall_value, month,
        cases_lag1, cases_lag2, deaths_lag1,
        lai_medians, selected_disease,
    )

    predicted_cases = predict_cases(reg, input_row)
    risk            = classify_from_predicted_cases(predicted_cases, selected_disease, risk_thresholds)

    hscore          = hotspot_score(
        predicted_cases, selected_disease, risk_thresholds,
        cases_lag1, cases_lag2,
        temp_c, rainfall_value,
        record_count,
    )
    h_label, h_color = hotspot_level_from_score(hscore)
    risk_color        = RISK_COLORS.get(risk, "blue")
    t                 = threshold_for_disease(selected_disease, risk_thresholds)

    mc1, mc2 = st.columns(2)
    mc1.metric("Predicted cases (next record)", f"{predicted_cases:.1f}")
    mc2.metric("Hotspot score",                   f"{hscore:.1f}/100")
    mc3, mc4 = st.columns(2)
    mc3.markdown(
        f"**Case-burden category:** <span style='color:{risk_color};font-weight:700'>{risk}</span>",
        unsafe_allow_html=True,
    )
    mc4.markdown(
        f"**Hotspot level:** <span style='color:{h_color};font-weight:700'>{h_label}</span>",
        unsafe_allow_html=True,
    )

    st.info(
        f"**{selected_disease}** thresholds (data-derived, not official cutoffs): "
        f"Low ≤ {t['q50']:.0f} · Medium ≤ {t['q80']:.0f} · High > {t['q80']:.0f} predicted cases."
    )

    if hscore >= 80:
        st.error("Severe hotspot score — highest relative priority in this prototype ranking; not a validated outbreak alert.")
    elif hscore >= 60:
        st.warning("High hotspot score — relatively high priority in this prototype ranking.")
    elif hscore >= 35:
        st.info("Moderate hotspot score — intermediate relative priority in this prototype ranking.")
    else:
        st.success("Low hotspot score — lower relative priority in this prototype ranking.")

    with st.expander("How the hotspot score is calculated"):
        st.markdown("""
**Hotspot score (0–100) — prototype decision-support index, not an official public-health metric.**

| Component | Weight | What it measures |
|---|---|---|
| Predicted case intensity | 50% | Predicted cases ÷ disease-specific q80 threshold |
| Recent case trend | 25% | Ratio of lag-1 to lag-2 cases (rising = higher score) |
| Climate signal | 15% | 7 × daily precipitation (capped at 80 mm) + temperature suitability (18–36 °C range) |
| Historical data support | 10% | Number of historical records for this district-disease pair |

**Climate thresholds are heuristic:**
- 80 mm rainfall cap is based on the typical heavy-monsoon threshold referenced in NCDC India guidelines for vector-borne disease risk. It is illustrative, not derived from this dataset.
- 18 °C lower temperature bound approximates the minimum for Aedes/Anopheles mosquito activity.

These weights were set by design, not statistical optimisation. The score should be interpreted as a relative prioritisation indicator, not as a precise probability.
        """)

# ---------------------------------------------------------------------------
# Left panel — map
# ---------------------------------------------------------------------------

with left:
    st.subheader("India hotspot map (prototype relative score)")
    st.caption(
        "Heatmap uses predicted case intensity, recent trend, historical climate data, and historical data support. "
        "All map predictions use historical EpiClim climate values — live weather applies to the sidebar card only."
    )

    mf1, mf2, mf3 = st.columns(3)
    with mf1:
        map_state = st.selectbox("Map state filter", ["All states"] + states, index=0)

    map_disease_options = diseases if map_state == "All states" else sorted(
        latest_df[latest_df["state_ut"] == map_state]["Disease"].dropna().unique().tolist()
    )
    with mf2:
        map_disease = st.selectbox("Map disease filter", ["All diseases"] + map_disease_options, index=0)
    with mf3:
        high_only = st.toggle("High/severe only", value=False)

    map_df = latest_rows_for_map(latest_df, map_disease, map_state)
    map_df = add_predictions_to_map_df(map_df, reg, risk_thresholds, lai_medians)

    if high_only and not map_df.empty:
        map_df = map_df[map_df["hotspot_score"] >= 60]

    st.caption(
        f"Showing {len(map_df):,} district-disease records. "
        "Map uses historical climate data — not live weather."
    )
    st_folium(draw_hotspot_map(map_df), width=None, height=590)

st.divider()

# ---------------------------------------------------------------------------
# Top hotspot table
# ---------------------------------------------------------------------------

if not map_df.empty:
    st.subheader("Top hotspot districts")
    top_cols    = ["state_ut", "district", "Disease", "predicted_cases",
                   "hotspot_score", "hotspot_level", "risk_from_predicted_cases", "record_count"]
    top_hotspots = (
        map_df.sort_values("hotspot_score", ascending=False)[top_cols]
        .head(15)
        .copy()
    )
    top_hotspots[["predicted_cases", "hotspot_score"]] = top_hotspots[["predicted_cases", "hotspot_score"]].round(1)
    top_hotspots.columns = ["State/UT", "District", "Disease", "Predicted Cases",
                             "Hotspot Score", "Hotspot Level", "Case-burden category", "Records"]
    st.dataframe(top_hotspots, width="stretch", hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

ch1, ch2 = st.columns(2)

with ch1:
    st.subheader("Disease case trend — selected district")
    # modelling rows of the group (records with an earlier and a later record) plus its latest record
    trend_df = pd.concat([
        processed_df[(processed_df["state_ut"] == selected_state)
                     & (processed_df["district"] == selected_district)
                     & (processed_df["Disease"] == selected_disease)],
        latest_match,
    ], ignore_index=True).sort_values("date")
    if not trend_df.empty:
        fig = px.line(
            trend_df, x="date", y="Cases", markers=True,
            title=f"{selected_disease} in {selected_district}",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Records that have an earlier record in the same district-disease group (the first record of a group is not shown).")
    else:
        st.info("No trend data available.")

with ch2:
    st.subheader("Case-burden category distribution (processed data)")
    dist = processed_df["risk_level_next"].value_counts().reset_index()
    dist.columns = ["Case-burden category", "Count"]
    fig = px.bar(dist, x="Case-burden category", y="Count",
                 title="Low / Medium / High labels in EpiClim dataset")
    st.plotly_chart(fig, width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

st.subheader("Model feature importance")
if os.path.exists(FEATURE_IMPORTANCE_PATH):
    fi  = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(20)
    fi["feature"] = fi["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    fig = px.bar(
        fi.sort_values("importance"), x="importance", y="feature",
        orientation="h", title="Top 20 classifier features",
    )
    fig.update_yaxes(dtick=1, automargin=True)   # show every feature label
    fig.update_layout(height=650)
    st.plotly_chart(fig, width="stretch")
else:
    st.info("Feature importance file not found. Run train_model.py again.")

st.divider()

# ---------------------------------------------------------------------------
# Methodology & limitations
# ---------------------------------------------------------------------------

with st.expander("Methodology, limitations, and important disclaimers"):
    st.markdown("""
**How this system works**

EpiClim historical outbreak records → feature engineering → ML model (RandomForestRegressor) →
predicted next-outbreak case count → disease-specific percentile thresholds → hotspot score → map.

**What 'predicted cases' means**

The model predicts `cases_next`, which is the **next recorded entry** for that district-disease pair
in the EpiClim dataset — not necessarily the next calendar week or month. Reported case counts reflect
surveillance records, not continuous monitoring. Interpret predictions as scenario estimates.

**Precipitation**

Current precipitation (Open-Meteo `current.precipitation`) is often 0 because it only reflects
whether it is raining at that exact moment. This version uses the **mean daily rainfall of the next 7 days**
(Open-Meteo `daily.precipitation_sum`, averaged) for the sidebar prediction, which keeps the unit
and daily scale of the training feature `preci`. The map uses the precipitation recorded with each
group's latest EpiClim record. The hotspot score converts daily precipitation to a 7-day equivalent
(7 × daily, capped at 80 mm). The map and the prediction card both start from the latest record of the
district-disease group, whose next record is not in the data.

**Live weather and scenario month mismatch**

Open-Meteo provides today's weather. If the scenario month differs from the current month,
live weather values may not match the seasonal conditions you are modelling. Use manual
input for non-current-month scenarios.

**Historical data support**

EpiClim contains reported outbreak records, not complete district-week surveillance. Many districts
have very few records, which limits model generalisation. Historical data support labels (Low/Medium/High) reflect
record count only; they are not a statistical confidence measure.

**Model performance caveat**

Metrics in `outputs/classification_report.txt` and `regression_metrics.txt` reflect
in-distribution performance on the EpiClim test split. The model is used at inference
with Open-Meteo weather — an out-of-distribution input domain. Treat performance metrics
as approximate indicators only.

**Not a medical or public-health alert system**

This is a prototype decision-support dashboard for academic research purposes.
It does not replace official surveillance, medical diagnosis, or government response systems.
Hotspot scores and case-burden categories are prototype indicators — not validated clinical or
epidemiological alerts.
    """)
