import joblib
import pandas as pd

classifier = joblib.load("models/outbreak_risk_classifier.pkl")
regressor = joblib.load("models/cases_regressor.pkl")

sample = pd.DataFrame([{
    "state_ut": "Uttar Pradesh",
    "district": "Lucknow",
    "Disease": "Malaria",
    "Latitude": 26.8467,
    "Longitude": 80.9462,
    "preci": 12.5,
    "LAI": 1.8,
    "Temp_C": 31.2,
    "month": 7,
    "week_number": 29,
    "season": "Monsoon",
    "cases_lag1": 25,
    "cases_lag2": 18,
    "cases_roll2": 21.5,
    "cases_roll4": 19.0,
    "deaths_lag1": 0,
}])

risk = classifier.predict(sample)[0]
cases = max(0, regressor.predict(sample)[0])

print("Predicted next recorded cases:", round(cases, 2))
print("Predicted case-burden category (classifier):", risk)
