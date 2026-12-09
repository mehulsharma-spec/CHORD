import os
import pandas as pd

DATA_PATH = "data/Final_data.csv"
OUTPUT_PATH = "outputs/epiclim_district_list.csv"

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

state_col = "state_ut" if "state_ut" in df.columns else "state"
district_col = "district"

df[state_col] = df[state_col].astype(str).str.strip()
df[district_col] = df[district_col].astype(str).str.strip()

district_table = (
    df[[state_col, district_col]]
    .drop_duplicates()
    .sort_values([state_col, district_col])
)

print("Total states/UTs:", df[state_col].nunique())
print("Total districts:", df[district_col].nunique())
print(district_table.to_string(index=False))

district_table.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved district list to {OUTPUT_PATH}")
