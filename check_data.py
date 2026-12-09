import pandas as pd

DATA_PATH = "data/Final_data.csv"

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("Columns:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nInfo:")
print(df.info())
