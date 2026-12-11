
import pandas as pd
from pathlib import Path

data_dir = Path("dataset/processed")

for filename in ["train.csv", "validation.csv", "test.csv"]:

    df = pd.read_csv(data_dir / filename)

    print(f"\n{filename}")
    print("Total records:", len(df))
    print("ISOT:", (df["source"] == "ISOT").sum())
    print("LIAR:", (df["source"] == "LIAR").sum())
    print("Fake:", (df["label"] == 0).sum())
    print("Real:", (df["label"] == 1).sum())
