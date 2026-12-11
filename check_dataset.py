
import pandas as pd

from pathlib import Path

data_dir = Path("dataset/processed")

files = {
    "Train": "train.csv",
    "Validation": "validation.csv",
    "Test": "test.csv"
}

datasets = {}

for name, filename in files.items():

    df = pd.read_csv(data_dir / filename)
    datasets[name] = df

    print(f"\n========== {name.upper()} ==========")

    print("Total records:", len(df))

    print("\nSource distribution:")
    print(df["source"].value_counts())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nSource-wise labels:")
    print(pd.crosstab(df["source"], df["label"]))


# Check duplicate text across splits

print("\n========== DUPLICATE CHECK ==========")

for name, df in datasets.items():

    df["text_hash"] = (
        df["text"].fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    print(
        name,
        "duplicate records:",
        df["text_hash"].duplicated().sum()
    )

train_texts = set(datasets["Train"]["text_hash"])
val_texts = set(datasets["Validation"]["text_hash"])
test_texts = set(datasets["Test"]["text_hash"])

print("\nTrain-validation overlap:", len(train_texts & val_texts))
print("Train-test overlap:", len(train_texts & test_texts))
print("Validation-test overlap:", len(val_texts & test_texts))

print("\nDIAGNOSTICS COMPLETED!")
