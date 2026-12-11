
import pandas as pd
from pathlib import Path

# Dataset directory
DATASET_DIR = Path("dataset/raw")


def inspect_isot():
    print("\n========== ISOT DATASET ==========")

    files = list(DATASET_DIR.rglob("*.csv"))

    for file in files:
        if file.name.lower() not in ["true.csv", "fake.csv"]:
            continue

        print(f"\nFile: {file}")
        
        df = pd.read_csv(file)

        print("Shape:", df.shape)
        print("\nColumns:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nSample records:")
        print(df.head(2))


def inspect_liar():
    print("\n========== LIAR DATASET ==========")

    liar_files = list(DATASET_DIR.rglob("*.tsv"))

    columns = [
        "id",
        "label",
        "statement",
        "subject",
        "speaker",
        "speaker_job_title",
        "state_info",
        "party_affiliation",
        "barely_true_counts",
        "false_counts",
        "half_true_counts",
        "mostly_true_counts",
        "pants_fire_counts",
        "context"
    ]

    for file in liar_files:
        print(f"\nFile: {file}")

        df = pd.read_csv(
            file,
            sep="\t",
            header=None,
            names=columns
        )

        print("Shape:", df.shape)
        print("\nColumns:")
        print(df.columns.tolist())

        print("\nLabel distribution:")
        print(df["label"].value_counts())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nSample records:")
        print(df[["label", "statement"]].head(3))


if __name__ == "__main__":
    if not DATASET_DIR.exists():
        print("Dataset directory not found:", DATASET_DIR)
    else:
        inspect_isot()
        inspect_liar()
