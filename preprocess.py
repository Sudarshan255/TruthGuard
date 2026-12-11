
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path("dataset/raw")
OUTPUT_DIR = Path("dataset/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

LIAR_COLUMNS = [
    "id", "label", "statement", "subject", "speaker",
    "speaker_job_title", "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_fire_counts", "context"
]

# ==========================================
# 2. LOAD ISOT DATASET
# ==========================================

print("\nLoading ISOT dataset...")

fake_path = BASE_DIR / "isot" / "Fake.csv"
true_path = BASE_DIR / "isot" / "True.csv"

fake = pd.read_csv(fake_path)
true = pd.read_csv(true_path)

fake["label"] = 0
fake["original_label"] = "fake"

true["label"] = 1
true["original_label"] = "true"

isot = pd.concat(
    [fake, true],
    ignore_index=True
)

print("\nISOT RAW DATA DIAGNOSTICS")

print("Fake records:", len(fake))
print("Real records:", len(true))
print("Combined records:", len(isot))

print("Missing titles:", isot["title"].isna().sum())
print("Missing text:", isot["text"].isna().sum())
isot["source"] = "ISOT"

isot["text"] = (
    isot["title"].fillna("").astype(str)
    + " "
    + isot["text"].fillna("").astype(str)
)

isot = isot[["text", "label", "source"]]

isot = isot.dropna(subset=["text"])
isot = isot[isot["text"].str.strip() != ""]

print("ISOT records after cleaning:", len(isot))

# ==========================================
# 3. LOAD LIAR DATASET
# ==========================================

print("\nLoading LIAR dataset...")

liar_dir = BASE_DIR / "liar"

def load_liar(filename):

    path = liar_dir / filename

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=LIAR_COLUMNS
    )

    return df


liar_train = load_liar("train.tsv")
liar_valid = load_liar("valid.tsv")
liar_test = load_liar("test.tsv")

liar = pd.concat(
    [liar_train, liar_valid, liar_test],
    ignore_index=True
)

print("Original LIAR records:", len(liar))

# ==========================================
# 4. LIAR LABEL CONVERSION
# ==========================================

print("\nConverting LIAR labels...")

fake_labels = [
    "pants-fire",
    "false",
    "barely-true"
]

real_labels = [
    "mostly-true",
    "true"
]

liar["original_label"] = liar["label"].str.lower().str.strip()

def convert_label(label):

    if label in fake_labels:
        return 0

    elif label in real_labels:
        return 1

    else:
        return np.nan


liar["label"] = liar["original_label"].apply(convert_label)

# Remove half-true and unknown labels
liar = liar.dropna(subset=["label"])

liar["label"] = liar["label"].astype(int)

# Use statement text only
liar["text"] = liar["statement"].fillna("").astype(str)

liar["source"] = "LIAR"

liar = liar[["text", "label", "source"]]

liar = liar[liar["text"].str.strip() != ""]

print("Processed LIAR records:", len(liar))

# ==========================================
# 5. CREATE ISOT TRAIN / VALIDATION / TEST
# ==========================================

print("\nSplitting ISOT dataset...")

isot_train, isot_temp = train_test_split(
    isot,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=isot["label"]
)

isot_val, isot_test = train_test_split(
    isot_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=isot_temp["label"]
)

# ==========================================
# 6. PRESERVE OFFICIAL LIAR SPLITS
# ==========================================

print("\nPreparing LIAR splits...")

def prepare_liar_split(df):

    df = df.copy()

    df["original_label"] = (
        df["label"].str.lower().str.strip()
    )

    df["label"] = df["original_label"].apply(convert_label)

    df = df.dropna(subset=["label"])

    df["label"] = df["label"].astype(int)

    df["text"] = df["statement"].fillna("").astype(str)

    df["source"] = "LIAR"

    return df[["text", "label", "source"]]


liar_train_processed = prepare_liar_split(liar_train)
liar_val_processed = prepare_liar_split(liar_valid)
liar_test_processed = prepare_liar_split(liar_test)

# ==========================================
# 7. COMBINE DATASETS
# ==========================================

train_df = pd.concat(
    [isot_train, liar_train_processed],
    ignore_index=True
)

val_df = pd.concat(
    [isot_val, liar_val_processed],
    ignore_index=True
)

test_df = pd.concat(
    [isot_test, liar_test_processed],
    ignore_index=True
)

# ==========================================
# 8. SHUFFLE DATASETS
# ==========================================

train_df = train_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

val_df = val_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# ==========================================
# 9. SAVE PROCESSED DATASETS
# ==========================================

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# ==========================================
# 10. DISPLAY DATASET INFORMATION
# ==========================================

def show_report(name, df):

    print(f"\n========== {name} ==========")

    print("Total records:", len(df))

    print("\nSource distribution:")
    print(df["source"].value_counts())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nSource-wise labels:")
    print(pd.crosstab(df["source"], df["label"]))


show_report("TRAINING DATA", train_df)
show_report("VALIDATION DATA", val_df)
show_report("TEST DATA", test_df)

print("\n================================")
print("PREPROCESSING COMPLETED!")
print("Files saved in:", OUTPUT_DIR)
print("================================")
