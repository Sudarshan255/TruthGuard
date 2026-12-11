
import pandas as pd
import json
import shutil

from pathlib import Path
from datetime import datetime

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = Path("dataset/processed")

FILES = {
    "Train": "train.csv",
    "Validation": "validation.csv",
    "Test": "test.csv"
}

# Test examples get priority over validation and training.
PRIORITY = {
    "Test": 0,
    "Validation": 1,
    "Train": 2
}

# ==========================================
# 2. CHECK INPUT FILES
# ==========================================

for filename in FILES.values():
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

print("\nTRUTHGUARD DATASET CLEANING")
print("=" * 45)

# ==========================================
# 3. CREATE AUTOMATIC BACKUP
# ==========================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

BACKUP_DIR = DATA_DIR / "backups" / timestamp
BACKUP_DIR.mkdir(parents=True, exist_ok=False)

for filename in FILES.values():
    shutil.copy2(
        DATA_DIR / filename,
        BACKUP_DIR / filename
    )

print("\nBackup created:")
print(BACKUP_DIR)

# ==========================================
# 4. LOAD DATASETS
# ==========================================

frames = []

for split, filename in FILES.items():

    df = pd.read_csv(DATA_DIR / filename)

    required = {"text", "label", "source"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{filename} is missing columns: "
            f"{required - set(df.columns)}"
        )

    df["split"] = split
    df["_original_row"] = range(len(df))

    frames.append(df)

combined = pd.concat(
    frames,
    ignore_index=True
)

print("\nOriginal records:", len(combined))

# ==========================================
# 5. NORMALIZE TEXT
# ==========================================

combined["normalized_text"] = (
    combined["text"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# ==========================================
# 6. REMOVE EMPTY TEXT
# ==========================================

empty_mask = combined["normalized_text"] == ""

removed_empty = combined[empty_mask].copy()
removed_empty["removal_reason"] = "empty_text"
removed_empty["kept_split"] = ""

valid = combined[~empty_mask].copy()

# ==========================================
# 7. REMOVE CONFLICTING LABEL GROUPS
# ==========================================

label_counts = (
    valid.groupby("normalized_text")["label"]
    .nunique()
)

conflict_texts = set(
    label_counts[label_counts > 1].index
)

conflicts = valid[
    valid["normalized_text"].isin(conflict_texts)
].copy()

conflicts["removal_reason"] = "conflicting_labels"
conflicts["kept_split"] = ""

valid = valid[
    ~valid["normalized_text"].isin(conflict_texts)
].copy()

print("Conflicting text groups:", len(conflict_texts))
print("Records removed for label conflicts:", len(conflicts))

# ==========================================
# 8. REMOVE EXACT DUPLICATES
# ==========================================

valid["_priority"] = valid["split"].map(PRIORITY)

# Sort by split priority, then original row order.
valid = valid.sort_values(
    ["_priority", "_original_row"],
    ascending=[True, True]
)

duplicate_groups = valid[
    valid.duplicated(
        subset=["normalized_text"],
        keep=False
    )
].groupby("normalized_text")

removed_duplicates = []

for text_value, group in duplicate_groups:

    if len(group) <= 1:
        continue

    # First row is retained according to priority.
    keep_index = group.index[0]
    keep_split = valid.loc[keep_index, "split"]

    for index, row in group.iloc[1:].iterrows():

        record = row.copy()

        if row["split"] == keep_split:
            reason = "duplicate_within_split"
        else:
            reason = "cross_split_overlap"

        record["removal_reason"] = reason
        record["kept_split"] = keep_split

        removed_duplicates.append(record)

if removed_duplicates:

    removed_duplicates = pd.DataFrame(removed_duplicates)

else:

    removed_duplicates = pd.DataFrame(
        columns=list(valid.columns)
        + ["removal_reason", "kept_split"]
    )

# Retain only the selected unique rows.
cleaned = valid.drop_duplicates(
    subset=["normalized_text"],
    keep="first"
).copy()

# Restore original row order within each split.
cleaned = cleaned.sort_values(
    ["split", "_original_row"]
)

# ==========================================
# 9. PREPARE REMOVAL REPORT
# ==========================================

reports = [
    removed_empty,
    conflicts,
    removed_duplicates
]

report_frames = [
    frame for frame in reports if len(frame) > 0
]

if report_frames:
    removal_report = pd.concat(
        report_frames,
        ignore_index=True
    )
else:
    removal_report = pd.DataFrame()

# ==========================================
# 10. SAVE CLEANED DATASETS
# ==========================================

for split, filename in FILES.items():

    split_df = cleaned[
        cleaned["split"] == split
    ].copy()

    split_df = split_df.drop(
        columns=[
            "split",
            "normalized_text",
            "_original_row",
            "_priority"
        ],
        errors="ignore"
    )

    split_df.to_csv(
        DATA_DIR / filename,
        index=False
    )

    print(f"{split} records: {len(split_df)}")

# ==========================================
# 11. SAVE REMOVAL REPORT
# ==========================================

if len(removal_report) > 0:

    removal_report.to_csv(
        DATA_DIR / "cleaning_removal_report.csv",
        index=False
    )

# ==========================================
# 12. VERIFY CLEANED DATA
# ==========================================

print("\n========== FINAL VERIFICATION ==========")

verification_frames = []

for split, filename in FILES.items():

    df = pd.read_csv(DATA_DIR / filename)

    df["split"] = split

    df["normalized_text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    verification_frames.append(df)

verified = pd.concat(
    verification_frames,
    ignore_index=True
)

duplicate_count = verified.duplicated(
    subset=["normalized_text"],
    keep=False
).sum()

print("Final total records:", len(verified))
print("Remaining duplicate records:", duplicate_count)

print("\nFinal split sizes:")
print(verified["split"].value_counts())

print("\nSource distribution:")
print(pd.crosstab(verified["split"], verified["source"]))

summary = {
    "original_records": int(len(combined)),
    "final_records": int(len(verified)),
    "conflicting_groups_removed": int(len(conflict_texts)),
    "conflicting_records_removed": int(len(conflicts)),
    "empty_records_removed": int(len(removed_empty)),
    "duplicate_records_removed": int(len(removed_duplicates)),
    "remaining_duplicate_records": int(duplicate_count),
    "backup_directory": str(BACKUP_DIR)
}

with open(
    DATA_DIR / "cleaning_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\nCLEANING SUMMARY")
print(json.dumps(summary, indent=4))

if duplicate_count == 0:
    print("\nSUCCESS: No exact-text duplicates remain!")
else:
    print("\nWARNING: Duplicates still remain. Investigate before training.")

print("\nDATASET CLEANING COMPLETED!")
