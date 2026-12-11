
import pandas as pd
from pathlib import Path

data_dir = Path("dataset/processed")

files = {
    "Train": "train.csv",
    "Validation": "validation.csv",
    "Test": "test.csv"
}

frames = []

for split, filename in files.items():

    df = pd.read_csv(data_dir / filename)

    df["split"] = split

    # Normalize text for duplicate comparison
    df["normalized_text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    frames.append(df)

combined = pd.concat(frames, ignore_index=True)

# Ignore empty text
combined = combined[
    combined["normalized_text"] != ""
]

# Find all repeated text groups
duplicates = combined[
    combined.duplicated(
        subset=["normalized_text"],
        keep=False
    )
].sort_values("normalized_text")

print("\n========== DUPLICATE INVESTIGATION ==========")

print("Total records:", len(combined))
print("Records involved in duplicates:", len(duplicates))

# Check conflicting labels
label_conflicts = (
    duplicates.groupby("normalized_text")["label"]
    .nunique()
)

conflicts = label_conflicts[label_conflicts > 1]

print("\nDuplicate groups with conflicting labels:", len(conflicts))

# Check duplicates across splits
print("\nDuplicate distribution by split:")
print(duplicates["split"].value_counts())

print("\nDuplicate distribution by source:")
print(duplicates["source"].value_counts())

# Display sample duplicate records
print("\n========== SAMPLE DUPLICATES ==========")

if len(duplicates) > 0:

    print(
        duplicates[
            ["split", "source", "label", "normalized_text"]
        ].head(15).to_string(index=False)
    )

# Save investigation results
duplicates.to_csv(
    data_dir / "duplicate_records_report.csv",
    index=False
)

print("\nReport saved: duplicate_records_report.csv")
print("\nINVESTIGATION COMPLETED!")

print("\n========== CONFLICTING LABEL INVESTIGATION ==========")

if len(conflicts) > 0:

    for text_value in conflicts.index:

        group = duplicates[
            duplicates["normalized_text"] == text_value
        ]

        print("\nConflicting article:")
        print("Sources:", group["source"].tolist())
        print("Splits:", group["split"].tolist())
        print("Labels:", group["label"].tolist())

        print("\nArticle text:")
        print(text_value[:1000])

else:
    print("No conflicting labels found.")
