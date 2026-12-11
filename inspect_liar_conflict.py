import pandas as pd
from pathlib import Path

LIAR_COLUMNS = [
    "id", "label", "statement", "subject", "speaker",
    "speaker_job_title", "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_fire_counts", "context"
]

liar_dir = Path("dataset/raw/liar")

target = "on support for gay marriage."

files = ["train.tsv", "valid.tsv", "test.tsv"]

for filename in files:

    df = pd.read_csv(
        liar_dir / filename,
        sep="\t",
        header=None,
        names=LIAR_COLUMNS
    )

    df["normalized"] = (
        df["statement"]
        .fillna("")
        .str.lower()
        .str.strip()
    )

    matches = df[df["normalized"] == target]

    if not matches.empty:

        print("\n==========", filename, "==========")

        print(
            matches[
                [
                    "id",
                    "label",
                    "statement",
                    "speaker",
                    "subject",
                    "context"
                ]
            ].to_string(index=False)
        )

print("\nINVESTIGATION COMPLETED!")