
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

INPUT = Path(
    "reports/character_lr_candidate_predictions.csv"
)

OUTPUT = Path(
    "reports/character_lr_uncertainty_analysis.csv"
)

df = pd.read_csv(INPUT)

# Candidate lower and upper probability thresholds
bands = [
    (0.30, 0.70),
    (0.35, 0.65),
    (0.35, 0.70),
    (0.40, 0.60),
    (0.30, 0.65)
]

results = []

for source in ["LIAR", "ISOT"]:

    source_df = df[df["source"] == source].copy()

    if source_df.empty:
        continue

    y = source_df["actual_label"].astype(int)
    p = source_df["real_probability"]

    print("\n" + "=" * 65)
    print(source, "UNCERTAINTY ANALYSIS")
    print("=" * 65)

    for lower, upper in bands:

        predictions = pd.Series(
            -1,
            index=source_df.index
        )

        # -1 = Uncertain
        #  0 = Likely Fake
        #  1 = Likely Real

        predictions[p <= lower] = 0
        predictions[p >= upper] = 1

        decided = predictions != -1

        coverage = decided.mean()
        uncertain_rate = 1 - coverage

        if decided.sum() > 0:

            actual_decided = y[decided]
            predicted_decided = predictions[decided]

            decided_accuracy = accuracy_score(
                actual_decided,
                predicted_decided
            )

            decided_balanced_accuracy = (
                balanced_accuracy_score(
                    actual_decided,
                    predicted_decided
                )
                if actual_decided.nunique() == 2
                else None
            )

            real_precision = precision_score(
                actual_decided,
                predicted_decided,
                zero_division=0
            )

            real_recall = recall_score(
                actual_decided,
                predicted_decided,
                zero_division=0
            )

            real_f1 = f1_score(
                actual_decided,
                predicted_decided,
                zero_division=0
            )

        else:
            decided_accuracy = None
            decided_balanced_accuracy = None
            real_precision = None
            real_recall = None
            real_f1 = None

        result = {
            "source": source,
            "lower_threshold": lower,
            "upper_threshold": upper,
            "total_records": len(source_df),
            "decided_records": int(decided.sum()),
            "uncertain_records": int((~decided).sum()),
            "coverage": coverage,
            "uncertain_rate": uncertain_rate,
            "decided_accuracy": decided_accuracy,
            "decided_balanced_accuracy":
                decided_balanced_accuracy,
            "real_precision": real_precision,
            "real_recall": real_recall,
            "real_f1": real_f1
        }

        results.append(result)

        print(
            f"\nBand: {lower:.2f} - {upper:.2f}"
        )

        print(
            f"Coverage: {coverage:.2%} | "
            f"Uncertain: {uncertain_rate:.2%}"
        )

        print(
            "Accuracy among decided:",
            f"{decided_accuracy:.4f}"
            if decided_accuracy is not None
            else "N/A"
        )

        print(
            "Balanced accuracy among decided:",
            f"{decided_balanced_accuracy:.4f}"
            if decided_balanced_accuracy is not None
            else "N/A"
        )

        print(
            "Real precision:",
            f"{real_precision:.4f}"
        )

        print(
            "Real recall:",
            f"{real_recall:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT,
    index=False
)

print("\nResults saved:", OUTPUT)
print("\nUNCERTAINTY ANALYSIS COMPLETED!")
