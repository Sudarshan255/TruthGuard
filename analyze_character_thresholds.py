
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

REPORT_DIR = Path("reports")

INPUT_PATH = (
    REPORT_DIR / "character_lr_candidate_predictions.csv"
)

OUTPUT_PATH = (
    REPORT_DIR / "character_lr_threshold_analysis.csv"
)

print("\nLoading candidate predictions...")

df = pd.read_csv(INPUT_PATH)

results = []

thresholds = np.arange(0.30, 0.71, 0.05)

for source in ["LIAR", "ISOT"]:

    source_df = df[df["source"] == source].copy()

    if source_df.empty:
        continue

    y_true = source_df["actual_label"].astype(int)

    probabilities = source_df["real_probability"]

    print("\n" + "=" * 65)
    print(f"{source} THRESHOLD ANALYSIS")
    print("=" * 65)

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = {
            "source": source,
            "threshold": round(float(threshold), 2),
            "accuracy": accuracy_score(
                y_true, predictions
            ),
            "precision": precision_score(
                y_true, predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_true, predictions,
                zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_true, predictions
            )
        }

        results.append(metrics)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Real Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1_score']:.4f} | "
            f"Balanced Accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 65)
print("BEST THRESHOLDS BY SOURCE")
print("=" * 65)

for source in ["LIAR", "ISOT"]:

    source_results = results_df[
        results_df["source"] == source
    ]

    if source_results.empty:
        continue

    best = source_results.loc[
        source_results["balanced_accuracy"].idxmax()
    ]

    print(f"\n{source}")
    print(best.to_string())

print("\nResults saved:", OUTPUT_PATH)
print("\nTHRESHOLD ANALYSIS COMPLETED!")
