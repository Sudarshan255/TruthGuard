
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve

INPUT = Path(
    "reports/character_lr_candidate_predictions.csv"
)

REPORT_DIR = Path("reports")

METRICS_OUTPUT = (
    REPORT_DIR / "character_lr_calibration_metrics.csv"
)

BINS_OUTPUT = (
    REPORT_DIR / "character_lr_calibration_bins.csv"
)

df = pd.read_csv(INPUT)

metrics_results = []
bin_results = []

print("\nPROBABILITY CALIBRATION ANALYSIS")

for source in ["LIAR", "ISOT"]:

    source_df = df[df["source"] == source].copy()

    y = source_df["actual_label"].astype(int).to_numpy()
    p = source_df["real_probability"].to_numpy()

    p = np.clip(p, 1e-15, 1 - 1e-15)

    brier = brier_score_loss(y, p)

    loss = log_loss(
        y,
        np.column_stack([1 - p, p]),
        labels=[0, 1]
    )

    observed, predicted = calibration_curve(
        y,
        p,
        n_bins=10,
        strategy="quantile"
    )

    # Calculate ECE using the same quantile-bin boundaries
    bin_edges = np.unique(
        np.quantile(p, np.linspace(0, 1, 11))
    )

    ece = 0.0

    print("\n" + "=" * 60)
    print(source, "CALIBRATION")
    print("=" * 60)

    print("Records:", len(y))
    print(f"Brier score: {brier:.5f}")
    print(f"Log loss: {loss:.5f}")

    for i in range(len(bin_edges) - 1):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == len(bin_edges) - 2:
            mask = (p >= lower) & (p <= upper)
        else:
            mask = (p >= lower) & (p < upper)

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(p[mask].mean())
        actual_frequency = float(y[mask].mean())

        ece += (
            count / len(y)
        ) * abs(
            mean_probability - actual_frequency
        )

        bin_results.append({
            "source": source,
            "bin": i + 1,
            "records": count,
            "mean_predicted_probability": mean_probability,
            "observed_real_frequency": actual_frequency
        })

        print(
            f"Bin {i + 1}: "
            f"Count={count} | "
            f"Predicted={mean_probability:.3f} | "
            f"Observed={actual_frequency:.3f}"
        )

    metrics_results.append({
        "source": source,
        "records": len(y),
        "brier_score": brier,
        "log_loss": loss,
        "ece": ece
    })

    print(f"\nExpected Calibration Error: {ece:.5f}")

pd.DataFrame(metrics_results).to_csv(
    METRICS_OUTPUT,
    index=False
)

pd.DataFrame(bin_results).to_csv(
    BINS_OUTPUT,
    index=False
)

print("\nMetrics saved:", METRICS_OUTPUT)
print("Calibration bins saved:", BINS_OUTPUT)

print("\nCALIBRATION ANALYSIS COMPLETED!")
