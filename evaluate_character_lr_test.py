
import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

MODEL_PATH = Path(
    "models/truthguard_char_lr_candidate.joblib"
)

TEST_PATH = Path(
    "dataset/processed/test.csv"
)

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = (
    REPORT_DIR / "character_lr_test_evaluation.csv"
)

LOWER_THRESHOLD = 0.30
UPPER_THRESHOLD = 0.65

print("\nLoading candidate model and test data...")

model = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_PATH)

test_df = test_df.dropna(
    subset=["text", "label", "source"]
).copy()

test_df["text"] = test_df["text"].astype(str)
test_df["label"] = pd.to_numeric(
    test_df["label"], errors="coerce"
)

test_df = test_df.dropna(subset=["label"])
test_df["label"] = test_df["label"].astype(int)

if not set(test_df["label"].unique()).issubset({0, 1}):
    raise ValueError("Test labels must be 0 or 1.")

classes = list(model.classes_)
real_index = classes.index(1)

results = []
prediction_frames = []

for source in ["LIAR", "ISOT"]:

    source_df = test_df[
        test_df["source"] == source
    ].copy()

    if source_df.empty:
        continue

    X = source_df["text"]
    y = source_df["label"]

    probabilities = model.predict_proba(X)[:, real_index]

    # Ordinary binary prediction at 0.50
    binary_predictions = (
        probabilities >= 0.50
    ).astype(int)

    # Three-outcome prediction
    selective_predictions = pd.Series(
        -1,
        index=source_df.index
    )

    selective_predictions[
        probabilities <= LOWER_THRESHOLD
    ] = 0

    selective_predictions[
        probabilities >= UPPER_THRESHOLD
    ] = 1

    decided = selective_predictions != -1

    print("\n" + "=" * 60)
    print(source, "TEST RESULTS")
    print("=" * 60)

    print("Total records:", len(source_df))

    print("\nBinary results at threshold 0.50")

    print(
        "Accuracy:",
        round(accuracy_score(y, binary_predictions), 4)
    )

    print(
        "F1:",
        round(
            f1_score(y, binary_predictions, zero_division=0),
            4
        )
    )

    print("\nThree-outcome results")

    print("Likely Fake:", int((selective_predictions == 0).sum()))
    print("Uncertain:", int((selective_predictions == -1).sum()))
    print("Likely Real:", int((selective_predictions == 1).sum()))

    coverage = decided.mean()

    print(f"Coverage: {coverage:.2%}")
    print(f"Uncertain rate: {1 - coverage:.2%}")

    if decided.sum() > 0:

        actual = y[decided]
        predicted = selective_predictions[decided]

        accuracy = accuracy_score(actual, predicted)

        balanced_accuracy = (
            balanced_accuracy_score(actual, predicted)
            if actual.nunique() == 2
            else None
        )

        precision = precision_score(
            actual, predicted, zero_division=0
        )

        recall = recall_score(
            actual, predicted, zero_division=0
        )

        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )

        print("\nMetrics among decided predictions")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy}")
        print(f"Real precision: {precision:.4f}")
        print(f"Real recall: {recall:.4f}")
        print(f"Real F1: {f1:.4f}")

        print("\nConfusion Matrix")
        print(matrix)

    else:
        accuracy = None
        balanced_accuracy = None
        precision = None
        recall = None
        f1 = None

    results.append({
        "source": source,
        "records": len(source_df),
        "binary_accuracy_050": accuracy_score(
            y, binary_predictions
        ),
        "coverage": coverage,
        "uncertain_rate": 1 - coverage,
        "decided_accuracy": accuracy,
        "decided_balanced_accuracy": balanced_accuracy,
        "real_precision": precision,
        "real_recall": recall,
        "real_f1": f1
    })

    output_df = source_df[["text", "label", "source"]].copy()

    output_df["real_probability"] = probabilities
    output_df["binary_prediction_050"] = binary_predictions
    output_df["selective_prediction"] = (
        selective_predictions
    )

    prediction_frames.append(output_df)

pd.DataFrame(results).to_csv(
    OUTPUT_PATH,
    index=False
)

if prediction_frames:
    pd.concat(
        prediction_frames,
        ignore_index=True
    ).to_csv(
        REPORT_DIR / "character_lr_test_predictions.csv",
        index=False
    )

print("\nEvaluation saved:", OUTPUT_PATH)
print("\nTEST EVALUATION COMPLETED!")
