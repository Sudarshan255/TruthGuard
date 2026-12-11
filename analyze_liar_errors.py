
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PATHS
# ==========================================

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD VALIDATION DATA
# ==========================================

print("\nLoading validation dataset...")

df = pd.read_csv(DATA_DIR / "validation.csv")

required = {"text", "label", "source"}

if not required.issubset(df.columns):
    raise ValueError("Validation CSV has missing columns.")

df = df.dropna(subset=["text", "label", "source"]).copy()

# Select LIAR only
liar_df = df[df["source"] == "LIAR"].copy()

if liar_df.empty:
    raise ValueError("No LIAR validation records found.")

liar_df["text"] = liar_df["text"].astype(str)
liar_df["label"] = liar_df["label"].astype(int)

X = liar_df["text"]
y = liar_df["label"]

print("LIAR validation records:", len(liar_df))
print("\nActual label distribution:")
print(y.value_counts().rename(index={0: "Fake", 1: "Real"}))

# ==========================================
# 3. LOAD EXISTING MODELS
# ==========================================

models = {
    "Logistic Regression": (
        MODEL_DIR / "truthguard_tfidf_lr.joblib"
    ),
    "Linear SVM": (
        MODEL_DIR / "truthguard_tfidf_svm.joblib"
    )
}

# ==========================================
# 4. EVALUATE EACH MODEL
# ==========================================

all_results = []

for model_name, model_path in models.items():

    print("\n" + "=" * 55)
    print(model_name.upper())
    print("=" * 55)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(
        y, predictions, zero_division=0
    )
    recall = recall_score(
        y, predictions, zero_division=0
    )
    f1 = f1_score(
        y, predictions, zero_division=0
    )
    balanced = balanced_accuracy_score(
        y, predictions
    )

    print(f"\nAccuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["Fake", "Real"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y, predictions, labels=[0, 1]
    ))

    # ======================================
    # 5. CREATE PREDICTION REPORT
    # ======================================

    output = liar_df[
        ["text", "label", "source"]
    ].copy()

    output["actual_label"] = output["label"].map({
        0: "Fake",
        1: "Real"
    })

    output["predicted_label"] = predictions

    output["predicted_class"] = pd.Series(
        predictions, index=output.index
    ).map({
        0: "Fake",
        1: "Real"
    })

    output["correct_prediction"] = (
        output["label"].to_numpy() == predictions
    )

    # Logistic Regression probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X)

        output["fake_probability"] = probabilities[:, 0]
        output["real_probability"] = probabilities[:, 1]

    # Linear SVM decision scores are NOT probabilities
    if hasattr(model, "decision_function"):

        scores = model.decision_function(X)

        output["decision_score"] = scores

    # Save all predictions
    safe_name = (
        model_name.lower().replace(" ", "_")
    )

    output_path = (
        REPORT_DIR / f"liar_{safe_name}_predictions.csv"
    )

    output.to_csv(output_path, index=False)

    # Save only incorrect predictions
    errors = output[
        output["correct_prediction"] == False
    ].copy()

    error_path = (
        REPORT_DIR / f"liar_{safe_name}_errors.csv"
    )

    errors.to_csv(error_path, index=False)

    print("\nIncorrect predictions:", len(errors))
    print("Prediction report:", output_path)
    print("Error report:", error_path)

    print("\nSample misclassified statements:")

    for _, row in errors.head(10).iterrows():

        print("\nActual:", row["actual_label"])
        print("Predicted:", row["predicted_class"])
        print("Statement:", row["text"][:300])

    all_results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "balanced_accuracy": balanced,
        "incorrect_predictions": len(errors)
    })

# ==========================================
# 6. SAVE MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame(all_results)

comparison.to_csv(
    REPORT_DIR / "liar_validation_comparison.csv",
    index=False
)

print("\n" + "=" * 55)
print("LIAR VALIDATION MODEL COMPARISON")
print("=" * 55)

print(comparison.to_string(index=False))

print("\nReports saved inside:", REPORT_DIR)
print("\nLIAR ERROR ANALYSIS COMPLETED!")
