
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# =====================================
# 1. CONFIGURATION
# =====================================

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. LOAD DATASETS
# =====================================

print("\nLoading processed datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

def prepare_data(df, name):

    required = {"text", "label", "source"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{name} is missing required columns: "
            f"{required - set(df.columns)}"
        )

    df = df.dropna(subset=["text", "label", "source"]).copy()

    df["text"] = df["text"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])

    if not df["label"].isin([0, 1]).all():
        raise ValueError(f"Invalid labels found in {name}")

    return df

train_df = prepare_data(train_df, "Training data")
val_df = prepare_data(val_df, "Validation data")
test_df = prepare_data(test_df, "Test data")

X_train = train_df["text"]
y_train = train_df["label"].astype(int)

X_val = val_df["text"]
y_val = val_df["label"].astype(int)

X_test = test_df["text"]
y_test = test_df["label"].astype(int)

print("\nDataset sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# =====================================
# 3. BUILD ML PIPELINE
# =====================================

print("\nBuilding TF-IDF + Logistic Regression...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode"
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

# =====================================
# 4. TRAIN MODEL
# =====================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("\nModel training completed!")

# =====================================
# 5. EVALUATION FUNCTION
# =====================================

def evaluate_model(model, X, y, name):

    predictions = model.predict(X)

    print(f"\n========== {name} RESULTS ==========")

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

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }


# =====================================
# 6. VALIDATION
# =====================================

validation_metrics = evaluate_model(
    model, X_val, y_val, "VALIDATION"
)

# =====================================
# 7. FINAL TEST EVALUATION
# =====================================

test_metrics = evaluate_model(
    model, X_test, y_test, "TEST"
)

# =====================================
# 8. EVALUATE EACH DATASET SOURCE
# =====================================

print("\n========== SOURCE-WISE TEST RESULTS ==========")

source_metrics = {}

for source in sorted(test_df["source"].unique()):

    source_df = test_df[test_df["source"] == source]

    metrics = evaluate_model(
        model,
        source_df["text"],
        source_df["label"].astype(int),
        source
    )

    source_metrics[source] = metrics

# =====================================
# 9. SAVE MODEL
# =====================================

model_path = MODEL_DIR / "truthguard_tfidf_lr.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)

# =====================================
# 10. SAVE EVALUATION METRICS
# =====================================

results = {
    "validation": validation_metrics,
    "test": test_metrics,
    "source_wise_test": source_metrics
}

with open(
    MODEL_DIR / "evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(results, file, indent=4)

print("\nEvaluation metrics saved!")

print("\nTRUTHGUARD MODEL TRAINING COMPLETE!")
