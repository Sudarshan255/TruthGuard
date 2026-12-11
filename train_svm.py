
import pandas as pd
import json
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(exist_ok=True)

print("\nLoading cleaned datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

def prepare_data(df, name):
    required = {"text", "label", "source"}

    if not required.issubset(df.columns):
        raise ValueError(f"Invalid columns in {name}")

    df = df.dropna(subset=["text", "label", "source"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])

    if not df["label"].isin([0, 1]).all():
        raise ValueError(f"Invalid labels in {name}")

    return df

train_df = prepare_data(train_df, "Training")
val_df = prepare_data(val_df, "Validation")
test_df = prepare_data(test_df, "Testing")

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

# ==========================================
# BUILD TF-IDF + LINEAR SVM
# ==========================================

print("\nBuilding TF-IDF + Linear SVM...")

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
        LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=42
        )
    )
])

# ==========================================
# TRAIN
# ==========================================

print("\nTraining Linear SVM...")

model.fit(X_train, y_train)

print("\nTraining completed!")

# ==========================================
# EVALUATION
# ==========================================

def evaluate(model, X, y, name):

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
    balanced = balanced_accuracy_score(y, predictions)

    print(f"\n========== {name} ==========")

    print(f"Accuracy:          {accuracy:.4f}")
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
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "balanced_accuracy": float(balanced)
    }

# ==========================================
# VALIDATION
# ==========================================

validation_metrics = evaluate(
    model, X_val, y_val, "VALIDATION"
)

# ==========================================
# TEST
# ==========================================

test_metrics = evaluate(
    model, X_test, y_test, "OVERALL TEST"
)

# ==========================================
# SOURCE-WISE TEST
# ==========================================

source_metrics = {}

for source in sorted(test_df["source"].unique()):

    source_df = test_df[test_df["source"] == source]

    source_metrics[source] = evaluate(
        model,
        source_df["text"],
        source_df["label"].astype(int),
        f"{source} TEST"
    )

# ==========================================
# SAVE MODEL
# ==========================================

model_path = MODEL_DIR / "truthguard_tfidf_svm.joblib"

joblib.dump(model, model_path)

print("\nSVM model saved:", model_path)

# ==========================================
# SAVE METRICS
# ==========================================

results = {
    "validation": validation_metrics,
    "test": test_metrics,
    "source_wise_test": source_metrics
}

with open(
    MODEL_DIR / "svm_evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4)

print("\nSVM evaluation metrics saved!")

# ==========================================
# COMPARE WITH LOGISTIC REGRESSION
# ==========================================

lr_path = MODEL_DIR / "evaluation_metrics.json"

if lr_path.exists():

    with open(lr_path, "r", encoding="utf-8") as file:
        lr_results = json.load(file)

    print("\n========== MODEL COMPARISON ==========")

    print(
        f"{'Metric':<22}"
        f"{'Logistic Regression':<23}"
        f"{'Linear SVM':<15}"
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:

        print(
            f"{metric:<22}"
            f"{lr_results['test'][metric]:<23.4f}"
            f"{test_metrics[metric]:.4f}"
        )

print("\nTRUTHGUARD SVM EXPERIMENT COMPLETED!")
