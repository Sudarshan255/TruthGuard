
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

# Paths
DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "truthguard_char_lr_candidate.joblib"

print("\nLoading cleaned datasets...")

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")


def prepare(df):
    df = df.dropna(subset=["text", "label", "source"]).copy()

    df["text"] = df["text"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    return df


train_df = prepare(train_df)
val_df = prepare(val_df)

if not set(train_df["label"].unique()).issubset({0, 1}):
    raise ValueError("Training labels must be 0 (Fake) or 1 (Real).")

print("\nTraining records:", len(train_df))
print("Validation records:", len(val_df))

# Character n-gram Logistic Regression
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=100000,
            analyzer="char",
            ngram_range=(3, 5),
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

print("\nTraining Character n-gram Logistic Regression...")

model.fit(
    train_df["text"],
    train_df["label"]
)

# Save as a separate candidate model
joblib.dump(model, MODEL_PATH)

print("\nCandidate model saved:", MODEL_PATH)

all_predictions = []
all_metrics = []

# Evaluate each dataset source independently
for source in ["LIAR", "ISOT"]:

    source_df = val_df[
        val_df["source"] == source
    ].copy()

    if source_df.empty:
        print(f"\nNo validation records found for {source}.")
        continue

    X = source_df["text"]
    y = source_df["label"]

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    classes = list(model.classes_)
    fake_index = classes.index(0)
    real_index = classes.index(1)

    fake_probability = probabilities[:, fake_index]
    real_probability = probabilities[:, real_index]

    metrics = {
        "source": source,
        "records": len(source_df),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        )
    }

    all_metrics.append(metrics)

    print("\n" + "=" * 55)
    print(f"{source} VALIDATION RESULTS")
    print("=" * 55)

    for key, value in metrics.items():
        if key not in ["source", "records"]:
            print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix")
    print("Labels: Fake = 0, Real = 1")

    print(
        confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        )
    )

    print("\nClassification Report")

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["Fake", "Real"],
            zero_division=0
        )
    )

    source_predictions = pd.DataFrame({
        "source": source,
        "text": X.values,
        "actual_label": y.values,
        "predicted_label": predictions,
        "fake_probability": fake_probability,
        "real_probability": real_probability
    })

    all_predictions.append(source_predictions)

# Save evaluation reports
metrics_df = pd.DataFrame(all_metrics)

metrics_path = REPORT_DIR / "character_lr_candidate_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

if all_predictions:
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    predictions_path = (
        REPORT_DIR / "character_lr_candidate_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nPredictions saved:", predictions_path)

print("\nMetrics saved:", metrics_path)
print("\nCHARACTER LR CANDIDATE TRAINING COMPLETED!")
