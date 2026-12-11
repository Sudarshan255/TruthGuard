
import pandas as pd
import json

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

DATA_DIR = Path("dataset/processed")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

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

X_train = train_df["text"]
y_train = train_df["label"]

experiments = [
    {
        "name": "word_unigram",
        "analyzer": "word",
        "ngram_range": (1, 1)
    },
    {
        "name": "word_unigram_bigram",
        "analyzer": "word",
        "ngram_range": (1, 2)
    },
    {
        "name": "character_ngram",
        "analyzer": "char",
        "ngram_range": (3, 5)
    }
]

results = []

for experiment in experiments:

    for algorithm in ["Logistic Regression", "Linear SVM"]:

        print("\n" + "=" * 55)
        print(experiment["name"], "-", algorithm)
        print("=" * 55)

        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=100000,
                    analyzer=experiment["analyzer"],
                    ngram_range=experiment["ngram_range"],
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
                ) if algorithm == "Logistic Regression"
                else LinearSVC(
                    C=1.0,
                    max_iter=5000,
                    random_state=42
                )
            )
        ])

        print("Training...")
        model.fit(X_train, y_train)

        # Evaluate LIAR and ISOT independently
        for source in ["LIAR", "ISOT"]:

            source_df = val_df[
                val_df["source"] == source
            ]

            X = source_df["text"]
            y = source_df["label"]

            predictions = model.predict(X)

            metrics = {
                "experiment": experiment["name"],
                "algorithm": algorithm,
                "source": source,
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

            results.append(metrics)

            print(
                f"{source} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"F1: {metrics['f1_score']:.4f} | "
                f"Balanced accuracy: "
                f"{metrics['balanced_accuracy']:.4f}"
            )

# Save results
results_df = pd.DataFrame(results)

output_path = REPORT_DIR / "tfidf_experiment_results.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 55)
print("EXPERIMENT SUMMARY")
print("=" * 55)

print(
    results_df.sort_values(
        ["source", "f1_score"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nResults saved:", output_path)
print("\nALL TF-IDF EXPERIMENTS COMPLETED!")
