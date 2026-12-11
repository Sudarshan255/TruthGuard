
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# Load trained model and test dataset
model = joblib.load("models/truthguard_tfidf_lr.joblib")

test_df = pd.read_csv("dataset/processed/test.csv")

print("\n========== SOURCE-WISE EVALUATION ==========")

for source in sorted(test_df["source"].unique()):

    df = test_df[test_df["source"] == source].copy()

    X = df["text"].fillna("").astype(str)
    y = df["label"].astype(int)

    predictions = model.predict(X)

    print(f"\n========== {source} ==========")

    print("Total records:", len(df))
    print("Accuracy:", round(accuracy_score(y, predictions), 4))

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
        y,
        predictions,
        labels=[0, 1]
    ))

print("\nSOURCE-WISE EVALUATION COMPLETED!")
