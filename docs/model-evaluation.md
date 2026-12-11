# TruthGuard V1 – Model Evaluation Report

## 1. Selected Model

The provisionally selected V1 model is:

**Character TF-IDF + Logistic Regression**

Configuration:

| Parameter | Value |
|---|---|
| Analyzer | Character |
| N-gram range | (3, 5) |
| Maximum features | 100,000 |
| Minimum document frequency | 2 |
| Maximum document frequency | 0.95 |
| Sublinear TF | True |
| Logistic Regression max iterations | 1,000 |
| Random state | 42 |

Model file:

`models/truthguard_char_lr_candidate.joblib`

## 2. Validation Results

The following results were obtained during model validation.

| Metric | LIAR | ISOT |
|---|---:|---:|
| Accuracy | 67.76% | 99.46% |
| F1-score | 0.5729 | 0.9947 |
| Balanced accuracy | 65.47% | 99.45% |

### LIAR validation confusion matrix

```text
                 Predicted
                 Fake  Real
Actual Fake       478   138
Actual Real       196   224
```

## 3. Test Evaluation

The candidate model was evaluated on the existing test split.

| Metric | LIAR | ISOT |
|---|---:|---:|
| Accuracy | 62.97% | 99.55% |
| F1-score | 0.5535 | 0.9953 |
| Balanced accuracy | — | — |

The three-outcome prediction distribution was:

| Outcome | LIAR | ISOT |
|---|---:|---:|
| Likely Fake | 229 | 3,263 |
| Uncertain | 623 | 127 |
| Likely Real | 150 | 3,207 |

### Coverage

| Metric | LIAR | ISOT |
|---|---:|---:|
| Decided predictions | 37.82% | 98.07% |
| Uncertain predictions | 62.18% | 1.93% |
| Accuracy among decided predictions | 74.67% | 99.86% |

## 4. Decision Thresholds

The application uses the following experimental thresholds:

- Fake score ≤ 0.30: Likely Fake.
- Real score ≥ 0.65: Likely Real.
- Otherwise: Uncertain.

These thresholds prioritize avoiding unsupported definitive classifications on more difficult examples.

## 5. Calibration Analysis

The model's raw Logistic Regression scores should not be interpreted as factual probabilities.

| Metric | LIAR | ISOT |
|---|---:|---:|
| Brier score | 0.20950 | 0.00829 |
| Log loss | 0.60749 | 0.05579 |
| Expected Calibration Error | 0.03505 | 0.04540 |

## 6. Interpretation

The model performs substantially better on ISOT than LIAR.

This difference highlights the challenge of generalizing across datasets with different writing styles, content types, and source characteristics.

The high ISOT performance should not be interpreted as proof of equivalent real-world accuracy.

## 7. Evaluation Limitations

- The test set was already used during earlier model comparisons.
- It is therefore not a fully pristine independent benchmark.
- Exact normalized duplicate overlap was removed during preprocessing, but near-duplicate and source-related biases have not been ruled out.
- Dataset-specific performance may not represent performance on current real-world news.
- Classification scores do not establish factual truth.

## 8. Conclusion

Character-level TF-IDF with Logistic Regression was provisionally selected for TruthGuard V1 based on its validation performance across the two datasets and its suitability for the three-outcome prediction interface.

Further evaluation on genuinely independent, recent, and diverse news data is needed before making real-world accuracy claims.