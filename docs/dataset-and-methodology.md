# TruthGuard V1 – Dataset and Methodology

## 1. Dataset Sources

TruthGuard V1 uses two publicly available fake-news datasets.

### ISOT Fake News Dataset

The ISOT dataset contains fake and real news articles.

Original dataset statistics:

| Category | Records |
|---|---:|
| Fake | 23,481 |
| True | 21,417 |
| Total | 44,898 |

### LIAR Dataset

The LIAR dataset contains short political statements with truthfulness labels.

For the V1 binary classification task, its labels were mapped into two categories.

## 2. Label Mapping

| Original LIAR label | V1 label |
|---|---|
| pants-fire | Fake |
| false | Fake |
| barely-true | Fake |
| mostly-true | Real |
| true | Real |
| half-true | Excluded |
| Unknown labels | Excluded |

The mapping is a simplification for binary classification and does not imply that all statements within a category have identical factual characteristics.

## 3. Data Cleaning

The original combined dataset contained 55,062 records.

Preprocessing included:

- Normalized exact-text duplicate detection.
- Removal of duplicate records.
- Identification of conflicting labels associated with identical normalized text.
- Removal of conflicting text groups.
- Preservation of the established LIAR split assignments.

### Cleaning Summary

| Description | Records |
|---|---:|
| Original combined records | 55,062 |
| Final cleaned records | 49,245 |
| Duplicate records removed | 5,815 |
| Conflicting text groups removed | 1 |
| Conflicting records removed | 2 |

## 4. Final Dataset Splits

| Split | Records | ISOT | LIAR |
|---|---:|---:|---:|
| Training | 34,299 | 26,192 | 8,107 |
| Validation | 7,347 | 6,311 | 1,036 |
| Testing | 7,599 | 6,597 | 1,002 |
| Total | 49,245 | 39,104 | 10,145 |

No exact normalized duplicate text overlap remained between the cleaned splits.

This does not establish that near-duplicate content or source-level leakage is absent.

## 5. Feature Extraction

TruthGuard V1 uses character-level TF-IDF.

Character n-grams of lengths 3, 4, and 5 are extracted from the input text.

TF-IDF converts these text patterns into numerical features that can be processed by the classifier.

The selected configuration uses:

- Character analyzer.
- N-gram range of 3–5.
- Maximum of 100,000 features.
- Minimum document frequency of 2.
- Maximum document frequency of 0.95.
- Sublinear term frequency scaling.
- Unicode accent stripping.

## 6. Classification

The extracted features are passed to a Logistic Regression classifier.

The classifier produces model scores for the Fake and Real classes.

The application uses experimental thresholds to produce three outcomes:

- Likely Fake.
- Uncertain.
- Likely Real.

## 7. Data and Reproducibility Notes

The cleaned processed datasets are the working datasets for V1.

The original raw datasets and previous split backups should be preserved.

The original preprocessing script should not be rerun without reviewing its split-generation behavior, because it can recreate the earlier splits rather than the cleaned working splits.

## 8. Scope

TruthGuard V1 uses news text only.

Image classification, OCR, article URL analysis, speaker metadata, and additional contextual features are not part of this version.

## 9. Ethical and Responsible Use

The datasets contain historical examples and may reflect biases in their collection, labeling, and source composition.

The model should not be treated as an authoritative fact-checking system.

Its predictions are experimental classifications based on learned text patterns.