# TruthGuard – AI-Powered Fake News Detection System

TruthGuard is a machine-learning-based web application that analyzes news text and predicts whether it is **Likely Fake**, **Likely Real**, or **Uncertain**.

The project uses Natural Language Processing (NLP) and machine learning to identify linguistic patterns associated with fake and real news.

> **Important:** TruthGuard is an experimental text-classification system. Its predictions are not independent verification of factual claims.

## Features

- Text-based news classification.
- Three prediction outcomes:
  - Likely Fake
  - Uncertain
  - Likely Real
- Character-level TF-IDF feature extraction.
- Logistic Regression classification.
- Model score visualization.
- Explanation and responsible-use disclaimer.
- Interactive web interface.
- Dashboard with illustrative sample data.
- API input validation and error handling.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Backend | Flask |
| Machine Learning | Scikit-learn |
| Data processing | Pandas |
| Feature extraction | TF-IDF |
| Classification | Logistic Regression |
| Model storage | Joblib |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js |

## How It Works

1. The user enters a news statement or article.
2. The application validates the submitted text.
3. The trained TF-IDF vectorizer transforms the text into numerical features.
4. The Logistic Regression model generates classification scores.
5. An uncertainty threshold determines the displayed outcome.
6. The result is displayed with model scores, an explanation, and a disclaimer.

### Prediction Logic

| Model score | Prediction |
|---|---|
| Fake score ≤ 0.30 | Likely Fake |
| Real score ≥ 0.65 | Likely Real |
| Otherwise | Uncertain |

These are experimental decision thresholds, not factual truth probabilities.

## Model Information

The selected V1 model uses:

- Character-level TF-IDF.
- Character n-grams: 3–5.
- Maximum features: 100,000.
- Logistic Regression.
- Maximum iterations: 1,000.

The model was trained using a combined ISOT and LIAR dataset after preprocessing and duplicate handling.

See [Model Evaluation](docs/model-evaluation.md) for evaluation details.

## Dataset

TruthGuard V1 uses two datasets:

- ISOT Fake News Dataset.
- LIAR Dataset.

The combined cleaned dataset contains 49,245 records.

See [Dataset and Methodology](docs/dataset-and-methodology.md) for preprocessing and label mapping details.

## Project Structure

```text
TruthGuard/
│
├── archive_v1/
├── backup_v1/
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── backup/
│   └── truthguard_char_lr_candidate.joblib
│
├── reports/
├── static/
│   ├── css/
│   ├── images/
│   └── js/
│
├── templates/
│   ├── index.html
│   └── dashboard.html
│
├── uploads/
├── app.py
├── requirements.txt
└── start_truthguard.bat
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd TruthGuard
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the application

```bash
python app.py
```

Open the application at:

```text
http://127.0.0.1:5000/
```

**Note:** The trained model file must be available at the location expected by the application. The repository must also include the required processed datasets if its training or evaluation scripts are to be reproduced.

## Limitations

- The system analyzes text patterns rather than independently verifying claims.
- It may misclassify satire, opinions, unusual writing styles, and unfamiliar topics.
- Dataset source and domain biases may influence predictions.
- The LIAR dataset presents greater classification difficulty than ISOT.
- An Uncertain result means the model cannot confidently meet the configured decision thresholds.
- Model scores must not be interpreted as factual probabilities.
- The dashboard includes illustrative sample data, not verified real-world usage statistics.

## Responsible Use

TruthGuard should be treated as an experimental research and educational tool.

Do not use its predictions as the sole basis for determining whether a news article, person, organization, or claim is trustworthy.

Always verify important claims using credible independent sources.

## Version Scope

**Current version: V1**

V1 is strictly text-based. Image analysis, OCR, URL-based verification, and additional contextual metadata are outside the scope of this version.

## Future Scope

Potential future improvements may include:

- Improved generalization across news sources.
- More diverse training data.
- Enhanced model explainability.
- External fact-checking integration.
- Additional language support.

These improvements are planned possibilities, not implemented V1 features.

## Author

Developed as an Artificial Intelligence and Data Science project.

## Disclaimer

TruthGuard is an experimental machine-learning application. Its output represents a prediction based on learned text patterns and does not establish the factual accuracy or authenticity of any news content.