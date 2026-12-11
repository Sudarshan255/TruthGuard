
from flask import Flask, render_template, request, jsonify
import joblib
from pathlib import Path

app = Flask(__name__)

# =====================================
# 1. LOAD SELECTED V1 MODEL
# =====================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = (
    BASE_DIR / "models" / "truthguard_char_lr_candidate.joblib"
)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# Three-outcome thresholds
FAKE_THRESHOLD = 0.30
REAL_THRESHOLD = 0.65


# =====================================
# 2. WEBSITE ROUTES
# =====================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# =====================================
# 3. TEXT PREDICTION API
# =====================================


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1. Validate content type
        if not request.is_json:
            return jsonify({
                "error": "Content-Type must be application/json."
            }), 415

        # 2. Parse JSON safely
        try:
            data = request.get_json(silent=False)
        except Exception:
            return jsonify({
                "error": "Invalid JSON request."
            }), 400

        # 3. Validate request structure
        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid request format."
            }), 400

        # 4. Get news text
        news_text = data.get("text", "")

        if not isinstance(news_text, str):
            return jsonify({
                "error": "News text must be a string."
            }), 400

        news_text = news_text.strip()

        # 5. Validate input
        if not news_text:
            return jsonify({
                "error": "Please enter news content."
            }), 400

        if len(news_text) < 20:
            return jsonify({
                "error": "Please enter at least 20 characters."
            }), 400

        if len(news_text) > 10000:
            return jsonify({
                "error": "News content cannot exceed 10,000 characters."
            }), 400

        # 6. Get model scores
        probabilities = model.predict_proba([news_text])[0]

        class_scores = {
            int(label): float(score)
            for label, score in zip(model.classes_, probabilities)
        }

        fake_score = class_scores.get(0, 0.0)
        real_score = class_scores.get(1, 0.0)

        # 7. Three-outcome classification
        if real_score <= FAKE_THRESHOLD:
            prediction = "Likely Fake"
            explanation = (
                "The model's learned text patterns lean toward "
                "the Fake class."
            )

        elif real_score >= REAL_THRESHOLD:
            prediction = "Likely Real"
            explanation = (
                "The model's learned text patterns lean toward "
                "the Real class."
            )

        else:
            prediction = "Uncertain"
            explanation = (
                "The model cannot make a sufficiently clear "
                "classification for this text."
            )

        # 8. Return prediction
        return jsonify({
            "prediction": prediction,
            "fake_score": round(fake_score * 100, 2),
            "real_score": round(real_score * 100, 2),
            "explanation": explanation,
            "disclaimer": (
                "This is an experimental machine-learning "
                "prediction based on text patterns. It does not "
                "independently verify whether a news claim is true."
            )
        })

    except Exception:
        app.logger.exception("Prediction error")

        return jsonify({
            "error": "Unable to analyse this news. Please try again."
        }), 500


# =====================================
# 4. START APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=True)
