"""
Flask REST API exposing the trained currency classifier for
real-time predictions.

Usage:
    python app.py

Then:
    curl -X POST -F "image=@path/to/note.png" http://localhost:5000/predict
"""

import os
import joblib
import numpy as np
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

from features import extract_features

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

_classifier = None
_scaler = None


def get_model():
    """Lazy-load the model so the app can start even before training
    has been run (with a clear error on first prediction attempt)."""
    global _classifier, _scaler
    if _classifier is None:
        classifier_path = os.path.join(MODEL_DIR, "classifier.pkl")
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        if not (os.path.exists(classifier_path) and os.path.exists(scaler_path)):
            raise FileNotFoundError(
                "Model not found. Run train.py first to train and save the classifier."
            )
        _classifier = joblib.load(classifier_path)
        _scaler = joblib.load(scaler_path)
    return _classifier, _scaler


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use form field 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    try:
        classifier, scaler = get_model()
        features = extract_features(filepath).reshape(1, -1)
        features_scaled = scaler.transform(features)

        prediction = classifier.predict(features_scaled)[0]
        probabilities = classifier.predict_proba(features_scaled)[0]

        label = "genuine" if prediction == 1 else "counterfeit"
        confidence = float(np.max(probabilities))

        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4),
            "filename": filename,
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500
    except ValueError as e:
        return jsonify({"error": f"Could not process image: {e}"}), 400
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
