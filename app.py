"""Flask REST API serving the trained Crop Recommendation Joblib pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MODEL_PATH = Path("artifacts/crop_pipeline.joblib")

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_PATH.exists()})


@app.post("/predict")
def predict():
    model = load_model()
    if model is None:
        return jsonify({"error": "Model not trained. Run `python src/train_pipeline.py` first."}), 503

    payload = request.get_json(silent=True) or {}
    missing = [col for col in FEATURE_COLUMNS if col not in payload]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

    try:
        features = pd.DataFrame([{col: float(payload[col]) for col in FEATURE_COLUMNS}])
    except (TypeError, ValueError):
        return jsonify({"error": "All feature values must be numeric."}), 400

    probs = model.predict_proba(features)[0]
    classes = model.classes_
    top_indices = probs.argsort()[::-1][:3]
    best_idx = top_indices[0]

    return jsonify({
        "recommended_crop": str(classes[best_idx]),
        "confidence_percent": round(float(probs[best_idx]) * 100, 2),
        "top_recommendations": [
            {"crop": str(classes[i]), "confidence_percent": round(float(probs[i]) * 100, 2)}
            for i in top_indices
        ],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
