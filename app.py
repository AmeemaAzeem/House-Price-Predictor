"""
Flask API that serves the trained house price model.

Run:  python3 backend/app.py
Then open frontend/index.html in a browser (it calls http://localhost:5000/predict)
"""
import json
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

MODEL_DIR = "."

app = Flask(__name__)
CORS(app)  # allow the static frontend (served from file:// or a different port) to call this API

model = joblib.load(f"{MODEL_DIR}/house_price_model.pkl")
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")

with open(f"{MODEL_DIR}/metrics.json") as f:
    METRICS = json.load(f)

FEATURES = METRICS["features"]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": METRICS["best_model"]})


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify(METRICS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        row = np.array([[float(data[f]) for f in FEATURES]])
    except (ValueError, TypeError):
        return jsonify({"error": "All fields must be numeric"}), 400

    row_scaled = scaler.transform(row)
    prediction = model.predict(row_scaled)[0]

    # Rough confidence band using the model's known RMSE for a simple range estimate
    rmse = METRICS["results"][METRICS["best_model"]]["rmse"]
    low = max(0, prediction - rmse)
    high = prediction + rmse

    return jsonify({
        "predicted_price": round(float(prediction), 2),
        "range_low": round(float(low), 2),
        "range_high": round(float(high), 2),
        "model_used": METRICS["best_model"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
