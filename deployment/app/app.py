"""
Flask API for nail anemia detection.

Endpoints:
    GET  /         → API info
    GET  /health   → Health check
    POST /predict  → Predict anemia from an uploaded nail image

Usage:
    python app.py                           # Run locally on port 8080
    gunicorn -w 2 -b 0.0.0.0:8080 app:app  # Production
"""

import json
import os
import sys
import traceback
from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image

# ── Setup paths ──────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "mlp_model.joblib"
SCALER_PATH = APP_DIR / "feature_scaler.joblib"
METADATA_PATH = APP_DIR / "model_metadata.json"

# Fallback to checkpoints/ in the project root
if not MODEL_PATH.exists():
    PROJECT_ROOT = APP_DIR.parent.parent
    MODEL_PATH = PROJECT_ROOT / "checkpoints" / "mlp_model.joblib"
    SCALER_PATH = PROJECT_ROOT / "checkpoints" / "feature_scaler.joblib"

# Add project root so we can import src modules
sys.path.insert(0, str(APP_DIR.parent.parent))

# ── App ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# Threshold
THRESHOLD = float(os.environ.get("THRESHOLD", "0.10"))

# Load model artifacts (lazy to avoid errors if files missing)
_model = None
_scaler = None


def _load_model():
    global _model, _scaler
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
    return _model, _scaler


def extract_features(image: Image.Image) -> np.ndarray:
    """Extract handcrafted colour features from a nail image."""
    from scipy.ndimage import uniform_filter
    from scipy.stats import kurtosis, skew

    img = image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float64)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = arr.mean(axis=2)

    import colorsys
    hsv_arr = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            hsv_arr[i, j] = colorsys.rgb_to_hsv(
                r[i, j] / 255.0, g[i, j] / 255.0, b[i, j] / 255.0
            )
    hue, sat, val = hsv_arr[:, :, 0], hsv_arr[:, :, 1], hsv_arr[:, :, 2]

    features = []

    # Pallor
    features.extend([
        brightness.mean(), brightness.std(), np.median(brightness),
        np.percentile(brightness, 10), np.percentile(brightness, 25),
        np.percentile(brightness, 75), np.percentile(brightness, 90),
    ])
    white = brightness > 200
    features.append(white.mean())
    pink = (r > 150) & (g < 180) & (b < 180) & (r > g) & (r > b)
    features.append(pink.mean())
    white_count = white.sum()
    pink_count = pink.sum()
    features.append(white_count / (white_count + pink_count + 1e-8))

    # Redness
    features.extend([r.mean(), r.std(), np.median(r)])
    rgb_sum = r + g + b + 1e-8
    ri = r / rgb_sum
    features.extend([ri.mean(), ri.std()])
    r_dominance = ((r > g) & (r > b)).astype(float)
    features.append(r_dominance.mean())

    # Colour ratios
    rg = r / (g + 1e-8)
    rb = r / (b + 1e-8)
    features.extend([rg.mean(), rg.std(), rb.mean(), rb.std()])
    hb_proxy = r / (g + b + 1e-8)
    features.extend([hb_proxy.mean(), hb_proxy.std()])
    cyanosis = b / (r + g + 1e-8)
    features.append(cyanosis.mean())

    # Saturation
    features.extend([
        sat.mean(), sat.std(), np.median(sat),
        np.percentile(sat, 10), np.percentile(sat, 90),
        (sat < 0.15).mean(), (sat > 0.5).mean(),
    ])

    # Spatial
    h_img = brightness.shape[0]
    top = brightness[:h_img // 2, :]
    bot = brightness[h_img // 2:, :]
    features.extend([top.mean(), bot.mean(), top.mean() - bot.mean()])
    features.append(top.mean() / (bot.mean() + 1e-8))

    h4, w4 = h_img // 4, brightness.shape[1] // 4
    center = brightness[h4:3 * h4, w4:3 * w4]
    edge_mask = np.ones_like(brightness, dtype=bool)
    edge_mask[h4:3 * h4, w4:3 * w4] = False
    edge = brightness[edge_mask]
    features.extend([center.mean(), edge.mean()])
    features.extend([center.mean() - edge.mean(), center.mean() / (edge.mean() + 1e-8)])

    # Green / Blue
    features.extend([g.mean(), g.std(), b.mean(), b.std(), (g / (b + 1e-8)).mean()])

    # HSV extra
    features.extend([hue.mean(), hue.std(), np.median(hue), val.mean(), val.std()])

    # Texture
    gy, gx = np.gradient(brightness)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    features.extend([gm.mean(), gm.std()])
    lm = uniform_filter(brightness, size=11)
    lc = np.abs(brightness - lm)
    features.extend([lc.mean(), lc.std()])
    hist, _ = np.histogram(brightness.ravel(), bins=64, range=(0, 256))
    hist = hist / (hist.sum() + 1e-8)
    features.append(-np.sum(hist * np.log2(hist + 1e-12)))

    # Percentiles
    features.extend([
        np.percentile(r, 5), np.percentile(r, 95),
        np.percentile(g, 5), np.percentile(g, 95),
        np.percentile(b, 5), np.percentile(b, 95),
    ])

    # Advanced
    features.append(np.var(arr, axis=2).mean())
    features.append((r.mean() - g.mean()) / (r.mean() + g.mean() + 1e-8))
    features.append(1.0 - (brightness.std() / (brightness.mean() + 1e-8)))
    features.append(float(skew(r.ravel())))
    features.append(float(kurtosis(r.ravel())))

    return np.array(features, dtype=np.float64)


# ── Routes ───────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Serve the web UI."""
    return render_template("index.html")


@app.route("/api", methods=["GET"])
def api_info():
    """API information (JSON)."""
    return jsonify({
        "name": "Nail Anemia Detection API",
        "version": "1.0.0",
        "description": "Upload a fingernail image to screen for anemia",
        "endpoints": {
            "/": "GET  — Web UI",
            "/api": "GET  — This info page",
            "/health": "GET  — Health check",
            "/predict": "POST — Predict anemia (multipart/form-data, field name: 'image')",
        },
        "threshold": THRESHOLD,
    })


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    model_loaded = _model is not None or MODEL_PATH.exists()
    return jsonify({
        "status": "healthy" if model_loaded else "degraded",
        "model_available": MODEL_PATH.exists(),
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Predict anemia from an uploaded nail image."""
    # Validate request
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use field name 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Read image
        image_bytes = file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        # Extract features
        features = extract_features(image)

        # Load model
        model, scaler = _load_model()
        features_scaled = scaler.transform(features.reshape(1, -1))

        # Predict
        prob = float(model.predict_proba(features_scaled)[0, 1])
        is_anemic = prob >= THRESHOLD
        prediction = "anemia" if is_anemic else "normal"

        recommendation = (
            "POSITIVE — Please confirm with blood test (CBC with hemoglobin)."
            if is_anemic
            else "NEGATIVE — No immediate action needed. Retest if symptoms develop."
        )

        return jsonify({
            "prediction": prediction,
            "probability": round(prob, 4),
            "threshold": THRESHOLD,
            "is_anemic": is_anemic,
            "recommendation": recommendation,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Main ─────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"Starting Nail Anemia Detection API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
