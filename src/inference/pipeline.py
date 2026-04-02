"""
Main inference pipeline.

Loads a trained model + scaler, extracts handcrafted features from a
nail image, and returns a structured prediction.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from PIL import Image

from src.config import (
    CHECKPOINTS_DIR,
    IMAGE_SIZE,
    LABEL_NAMES,
    MODEL_PATH,
    SCALER_PATH,
    THRESHOLD_BALANCED,
    THRESHOLD_HIGH_RECALL,
)


@dataclass
class PredictionResult:
    """Structured result from the inference pipeline."""

    prediction: str          # "normal" or "anemia"
    probability: float       # anemia probability [0, 1]
    threshold: float         # decision threshold used
    is_anemic: bool          # probability >= threshold
    recommendation: str      # human-readable recommendation
    features: dict | None = None  # optional feature values

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class InferencePipeline:
    """End-to-end inference from image path to prediction.

    Args:
        model_path: Path to trained model (.joblib).
        scaler_path: Path to feature scaler (.joblib).
        threshold: Decision threshold. Use THRESHOLD_HIGH_RECALL (0.255)
                   for 100% recall or THRESHOLD_BALANCED (0.10) for balanced.
        mode: 'high_recall' or 'balanced' — sets threshold automatically
              if *threshold* is not provided.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        scaler_path: str | Path | None = None,
        threshold: float | None = None,
        mode: str = "high_recall",
    ) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.scaler_path = Path(scaler_path or SCALER_PATH)

        if threshold is not None:
            self.threshold = threshold
        elif mode == "balanced":
            self.threshold = THRESHOLD_BALANCED
        else:
            self.threshold = THRESHOLD_HIGH_RECALL

        # Load model and scaler
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def predict(
        self,
        image: str | Path | Image.Image,
        return_features: bool = False,
    ) -> PredictionResult:
        """Run inference on a single nail image.

        Args:
            image: File path or PIL Image.
            return_features: If True, include feature values in the result.

        Returns:
            PredictionResult with prediction and metadata.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        # Extract handcrafted features
        features = extract_handcrafted_features(image)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Get probability
        prob = self.model.predict_proba(features_scaled)[0, 1]
        is_anemic = prob >= self.threshold

        prediction = "anemia" if is_anemic else "normal"
        recommendation = (
            "POSITIVE — Please confirm with a blood test (CBC with hemoglobin)."
            if is_anemic
            else "NEGATIVE — No immediate action needed. Retest if symptoms develop."
        )

        return PredictionResult(
            prediction=prediction,
            probability=float(prob),
            threshold=self.threshold,
            is_anemic=is_anemic,
            recommendation=recommendation,
            features=dict(zip(range(len(features)), features.tolist()))
            if return_features
            else None,
        )

    def predict_batch(
        self,
        image_paths: list[str | Path],
    ) -> list[PredictionResult]:
        """Run inference on multiple images."""
        return [self.predict(p) for p in image_paths]


# ──────────────────────────────────────────────────────────────
# Handcrafted feature extraction (mirrors feature_engineering.py)
# ──────────────────────────────────────────────────────────────

def extract_handcrafted_features(image: Image.Image) -> np.ndarray:
    """Extract the full set of handcrafted colour features from a nail image.

    This is the core feature-engineering function that captures medically
    relevant colour signals for anemia detection.

    Args:
        image: PIL Image (will be resized to 224×224).

    Returns:
        1-D numpy array of feature values.
    """
    from scipy.ndimage import uniform_filter
    from scipy.stats import kurtosis, skew

    img = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float64)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = arr.mean(axis=2)

    # ── HSV ───────────────────────────────────────
    import colorsys

    hsv_arr = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            hsv_arr[i, j] = colorsys.rgb_to_hsv(
                r[i, j] / 255.0, g[i, j] / 255.0, b[i, j] / 255.0
            )
    hue = hsv_arr[:, :, 0]
    sat = hsv_arr[:, :, 1]
    val = hsv_arr[:, :, 2]

    features = []

    # ── Pallor indicators ─────────────────────────
    features.append(brightness.mean())
    features.append(brightness.std())
    features.append(np.median(brightness))
    features.append(np.percentile(brightness, 10))
    features.append(np.percentile(brightness, 25))
    features.append(np.percentile(brightness, 75))
    features.append(np.percentile(brightness, 90))

    white_mask = brightness > 200
    features.append(white_mask.mean())  # white pixel ratio

    pink_mask = (r > 150) & (g < 180) & (b < 180) & (r > g) & (r > b)
    features.append(pink_mask.mean())  # pink pixel ratio

    white_count = white_mask.sum()
    pink_count = pink_mask.sum()
    features.append(
        white_count / (white_count + pink_count + 1e-8)
    )  # pallor ratio

    # ── Redness measures ──────────────────────────
    features.append(r.mean())
    features.append(r.std())
    features.append(np.median(r))

    rgb_sum = r + g + b + 1e-8
    redness_index = r / rgb_sum
    features.append(redness_index.mean())
    features.append(redness_index.std())

    r_dominance = (r > g).astype(float) & (r > b).astype(float)
    features.append(r_dominance.mean())

    # ── Colour ratios ────────────────────────────
    rg = r / (g + 1e-8)
    rb = r / (b + 1e-8)
    features.append(rg.mean())
    features.append(rg.std())
    features.append(rb.mean())
    features.append(rb.std())

    hb_proxy = r / (g + b + 1e-8)
    features.append(hb_proxy.mean())
    features.append(hb_proxy.std())

    cyanosis = b / (r + g + 1e-8)
    features.append(cyanosis.mean())

    # ── Saturation ────────────────────────────────
    features.append(sat.mean())
    features.append(sat.std())
    features.append(np.median(sat))
    features.append(np.percentile(sat, 10))
    features.append(np.percentile(sat, 90))

    low_sat = sat < 0.15
    features.append(low_sat.mean())
    high_sat = sat > 0.5
    features.append(high_sat.mean())

    # ── Spatial features ──────────────────────────
    h_img = brightness.shape[0]
    top_half = brightness[: h_img // 2, :]
    bottom_half = brightness[h_img // 2 :, :]
    features.append(top_half.mean())
    features.append(bottom_half.mean())
    features.append(top_half.mean() - bottom_half.mean())
    features.append(
        top_half.mean() / (bottom_half.mean() + 1e-8)
    )

    h4, w4 = h_img // 4, brightness.shape[1] // 4
    center = brightness[h4 : 3 * h4, w4 : 3 * w4]
    edge_mask = np.ones_like(brightness, dtype=bool)
    edge_mask[h4 : 3 * h4, w4 : 3 * w4] = False
    edge = brightness[edge_mask]
    features.append(center.mean())
    features.append(edge.mean())
    features.append(center.mean() - edge.mean())
    features.append(center.mean() / (edge.mean() + 1e-8))

    # ── Green / Blue channels ────────────────────
    features.append(g.mean())
    features.append(g.std())
    features.append(b.mean())
    features.append(b.std())
    features.append((g / (b + 1e-8)).mean())

    # ── HSV additional ───────────────────────────
    features.append(hue.mean())
    features.append(hue.std())
    features.append(np.median(hue))
    features.append(val.mean())
    features.append(val.std())

    # ── Texture ──────────────────────────────────
    gy, gx = np.gradient(brightness)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    features.append(grad_mag.mean())
    features.append(grad_mag.std())

    local_mean = uniform_filter(brightness, size=11)
    local_contrast = np.abs(brightness - local_mean)
    features.append(local_contrast.mean())
    features.append(local_contrast.std())

    # Entropy (binned)
    hist, _ = np.histogram(brightness.ravel(), bins=64, range=(0, 256))
    hist = hist / (hist.sum() + 1e-8)
    entropy = -np.sum(hist * np.log2(hist + 1e-12))
    features.append(entropy)

    # ── Percentiles ──────────────────────────────
    features.append(np.percentile(r, 5))
    features.append(np.percentile(r, 95))
    features.append(np.percentile(g, 5))
    features.append(np.percentile(g, 95))
    features.append(np.percentile(b, 5))
    features.append(np.percentile(b, 95))

    # ── Advanced ─────────────────────────────────
    color_var = np.var(arr, axis=2).mean()
    features.append(color_var)

    skin_tone = (r.mean() - g.mean()) / (r.mean() + g.mean() + 1e-8)
    features.append(skin_tone)

    uniformity = 1.0 - (brightness.std() / (brightness.mean() + 1e-8))
    features.append(uniformity)

    features.append(float(skew(r.ravel())))
    features.append(float(kurtosis(r.ravel())))

    return np.array(features, dtype=np.float64)
