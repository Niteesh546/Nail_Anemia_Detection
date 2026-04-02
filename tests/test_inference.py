#!/usr/bin/env python3
"""
Unit tests for the inference pipeline.

Tests feature extraction, model loading, and prediction flow.
Run with: pytest tests/test_inference.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import IMAGE_SIZE, NUM_FEATURES
from src.inference.pipeline import (
    PredictionResult,
    extract_handcrafted_features,
)


# ── Fixtures ─────────────────────────────────────────

@pytest.fixture
def dummy_image():
    """Create a simple synthetic nail image for testing."""
    arr = np.random.randint(100, 220, size=(224, 224, 3), dtype=np.uint8)
    # Make it slightly pink (simulate healthy nail)
    arr[:, :, 0] = np.clip(arr[:, :, 0] + 30, 0, 255)  # bump red
    return Image.fromarray(arr)


@pytest.fixture
def pale_image():
    """Create a pale synthetic nail image (simulate anemic)."""
    arr = np.full((224, 224, 3), 200, dtype=np.uint8)
    arr += np.random.randint(-10, 10, size=(224, 224, 3), dtype=np.int16).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr.astype(np.uint8))


# ── Feature extraction tests ────────────────────────

class TestFeatureExtraction:
    """Tests for handcrafted feature extraction."""

    def test_returns_numpy_array(self, dummy_image):
        features = extract_handcrafted_features(dummy_image)
        assert isinstance(features, np.ndarray)

    def test_feature_count(self, dummy_image):
        features = extract_handcrafted_features(dummy_image)
        # Should produce the expected number of features
        assert len(features) >= 60, f"Expected ≥60 features, got {len(features)}"

    def test_no_nans(self, dummy_image):
        features = extract_handcrafted_features(dummy_image)
        assert not np.any(np.isnan(features)), "Features contain NaN values"

    def test_no_infs(self, dummy_image):
        features = extract_handcrafted_features(dummy_image)
        assert not np.any(np.isinf(features)), "Features contain Inf values"

    def test_brightness_in_range(self, dummy_image):
        features = extract_handcrafted_features(dummy_image)
        brightness_mean = features[0]
        assert 0 <= brightness_mean <= 255, f"Brightness mean out of range: {brightness_mean}"

    def test_pale_vs_pink_features_differ(self, dummy_image, pale_image):
        features_pink = extract_handcrafted_features(dummy_image)
        features_pale = extract_handcrafted_features(pale_image)
        # Features should be different between pink and pale images
        assert not np.allclose(features_pink, features_pale)

    def test_accepts_different_sizes(self):
        """Feature extraction should work on images of any size."""
        for size in [(100, 100), (300, 400), (50, 200)]:
            img = Image.fromarray(
                np.random.randint(0, 255, size=(*size, 3), dtype=np.uint8)
            )
            features = extract_handcrafted_features(img)
            assert len(features) >= 60

    def test_deterministic(self, dummy_image):
        """Same image should produce same features."""
        f1 = extract_handcrafted_features(dummy_image)
        f2 = extract_handcrafted_features(dummy_image)
        np.testing.assert_array_equal(f1, f2)


# ── PredictionResult tests ──────────────────────────

class TestPredictionResult:
    def test_to_dict(self):
        result = PredictionResult(
            prediction="anemia",
            probability=0.72,
            threshold=0.10,
            is_anemic=True,
            recommendation="POSITIVE — confirm with blood test",
        )
        d = result.to_dict()
        assert d["prediction"] == "anemia"
        assert d["probability"] == 0.72
        assert d["is_anemic"] is True

    def test_to_json(self):
        result = PredictionResult(
            prediction="normal",
            probability=0.05,
            threshold=0.10,
            is_anemic=False,
            recommendation="NEGATIVE",
        )
        json_str = result.to_json()
        assert '"prediction": "normal"' in json_str
        assert '"is_anemic": false' in json_str


# ── Pipeline integration tests ──────────────────────

class TestPipelineIntegration:
    """Integration tests (require model files to exist)."""

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parent.parent / "checkpoints" / "mlp_model.joblib").exists(),
        reason="Model checkpoint not found — skipping integration tests",
    )
    def test_end_to_end_inference(self, dummy_image):
        from src.inference.pipeline import InferencePipeline

        pipeline = InferencePipeline(mode="balanced")
        result = pipeline.predict(dummy_image)

        assert result.prediction in ("anemia", "normal")
        assert 0.0 <= result.probability <= 1.0
        assert isinstance(result.recommendation, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
