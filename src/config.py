"""
Configuration constants for the Nail Anemia Detection system.

Centralises all paths, hyper-parameters, feature names, and model
settings so that every module draws from a single source of truth.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment" / "app"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"

MODEL_PATH = CHECKPOINTS_DIR / "mlp_model.joblib"
SCALER_PATH = CHECKPOINTS_DIR / "feature_scaler.joblib"
THRESHOLD_PATH = CHECKPOINTS_DIR / "optimal_threshold.txt"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"

# ──────────────────────────────────────────────
# Image settings
# ──────────────────────────────────────────────
IMAGE_SIZE = (224, 224)
IMAGE_MEAN = [0.485, 0.456, 0.406]  # ImageNet defaults
IMAGE_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Labels
# ──────────────────────────────────────────────
LABEL_NORMAL = 0
LABEL_ANEMIC = 1
LABEL_NAMES = {LABEL_NORMAL: "normal", LABEL_ANEMIC: "anemia"}

# ──────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────
# Names of the 68+ handcrafted features (order matters for the scaler)
FEATURE_GROUPS = {
    "pallor": [
        "brightness_mean", "brightness_std", "brightness_median",
        "brightness_p10", "brightness_p25", "brightness_p75", "brightness_p90",
        "white_pixel_ratio", "pink_pixel_ratio", "pallor_ratio",
    ],
    "redness": [
        "r_mean", "r_std", "r_median",
        "redness_index_mean", "redness_index_std",
        "r_dominance_ratio",
    ],
    "color_ratios": [
        "rg_ratio_mean", "rg_ratio_std",
        "rb_ratio_mean", "rb_ratio_std",
        "hemoglobin_proxy_mean", "hemoglobin_proxy_std",
        "cyanosis_index_mean",
    ],
    "saturation": [
        "saturation_mean", "saturation_std", "saturation_median",
        "saturation_p10", "saturation_p90",
        "low_sat_ratio", "high_sat_ratio",
    ],
    "spatial": [
        "top_brightness", "bottom_brightness",
        "tb_gradient", "tb_gradient_ratio",
        "center_brightness", "edge_brightness",
        "ce_diff", "ce_ratio",
    ],
    "green_blue": [
        "g_mean", "g_std", "b_mean", "b_std",
        "gb_ratio_mean",
    ],
    "hsv": [
        "hue_mean", "hue_std", "hue_median",
        "value_mean", "value_std",
    ],
    "texture": [
        "gradient_magnitude_mean", "gradient_magnitude_std",
        "local_contrast_mean", "local_contrast_std",
        "entropy",
    ],
    "percentiles": [
        "r_p5", "r_p95", "g_p5", "g_p95", "b_p5", "b_p95",
    ],
    "advanced": [
        "color_variance", "skin_tone_index",
        "nail_bed_uniformity", "r_skewness", "r_kurtosis",
    ],
}

ALL_FEATURE_NAMES: list[str] = []
for group_features in FEATURE_GROUPS.values():
    ALL_FEATURE_NAMES.extend(group_features)

NUM_FEATURES = len(ALL_FEATURE_NAMES)

# ──────────────────────────────────────────────
# Model hyper-parameters
# ──────────────────────────────────────────────
# MLP hidden layers
MLP_HIDDEN_SIZES = [128, 64]
MLP_DROPOUT = 0.3
MLP_LEARNING_RATE = 1e-3
MLP_WEIGHT_DECAY = 1e-4

# Training
DEFAULT_EPOCHS = 100
DEFAULT_PATIENCE = 15
DEFAULT_BATCH_SIZE = 32

# Ensemble
ENSEMBLE_ESTIMATORS = {
    "lr_C": 0.1,
    "rf_n_estimators": 200,
    "gb_n_estimators": 200,
}

# ──────────────────────────────────────────────
# Thresholds
# ──────────────────────────────────────────────
THRESHOLD_HIGH_RECALL = 0.255   # 100 % recall mode
THRESHOLD_BALANCED = 0.10       # balanced accuracy / recall

# ──────────────────────────────────────────────
# Cross-validation
# ──────────────────────────────────────────────
N_CV_FOLDS = 5

# ──────────────────────────────────────────────
# Deployment
# ──────────────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 8080

# ──────────────────────────────────────────────
# Random seeds
# ──────────────────────────────────────────────
RANDOM_SEED = 42
