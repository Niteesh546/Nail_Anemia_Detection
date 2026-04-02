# Nail Anemia Detection

A machine learning system for detecting anemia from fingernail images using handcrafted color features and ensemble methods.

## Overview

This project develops a screening tool for anemia detection using fingernail images. The system extracts medically-relevant color features (pallor indices, redness measures, hemoglobin proxies) and uses an ensemble of classifiers to predict anemia risk.

**Key Result:** The model achieves **100% recall** (catches all anemic patients) at the cost of lower specificity, making it suitable as a **pre-screening tool** followed by confirmatory blood testing.

## Performance Summary

| Metric | Value |
|--------|-------|
| **Patient-level AUC** | 0.77 |
| **Recall (Sensitivity)** | 100% |
| **Specificity** | 17.1% |
| **Accuracy** | 68.8% |
| **Threshold** | 0.255 |

### Alternative Balanced Model

For applications requiring better balance:

| Metric | Value |
|--------|-------|
| **Accuracy** | 73% |
| **Recall** | 90% |
| **Specificity** | 46% |
| **F1 Score** | 0.81 |
| **AUC** | 0.75 |

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/nail-anemia-detection.git
cd nail-anemia-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- PyTorch 2.0+
- scikit-learn 1.1+
- NumPy, Pandas, Pillow
- Flask (for deployment)

## Quick Start

### Inference on a Single Image

```bash
# Using the trained model
python scripts/inference.py --image path/to/nail.jpg

# With detailed output
python scripts/inference.py --image nail.jpg --details

# Save results to JSON
python scripts/inference.py --image nail.jpg --output results.json
```

### Using the Python API

```python
import joblib
import numpy as np
from PIL import Image
from src.inference.pipeline import InferencePipeline

# Simple inference
pipeline = InferencePipeline(mode="high_recall")
result = pipeline.predict("nail.jpg")
print(result.prediction, result.probability)
```

## Training Pipeline

### 1. Data Preparation

```bash
python scripts/prepare_data.py --data-dir data/raw
```

### 2. Feature Extraction

```bash
python scripts/feature_engineering.py
```

Extracts 68+ handcrafted features including pallor indicators, redness measures, color ratios, saturation, spatial features, and texture.

### 3. Model Training

```bash
python scripts/train_model.py --embeddings data/embeddings.npz --output-dir checkpoints/exp1
```

### 4. Cross-Validation

```bash
python scripts/run_cross_validation.py
```

## Deployment

### Flask API

```bash
cd deployment/app
python app.py
# Test: curl -X POST -F "image=@nail.jpg" http://localhost:8080/predict
```

### Docker

```bash
docker build -t nail-anemia-api deployment/app/
docker run -p 8080:8080 nail-anemia-api
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Predict anemia from image |

## Project Structure

```
nail-anemia-detection/
├── README.md                   # This file
├── REPORT.md                   # Detailed technical report
├── requirements.txt            # Python dependencies
├── src/                        # Core source modules
│   ├── config.py               # Configuration constants
│   ├── data/                   # Dataset, splits, verification
│   ├── features/               # ResNet50 extractor, embeddings
│   ├── training/               # Classifier, trainer, losses, ensemble, metrics
│   ├── inference/              # Pipeline, TTA, MedGemma
│   ├── preprocessing/          # Transforms, harmonisation, reference
│   ├── evaluation/             # Cross-validation, threshold optimisation
│   └── utils/                  # Seed, reproducibility
├── scripts/                    # Executable scripts
├── deployment/app/             # Flask API + Docker
├── data/splits/                # Data split CSVs
├── checkpoints/                # Saved models
└── tests/                      # Unit tests
```

## Dataset

> Asare, Justice Williams; APPIAHENE, PETER; DONKOH, EMMANUEL (2022),
> "Detection of Anemia using Colour of the Fingernails Image Datasets from Ghana",
> Mendeley Data, V1, doi: 10.17632/2xx4j3kjg2.1

## License

MIT License — see [LICENSE](LICENSE) file.

---

**Note**: This tool is for research purposes only and should not be used as a substitute for professional medical diagnosis. Always confirm results with proper blood tests.
