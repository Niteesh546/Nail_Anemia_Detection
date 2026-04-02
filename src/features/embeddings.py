"""
Embedding utilities.

Save / load / merge embedding arrays, plus convenience functions for
combining ResNet50 embeddings with handcrafted features.
"""

from pathlib import Path

import numpy as np


def save_embeddings(
    path: str | Path,
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray | None = None,
    feature_names: list[str] | None = None,
) -> None:
    """Save embeddings and metadata to a compressed .npz file.

    Args:
        path: Output file path (should end in .npz).
        embeddings: (N, D) float array.
        labels: (N,) int array.
        patient_ids: Optional (N,) array of patient IDs.
        feature_names: Optional list of D feature names.
    """
    data = {"embeddings": embeddings, "labels": labels}
    if patient_ids is not None:
        data["patient_ids"] = patient_ids
    if feature_names is not None:
        data["feature_names"] = np.array(feature_names, dtype=object)

    np.savez_compressed(str(path), **data)
    print(f"Saved embeddings → {path}  (shape {embeddings.shape})")


def load_embeddings(
    path: str | Path,
) -> dict[str, np.ndarray]:
    """Load embeddings from a .npz file.

    Returns:
        Dict with at least 'embeddings' and 'labels' keys.
    """
    data = np.load(str(path), allow_pickle=True)
    result = {key: data[key] for key in data.files}
    print(
        f"Loaded embeddings from {path}  "
        f"(shape {result['embeddings'].shape})"
    )
    return result


def merge_features(
    *feature_arrays: np.ndarray,
) -> np.ndarray:
    """Concatenate multiple feature arrays along the feature axis.

    All arrays must have the same number of samples (axis 0).

    Returns:
        Merged (N, D_total) array.
    """
    if not feature_arrays:
        raise ValueError("At least one feature array is required")

    n_samples = feature_arrays[0].shape[0]
    for i, arr in enumerate(feature_arrays):
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"Array {i} has {arr.shape[0]} samples, expected {n_samples}"
            )

    return np.concatenate(feature_arrays, axis=1)


def normalize_embeddings(
    embeddings: np.ndarray,
    method: str = "l2",
) -> np.ndarray:
    """Normalise embedding vectors.

    Args:
        embeddings: (N, D) array.
        method: 'l2' for L2 normalisation, 'zscore' for zero-mean unit-var.

    Returns:
        Normalised (N, D) array.
    """
    if method == "l2":
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return embeddings / norms
    elif method == "zscore":
        mean = embeddings.mean(axis=0, keepdims=True)
        std = embeddings.std(axis=0, keepdims=True)
        std = np.maximum(std, 1e-8)
        return (embeddings - mean) / std
    else:
        raise ValueError(f"Unknown normalisation method: {method}")
