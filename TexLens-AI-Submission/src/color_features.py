"""HSV colour histogram extraction and histogram intersection for TexLens AI.

Converts RGB textile images to HSV colour space using OpenCV, computes a
compact L1-normalized 2D Hue-Saturation (H-S) histogram, and compares
histograms using histogram intersection in [0.0, 1.0].
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

import cv2
import numpy as np

from config import COLOR_HUE_BINS, COLOR_SAT_BINS
from src.preprocessing import ImageSource, load_and_preprocess_image


def get_color_feature_config(
    hue_bins: int = COLOR_HUE_BINS,
    sat_bins: int = COLOR_SAT_BINS,
) -> dict[str, object]:
    """Return a manifest-friendly dictionary describing colour feature settings."""
    return {
        "color_space": "HSV",
        "hue_bins": int(hue_bins),
        "sat_bins": int(sat_bins),
        "feature_dim": int(hue_bins * sat_bins),
        "normalization": "L1",
        "similarity_metric": "histogram_intersection",
    }


def extract_hsv_histogram(
    source: ImageSource,
    hue_bins: int = COLOR_HUE_BINS,
    sat_bins: int = COLOR_SAT_BINS,
) -> np.ndarray:
    """Extract an L1-normalized 2D Hue-Saturation histogram from an image.

    Args:
        source: File path, PIL Image, bytes, or binary stream.
        hue_bins: Number of Hue bins (OpenCV H range 0..179).
        sat_bins: Number of Saturation bins (OpenCV S range 0..255).

    Returns:
        1D contiguous float32 NumPy array of shape (hue_bins * sat_bins,)
        whose elements sum to 1.0 (or 0.0 for an empty edge case).
    """
    if hue_bins <= 0 or sat_bins <= 0:
        raise ValueError(f"Histogram bins must be positive, got hue={hue_bins}, sat={sat_bins}")

    rgb_image = load_and_preprocess_image(source)
    rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    hsv_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2HSV)

    hist = cv2.calcHist(
        [hsv_array],
        channels=[0, 1],
        mask=None,
        histSize=[hue_bins, sat_bins],
        ranges=[0, 180, 0, 256],
    )
    flat_hist = hist.flatten().astype(np.float32)
    total = float(flat_hist.sum())
    if total > 0.0:
        flat_hist /= total

    return np.ascontiguousarray(flat_hist, dtype=np.float32)


def extract_color_features_batch(
    sources: Iterable[ImageSource],
    hue_bins: int = COLOR_HUE_BINS,
    sat_bins: int = COLOR_SAT_BINS,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract L1-normalized HSV histograms for a sequence of images."""
    source_list = list(sources)
    total = len(source_list)
    dim = hue_bins * sat_bins
    if total == 0:
        return np.empty((0, dim), dtype=np.float32)

    features = np.empty((total, dim), dtype=np.float32)
    for idx, src in enumerate(source_list):
        features[idx] = extract_hsv_histogram(src, hue_bins=hue_bins, sat_bins=sat_bins)
        if show_progress and ((idx + 1) % 50 == 0 or (idx + 1) == total):
            pct = ((idx + 1) / total) * 100
            print(f"\rExtracting HSV colour features: {idx + 1}/{total} ({pct:.1f}%)", end="", flush=True)

    if show_progress:
        print()

    return np.ascontiguousarray(features, dtype=np.float32)


def histogram_intersection(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Compute histogram intersection similarity between two L1-normalized histograms.

    For two L1-normalized histograms (each summing to 1.0),
    sum(min(h1, h2)) lies in [0.0, 1.0], where 1.0 indicates identical
    colour distributions and 0.0 indicates completely disjoint colours.
    """
    a = np.asarray(hist_a, dtype=np.float32)
    b = np.asarray(hist_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Histogram shape mismatch: {a.shape} vs {b.shape}")
    score = float(np.sum(np.minimum(a, b)))
    return float(np.clip(score, 0.0, 1.0))


def save_color_features(features: np.ndarray, path: Union[str, Path]) -> Path:
    """Save contiguous float32 colour feature matrix to disk (.npy)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(features, dtype=np.float32)
    np.save(target, arr)
    return target


def load_color_features(path: Union[str, Path]) -> np.ndarray:
    """Load precomputed colour feature matrix from disk (.npy)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"Colour features file not found at {target}. "
            "Run 'python -m scripts.build_index' to generate it."
        )
    return np.ascontiguousarray(np.load(target), dtype=np.float32)
