"""Dataset loading, metadata validation, and fingerprinting utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

import pandas as pd

from config import BASE_DIR, METADATA_PATH

REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "image_id",
    "filename",
    "relative_path",
    "category",
    "original_source",
    "width",
    "height",
)


def load_metadata(metadata_path: Union[str, Path] = METADATA_PATH) -> pd.DataFrame:
    """Load and validate the dataset metadata CSV.

    Args:
        metadata_path: Path to metadata.csv.

    Returns:
        Validated pandas DataFrame sorted in index order.

    Raises:
        FileNotFoundError: If metadata.csv does not exist.
        ValueError: If required columns are missing or metadata is empty.
    """
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset metadata not found at {path}. "
            "Run 'python -m scripts.prepare_dataset' first."
        )

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Metadata file {path} is missing required columns: {missing_cols}"
        )

    if df.empty:
        raise ValueError(f"Metadata file {path} contains 0 rows.")

    return df


def resolve_image_path(relative_path: str, base_dir: Path = BASE_DIR) -> Path:
    """Resolve a stored relative path against the project root."""
    return (base_dir / relative_path).resolve()


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint for the indexed dataset.

    Used to detect if metadata.csv has changed since the FAISS index was built.
    """
    hasher = hashlib.sha256()
    hasher.update(str(len(df)).encode("utf-8"))
    for _, row in df.iterrows():
        line = f"{row['image_id']}|{row['filename']}|{row['relative_path']}|{row['category']}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()
