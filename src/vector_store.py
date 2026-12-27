"""FAISS vector store for exact cosine similarity search over fabric embeddings.

Uses FAISS IndexFlatIP (exact inner product). Because CLIP embeddings are
L2-normalized to unit length, inner product equals cosine similarity.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

import faiss
import numpy as np
import pandas as pd

from config import (
    CLIP_MODEL_ID,
    EXPECTED_EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
)
from src.dataset import compute_dataset_fingerprint


class EmptyIndexError(RuntimeError):
    """Raised when searching an index that contains zero vectors."""


class StaleIndexError(RuntimeError):
    """Raised when the saved index does not match the current dataset metadata."""


class VectorStore:
    """Manages a FAISS IndexFlatIP index, its manifest, and metadata alignment."""

    INDEX_TYPE = "IndexFlatIP"

    def __init__(self, dimension: int = EXPECTED_EMBEDDING_DIM) -> None:
        self.dimension = int(dimension)
        self.index: faiss.IndexFlatIP = self.create_index(self.dimension)
        self.manifest: dict[str, Any] = {}

    @staticmethod
    def create_index(dimension: int = EXPECTED_EMBEDDING_DIM) -> faiss.IndexFlatIP:
        """Create a new empty FAISS IndexFlatIP."""
        if dimension <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dimension}")
        return faiss.IndexFlatIP(dimension)

    @property
    def total_vectors(self) -> int:
        """Return the number of vectors currently stored in the FAISS index."""
        return int(self.index.ntotal)

    def add_embeddings(self, embeddings: np.ndarray) -> None:
        """Add L2-normalized float32 embeddings of shape (N, dimension) to the index."""
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings shape (N, {self.dimension}), got {arr.shape}"
            )
        if arr.shape[0] == 0:
            raise ValueError("Cannot add empty embeddings array to FAISS index.")
        self.index.add(arr)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Search the FAISS index for the top_k most similar vectors.

        Args:
            query_embedding: 1D (dim,) or 2D (1, dim) normalized float32 vector.
            top_k: Number of top matches to retrieve.

        Returns:
            Tuple of (scores, indices) as 1D arrays sorted in descending order
            of cosine similarity.
        """
        if self.total_vectors == 0:
            raise EmptyIndexError(
                "FAISS index is empty (0 vectors). "
                "Run 'python -m scripts.build_index' to build the index."
            )

        query = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.shape != (1, self.dimension):
            raise ValueError(
                f"Expected query shape (1, {self.dimension}), got {query.shape}"
            )

        k = min(max(1, int(top_k)), self.total_vectors)
        scores, indices = self.index.search(query, k)
        return scores[0], indices[0]

    @staticmethod
    def map_results_to_metadata(
        scores: np.ndarray,
        indices: np.ndarray,
        metadata_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Map FAISS row indices and cosine scores to image metadata records."""
        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
            row_idx = int(idx)
            if row_idx < 0 or row_idx >= len(metadata_df):
                continue
            row = metadata_df.iloc[row_idx]
            results.append(
                {
                    "rank": rank,
                    "index_row": row_idx,
                    "image_id": str(row["image_id"]),
                    "filename": str(row["filename"]),
                    "relative_path": str(row["relative_path"]),
                    "category": str(row["category"]),
                    "original_source": str(row["original_source"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "cosine_similarity": float(score),
                }
            )
        results.sort(key=lambda item: item["cosine_similarity"], reverse=True)
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return results

    def save(
        self,
        metadata_df: pd.DataFrame,
        index_path: Union[str, Path] = FAISS_INDEX_PATH,
        manifest_path: Union[str, Path] = INDEX_METADATA_PATH,
        model_id: str = CLIP_MODEL_ID,
        color_features_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save the FAISS index and manifest JSON, validating count alignment."""
        if self.total_vectors != len(metadata_df):
            raise ValueError(
                f"Cannot save index: vector count ({self.total_vectors}) does not match "
                f"metadata row count ({len(metadata_df)})."
            )

        idx_path = Path(index_path)
        man_path = Path(manifest_path)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        man_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(idx_path))

        manifest: dict[str, Any] = {
            "model_id": model_id,
            "embedding_dimension": self.dimension,
            "indexed_image_count": self.total_vectors,
            "dataset_fingerprint": compute_dataset_fingerprint(metadata_df),
            "index_type": self.INDEX_TYPE,
            "build_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if color_features_config is not None:
            manifest["color_features"] = color_features_config

        man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.manifest = manifest
        return manifest

    @classmethod
    def load(
        cls,
        metadata_df: pd.DataFrame,
        index_path: Union[str, Path] = FAISS_INDEX_PATH,
        manifest_path: Union[str, Path] = INDEX_METADATA_PATH,
        verify_fingerprint: bool = True,
    ) -> "VectorStore":
        """Load a saved FAISS index and validate it against metadata.csv."""
        idx_path = Path(index_path)
        man_path = Path(manifest_path)

        if not idx_path.is_file():
            raise FileNotFoundError(
                f"FAISS index not found at {idx_path}. "
                "Run 'python -m scripts.build_index' first."
            )
        if not man_path.is_file():
            raise FileNotFoundError(
                f"Index manifest not found at {man_path}. "
                "Run 'python -m scripts.build_index' first."
            )

        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(idx_path))

        store = cls(dimension=int(index.d))
        store.index = index
        store.manifest = manifest

        if store.total_vectors == 0:
            raise EmptyIndexError(
                "Loaded FAISS index is empty. Run 'python -m scripts.build_index'."
            )

        if store.total_vectors != len(metadata_df):
            raise StaleIndexError(
                f"Index count ({store.total_vectors}) != metadata count ({len(metadata_df)}). "
                "Dataset has changed; rebuild with: python -m scripts.build_index"
            )

        if int(manifest.get("indexed_image_count", -1)) != store.total_vectors:
            raise StaleIndexError(
                "Index manifest count does not match FAISS index count. "
                "Rebuild with: python -m scripts.build_index"
            )

        if verify_fingerprint:
            current_fp = compute_dataset_fingerprint(metadata_df)
            saved_fp = manifest.get("dataset_fingerprint")
            if saved_fp != current_fp:
                raise StaleIndexError(
                    "Dataset metadata fingerprint changed since the index was built. "
                    "Rebuild with: python -m scripts.build_index"
                )

        return store
