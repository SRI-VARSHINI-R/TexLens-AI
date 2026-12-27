"""CLIP image embedding generation and L2 normalization for TexLens AI.

Uses Hugging Face Transformers (openai/clip-vit-base-patch32) to convert
textile images into 512-dimensional L2-normalized float32 vectors suitable
for exact cosine similarity search via FAISS IndexFlatIP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import (
    CLIP_MODEL_ID,
    DEFAULT_BATCH_SIZE,
    EXPECTED_EMBEDDING_DIM,
)
from src.preprocessing import ImageSource, load_and_preprocess_image


def select_device(preferred_device: str | None = None) -> str:
    """Detect CUDA availability and default to CPU when CUDA is unavailable."""
    if preferred_device is not None:
        return preferred_device
    return "cuda" if torch.cuda.is_available() else "cpu"


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array along the last axis.

    L2 normalization ensures every vector has unit length (norm = 1.0),
    which makes inner product (dot product) mathematically identical to
    cosine similarity.
    """
    arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.clip(norms, a_min=1e-12, a_max=None)
    normalized = arr / safe_norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


class ImageEmbedder:
    """Generates L2-normalized CLIP image embeddings on CPU or GPU."""

    def __init__(
        self,
        model_id: str = CLIP_MODEL_ID,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.model_id = model_id
        self.device = select_device(device)
        self.batch_size = max(1, int(batch_size))

        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()

        self.embedding_dim = int(self.model.config.projection_dim)
        if self.embedding_dim != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Expected CLIP projection_dim={EXPECTED_EMBEDDING_DIM}, "
                f"got {self.embedding_dim}"
            )

    @staticmethod
    def _extract_tensor(outputs: object) -> torch.Tensor:
        """Handle both raw tensor returns and model output objects across transformers versions."""
        if isinstance(outputs, torch.Tensor):
            return outputs
        if hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
            return outputs.image_embeds
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        raise TypeError(f"Unexpected output type from get_image_features: {type(outputs)}")

    def _encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Run CLIP processor + projected image encoder on a batch of RGB PIL images."""
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.inference_mode():
            raw_features = self.model.get_image_features(pixel_values=pixel_values)
            tensor_features = self._extract_tensor(raw_features)

        np_features = tensor_features.detach().cpu().numpy().astype(np.float32)
        if np_features.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {np_features.shape[1]}"
            )
        return l2_normalize(np_features)

    def embed_image(self, source: ImageSource) -> np.ndarray:
        """Validate, preprocess, and embed a single image into a 1D (512,) vector."""
        rgb_image = load_and_preprocess_image(source)
        batch_embeddings = self._encode_pil_batch([rgb_image])
        return np.ascontiguousarray(batch_embeddings[0], dtype=np.float32)

    def embed_batch(
        self,
        sources: Iterable[ImageSource],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Validate, preprocess, and embed a sequence of images in batches.

        Args:
            sources: Iterable of file paths, PIL images, bytes, or streams.
            show_progress: Whether to print batch progress.

        Returns:
            Contiguous float32 NumPy array of shape (N, 512), L2-normalized.
        """
        source_list = list(sources)
        total = len(source_list)
        if total == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        all_embeddings: list[np.ndarray] = []
        for start in range(0, total, self.batch_size):
            end = min(start + self.batch_size, total)
            batch_sources = source_list[start:end]
            pil_batch = [load_and_preprocess_image(src) for src in batch_sources]
            batch_vecs = self._encode_pil_batch(pil_batch)
            all_embeddings.append(batch_vecs)

            if show_progress:
                pct = (end / total) * 100
                print(f"\rEmbedding images: {end}/{total} ({pct:.1f}%)", end="", flush=True)

        if show_progress:
            print()

        stacked = np.vstack(all_embeddings)
        return np.ascontiguousarray(stacked, dtype=np.float32)


def save_embeddings(embeddings: np.ndarray, path: Union[str, Path]) -> Path:
    """Save contiguous float32 embeddings array to disk (.npy)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(embeddings, dtype=np.float32)
    np.save(target, arr)
    return target


def load_embeddings(path: Union[str, Path]) -> np.ndarray:
    """Load embeddings array from disk (.npy)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {target}")
    return np.ascontiguousarray(np.load(target), dtype=np.float32)
