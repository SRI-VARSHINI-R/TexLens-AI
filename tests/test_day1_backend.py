"""Day 1 unit and integration tests for TexLens AI backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from config import EXPECTED_EMBEDDING_DIM
from src.embedding import ImageEmbedder, l2_normalize
from src.preprocessing import InvalidImageError, load_and_preprocess_image
from src.search import search_similar_fabrics
from src.vector_store import EmptyIndexError, StaleIndexError, VectorStore


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

def test_rgb_conversion_from_grayscale_and_rgba(tmp_path: Path) -> None:
    gray_path = tmp_path / "gray.png"
    Image.new("L", (64, 64), color=128).save(gray_path)
    rgb_from_gray = load_and_preprocess_image(gray_path)
    assert rgb_from_gray.mode == "RGB"
    assert rgb_from_gray.size == (64, 64)

    rgba_path = tmp_path / "rgba.png"
    Image.new("RGBA", (64, 64), color=(255, 0, 0, 128)).save(rgba_path)
    rgb_from_rgba = load_and_preprocess_image(rgba_path)
    assert rgb_from_rgba.mode == "RGB"
    assert rgb_from_rgba.size == (64, 64)


def test_invalid_image_rejection(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(InvalidImageError):
        load_and_preprocess_image(tmp_path / "does_not_exist.jpg")

    # Unsupported extension
    gif_path = tmp_path / "sample.gif"
    Image.new("RGB", (64, 64)).save(gif_path)
    with pytest.raises(InvalidImageError):
        load_and_preprocess_image(gif_path)

    # Corrupted bytes
    bad_path = tmp_path / "corrupt.jpg"
    bad_path.write_bytes(b"not_a_real_jpeg_stream")
    with pytest.raises(InvalidImageError):
        load_and_preprocess_image(bad_path)

    # Too small dimensions
    tiny_path = tmp_path / "tiny.png"
    Image.new("RGB", (10, 10)).save(tiny_path)
    with pytest.raises(InvalidImageError):
        load_and_preprocess_image(tiny_path)


# ---------------------------------------------------------------------------
# VectorStore unit tests
# ---------------------------------------------------------------------------

def _make_dummy_metadata(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "image_id": f"TEX_{i:04d}",
                "filename": f"TEX_{i:04d}_striped.jpg",
                "relative_path": f"data/images/TEX_{i:04d}_striped.jpg",
                "category": "striped",
                "original_source": "unit-test",
                "width": 128,
                "height": 128,
            }
            for i in range(1, n + 1)
        ]
    )


def test_empty_index_handling() -> None:
    store = VectorStore(dimension=EXPECTED_EMBEDDING_DIM)
    query = l2_normalize(np.ones((EXPECTED_EMBEDDING_DIM,), dtype=np.float32))
    with pytest.raises(EmptyIndexError):
        store.search(query, top_k=5)


def test_faiss_index_count_top5_order_save_reload_and_mapping(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    num_items = 10
    dim = EXPECTED_EMBEDDING_DIM
    raw_vecs = rng.normal(size=(num_items, dim)).astype(np.float32)
    norm_vecs = l2_normalize(raw_vecs)

    # Verify L2 normalization
    norms = np.linalg.norm(norm_vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    df = _make_dummy_metadata(num_items)
    store = VectorStore(dimension=dim)
    store.add_embeddings(norm_vecs)
    assert store.total_vectors == num_items

    index_path = tmp_path / "fabric.index"
    manifest_path = tmp_path / "index_metadata.json"
    store.save(metadata_df=df, index_path=index_path, manifest_path=manifest_path)

    reloaded = VectorStore.load(
        metadata_df=df,
        index_path=index_path,
        manifest_path=manifest_path,
    )
    assert reloaded.total_vectors == num_items

    # Query with vector 3; exact match should be rank 1 with cosine similarity ~1.0
    scores, indices = reloaded.search(norm_vecs[3], top_k=5)
    results = VectorStore.map_results_to_metadata(scores, indices, df)

    assert len(results) == 5
    assert results[0]["image_id"] == "TEX_0004"
    assert results[0]["cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    similarities = [r["cosine_similarity"] for r in results]
    assert similarities == sorted(similarities, reverse=True)

    # Stale metadata detection
    modified_df = df.iloc[:-1].copy()
    with pytest.raises(StaleIndexError):
        VectorStore.load(
            metadata_df=modified_df,
            index_path=index_path,
            manifest_path=manifest_path,
        )


# ---------------------------------------------------------------------------
# Real CLIP model integration test
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_embedder() -> ImageEmbedder:
    return ImageEmbedder()


def test_real_clip_embedding_and_search_pipeline(
    real_embedder: ImageEmbedder, tmp_path: Path
) -> None:
    # Create 6 distinct synthetic RGB swatches for an end-to-end integration test
    colors = [
        ("red", (220, 30, 30)),
        ("green", (30, 200, 30)),
        ("blue", (30, 40, 220)),
        ("yellow", (230, 220, 30)),
        ("purple", (160, 30, 200)),
        ("cyan", (30, 210, 210)),
    ]
    rows = []
    image_paths = []
    for idx, (name, rgb) in enumerate(colors, start=1):
        img_path = tmp_path / f"TEX_{idx:04d}_{name}.png"
        Image.new("RGB", (96, 96), color=rgb).save(img_path)
        image_paths.append(img_path)
        rows.append(
            {
                "image_id": f"TEX_{idx:04d}",
                "filename": img_path.name,
                "relative_path": str(img_path),
                "category": name,
                "original_source": "integration-test",
                "width": 96,
                "height": 96,
            }
        )

    df = pd.DataFrame(rows)
    embeddings = real_embedder.embed_batch(image_paths, show_progress=False)

    assert embeddings.shape == (6, EXPECTED_EMBEDDING_DIM)
    assert embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)

    store = VectorStore(dimension=EXPECTED_EMBEDDING_DIM)
    store.add_embeddings(embeddings)

    # Search using the blue swatch; top match must be blue with score ~1.0
    response = search_similar_fabrics(
        image_source=image_paths[2],
        top_k=5,
        embedder=real_embedder,
        vector_store=store,
        metadata_df=df,
    )

    assert response["top_k"] == 5
    assert response["results"][0]["category"] == "blue"
    assert response["results"][0]["cosine_similarity"] == pytest.approx(1.0, abs=1e-4)
    sims = [r["cosine_similarity"] for r in response["results"]]
    assert sims == sorted(sims, reverse=True)
