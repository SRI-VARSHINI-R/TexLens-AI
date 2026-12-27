"""Day 2 unit and integration tests for HSV colour features and hybrid search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from config import (
    COLOR_FEATURE_DIM,
    COLOR_HUE_BINS,
    COLOR_SAT_BINS,
    EXPECTED_EMBEDDING_DIM,
)
from src.color_features import (
    extract_color_features_batch,
    extract_hsv_histogram,
    histogram_intersection,
    save_color_features,
)
from src.embedding import ImageEmbedder, l2_normalize
from src.search import (
    compare_baseline_vs_hybrid,
    search_hybrid_fabrics,
    search_similar_fabrics,
    validate_hybrid_weights,
)
from src.vector_store import VectorStore


# ---------------------------------------------------------------------------
# HSV Colour feature tests
# ---------------------------------------------------------------------------

def test_hsv_histogram_dimension_normalization_and_similarity(tmp_path: Path) -> None:
    red_path = tmp_path / "red.png"
    blue_path = tmp_path / "blue.png"
    Image.new("RGB", (64, 64), color=(220, 20, 20)).save(red_path)
    Image.new("RGB", (64, 64), color=(20, 20, 220)).save(blue_path)

    hist_red = extract_hsv_histogram(red_path)
    hist_blue = extract_hsv_histogram(blue_path)

    assert hist_red.shape == (COLOR_FEATURE_DIM,)
    assert hist_red.dtype == np.float32
    assert np.isclose(hist_red.sum(), 1.0, atol=1e-5)
    assert np.isclose(hist_blue.sum(), 1.0, atol=1e-5)

    same_score = histogram_intersection(hist_red, hist_red)
    diff_score = histogram_intersection(hist_red, hist_blue)

    assert same_score == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= diff_score <= 1.0
    assert diff_score < same_score


def test_weight_validation() -> None:
    vw, cw = validate_hybrid_weights(0.8, 0.2)
    assert vw == pytest.approx(0.8)
    assert cw == pytest.approx(0.2)

    with pytest.raises(ValueError):
        validate_hybrid_weights(0.7, 0.5)

    with pytest.raises(ValueError):
        validate_hybrid_weights(-0.1, 1.1)


def test_missing_index_handling(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "image_id": "TEX_0001",
                "filename": "a.jpg",
                "relative_path": "data/images/a.jpg",
                "category": "striped",
                "original_source": "test",
                "width": 64,
                "height": 64,
            }
        ]
    )
    with pytest.raises(FileNotFoundError):
        VectorStore.load(
            metadata_df=df,
            index_path=tmp_path / "missing.index",
            manifest_path=tmp_path / "missing.json",
        )


def test_hybrid_score_calculation_and_reranking(tmp_path: Path) -> None:
    """Verify that colour similarity can re-rank candidates when colour weight is high."""
    # Create 6 images: item 0 is blue, item 1..5 are red/green/etc.
    # Give item 1 a slightly higher CLIP cosine similarity to query than item 0,
    # but give item 0 identical colour to query so hybrid re-ranking promotes item 0.
    colors = [
        ("blue_match", (20, 40, 220)),
        ("red_1", (220, 30, 30)),
        ("red_2", (210, 40, 30)),
        ("green_1", (30, 200, 30)),
        ("yellow_1", (230, 220, 30)),
        ("purple_1", (160, 30, 200)),
    ]
    rows = []
    paths = []
    for idx, (name, rgb) in enumerate(colors, start=1):
        p = tmp_path / f"TEX_{idx:04d}.png"
        Image.new("RGB", (64, 64), color=rgb).save(p)
        paths.append(p)
        rows.append(
            {
                "image_id": f"TEX_{idx:04d}",
                "filename": p.name,
                "relative_path": str(p),
                "category": name,
                "original_source": "unit-test",
                "width": 64,
                "height": 64,
            }
        )

    df = pd.DataFrame(rows)
    color_feats = extract_color_features_batch(
        paths, hue_bins=COLOR_HUE_BINS, sat_bins=COLOR_SAT_BINS, show_progress=False
    )

    # Synthetic normalized CLIP embeddings where query is close to item 1 (red_1)
    # and slightly less close to item 0 (blue_match)
    vecs = np.zeros((6, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
    vecs[0, 0] = 0.85
    vecs[0, 1] = 0.52
    vecs[1, 0] = 0.98
    vecs[1, 1] = 0.19
    for i in range(2, 6):
        vecs[i, i] = 1.0
    vecs = l2_normalize(vecs)

    store = VectorStore(dimension=EXPECTED_EMBEDDING_DIM)
    store.add_embeddings(vecs)

    class _MockEmbedder:
        def embed_image(self, _img: object) -> np.ndarray:
            q = np.zeros((EXPECTED_EMBEDDING_DIM,), dtype=np.float32)
            q[0] = 1.0
            return l2_normalize(q)

    # Query image is blue -> matches item 0 in colour
    query_img = paths[0]
    res = search_hybrid_fabrics(
        image_source=query_img,
        top_k=5,
        visual_weight=0.3,
        color_weight=0.7,
        embedder=_MockEmbedder(),  # type: ignore[arg-type]
        vector_store=store,
        metadata_df=df,
        color_features=color_feats,
    )

    assert res["top_k"] == 5
    assert res["results"][0]["image_id"] == "TEX_0001"
    # Verify exact hybrid score formula on rank 1
    r0 = res["results"][0]
    expected_hybrid = 0.3 * r0["visual_score"] + 0.7 * r0["color_score"]
    assert r0["hybrid_score"] == pytest.approx(expected_hybrid, abs=1e-5)


# ---------------------------------------------------------------------------
# Real CLIP + FAISS + HSV integration test
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_embedder() -> ImageEmbedder:
    return ImageEmbedder()


def test_baseline_hybrid_and_comparison_integration(
    real_embedder: ImageEmbedder, tmp_path: Path
) -> None:
    colors = [
        ("red", (220, 30, 30)),
        ("green", (30, 200, 30)),
        ("blue", (30, 40, 220)),
        ("yellow", (230, 220, 30)),
        ("purple", (160, 30, 200)),
        ("cyan", (30, 210, 210)),
    ]
    rows = []
    paths = []
    for idx, (name, rgb) in enumerate(colors, start=1):
        p = tmp_path / f"TEX_{idx:04d}_{name}.png"
        Image.new("RGB", (96, 96), color=rgb).save(p)
        paths.append(p)
        rows.append(
            {
                "image_id": f"TEX_{idx:04d}",
                "filename": p.name,
                "relative_path": str(p),
                "category": name,
                "original_source": "integration-test",
                "width": 96,
                "height": 96,
            }
        )

    df = pd.DataFrame(rows)
    embeddings = real_embedder.embed_batch(paths, show_progress=False)
    color_feats = extract_color_features_batch(paths, show_progress=False)

    c_path = tmp_path / "color_features.npy"
    save_color_features(color_feats, c_path)

    store = VectorStore(dimension=EXPECTED_EMBEDDING_DIM)
    store.add_embeddings(embeddings)

    baseline = search_similar_fabrics(
        image_source=paths[2],
        top_k=5,
        embedder=real_embedder,
        vector_store=store,
        metadata_df=df,
    )
    hybrid = search_hybrid_fabrics(
        image_source=paths[2],
        top_k=5,
        visual_weight=0.8,
        embedder=real_embedder,
        vector_store=store,
        metadata_df=df,
        color_features=color_feats,
    )
    comparison = compare_baseline_vs_hybrid(
        image_source=paths[2],
        top_k=5,
        visual_weight=0.8,
        embedder=real_embedder,
        vector_store=store,
        metadata_df=df,
        color_features=color_feats,
    )

    assert baseline["top_k"] == 5
    assert hybrid["top_k"] == 5
    assert hybrid["results"][0]["category"] == "blue"
    assert hybrid["results"][0]["hybrid_score"] == pytest.approx(1.0, abs=1e-4)
    assert len(comparison["baseline_results"]) == 5
    assert len(comparison["hybrid_results"]) == 5
    assert "rank_change" in comparison["hybrid_results"][0]
