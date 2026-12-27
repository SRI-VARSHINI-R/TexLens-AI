"""Baseline, Hybrid, and Comparison textile similarity search for TexLens AI.

Supports:
  - Baseline mode: CLIP image embeddings + FAISS IndexFlatIP cosine similarity.
  - Hybrid mode:   Top-50 FAISS candidates re-ranked using a weighted combination
                   of scaled CLIP visual similarity and HSV colour histogram
                   intersection.
  - Compare mode:  Runs both modes on the same query embedding to inspect
                   ranking and score differences.

Note:
    Neither raw cosine similarity nor the weighted hybrid score is a calibrated
    classification probability or accuracy metric.

Usage:
    python -m src.search --image data/queries/QRY_0001_striped.jpg
    python -m src.search --image data/queries/QRY_0001_striped.jpg --mode hybrid --visual-weight 0.8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    COLOR_FEATURES_PATH,
    DEFAULT_COLOR_WEIGHT,
    DEFAULT_TOP_K,
    DEFAULT_VISUAL_WEIGHT,
    FAISS_INDEX_PATH,
    HYBRID_CANDIDATE_K,
    INDEX_METADATA_PATH,
    METADATA_PATH,
)
from src.color_features import (
    extract_hsv_histogram,
    histogram_intersection,
    load_color_features,
)
from src.dataset import load_metadata
from src.embedding import ImageEmbedder
from src.preprocessing import ImageSource, load_and_preprocess_image
from src.vector_store import VectorStore


def validate_hybrid_weights(visual_weight: float, color_weight: float) -> tuple[float, float]:
    """Validate that visual_weight and color_weight are in [0, 1] and sum to 1."""
    vw = float(visual_weight)
    cw = float(color_weight)
    if vw < 0.0 or vw > 1.0 or cw < 0.0 or cw > 1.0:
        raise ValueError(
            f"Weights must be between 0.0 and 1.0, got visual_weight={vw}, color_weight={cw}."
        )
    if abs((vw + cw) - 1.0) > 1e-5:
        raise ValueError(
            f"visual_weight + color_weight must equal 1.0, got {vw} + {cw} = {vw + cw:.6f}."
        )
    return vw, cw


def _resolve_resources(
    embedder: ImageEmbedder | None,
    vector_store: VectorStore | None,
    metadata_df: pd.DataFrame | None,
    index_path: Path,
    manifest_path: Path,
    metadata_path: Path,
) -> tuple[pd.DataFrame, VectorStore, ImageEmbedder]:
    df = metadata_df if metadata_df is not None else load_metadata(metadata_path)
    store = (
        vector_store
        if vector_store is not None
        else VectorStore.load(df, index_path=index_path, manifest_path=manifest_path)
    )
    active_embedder = embedder if embedder is not None else ImageEmbedder()
    return df, store, active_embedder


def _get_query_name(image_source: ImageSource) -> str:
    return (
        Path(image_source).name
        if isinstance(image_source, (str, Path))
        else "uploaded_image"
    )


def search_similar_fabrics(
    image_source: ImageSource,
    top_k: int = DEFAULT_TOP_K,
    embedder: ImageEmbedder | None = None,
    vector_store: VectorStore | None = None,
    metadata_df: pd.DataFrame | None = None,
    index_path: Path = FAISS_INDEX_PATH,
    manifest_path: Path = INDEX_METADATA_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, Any]:
    """Mode 1: Baseline CLIP + FAISS cosine similarity search."""
    total_start = time.perf_counter()

    df, store, active_embedder = _resolve_resources(
        embedder, vector_store, metadata_df, index_path, manifest_path, metadata_path
    )

    rgb_image = load_and_preprocess_image(image_source)

    embed_start = time.perf_counter()
    query_vector = active_embedder.embed_image(rgb_image)
    embedding_time_ms = (time.perf_counter() - embed_start) * 1000.0

    retrieval_start = time.perf_counter()
    scores, indices = store.search(query_vector, top_k=top_k)
    matches = VectorStore.map_results_to_metadata(scores, indices, df)
    for item in matches:
        item["visual_score"] = float(np.clip((item["cosine_similarity"] + 1.0) / 2.0, 0.0, 1.0))
    retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000.0

    elapsed_sec = time.perf_counter() - total_start

    return {
        "mode": "baseline",
        "query_name": _get_query_name(image_source),
        "top_k": len(matches),
        "embedding_time_ms": embedding_time_ms,
        "retrieval_time_ms": retrieval_time_ms,
        "search_duration_sec": elapsed_sec,
        "search_duration_ms": elapsed_sec * 1000.0,
        "results": matches,
    }


def search_hybrid_fabrics(
    image_source: ImageSource,
    top_k: int = DEFAULT_TOP_K,
    visual_weight: float = DEFAULT_VISUAL_WEIGHT,
    color_weight: float | None = None,
    candidate_k: int = HYBRID_CANDIDATE_K,
    embedder: ImageEmbedder | None = None,
    vector_store: VectorStore | None = None,
    metadata_df: pd.DataFrame | None = None,
    color_features: np.ndarray | None = None,
    index_path: Path = FAISS_INDEX_PATH,
    manifest_path: Path = INDEX_METADATA_PATH,
    metadata_path: Path = METADATA_PATH,
    color_features_path: Path = COLOR_FEATURES_PATH,
) -> dict[str, Any]:
    """Mode 2: Hybrid visual (CLIP) + colour (HSV histogram intersection) search.

    Retrieves up to candidate_k (default 50) candidates from FAISS, scales
    cosine similarity from [-1, 1] to [0, 1], computes HSV histogram
    intersection, and ranks by:
        hybrid_score = visual_weight * visual_score + color_weight * color_score
    """
    total_start = time.perf_counter()

    resolved_cw = (1.0 - float(visual_weight)) if color_weight is None else float(color_weight)
    vw, cw = validate_hybrid_weights(visual_weight, resolved_cw)

    df, store, active_embedder = _resolve_resources(
        embedder, vector_store, metadata_df, index_path, manifest_path, metadata_path
    )
    c_features = (
        color_features
        if color_features is not None
        else load_color_features(color_features_path)
    )
    if len(c_features) != store.total_vectors:
        raise ValueError(
            f"Colour feature count ({len(c_features)}) does not match FAISS index count "
            f"({store.total_vectors}). Rebuild with: python -m scripts.build_index"
        )

    rgb_image = load_and_preprocess_image(image_source)

    embed_start = time.perf_counter()
    query_vector = active_embedder.embed_image(rgb_image)
    query_color_hist = extract_hsv_histogram(rgb_image)
    embedding_time_ms = (time.perf_counter() - embed_start) * 1000.0

    retrieval_start = time.perf_counter()
    pool_k = min(max(int(candidate_k), int(top_k)), store.total_vectors)
    scores, indices = store.search(query_vector, top_k=pool_k)
    candidates = VectorStore.map_results_to_metadata(scores, indices, df)

    for item in candidates:
        row_idx = item["index_row"]
        cos_sim = item["cosine_similarity"]
        visual_score = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))
        color_score = histogram_intersection(query_color_hist, c_features[row_idx])
        hybrid_score = float(np.clip(vw * visual_score + cw * color_score, 0.0, 1.0))
        item["visual_score"] = visual_score
        item["color_score"] = color_score
        item["hybrid_score"] = hybrid_score

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    top_matches = candidates[: min(max(1, int(top_k)), len(candidates))]
    for rank, item in enumerate(top_matches, start=1):
        item["rank"] = rank

    retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000.0
    elapsed_sec = time.perf_counter() - total_start

    return {
        "mode": "hybrid",
        "query_name": _get_query_name(image_source),
        "top_k": len(top_matches),
        "candidate_pool_size": len(candidates),
        "visual_weight": vw,
        "color_weight": cw,
        "embedding_time_ms": embedding_time_ms,
        "retrieval_time_ms": retrieval_time_ms,
        "search_duration_sec": elapsed_sec,
        "search_duration_ms": elapsed_sec * 1000.0,
        "results": top_matches,
    }


def compare_baseline_vs_hybrid(
    image_source: ImageSource,
    top_k: int = DEFAULT_TOP_K,
    visual_weight: float = DEFAULT_VISUAL_WEIGHT,
    color_weight: float | None = None,
    candidate_k: int = HYBRID_CANDIDATE_K,
    embedder: ImageEmbedder | None = None,
    vector_store: VectorStore | None = None,
    metadata_df: pd.DataFrame | None = None,
    color_features: np.ndarray | None = None,
    index_path: Path = FAISS_INDEX_PATH,
    manifest_path: Path = INDEX_METADATA_PATH,
    metadata_path: Path = METADATA_PATH,
    color_features_path: Path = COLOR_FEATURES_PATH,
) -> dict[str, Any]:
    """Run both Baseline and Hybrid search using a single query embedding pass."""
    total_start = time.perf_counter()

    resolved_cw = (1.0 - float(visual_weight)) if color_weight is None else float(color_weight)
    vw, cw = validate_hybrid_weights(visual_weight, resolved_cw)

    df, store, active_embedder = _resolve_resources(
        embedder, vector_store, metadata_df, index_path, manifest_path, metadata_path
    )
    c_features = (
        color_features
        if color_features is not None
        else load_color_features(color_features_path)
    )
    if len(c_features) != store.total_vectors:
        raise ValueError(
            f"Colour feature count ({len(c_features)}) does not match FAISS index count "
            f"({store.total_vectors}). Rebuild with: python -m scripts.build_index"
        )

    rgb_image = load_and_preprocess_image(image_source)

    embed_start = time.perf_counter()
    query_vector = active_embedder.embed_image(rgb_image)
    query_color_hist = extract_hsv_histogram(rgb_image)
    embedding_time_ms = (time.perf_counter() - embed_start) * 1000.0

    # Baseline retrieval
    base_start = time.perf_counter()
    b_scores, b_indices = store.search(query_vector, top_k=top_k)
    baseline_results = VectorStore.map_results_to_metadata(b_scores, b_indices, df)
    for item in baseline_results:
        item["visual_score"] = float(np.clip((item["cosine_similarity"] + 1.0) / 2.0, 0.0, 1.0))
    baseline_retrieval_ms = (time.perf_counter() - base_start) * 1000.0

    # Hybrid retrieval
    hyb_start = time.perf_counter()
    pool_k = min(max(int(candidate_k), int(top_k)), store.total_vectors)
    h_scores, h_indices = store.search(query_vector, top_k=pool_k)
    candidates = VectorStore.map_results_to_metadata(h_scores, h_indices, df)

    for item in candidates:
        row_idx = item["index_row"]
        cos_sim = item["cosine_similarity"]
        visual_score = float(np.clip((cos_sim + 1.0) / 2.0, 0.0, 1.0))
        color_score = histogram_intersection(query_color_hist, c_features[row_idx])
        hybrid_score = float(np.clip(vw * visual_score + cw * color_score, 0.0, 1.0))
        item["visual_score"] = visual_score
        item["color_score"] = color_score
        item["hybrid_score"] = hybrid_score

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    hybrid_results = candidates[: min(max(1, int(top_k)), len(candidates))]
    for rank, item in enumerate(hybrid_results, start=1):
        item["rank"] = rank
    hybrid_retrieval_ms = (time.perf_counter() - hyb_start) * 1000.0

    # Track rank changes relative to baseline top-k
    baseline_rank_by_id = {item["image_id"]: item["rank"] for item in baseline_results}
    for item in hybrid_results:
        prev_rank = baseline_rank_by_id.get(item["image_id"])
        item["baseline_rank"] = prev_rank
        if prev_rank is None:
            item["rank_change"] = "New in Top 5"
        elif prev_rank == item["rank"]:
            item["rank_change"] = "Unchanged"
        else:
            delta = prev_rank - item["rank"]
            item["rank_change"] = f"+{delta}" if delta > 0 else str(delta)

    total_time_ms = (time.perf_counter() - total_start) * 1000.0

    return {
        "mode": "compare",
        "query_name": _get_query_name(image_source),
        "visual_weight": vw,
        "color_weight": cw,
        "embedding_time_ms": embedding_time_ms,
        "baseline_retrieval_ms": baseline_retrieval_ms,
        "hybrid_retrieval_ms": hybrid_retrieval_ms,
        "total_time_ms": total_time_ms,
        "baseline_results": baseline_results,
        "hybrid_results": hybrid_results,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TexLens AI - CLIP + FAISS + HSV Colour textile similarity search CLI"
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to a query image (.jpg, .jpeg, .png).",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "hybrid", "compare"),
        default="baseline",
        help="Search mode (default: baseline).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top matches to return (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--visual-weight",
        type=float,
        default=DEFAULT_VISUAL_WEIGHT,
        help=f"Visual weight for hybrid mode (default: {DEFAULT_VISUAL_WEIGHT}).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.mode == "baseline":
        response = search_similar_fabrics(args.image, top_k=args.top_k)
        print("\n=== TexLens AI - Baseline Similarity Search Results ===")
        print(f"Query image:     {response['query_name']}")
        print(f"Search duration: {response['search_duration_ms']:.2f} ms ({response['search_duration_sec']:.4f} s)")
        print("-" * 78)
        print(f"{'Rank':<5} {'Image ID':<10} {'Category':<14} {'Cosine Sim':<12} {'Filename'}")
        print("-" * 78)
        for item in response["results"]:
            print(
                f"{item['rank']:<5} "
                f"{item['image_id']:<10} "
                f"{item['category']:<14} "
                f"{item['cosine_similarity']:<12.4f} "
                f"{item['filename']}"
            )
        print("-" * 78)

    elif args.mode == "hybrid":
        response = search_hybrid_fabrics(
            args.image,
            top_k=args.top_k,
            visual_weight=args.visual_weight,
        )
        print("\n=== TexLens AI - Hybrid Similarity Search Results ===")
        print(f"Query image:     {response['query_name']}")
        print(f"Weights:         Visual={response['visual_weight']:.2f}, Colour={response['color_weight']:.2f}")
        print(f"Search duration: {response['search_duration_ms']:.2f} ms")
        print("-" * 96)
        print(f"{'Rank':<5} {'Image ID':<10} {'Category':<14} {'Hybrid':<9} {'Visual':<9} {'Colour':<9} {'Filename'}")
        print("-" * 96)
        for item in response["results"]:
            print(
                f"{item['rank']:<5} "
                f"{item['image_id']:<10} "
                f"{item['category']:<14} "
                f"{item['hybrid_score']:<9.4f} "
                f"{item['visual_score']:<9.4f} "
                f"{item['color_score']:<9.4f} "
                f"{item['filename']}"
            )
        print("-" * 96)

    else:
        response = compare_baseline_vs_hybrid(
            args.image,
            top_k=args.top_k,
            visual_weight=args.visual_weight,
        )
        print("\n=== TexLens AI - Baseline vs Hybrid Comparison ===")
        print(f"Query image: {response['query_name']}")
        print(f"Embedding: {response['embedding_time_ms']:.2f} ms | Baseline: {response['baseline_retrieval_ms']:.2f} ms | Hybrid: {response['hybrid_retrieval_ms']:.2f} ms")
        print("\nBaseline Top 5:")
        for item in response["baseline_results"]:
            print(f"  #{item['rank']} {item['image_id']} ({item['category']}) cos={item['cosine_similarity']:.4f}")
        print("\nHybrid Top 5:")
        for item in response["hybrid_results"]:
            print(
                f"  #{item['rank']} {item['image_id']} ({item['category']}) "
                f"hybrid={item['hybrid_score']:.4f} visual={item['visual_score']:.4f} "
                f"color={item['color_score']:.4f} [{item['rank_change']}]"
            )


if __name__ == "__main__":
    main()
