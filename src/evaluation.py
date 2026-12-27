"""Evaluation metrics and benchmarking utilities for TexLens AI.

Computes Precision@5, query-level comparisons (improved/unchanged/worsened),
and fair retrieval-only vs. end-to-end latency statistics using
time.perf_counter().
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_COLOR_WEIGHT,
    DEFAULT_TOP_K,
    DEFAULT_VISUAL_WEIGHT,
    HYBRID_CANDIDATE_K,
)
from src.color_features import extract_hsv_histogram, histogram_intersection
from src.dataset import resolve_image_path
from src.embedding import ImageEmbedder
from src.preprocessing import load_and_preprocess_image
from src.vector_store import VectorStore


def compute_precision_at_k(
    results: list[dict[str, Any]],
    ground_truth_category: str,
    k: int = DEFAULT_TOP_K,
) -> float:
    """Compute Precision@k using ground-truth category agreement as relevance proxy.

    Note:
        Dataset category agreement is an objective proxy for pattern relevance
        and is not identical to human-graded aesthetic relevance.
    """
    top = results[:k]
    if not top:
        return 0.0
    relevant = sum(
        1 for item in top if str(item.get("category", "")).strip() == ground_truth_category
    )
    return float(relevant / k)


def evaluate_queries(
    query_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    embedder: ImageEmbedder,
    store: VectorStore,
    color_features: np.ndarray,
    visual_weight: float = DEFAULT_VISUAL_WEIGHT,
    color_weight: float = DEFAULT_COLOR_WEIGHT,
    candidate_k: int = HYBRID_CANDIDATE_K,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate Baseline CLIP vs Hybrid CLIP+HSV on a held-out query DataFrame.

    Warms up the CLIP model once before timing, precomputes each query's
    embedding/histogram for fair retrieval-only timing, and also measures
    end-to-end query latency separately.
    """
    if query_df.empty:
        raise ValueError("Evaluation query DataFrame is empty.")

    # Warm up CLIP model on the first query image so cold-start overhead is excluded
    warmup_path = resolve_image_path(str(query_df.iloc[0]["relative_path"]))
    _ = embedder.embed_image(warmup_path)
    _ = extract_hsv_histogram(warmup_path)

    rows: list[dict[str, Any]] = []

    for _, q_row in query_df.iterrows():
        query_id = str(q_row["query_id"])
        filename = str(q_row["filename"])
        gt_category = str(q_row["category"]).strip()
        q_path = resolve_image_path(str(q_row["relative_path"]))

        # Measure query preprocessing + CLIP embedding + HSV extraction
        e2e_prep_start = time.perf_counter()
        rgb_img = load_and_preprocess_image(q_path)
        query_vec = embedder.embed_image(rgb_img)
        query_hist = extract_hsv_histogram(rgb_img)
        embed_ms = (time.perf_counter() - e2e_prep_start) * 1000.0

        # 1. Baseline retrieval-only timing (using precomputed query_vec)
        base_start = time.perf_counter()
        b_scores, b_indices = store.search(query_vec, top_k=top_k)
        baseline_results = VectorStore.map_results_to_metadata(b_scores, b_indices, metadata_df)
        base_retrieval_ms = (time.perf_counter() - base_start) * 1000.0

        # 2. Hybrid retrieval + re-ranking timing (using same precomputed query_vec & query_hist)
        hyb_start = time.perf_counter()
        pool_k = min(max(candidate_k, top_k), store.total_vectors)
        h_scores, h_indices = store.search(query_vec, top_k=pool_k)
        candidates = VectorStore.map_results_to_metadata(h_scores, h_indices, metadata_df)
        for item in candidates:
            row_idx = item["index_row"]
            v_score = float(np.clip((item["cosine_similarity"] + 1.0) / 2.0, 0.0, 1.0))
            c_score = histogram_intersection(query_hist, color_features[row_idx])
            item["visual_score"] = v_score
            item["color_score"] = c_score
            item["hybrid_score"] = float(
                np.clip(visual_weight * v_score + color_weight * c_score, 0.0, 1.0)
            )
        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        hybrid_results = candidates[:top_k]
        hyb_retrieval_ms = (time.perf_counter() - hyb_start) * 1000.0

        baseline_p5 = compute_precision_at_k(baseline_results, gt_category, k=top_k)
        hybrid_p5 = compute_precision_at_k(hybrid_results, gt_category, k=top_k)
        delta_p5 = hybrid_p5 - baseline_p5

        if delta_p5 > 1e-9:
            outcome = "improved"
        elif delta_p5 < -1e-9:
            outcome = "worsened"
        else:
            outcome = "unchanged"

        rows.append(
            {
                "query_id": query_id,
                "filename": filename,
                "category": gt_category,
                "baseline_p5": round(baseline_p5, 4),
                "hybrid_p5": round(hybrid_p5, 4),
                "delta_p5": round(delta_p5, 4),
                "outcome": outcome,
                "embedding_time_ms": round(embed_ms, 3),
                "baseline_retrieval_ms": round(base_retrieval_ms, 3),
                "hybrid_retrieval_ms": round(hyb_retrieval_ms, 3),
                "baseline_e2e_ms": round(embed_ms + base_retrieval_ms, 3),
                "hybrid_e2e_ms": round(embed_ms + hyb_retrieval_ms, 3),
                "baseline_top1_id": baseline_results[0]["image_id"] if baseline_results else "",
                "baseline_top1_cat": baseline_results[0]["category"] if baseline_results else "",
                "hybrid_top1_id": hybrid_results[0]["image_id"] if hybrid_results else "",
                "hybrid_top1_cat": hybrid_results[0]["category"] if hybrid_results else "",
            }
        )

    results_df = pd.DataFrame(rows)

    mean_base_p5 = float(results_df["baseline_p5"].mean())
    mean_hyb_p5 = float(results_df["hybrid_p5"].mean())
    pp_diff = (mean_hyb_p5 - mean_base_p5) * 100.0

    summary: dict[str, Any] = {
        "num_test_queries": int(len(results_df)),
        "indexed_image_count": int(store.total_vectors),
        "visual_weight": float(visual_weight),
        "color_weight": float(color_weight),
        "candidate_pool_k": int(candidate_k),
        "baseline_mean_precision_at_5": round(mean_base_p5, 4),
        "hybrid_mean_precision_at_5": round(mean_hyb_p5, 4),
        "precision_at_5_diff_pp": round(pp_diff, 2),
        "queries_improved": int((results_df["outcome"] == "improved").sum()),
        "queries_unchanged": int((results_df["outcome"] == "unchanged").sum()),
        "queries_worsened": int((results_df["outcome"] == "worsened").sum()),
        "baseline_avg_retrieval_ms": round(float(results_df["baseline_retrieval_ms"].mean()), 3),
        "baseline_median_retrieval_ms": round(float(statistics.median(results_df["baseline_retrieval_ms"])), 3),
        "hybrid_avg_retrieval_ms": round(float(results_df["hybrid_retrieval_ms"].mean()), 3),
        "hybrid_median_retrieval_ms": round(float(statistics.median(results_df["hybrid_retrieval_ms"])), 3),
        "baseline_avg_e2e_ms": round(float(results_df["baseline_e2e_ms"].mean()), 3),
        "baseline_median_e2e_ms": round(float(statistics.median(results_df["baseline_e2e_ms"])), 3),
        "hybrid_avg_e2e_ms": round(float(results_df["hybrid_e2e_ms"].mean()), 3),
        "hybrid_median_e2e_ms": round(float(statistics.median(results_df["hybrid_e2e_ms"])), 3),
        "relevance_methodology": (
            "Evaluated on held-out queries from data/query_metadata.csv with zero overlap "
            "against the 800 indexed images. Precision@5 uses ground-truth DTD category "
            "agreement (relevant = candidate category == query category) as an objective "
            "proxy for visual/pattern relevance, noting that category agreement is not "
            "identical to human-graded aesthetic relevance."
        ),
    }

    return results_df, summary
