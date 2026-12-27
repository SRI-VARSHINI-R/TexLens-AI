"""Run real dev/test evaluation for Baseline CLIP vs Hybrid CLIP+HSV search.

Splits data/query_metadata.csv deterministically into:
  - Development set (1 query per category = 10 queries) for checking hybrid weights.
  - Held-out Test set (2 queries per category = 20 queries) for final evaluation.

Saves:
  - reports/evaluation_results.csv
  - reports/evaluation_summary.json
  - reports/improvement_report.md

Usage:
    python -m scripts.run_evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import (
    BASE_DIR,
    COLOR_FEATURES_PATH,
    DEFAULT_VISUAL_WEIGHT,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
    METADATA_PATH,
    QUERY_METADATA_PATH,
)
from src.color_features import load_color_features
from src.dataset import load_metadata
from src.embedding import ImageEmbedder
from src.evaluation import evaluate_queries
from src.vector_store import VectorStore

REPORTS_DIR = BASE_DIR / "reports"
EVAL_CSV_PATH = REPORTS_DIR / "evaluation_results.csv"
EVAL_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"
IMPROVEMENT_REPORT_PATH = REPORTS_DIR / "improvement_report.md"


def split_dev_and_test_queries(query_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split held-out queries into 10 dev queries (1/cat) and 20 test queries (2/cat)."""
    dev_rows = []
    test_rows = []
    for _, group in query_df.groupby("category", sort=True):
        sorted_group = group.sort_values("query_id")
        dev_rows.append(sorted_group.iloc[:1])
        test_rows.append(sorted_group.iloc[1:])
    dev_df = pd.concat(dev_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True)
    return dev_df, test_df


def _write_improvement_report(
    summary: dict,
    results_df: pd.DataFrame,
    dev_summary: dict,
    output_path: Path,
) -> None:
    """Write reports/improvement_report.md using only real measured results."""
    pp_diff = summary["precision_at_5_diff_pp"]
    sign = "+" if pp_diff >= 0 else ""

    worsened_df = results_df[results_df["outcome"] == "worsened"]
    worsened_lines = (
        "\n".join(
            f"- `{r['query_id']}` ({r['category']}): Baseline P@5 = {r['baseline_p5']:.2f}, "
            f"Hybrid P@5 = {r['hybrid_p5']:.2f} (Top-1 shifted from `{r['baseline_top1_cat']}` "
            f"to `{r['hybrid_top1_cat']}`)"
            for _, r in worsened_df.iterrows()
        )
        if not worsened_df.empty
        else "- None of the 20 test queries showed lower Precision@5 under the hybrid method."
    )

    improved_df = results_df[results_df["outcome"] == "improved"]
    improved_lines = (
        "\n".join(
            f"- `{r['query_id']}` ({r['category']}): Baseline P@5 = {r['baseline_p5']:.2f}, "
            f"Hybrid P@5 = {r['hybrid_p5']:.2f}"
            for _, r in improved_df.iterrows()
        )
        if not improved_df.empty
        else "- None of the 20 test queries showed higher Precision@5 under the hybrid method."
    )

    md = f"""# TexLens AI — Improvement Report

## 1. Implemented Improvement: Hybrid Visual + Colour Similarity Search

- **Status:** Implemented (`src/color_features.py`, `src/search.py`)
- **Motivation / Baseline Limitation:** Baseline CLIP (`openai/clip-vit-base-patch32`) captures high-level semantic patterns (stripes, checks, paisley, weaves) well, but can rank a differently coloured fabric with a similar pattern above a colour-matched fabric.
- **Method:**
  1. Retrieve top-{summary['candidate_pool_k']} candidates from FAISS `IndexFlatIP` using L2-normalized CLIP embeddings.
  2. Scale raw CLIP cosine similarity `[-1, 1]` to `[0, 1]` via `visual_score = (cosine_similarity + 1) / 2`.
  3. Extract a 16×16 Hue-Saturation (HSV) colour histogram (256 bins, L1-normalized) for the query and compare against precomputed `artifacts/color_features.npy` using histogram intersection (`sum(min(h1, h2))`).
  4. Re-rank candidates using `hybrid_score = {summary['visual_weight']:.2f} * visual_score + {summary['color_weight']:.2f} * color_score`.

### Development Set Weight Check (10 Queries, Separate from Test Set)
- Selected weights: Visual = `{dev_summary['visual_weight']:.2f}`, Colour = `{dev_summary['color_weight']:.2f}`
- Dev Baseline Mean Precision@5: `{dev_summary['baseline_mean_precision_at_5']:.4f}`
- Dev Hybrid Mean Precision@5: `{dev_summary['hybrid_mean_precision_at_5']:.4f}`

### Held-Out Test Set Results ({summary['num_test_queries']} Queries, 2 per Category)

| Metric | Baseline (CLIP) | Hybrid (CLIP + HSV) | Difference |
| --- | ---: | ---: | ---: |
| **Mean Precision@5** | {summary['baseline_mean_precision_at_5']:.4f} | {summary['hybrid_mean_precision_at_5']:.4f} | {sign}{pp_diff:.2f} pp |
| **Avg Retrieval Latency** | {summary['baseline_avg_retrieval_ms']:.3f} ms | {summary['hybrid_avg_retrieval_ms']:.3f} ms | +{summary['hybrid_avg_retrieval_ms'] - summary['baseline_avg_retrieval_ms']:.3f} ms |
| **Median Retrieval Latency** | {summary['baseline_median_retrieval_ms']:.3f} ms | {summary['hybrid_median_retrieval_ms']:.3f} ms | — |
| **Avg End-to-End Latency** | {summary['baseline_avg_e2e_ms']:.3f} ms | {summary['hybrid_avg_e2e_ms']:.3f} ms | +{summary['hybrid_avg_e2e_ms'] - summary['baseline_avg_e2e_ms']:.3f} ms |

- **Queries Improved:** {summary['queries_improved']}
- **Queries Unchanged:** {summary['queries_unchanged']}
- **Queries Worsened:** {summary['queries_worsened']}

#### Improved Queries
{improved_lines}

#### Worsened Queries & Trade-Off Analysis
{worsened_lines}

**Trade-off note:** Global HSV colour histograms measure overall colour distribution without spatial layout. When a different-category fabric shares a very similar colour palette with the query, colour re-ranking can promote it ahead of a same-category fabric with different colours—reducing category-level Precision@5 even when colour alignment improves visually.

---

## 2. Proposed Future Improvement: Textile-Specific Model Fine-Tuning

- **Status:** Proposed (Not Implemented)
- **Idea:** Fine-tune a lightweight vision backbone (or LoRA adapters on CLIP) using contrastive/triplet loss on labelled textile pairs (same weave/pattern/material vs. different).
- **Expected Benefit:** Improves sensitivity to fine-grained weave structures (e.g., twill vs. plain weave, knit gauge) that general web-trained CLIP embeddings may treat similarly.

## 3. Proposed Future Scalability Improvement: Approximate FAISS Indexing (HNSW)

- **Status:** Proposed (Not Implemented)
- **Idea:** For catalogues growing from 800 images to 100,000+ SKUs, replace exact `IndexFlatIP` with `IndexHNSWFlat` to achieve sub-linear approximate nearest-neighbour retrieval.
"""
    output_path.write_text(md, encoding="utf-8")


def run_evaluation() -> None:
    """Execute dev-set check and final held-out test-set evaluation."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not QUERY_METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Query metadata not found at {QUERY_METADATA_PATH}. "
            "Run 'python -m scripts.prepare_dataset' first."
        )

    metadata_df = load_metadata(METADATA_PATH)
    query_df = pd.read_csv(QUERY_METADATA_PATH)
    dev_df, test_df = split_dev_and_test_queries(query_df)

    # Verify zero filename/image overlap with indexed metadata
    indexed_names = set(metadata_df["filename"].astype(str))
    query_names = set(query_df["filename"].astype(str))
    assert indexed_names.isdisjoint(query_names), "Query and index filenames must not overlap."

    embedder = ImageEmbedder()
    store = VectorStore.load(metadata_df, index_path=FAISS_INDEX_PATH, manifest_path=INDEX_METADATA_PATH)
    color_features = load_color_features(COLOR_FEATURES_PATH)

    print(f"Running dev-set check on {len(dev_df)} queries...")
    _, dev_summary = evaluate_queries(
        query_df=dev_df,
        metadata_df=metadata_df,
        embedder=embedder,
        store=store,
        color_features=color_features,
        visual_weight=DEFAULT_VISUAL_WEIGHT,
        color_weight=round(1.0 - DEFAULT_VISUAL_WEIGHT, 2),
    )

    print(f"Running final evaluation on {len(test_df)} held-out test queries...")
    results_df, summary = evaluate_queries(
        query_df=test_df,
        metadata_df=metadata_df,
        embedder=embedder,
        store=store,
        color_features=color_features,
        visual_weight=DEFAULT_VISUAL_WEIGHT,
        color_weight=round(1.0 - DEFAULT_VISUAL_WEIGHT, 2),
    )

    summary["dev_set_queries"] = int(len(dev_df))
    summary["dev_baseline_mean_p5"] = dev_summary["baseline_mean_precision_at_5"]
    summary["dev_hybrid_mean_p5"] = dev_summary["hybrid_mean_precision_at_5"]

    results_df.to_csv(EVAL_CSV_PATH, index=False)
    EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_improvement_report(summary, results_df, dev_summary, IMPROVEMENT_REPORT_PATH)

    print("\n=== Evaluation Summary (Held-Out Test Set) ===")
    print(f"Test queries:              {summary['num_test_queries']}")
    print(f"Baseline Mean Precision@5: {summary['baseline_mean_precision_at_5']:.4f}")
    print(f"Hybrid Mean Precision@5:   {summary['hybrid_mean_precision_at_5']:.4f}")
    print(f"Difference (pp):           {summary['precision_at_5_diff_pp']:+.2f} pp")
    print(f"Improved / Unchanged / Worsened: {summary['queries_improved']} / {summary['queries_unchanged']} / {summary['queries_worsened']}")
    print(f"Baseline Avg E2E Latency:  {summary['baseline_avg_e2e_ms']:.2f} ms")
    print(f"Hybrid Avg E2E Latency:    {summary['hybrid_avg_e2e_ms']:.2f} ms")
    print(f"Saved CSV:     {EVAL_CSV_PATH}")
    print(f"Saved Summary: {EVAL_SUMMARY_PATH}")
    print(f"Saved Report:  {IMPROVEMENT_REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()
