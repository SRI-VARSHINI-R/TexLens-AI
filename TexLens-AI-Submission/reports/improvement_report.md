# TexLens AI — Improvement Report

## 1. Implemented Improvement: Hybrid Visual + Colour Similarity Search

- **Status:** Implemented (`src/color_features.py`, `src/search.py`)
- **Motivation / Baseline Limitation:** Baseline CLIP (`openai/clip-vit-base-patch32`) captures high-level semantic patterns (stripes, checks, paisley, weaves) well, but can rank a differently coloured fabric with a similar pattern above a colour-matched fabric.
- **Method:**
  1. Retrieve top-50 candidates from FAISS `IndexFlatIP` using L2-normalized CLIP embeddings.
  2. Scale raw CLIP cosine similarity `[-1, 1]` to `[0, 1]` via `visual_score = (cosine_similarity + 1) / 2`.
  3. Extract a 16×16 Hue-Saturation (HSV) colour histogram (256 bins, L1-normalized) for the query and compare against precomputed `artifacts/color_features.npy` using histogram intersection (`sum(min(h1, h2))`).
  4. Re-rank candidates using `hybrid_score = 0.80 * visual_score + 0.20 * color_score`.

### Development Set Weight Check (10 Queries, Separate from Test Set)
- Selected weights: Visual = `0.80`, Colour = `0.20`
- Dev Baseline Mean Precision@5: `0.8800`
- Dev Hybrid Mean Precision@5: `0.8000`

### Held-Out Test Set Results (20 Queries, 2 per Category)

| Metric | Baseline (CLIP) | Hybrid (CLIP + HSV) | Difference |
| --- | ---: | ---: | ---: |
| **Mean Precision@5** | 0.8200 | 0.6000 | -22.00 pp |
| **Avg Retrieval Latency** | 2.654 ms | 13.798 ms | +11.144 ms |
| **Median Retrieval Latency** | 2.121 ms | 11.658 ms | — |
| **Avg End-to-End Latency** | 488.643 ms | 499.787 ms | +11.144 ms |

- **Queries Improved:** 2
- **Queries Unchanged:** 9
- **Queries Worsened:** 9

#### Improved Queries
- `QRY_0027` (braided): Baseline P@5 = 0.20, Hybrid P@5 = 0.40
- `QRY_0015` (woven): Baseline P@5 = 0.60, Hybrid P@5 = 0.80

#### Worsened Queries & Trade-Off Analysis
- `QRY_0020` (lacelike): Baseline P@5 = 1.00, Hybrid P@5 = 0.80 (Top-1 shifted from `lacelike` to `lacelike`)
- `QRY_0021` (lacelike): Baseline P@5 = 1.00, Hybrid P@5 = 0.20 (Top-1 shifted from `lacelike` to `paisley`)
- `QRY_0011` (paisley): Baseline P@5 = 1.00, Hybrid P@5 = 0.80 (Top-1 shifted from `paisley` to `paisley`)
- `QRY_0012` (paisley): Baseline P@5 = 0.60, Hybrid P@5 = 0.00 (Top-1 shifted from `lacelike` to `lacelike`)
- `QRY_0023` (pleated): Baseline P@5 = 0.80, Hybrid P@5 = 0.40 (Top-1 shifted from `pleated` to `polka-dotted`)
- `QRY_0024` (pleated): Baseline P@5 = 1.00, Hybrid P@5 = 0.40 (Top-1 shifted from `pleated` to `lacelike`)
- `QRY_0008` (polka-dotted): Baseline P@5 = 1.00, Hybrid P@5 = 0.60 (Top-1 shifted from `polka-dotted` to `woven`)
- `QRY_0009` (polka-dotted): Baseline P@5 = 1.00, Hybrid P@5 = 0.20 (Top-1 shifted from `polka-dotted` to `lacelike`)
- `QRY_0030` (zigzagged): Baseline P@5 = 1.00, Hybrid P@5 = 0.20 (Top-1 shifted from `zigzagged` to `paisley`)

**Trade-off note:** Global HSV colour histograms measure overall colour distribution without spatial layout. When a different-category fabric shares a very similar colour palette with the query, colour re-ranking can promote it ahead of a same-category fabric with different colours—reducing category-level Precision@5 even when colour alignment improves visually.

---

## 2. Proposed Future Improvement: Textile-Specific Model Fine-Tuning

- **Status:** Proposed (Not Implemented)
- **Idea:** Fine-tune a lightweight vision backbone (or LoRA adapters on CLIP) using contrastive/triplet loss on labelled textile pairs (same weave/pattern/material vs. different).
- **Expected Benefit:** Improves sensitivity to fine-grained weave structures (e.g., twill vs. plain weave, knit gauge) that general web-trained CLIP embeddings may treat similarly.

## 3. Proposed Future Scalability Improvement: Approximate FAISS Indexing (HNSW)

- **Status:** Proposed (Not Implemented)
- **Idea:** For catalogues growing from 800 images to 100,000+ SKUs, replace exact `IndexFlatIP` with `IndexHNSWFlat` to achieve sub-linear approximate nearest-neighbour retrieval.
