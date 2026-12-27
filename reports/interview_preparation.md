# TexLens AI — Internship Interview Preparation Guide

## 1. 60-Second Project Introduction

> "I built **TexLens AI**, a textile visual similarity search engine designed for fabric sourcing teams who need to find matching swatches from a photo rather than text keywords. The system indexes 800 real texture and fabric pattern images from the Oxford Describable Textures Dataset across 10 pattern categories. Each image is validated, converted to RGB, and encoded into a 512-dimensional L2-normalized embedding using OpenAI's pre-trained CLIP ViT-B/32 model, then stored in a FAISS `IndexFlatIP` index for exact cosine similarity search in ~3 milliseconds on CPU. I also implemented a hybrid visual-plus-colour re-ranking mode using OpenCV 16×16 HSV colour histograms and histogram intersection, wrapped in a 5-page dark-themed Streamlit web app. Finally, I evaluated both modes on 20 held-out test queries and honestly documented why colour re-ranking traded off pattern-category Precision@5 (0.8200 baseline vs. 0.6000 hybrid) when colour varies within pattern classes."

---

## 2. Three-Minute Live Demo Script

1. **Overview Page (30s):** Show the live artifact metrics (800 indexed fabrics, 512-D embeddings, 10 categories, `IndexFlatIP`, Ready status) and the Plotly category distribution chart.
2. **Visual Search — Baseline vs. Compare (90s):** Upload a held-out query image from `data/queries/`, select **Compare (Baseline vs Hybrid)**, adjust the visual/colour weight slider, and click **Search Similar Fabrics**. Point out the measured embedding time (~500 ms–1.6 s on CPU) vs. FAISS retrieval time (~2–15 ms), the cosine/hybrid scores, and the rank-change badges (`New in Top 5`, `+1`, `-4`).
3. **Fabric Gallery (20s):** Filter by category (e.g., `paisley` or `chequered`) and show pagination (20 items per page) so 800 images never overload browser memory.
4. **Evaluation Page (40s):** Show the real benchmark results on 20 held-out queries—highlighting that Baseline CLIP achieved 0.8200 Mean Precision@5 and explaining the -22.00 pp trade-off when global HSV colour overrides fine pattern differences.

---

## 3. Source File Walkthrough

- **`config.py`:** Centralizes all paths, model ID (`openai/clip-vit-base-patch32`), batch size (`8`), image limits, and hybrid weights (`0.8` / `0.2`).
- **`src/preprocessing.py`:** Opens `.jpg`/`.jpeg`/`.png` safely with Pillow, enforces file size (`<= 20 MB`) and dimension bounds (`32` to `10000` px), applies `ImageOps.exif_transpose()` to fix camera rotation, and converts grayscale/RGBA to RGB.
- **`src/embedding.py`:** `ImageEmbedder` loads `CLIPModel` and `CLIPProcessor` once in `eval()` mode with `torch.inference_mode()`, extracts 512-D projected image features, and applies `l2_normalize()`.
- **`src/vector_store.py`:** `VectorStore` wraps `faiss.IndexFlatIP(512)`, saves/loads `artifacts/fabric.index` and `artifacts/index_metadata.json`, and checks SHA-256 dataset fingerprints to detect stale indexes.
- **`src/color_features.py`:** Converts RGB images to HSV via `cv2.cvtColor(..., cv2.COLOR_RGB2HSV)`, computes a 16×16 Hue-Saturation histogram (256 bins), L1-normalizes it, and compares histograms using `histogram_intersection()`.
- **`src/search.py`:** Implements `search_similar_fabrics()` (Baseline), `search_hybrid_fabrics()` (top-50 FAISS candidates re-ranked by `visual_weight * visual_score + color_weight * color_score`), and `compare_baseline_vs_hybrid()`.
- **`src/evaluation.py` & `scripts/run_evaluation.py`:** Warms up CLIP, splits 30 held-out queries into 10 dev + 20 test queries, and computes Precision@5, outcome counts, and retrieval vs. end-to-end latency.
- **`app.py`, `src/ui_utils.py`, `pages/`:** Multipage Streamlit app using `@st.cache_resource` and `@st.cache_data` so the model and index load only once.

---

## 4. Line-by-Line Key Function Explanations

### `l2_normalize` (`src/embedding.py`)
```python
arr = np.ascontiguousarray(embeddings, dtype=np.float32)  # Ensure C-contiguous float32 for FAISS
norms = np.linalg.norm(arr, axis=-1, keepdims=True)       # Compute Euclidean length of each vector
safe_norms = np.clip(norms, a_min=1e-12, a_max=None)      # Prevent division by zero
normalized = arr / safe_norms                             # Divide each vector by its length -> unit norm 1.0
return np.ascontiguousarray(normalized, dtype=np.float32)
```

### `histogram_intersection` (`src/color_features.py`)
```python
a = np.asarray(hist_a, dtype=np.float32)                  # Convert query histogram to float32
b = np.asarray(hist_b, dtype=np.float32)                  # Convert candidate histogram to float32
score = float(np.sum(np.minimum(a, b)))                   # Sum bin-wise overlap between L1 histograms
return float(np.clip(score, 0.0, 1.0))                    # Clip rounding errors to [0.0, 1.0]
```

---

## 5. Twenty Technical Interview Questions & Answers

1. **What is CLIP and why use it for textile search?**  
   CLIP (Contrastive Language–Image Pre-training) is a vision-language model trained on image-text pairs. Its image encoder maps photos into a semantic 512-D space that captures patterns, textures, and shapes without task-specific training.
2. **What is an image embedding?**  
   A fixed-length numerical vector (512 floats here) representing the visual content of an image so similar images lie close together in vector space.
3. **Why do we L2-normalize embeddings before using FAISS `IndexFlatIP`?**  
   Cosine similarity is `dot(a, b) / (||a|| * ||b||)`. When `||a|| = ||b|| = 1`, inner product (`IndexFlatIP`) is mathematically identical to cosine similarity.
4. **Why `IndexFlatIP` instead of an approximate index like HNSW or IVF?**  
   With 800 vectors, exact brute-force search takes ~2.7 ms on CPU and guarantees 100% exact nearest neighbours with zero approximation error.
5. **Is FAISS a vector database?**  
   No—FAISS is a similarity search library. We pair it with `data/metadata.csv` and `index_metadata.json` to manage metadata and detect stale indexes.
6. **Why did you use `torch.inference_mode()` and `model.eval()`?**  
   `eval()` disables dropout/training layers, and `inference_mode()` disables gradient tracking, reducing memory usage and speeding up CPU inference.
7. **Why use HSV instead of RGB for colour histograms?**  
   RGB mixes brightness and colour across all three channels. HSV separates Hue (colour type) and Saturation (purity) from Value (brightness), making H-S histograms more robust to mild lighting changes.
8. **What is histogram intersection?**  
   `sum(min(h1, h2))` across all bins. Because both histograms are L1-normalized (sum to 1), the intersection is naturally bounded in `[0, 1]`.
9. **Why retrieve top-50 candidates in Hybrid mode instead of scanning all 800?**  
   CLIP filters out visually unrelated patterns first (top-50), and HSV re-ranking refines colour ordering among plausible pattern candidates.
10. **Why scale CLIP cosine similarity from `[-1, 1]` to `[0, 1]` in Hybrid mode?**  
    So `visual_score` and `color_score` share the same `[0, 1]` range before taking their weighted sum.
11. **Is the hybrid score a probability?**  
    No. It is a heuristic weighted ranking score, not a calibrated classification probability.
12. **Why did Hybrid Precision@5 drop from 0.8200 to 0.6000 in your evaluation?**  
    DTD categories are pattern-based (`striped`, `woven`, etc.), not colour-based. Top-50 CLIP cosine scores have small variance (~0.05), while HSV scores vary widely, so a 0.20 colour weight let same-colour fabrics from other pattern categories outrank same-pattern matches.
13. **What is Precision@5, and why didn't you report Recall@5?**  
    Precision@5 is `(relevant items in top 5) / 5`. Recall@5 requires knowing every relevant item in the entire 800-image catalogue under human judgment, which is not fully annotated.
14. **Why is category agreement only a proxy for relevance?**  
    Two images in different categories might look visually similar, or two images in the same category might have completely different colours or scales.
15. **How did you prevent data leakage during evaluation?**  
    We deduplicated with SHA-256 hashes, verified zero overlap between `data/images/` and `data/queries/`, and separated the 10-query dev check from the 20-query final test set.
16. **Why warm up the model before timing latency?**  
    The first forward pass includes one-time PyTorch/CPU initialization overhead; warming up gives realistic steady-state query latency.
17. **Why separate retrieval-only latency from end-to-end latency?**  
    Retrieval-only (~2.7–13.8 ms) measures FAISS + re-ranking speed, whereas end-to-end (~489–500 ms) is dominated by CLIP CPU inference.
18. **How does your Streamlit app avoid reloading CLIP on every click?**  
    `@st.cache_resource` caches the model, FAISS index, and colour matrix once per server process, and `st.session_state` caches the last query result.
19. **How do you handle invalid or malicious image uploads?**  
    `src/preprocessing.py` checks extensions, enforces a 20 MB cap and 32–10,000 px dimension bounds, catches Pillow decode errors, and keeps uploads in memory only.
20. **How would you scale TexLens AI to 100,000+ fabrics?**  
    Switch `IndexFlatIP` to `IndexHNSWFlat` for sub-linear approximate search, move metadata to SQLite/PostgreSQL or a managed vector DB, and fine-tune CLIP with LoRA on domain-specific textile pairs.
