# TexLens AI — Technology Selection & Comparison Report

> **Note:** Conceptual comparisons below reflect documented architecture and design trade-offs. Only CLIP ViT-B/32 and FAISS `IndexFlatIP` were benchmarked in this project; no benchmark numbers are claimed for SigLIP or Chroma.

---

## 1. Vision Embedding Model: CLIP ViT-B/32 vs. SigLIP

| Criterion | CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | SigLIP (e.g., `google/siglip-base-patch16-224`) |
| --- | --- | --- |
| **Training Approach** | Contrastive learning with Softmax cross-entropy loss across batch-wide image-text pairs. | Sigmoid loss for language-image pre-training, treating each pair independently without global batch softmax. |
| **Visual Representation** | 32×32 patch Vision Transformer projected to a **512-dimensional** L2-normalized embedding space. | Typically 16×16 patch Vision Transformer projected to a **768-dimensional** embedding space. |
| **Pre-trained Availability** | Widely available on Hugging Face Hub (`CLIPModel`, `CLIPProcessor`) with mature documentation. | Available on Hugging Face Hub (`SiglipModel`, `SiglipProcessor`). |
| **Integration Complexity** | Straightforward single `CLIPProcessor` + `get_image_features()` API. | Similarly straightforward via Hugging Face `transformers`, though input resolution/preprocessing defaults vary by checkpoint. |
| **CPU Resource Requirements** | ~151M parameters, 32×32 patches (fewer tokens per image), making CPU inference practical on a laptop. | 16×16 patches produce ~4× more spatial tokens than 32×32, increasing CPU compute and memory per image. |
| **Suitability for This Assignment** | Well-suited for a CPU-only laptop environment indexing ~800 images with fast interactive query latency. | Strong candidate for higher-resolution or fine-grained visual tasks when more CPU/GPU budget is available. |

### Why CLIP ViT-B/32 Was Selected
- **CPU Efficiency:** Because the ViT-B/32 backbone uses 32×32 patches, each 224×224 image produces 49 patch tokens (+1 CLS token), keeping CPU embedding latency around ~1–2 seconds per query without a GPU.
- **Compact Vectors:** 512-dimensional float32 embeddings keep memory and disk footprints small (~1.6 MB for 800 images).
- **Fairness Note:** CLIP is **not** claimed to be universally more accurate than SigLIP; SigLIP's finer 16×16 patches and sigmoid objective can be advantageous in other settings.

---

## 2. Vector Retrieval Engine: FAISS `IndexFlatIP` vs. Chroma

| Criterion | FAISS `IndexFlatIP` | Chroma (`chromadb`) |
| --- | --- | --- |
| **Primary Role** | High-performance C++/Python **vector similarity search library** (not a full database management system). | Embedded or client-server **vector database** with built-in document/metadata storage. |
| **Local Vector Indexing** | Direct in-memory exact or approximate vector indexes (`IndexFlatIP`, `IndexHNSWFlat`, etc.). | Wraps HNSW indexing (via hnswlib) alongside SQLite/DuckDB metadata persistence. |
| **Metadata Management** | External — requires pairing row indices with `data/metadata.csv` and a manifest (`index_metadata.json`). | Built-in — stores embeddings, IDs, and metadata dictionaries together with `where` filtering. |
| **Persistence** | Lightweight binary file (`artifacts/fabric.index`) saved and loaded via `faiss.write_index` / `faiss.read_index`. | Manages its own persistent directory structure (SQLite + index files). |
| **Deployment Complexity** | Minimal dependencies (`faiss-cpu`), zero background server, easy to bundle in a single Streamlit process. | Requires `chromadb` and its transitive dependencies (SQLite/Pydantic/ONNX defaults). |
| **Exact Similarity Search** | `IndexFlatIP` guarantees **100% exact** inner-product (cosine) search with zero approximation error. | Uses approximate nearest neighbours (HNSW) by default. |
| **Suitability for 800 Images** | Ideal: exact search over 800 × 512-D vectors takes only a few milliseconds on CPU. | Useful if complex metadata filtering or CRUD updates are required, though heavier than needed for an 800-image static catalogue. |

### Why FAISS `IndexFlatIP` Was Selected
- **Exactness:** For 800 indexed fabrics, brute-force exact inner product (`IndexFlatIP`) runs in milliseconds and eliminates approximate-search recall loss.
- **Simplicity & Transparency:** Pairing `fabric.index` with `metadata.csv` and `index_metadata.json` keeps every vector row position explicit and easy to audit.
- **Clear Distinction:** FAISS is a **similarity search library**, not a full DBMS; if the catalogue grows to require frequent CRUD operations, user-scoped permissions, or distributed filtering, a vector database like Chroma, Qdrant, or pgvector would be appropriate.
