# TexLens AI — System Architecture

TexLens AI consists of two offline indexing pipelines (visual embeddings and colour histograms) and one online retrieval pipeline served through both a CLI and a multipage Streamlit web application.

## Architecture Flowchart

```mermaid
flowchart TD
    subgraph Offline_Visual ["Offline Visual Indexing Pipeline"]
        D1["Dataset (800 Textile Images)"] --> V1["Validation & Deduplication (SHA-256)"]
        V1 --> P1["Preprocessing (EXIF Fix, RGB)"]
        P1 --> C1["CLIP ViT-B/32 Embeddings (512-D)"]
        C1 --> L1["L2 Normalization (Unit Vectors)"]
        L1 --> F1["FAISS IndexFlatIP (artifacts/fabric.index)"]
    end

    subgraph Offline_Colour ["Parallel Offline Colour Pipeline"]
        D2["Dataset (800 Textile Images)"] --> H1["OpenCV RGB -> HSV Conversion"]
        H1 --> H2["16x16 H-S Histogram + L1 Norm"]
        H2 --> S1["Stored Colour Features (artifacts/color_features.npy)"]
    end

    subgraph Online_Search ["Online Visual Search Pipeline"]
        U1["User Upload (JPG / JPEG / PNG)"] --> V2["Image Validation & RGB Preprocessing"]
        V2 --> Q1["CLIP Query Embedding (L2-Normalized)"]
        V2 --> Q2["Query HSV Histogram (L1-Normalized)"]
        Q1 --> R1["FAISS Candidate Retrieval (Top-5 or Top-50)"]
        R1 --> R2{"Search Mode?"}
        R2 -- "Baseline" --> T1["Top-5 Cosine Similarity Results"]
        R2 -- "Hybrid" --> R3["HSV Histogram Intersection + Weighted Re-ranking"]
        S1 --> R3
        Q2 --> R3
        R3 --> T1
        T1 --> UI["Streamlit UI / CLI Result Cards"]
    end
```

## Component Explanations (Beginner-Friendly)

1. **Dataset & Validation (`scripts/prepare_dataset.py`):**
   Downloads real texture/pattern images from the Describable Textures Dataset (DTD v1.0.1), checks that every file opens cleanly, removes exact duplicates using SHA-256 hashes, and reserves separate held-out query images so evaluation never tests on indexed images.
2. **Preprocessing (`src/preprocessing.py`):**
   Ensures every uploaded or indexed image is a valid `.jpg`, `.jpeg`, or `.png` within size limits, fixes sideways camera rotation (EXIF orientation), and converts grayscale or transparent images to standard 3-channel RGB without distorting fabric colours.
3. **CLIP Embeddings & L2 Normalization (`src/embedding.py`):**
   Passes each RGB image through OpenAI's pre-trained `openai/clip-vit-base-patch32` vision encoder to get a 512-number summary (embedding). L2 normalization scales each vector to length `1.0` so that dot products equal cosine similarity.
4. **FAISS Index (`src/vector_store.py`):**
   Stores all 800 normalized vectors in `IndexFlatIP` (`artifacts/fabric.index`) alongside `data/metadata.csv` and `artifacts/index_metadata.json` for fast, exact nearest-neighbour search.
5. **HSV Colour Pipeline (`src/color_features.py`):**
   Converts RGB images to HSV (Hue, Saturation, Value) and builds a compact 256-bin (16×16 H-S) L1-normalized colour histogram, saved to `artifacts/color_features.npy`.
6. **Hybrid Re-ranking (`src/search.py`):**
   In Hybrid mode, FAISS retrieves the top-50 visual candidates, scales their CLIP cosine similarity to `[0, 1]`, computes HSV histogram intersection with the query, and ranks by `hybrid_score = visual_weight * visual_score + color_weight * color_score`.
7. **Streamlit Web App (`app.py`, `pages/`):**
   Caches the CLIP model, FAISS index, and colour features in memory so interactive searches run in ~1–2 seconds on CPU without reloading weights.
