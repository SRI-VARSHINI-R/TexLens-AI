"""Build and validate CLIP embeddings, HSV colour features, and FAISS IndexFlatIP.

Usage:
    python -m scripts.build_index
"""

from __future__ import annotations

import time

from config import (
    CLIP_MODEL_ID,
    COLOR_FEATURES_PATH,
    COLOR_HUE_BINS,
    COLOR_SAT_BINS,
    DEFAULT_BATCH_SIZE,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
    METADATA_PATH,
)
from src.color_features import (
    extract_color_features_batch,
    get_color_feature_config,
    save_color_features,
)
from src.dataset import load_metadata, resolve_image_path
from src.embedding import ImageEmbedder, save_embeddings
from src.vector_store import VectorStore


def build_index(batch_size: int = DEFAULT_BATCH_SIZE) -> None:
    """Generate CLIP embeddings & HSV colour histograms and save FAISS artifacts."""
    start_time = time.perf_counter()

    metadata_df = load_metadata(METADATA_PATH)
    image_paths = [resolve_image_path(rel) for rel in metadata_df["relative_path"]]

    missing = [p for p in image_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) listed in metadata.csv are missing on disk. "
            f"First missing: {missing[0]}"
        )

    print(f"Loaded metadata for {len(metadata_df)} images.")
    embedder = ImageEmbedder(model_id=CLIP_MODEL_ID, batch_size=batch_size)
    print(f"Initialized {embedder.model_id} on device='{embedder.device}' (batch_size={embedder.batch_size}).")

    embeddings = embedder.embed_batch(image_paths, show_progress=True)
    save_embeddings(embeddings, EMBEDDINGS_PATH)
    print(f"Saved embeddings to {EMBEDDINGS_PATH} with shape {embeddings.shape} and dtype {embeddings.dtype}.")

    color_features = extract_color_features_batch(
        image_paths,
        hue_bins=COLOR_HUE_BINS,
        sat_bins=COLOR_SAT_BINS,
        show_progress=True,
    )
    save_color_features(color_features, COLOR_FEATURES_PATH)
    print(
        f"Saved colour features to {COLOR_FEATURES_PATH} "
        f"with shape {color_features.shape} and dtype {color_features.dtype}."
    )

    color_config = get_color_feature_config(COLOR_HUE_BINS, COLOR_SAT_BINS)

    store = VectorStore(dimension=embedder.embedding_dim)
    store.add_embeddings(embeddings)
    manifest = store.save(
        metadata_df=metadata_df,
        index_path=FAISS_INDEX_PATH,
        manifest_path=INDEX_METADATA_PATH,
        model_id=embedder.model_id,
        color_features_config=color_config,
    )

    # Validate artifact counts and dimensions
    assert embeddings.shape == (len(metadata_df), embedder.embedding_dim)
    assert color_features.shape == (len(metadata_df), COLOR_HUE_BINS * COLOR_SAT_BINS)
    assert store.total_vectors == len(metadata_df)

    elapsed = time.perf_counter() - start_time
    print("\n=== Index Build Summary ===")
    print(f"Model ID:            {manifest['model_id']}")
    print(f"Index type:          {manifest['index_type']}")
    print(f"Embedding dimension: {manifest['embedding_dimension']}")
    print(f"Colour feature dim:  {color_config['feature_dim']} (HSV {COLOR_HUE_BINS}x{COLOR_SAT_BINS})")
    print(f"Indexed image count: {manifest['indexed_image_count']}")
    print(f"FAISS index saved:   {FAISS_INDEX_PATH}")
    print(f"Colour saved:        {COLOR_FEATURES_PATH}")
    print(f"Manifest saved:      {INDEX_METADATA_PATH}")
    print(f"Total duration:      {elapsed:.2f} seconds")


if __name__ == "__main__":
    build_index()
