"""Central configuration for TexLens AI.

Defines project paths, model identifiers, preprocessing limits,
and FAISS indexing parameters in one place so every module stays consistent.
"""

from pathlib import Path

# Base project directory
BASE_DIR: Path = Path(__file__).resolve().parent

# Data directories and files
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
IMAGES_DIR: Path = DATA_DIR / "images"
THUMBNAILS_DIR: Path = DATA_DIR / "thumbnails"
QUERIES_DIR: Path = DATA_DIR / "queries"
METADATA_PATH: Path = DATA_DIR / "metadata.csv"
QUERY_METADATA_PATH: Path = DATA_DIR / "query_metadata.csv"

# Artifact directories and files
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
FAISS_INDEX_PATH: Path = ARTIFACTS_DIR / "fabric.index"
EMBEDDINGS_PATH: Path = ARTIFACTS_DIR / "embeddings.npy"
COLOR_FEATURES_PATH: Path = ARTIFACTS_DIR / "color_features.npy"
INDEX_METADATA_PATH: Path = ARTIFACTS_DIR / "index_metadata.json"

# Pre-trained CLIP model settings
CLIP_MODEL_ID: str = "openai/clip-vit-base-patch32"
EXPECTED_EMBEDDING_DIM: int = 512
DEFAULT_BATCH_SIZE: int = 8  # Safe default for CPU inference on a laptop

# Image preprocessing & validation settings
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
MAX_IMAGE_FILE_SIZE_MB: float = 20.0
MIN_IMAGE_DIMENSION: int = 32
MAX_IMAGE_DIMENSION: int = 10000

# Dataset preparation settings
TARGET_INDEX_SIZE: int = 800
QUERIES_PER_CATEGORY: int = 3
RANDOM_SEED: int = 42

# Search & Hybrid ranking settings
DEFAULT_TOP_K: int = 5
HYBRID_CANDIDATE_K: int = 50
COLOR_HUE_BINS: int = 16
COLOR_SAT_BINS: int = 16
COLOR_FEATURE_DIM: int = COLOR_HUE_BINS * COLOR_SAT_BINS
DEFAULT_VISUAL_WEIGHT: float = 0.8
DEFAULT_COLOR_WEIGHT: float = 0.2

# Evaluation report paths (populated by scripts/run_evaluation.py)
EVALUATION_REPORT_PATH: Path = BASE_DIR / "reports" / "evaluation_summary.json"
EVALUATION_CSV_PATH: Path = BASE_DIR / "reports" / "evaluation_results.csv"
