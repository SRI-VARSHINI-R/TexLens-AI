"""Prepare a genuine, deduplicated textile/pattern dataset for TexLens AI.

Downloads the official Describable Textures Dataset (DTD v1.0.1) from the
University of Oxford Visual Geometry Group (VGG), selects 10 textile-relevant
pattern categories, validates all images, removes exact duplicates via SHA-256
file hashing, reserves held-out query images, and builds data/metadata.csv
for up to 800 unique indexed images.

Usage:
    python -m scripts.prepare_dataset
"""

from __future__ import annotations

import hashlib
import random
import shutil
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

from config import (
    BASE_DIR,
    IMAGES_DIR,
    METADATA_PATH,
    QUERIES_DIR,
    QUERIES_PER_CATEGORY,
    QUERY_METADATA_PATH,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    TARGET_INDEX_SIZE,
)
from src.preprocessing import InvalidImageError, load_and_preprocess_image

DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
DTD_ARCHIVE_NAME = "dtd-r1.0.1.tar.gz"
DATASET_SOURCE_LABEL = "University of Oxford VGG - Describable Textures Dataset (DTD v1.0.1)"

# 10 textile & fabric pattern categories directly present in DTD
TEXTILE_CATEGORIES: tuple[str, ...] = (
    "striped",
    "chequered",
    "polka-dotted",
    "paisley",
    "woven",
    "knitted",
    "lacelike",
    "pleated",
    "braided",
    "zigzagged",
)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_dtd_archive(raw_dir: Path) -> Path:
    """Download the official DTD archive if not already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / DTD_ARCHIVE_NAME
    if archive_path.is_file() and archive_path.stat().st_size > 1_000_000:
        print(f"Using existing archive: {archive_path}")
        return archive_path

    print(f"Downloading DTD v1.0.1 from {DTD_URL} ...")
    with requests.get(DTD_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))
        downloaded = 0
        with archive_path.open("wb") as out_file:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = (downloaded / total_bytes) * 100
                        print(f"\r  Downloaded {downloaded / (1024*1024):.1f} MB ({pct:.1f}%)", end="")
    print("\nDownload complete.")
    return archive_path


def extract_selected_categories(archive_path: Path, extract_dir: Path) -> Path:
    """Extract only the selected textile categories from the DTD tarball."""
    dtd_images_root = extract_dir / "dtd" / "images"
    all_present = all((dtd_images_root / cat).is_dir() for cat in TEXTILE_CATEGORIES)
    if all_present:
        print(f"Using already extracted categories in {dtd_images_root}")
        return dtd_images_root

    print(f"Extracting selected categories into {extract_dir} ...")
    target_prefixes = tuple(f"dtd/images/{cat}/" for cat in TEXTILE_CATEGORIES)
    with tarfile.open(archive_path, "r:gz") as tar:
        members = [
            m for m in tar.getmembers()
            if m.isfile() and m.name.startswith(target_prefixes)
        ]
        try:
            tar.extractall(path=extract_dir, members=members, filter="data")
        except TypeError:
            tar.extractall(path=extract_dir, members=members)
    print(f"Extracted {len(members)} candidate files.")
    return dtd_images_root


def clear_directory(directory: Path) -> None:
    """Remove existing image files in a target directory while keeping .gitkeep."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if item.name == ".gitkeep":
            continue
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def prepare_dataset() -> None:
    """Run the full dataset download, validation, deduplication, and split pipeline."""
    rng = random.Random(RANDOM_SEED)

    archive_path = download_dtd_archive(RAW_DATA_DIR)
    dtd_images_root = extract_selected_categories(archive_path, RAW_DATA_DIR)

    clear_directory(IMAGES_DIR)
    clear_directory(QUERIES_DIR)

    seen_hashes: set[str] = set()
    corrupted_count = 0
    duplicate_count = 0
    candidates_by_cat: dict[str, list[dict]] = {cat: [] for cat in TEXTILE_CATEGORIES}

    print("Validating candidate images and checking for exact duplicates...")
    for cat in TEXTILE_CATEGORIES:
        cat_dir = dtd_images_root / cat
        files = sorted(cat_dir.iterdir())
        for file_path in files:
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue

            file_hash = compute_sha256(file_path)
            if file_hash in seen_hashes:
                duplicate_count += 1
                continue

            try:
                img = load_and_preprocess_image(file_path)
                width, height = img.size
            except InvalidImageError:
                corrupted_count += 1
                continue

            seen_hashes.add(file_hash)
            candidates_by_cat[cat].append(
                {
                    "src_path": file_path,
                    "category": cat,
                    "sha256": file_hash,
                    "width": width,
                    "height": height,
                }
            )

        rng.shuffle(candidates_by_cat[cat])

    # Reserve held-out query images first
    query_records: list[dict] = []
    query_hashes: set[str] = set()
    query_idx = 1

    for cat in TEXTILE_CATEGORIES:
        cat_items = candidates_by_cat[cat]
        take_q = min(QUERIES_PER_CATEGORY, len(cat_items))
        for _ in range(take_q):
            item = cat_items.pop(0)
            ext = item["src_path"].suffix.lower()
            query_id = f"QRY_{query_idx:04d}"
            dest_name = f"{query_id}_{cat}{ext}"
            dest_path = QUERIES_DIR / dest_name
            shutil.copy2(item["src_path"], dest_path)
            query_hashes.add(item["sha256"])
            query_records.append(
                {
                    "query_id": query_id,
                    "filename": dest_name,
                    "relative_path": dest_path.relative_to(BASE_DIR).as_posix(),
                    "category": cat,
                    "original_source": DATASET_SOURCE_LABEL,
                    "width": item["width"],
                    "height": item["height"],
                }
            )
            query_idx += 1

    # Select balanced index images up to TARGET_INDEX_SIZE
    per_cat_target = TARGET_INDEX_SIZE // len(TEXTILE_CATEGORIES)
    selected_index_items: list[dict] = []

    for cat in TEXTILE_CATEGORIES:
        cat_items = candidates_by_cat[cat]
        take_n = min(per_cat_target, len(cat_items))
        selected_index_items.extend(cat_items[:take_n])
        candidates_by_cat[cat] = cat_items[take_n:]

    # Top up if any category had fewer than per_cat_target
    remaining_needed = TARGET_INDEX_SIZE - len(selected_index_items)
    if remaining_needed > 0:
        leftover_pool = [
            item for cat in TEXTILE_CATEGORIES for item in candidates_by_cat[cat]
        ]
        rng.shuffle(leftover_pool)
        selected_index_items.extend(leftover_pool[:remaining_needed])

    # Verify zero hash overlap between index and query sets
    index_hashes = {item["sha256"] for item in selected_index_items}
    overlap = index_hashes.intersection(query_hashes)
    if overlap:
        raise RuntimeError(f"Detected {len(overlap)} overlapping hashes between index and query sets!")

    # Copy index images and build metadata.csv
    index_records: list[dict] = []
    for idx, item in enumerate(selected_index_items, start=1):
        image_id = f"TEX_{idx:04d}"
        ext = item["src_path"].suffix.lower()
        dest_name = f"{image_id}_{item['category']}{ext}"
        dest_path = IMAGES_DIR / dest_name
        shutil.copy2(item["src_path"], dest_path)

        index_records.append(
            {
                "image_id": image_id,
                "filename": dest_name,
                "relative_path": dest_path.relative_to(BASE_DIR).as_posix(),
                "category": item["category"],
                "original_source": DATASET_SOURCE_LABEL,
                "width": item["width"],
                "height": item["height"],
            }
        )

    metadata_df = pd.DataFrame(index_records)
    metadata_df.to_csv(METADATA_PATH, index=False)

    query_df = pd.DataFrame(query_records)
    query_df.to_csv(QUERY_METADATA_PATH, index=False)

    cat_counts = Counter(metadata_df["category"])
    print("\n=== Dataset Preparation Summary ===")
    print(f"Source:                {DATASET_SOURCE_LABEL}")
    print(f"Corrupted skipped:     {corrupted_count}")
    print(f"Duplicates removed:    {duplicate_count}")
    print(f"Valid indexed images:  {len(metadata_df)}")
    print(f"Held-out query images: {len(query_df)}")
    print(f"Index/Query overlap:   {len(overlap)}")
    print(f"Metadata saved to:     {METADATA_PATH}")
    print("\nCategory distribution (indexed):")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat:<15} {count}")


if __name__ == "__main__":
    prepare_dataset()
