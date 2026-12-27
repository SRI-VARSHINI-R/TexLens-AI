"""Image validation and safe preprocessing utilities for TexLens AI.

Handles opening uploaded or local textile images safely with Pillow,
correcting EXIF orientation, converting to RGB, and enforcing file-size
and dimension limits without distorting fabric colors or patterns.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_FILE_SIZE_MB,
    MIN_IMAGE_DIMENSION,
    SUPPORTED_IMAGE_EXTENSIONS,
)

ImageSource = Union[str, Path, bytes, BinaryIO, Image.Image]


class InvalidImageError(ValueError):
    """Raised when an image file is missing, corrupted, unsupported, or out of bounds."""


def validate_file_extension(path: Union[str, Path]) -> None:
    """Validate that a file path has a supported image extension (.jpg, .jpeg, .png)."""
    ext = Path(path).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported image extension '{ext}'. "
            f"Supported formats: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )


def validate_file_size(size_bytes: int, max_mb: float = MAX_IMAGE_FILE_SIZE_MB) -> None:
    """Reject empty files or files exceeding the configured size limit."""
    if size_bytes <= 0:
        raise InvalidImageError("Image file is empty (0 bytes).")
    max_bytes = int(max_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise InvalidImageError(
            f"Image file size ({size_mb:.2f} MB) exceeds maximum allowed ({max_mb:.1f} MB)."
        )


def validate_image_dimensions(
    width: int,
    height: int,
    min_dim: int = MIN_IMAGE_DIMENSION,
    max_dim: int = MAX_IMAGE_DIMENSION,
) -> None:
    """Ensure image width and height are within reasonable bounds."""
    if width < min_dim or height < min_dim:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) are smaller than minimum ({min_dim}x{min_dim})."
        )
    if width > max_dim or height > max_dim:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) exceed maximum ({max_dim}x{max_dim})."
        )


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow image mode (grayscale, RGBA, palette, etc.) cleanly to RGB.

    For images with an alpha channel, composites onto a white background
    so transparent regions do not turn black.
    """
    if image.mode == "RGB":
        return image

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background

    return image.convert("RGB")


def load_and_preprocess_image(source: ImageSource) -> Image.Image:
    """Safely load, validate, orient, and convert an image to RGB.

    Args:
        source: File path (str/Path), raw bytes, binary stream, or PIL Image.

    Returns:
        A validated, EXIF-corrected RGB PIL.Image.Image ready for CLIPProcessor.

    Raises:
        InvalidImageError: If the image cannot be read, is corrupted,
            has an unsupported format, or fails size/dimension checks.
    """
    try:
        if isinstance(source, Image.Image):
            img = source.copy()
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise InvalidImageError(f"Image file not found: {path}")
            validate_file_extension(path)
            validate_file_size(path.stat().st_size)
            with Image.open(path) as opened:
                opened.load()
                img = opened.copy()
        elif isinstance(source, (bytes, bytearray)):
            validate_file_size(len(source))
            with Image.open(io.BytesIO(source)) as opened:
                opened.load()
                img = opened.copy()
        elif hasattr(source, "read"):
            pos = source.tell() if hasattr(source, "tell") else None
            raw_bytes = source.read()
            if pos is not None and hasattr(source, "seek"):
                source.seek(pos)
            validate_file_size(len(raw_bytes))
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                opened.load()
                img = opened.copy()
        else:
            raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Failed to decode image: {exc}") from exc

    # Correct orientation from EXIF metadata before checking dimensions
    img = ImageOps.exif_transpose(img)

    # Validate dimensions
    width, height = img.size
    validate_image_dimensions(width, height)

    # Convert grayscale / RGBA / palette images to 3-channel RGB
    img = _convert_to_rgb(img)
    return img
