"""Pytest configuration: initialize numpy and faiss before torch on Windows."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy  # noqa: F401
import faiss  # noqa: F401
