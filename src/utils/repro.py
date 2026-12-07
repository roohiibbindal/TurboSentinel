"""Reproducibility and hardware helpers."""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


def get_device() -> str:
    """Use an NVIDIA GPU when one is visible, otherwise fall back to CPU.

    ``FORCE_CPU=1`` forces CPU even when CUDA is available.
    """
    import torch

    if os.getenv("FORCE_CPU") != "1" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, used for download integrity and data lineage."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()
