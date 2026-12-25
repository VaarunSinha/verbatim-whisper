"""Load Whisper small.en on whatever hardware is here."""

from __future__ import annotations

import torch
import whisper
from whisper.model import Whisper

from .references import BUNDLED_MODEL


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(
    name: str = BUNDLED_MODEL, device: str | None = None, download_root: str | None = None
) -> Whisper:
    """`whisper.load_model`, plus the one change it needs to run on an Apple GPU."""
    model = whisper.load_model(name, device="cpu", download_root=download_root)
    model.alignment_heads = model.alignment_heads.to_dense()  # Apple GPUs have no sparse tensors
    return model.to(device or best_device()).eval().requires_grad_(False)
