"""Averages and directions measured on calibration speech, which some operations need."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

AttentionKind = Literal["attn", "cross_attn"]
"""Whisper's names for attention to the text so far, and to the audio."""

BUNDLED_MODEL = "small.en"


@dataclass(frozen=True)
class References:
    """What `small.en` does on average while transcribing speech.

    mlp_means:          (layers, width)            average output of each MLP
    head_means:         {kind: (layers, heads, width / heads)}
    grammar_direction:  (layers, width)            decoder state while writing the grammatical
                                                   sentence, minus the ungrammatical one, same audio
    """

    mlp_means: Tensor
    head_means: Mapping[AttentionKind, Tensor]
    grammar_direction: Tensor

    @property
    def shape(self) -> tuple[int, int]:
        """(decoder layers, decoder width) of the model these were measured on."""
        layers, width = self.mlp_means.shape
        return layers, width

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            mlp_means=self.mlp_means.cpu().numpy(),
            self_head_means=self.head_means["attn"].cpu().numpy(),
            cross_head_means=self.head_means["cross_attn"].cpu().numpy(),
            grammar_direction=self.grammar_direction.cpu().numpy(),
        )

    @classmethod
    def load(cls, path: Path) -> References:
        with np.load(path, allow_pickle=False) as stored:
            return cls(
                mlp_means=torch.from_numpy(stored["mlp_means"]),
                head_means={
                    "attn": torch.from_numpy(stored["self_head_means"]),
                    "cross_attn": torch.from_numpy(stored["cross_head_means"]),
                },
                grammar_direction=torch.from_numpy(stored["grammar_direction"]),
            )


@cache
def bundled() -> References:
    """The measurements shipped with this package, for Whisper small.en."""
    with as_file(files(__package__) / "assets" / f"{BUNDLED_MODEL}.npz") as path:
        return References.load(path)
