"""How strongly a model prefers the sentence that was said over its corrected twin.

Transcripts only change when a design is strong enough to flip a word. This measure moves smoothly,
so it can rank hundreds of small changes, such as muting a single attention head.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from verbatim_whisper import Operation, References, operate

from .teacher_forcing import log_likelihood, text_tokens
from .workbench import ClipSet, Workbench

BATCH = 24


@dataclass(frozen=True)
class Lean:
    toward_mistakes: float
    """Average preference for the ungrammatical sentence, whatever was said."""
    hearing: float
    """How much that preference follows the audio. Zero is a model that cannot tell the two apart."""

    def __sub__(self, other: Lean) -> Lean:
        return Lean(self.toward_mistakes - other.toward_mistakes, self.hearing - other.hearing)


def lean(
    bench: Workbench, clips: ClipSet, operations: Sequence[Operation], references: References
) -> Lean:
    margins = []
    with operate(bench.model, operations, references):
        for start in range(0, len(clips), BATCH):
            chunk = clips[start : start + BATCH]
            twins = [[c.ungrammatical for c in chunk.clips], [c.grammatical for c in chunk.clips]]
            sentences = [text_tokens(bench.tokenizer, t) for texts in twins for t in texts]
            audio = torch.cat([chunk.audio, chunk.audio])
            wrong, right = log_likelihood(bench.model, bench.tokenizer, audio, sentences).chunk(2)
            margins.append((wrong - right).numpy())
            bench.free_memory()
    margin = np.concatenate(margins)
    spoke_mistake = np.array([c.spoke_mistake for c in clips.clips])
    with_mistake, without = margin[spoke_mistake].mean(), margin[~spoke_mistake].mean()
    return Lean(float(with_mistake + without) / 2, float(with_mistake - without) / 2)
