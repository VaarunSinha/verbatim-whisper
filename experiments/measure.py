"""Measure the averages and the "grammatical" direction that the surgeries need.

    python -m experiments.measure     # writes src/verbatim_whisper/assets/small.en.npz

Only the calibration clips are used: 36 sentence pairs, four voices, with and without noise.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

import verbatim_whisper
from data.speech import Clip
from verbatim_whisper import References, operate
from verbatim_whisper.references import BUNDLED_MODEL, AttentionKind

from .teacher_forcing import first_difference, make_batch, text_tokens
from .workbench import ClipSet, Workbench

ASSET = Path(verbatim_whisper.__file__).parent / "assets" / f"{BUNDLED_MODEL}.npz"
BATCH = 32
KINDS: tuple[AttentionKind, ...] = ("attn", "cross_attn")


class _Average:
    """Running mean over the real (not padded) positions of many batches."""

    def __init__(self) -> None:
        self.total: Tensor | float = 0.0
        self.count: Tensor | float = 0.0

    def add(self, values: Tensor, real: Tensor) -> None:
        self.total = self.total + (values * real[..., None]).sum((0, 1))
        self.count = self.count + real.sum()

    @property
    def mean(self) -> Tensor:
        return torch.as_tensor(self.total / self.count).cpu()


@torch.no_grad()
def average_outputs(bench: Workbench, clips: ClipSet) -> tuple[Tensor, dict[AttentionKind, Tensor]]:
    """Average output of every MLP and attention head while writing what was really said."""
    averages: defaultdict[tuple[str, int], _Average] = defaultdict(_Average)
    real = torch.empty(0)
    blocks: Any = bench.model.decoder.blocks
    hooks = []
    for layer, block in enumerate(blocks):

        def after_mlp(_m: Any, _args: Any, output: Tensor, layer: int = layer) -> None:
            averages["mlp", layer].add(output, real)

        hooks.append(block.mlp.register_forward_hook(after_mlp))
        for kind in KINDS:

            def before_out(_m: Any, args: Any, kind: str = kind, layer: int = layer) -> None:
                averages[kind, layer].add(args[0], real)

            hooks.append(getattr(block, kind).out.register_forward_pre_hook(before_out))
    try:
        for start in range(0, len(clips), BATCH):
            chunk = clips[start : start + BATCH]
            spoken = [text_tokens(bench.tokenizer, c.reference.spoken) for c in chunk.clips]
            batch = make_batch(bench.tokenizer, spoken, bench.model.device)
            real = torch.cat([torch.ones_like(batch.real[:, :1]), batch.real], dim=1)
            bench.model.decoder(batch.inputs, chunk.audio.to(bench.model.device).float())
    finally:
        for hook in hooks:
            hook.remove()

    layers, heads = range(bench.model.dims.n_text_layer), bench.model.dims.n_text_head
    mlps = torch.stack([averages["mlp", layer].mean for layer in layers])
    per_head = {
        kind: torch.stack([averages[kind, layer].mean.view(heads, -1) for layer in layers])
        for kind in KINDS
    }
    return mlps, per_head


@contextmanager
def _states(bench: Workbench) -> Iterator[list[Tensor]]:
    """The decoder state after every layer of the latest run, filled in as the model runs."""
    blocks: Any = bench.model.decoder.blocks
    states: list[Tensor] = [torch.empty(0)] * len(blocks)

    def keep(layer: int) -> Any:
        return lambda _m, _args, output: states.__setitem__(layer, output)

    hooks = [block.register_forward_hook(keep(layer)) for layer, block in enumerate(blocks)]
    try:
        yield states
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def grammar_shifts(bench: Workbench, clips: ClipSet) -> dict[int, Tensor]:
    """For each sentence pair, how the decoder's state moves when it writes the correct version.

    The audio is the same both times. Only positions from the first differing token on count.
    Shaped (layers, width) per pair.
    """
    shifts: defaultdict[int, list[Tensor]] = defaultdict(list)
    tok, device = bench.tokenizer, bench.model.device
    with _states(bench) as states:
        for i, clip in enumerate(clips.clips):
            audio = clips[i : i + 1].audio.to(device).float()
            versions = [text_tokens(tok, t) for t in (clip.grammatical, clip.ungrammatical)]
            first = first_difference(*versions)
            means = []
            for tokens in versions:
                prompted = [tok.sot, tok.timestamp_begin, *tokens]
                bench.model.decoder(torch.tensor([prompted], device=device), audio)
                means.append(torch.stack([s[0, 1 + first :].mean(0) for s in states]).cpu())
            shifts[clip.pair].append(means[0] - means[1])
    return {pair: torch.stack(rows).mean(0) for pair, rows in shifts.items()}


def spread_over_categories(clips: Sequence[Clip]) -> list[int]:
    """Pair ids with one of each kind of mistake first, so the first few already cover many kinds."""
    by_category: defaultdict[str, list[int]] = defaultdict(list)
    for clip in clips:
        if clip.pair not in by_category[clip.category]:
            by_category[clip.category].append(clip.pair)
    longest = max(map(len, by_category.values()))
    return [ids[n] for n in range(longest) for ids in by_category.values() if n < len(ids)]


def direction(shifts: Sequence[Tensor], shuffle_seed: int | None = None) -> Tensor:
    """The average shift. With a seed, each pair's labels are swapped at random, as a control."""
    if shuffle_seed is None:
        return torch.stack(list(shifts)).mean(0)
    rng = random.Random(shuffle_seed)
    return torch.stack([shift * rng.choice((-1, 1)) for shift in shifts]).mean(0)


def measure(bench: Workbench) -> References:
    clips = bench.clips("practice", split="calibration")
    with operate(bench.model, (), bench.no_references):  # exact attention on Apple GPUs
        mlps, heads = average_outputs(bench, clips)
        shifts = grammar_shifts(bench, clips)
    return References(mlps, heads, direction(list(shifts.values())))


if __name__ == "__main__":
    ASSET.parent.mkdir(exist_ok=True)
    measure(Workbench()).save(ASSET)
    print(f"wrote {ASSET}")
