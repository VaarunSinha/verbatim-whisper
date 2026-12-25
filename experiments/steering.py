"""Push the decoder's state away from the direction that writes the corrected sentence.

    python -m experiments.steering

Finds the best layer, then asks how few example pairs are enough. The controls push equally hard along
random directions, and along directions measured with the labels shuffled.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from verbatim_whisper import References, Steer, operate

from .decoding import Design
from .margins import lean
from .measure import direction, grammar_shifts, spread_over_categories
from .sweep import sweep
from .workbench import Workbench, save

STRENGTHS = (0.5, 1.0, 2.0, 4.0)
MAX_HEARING_LOSS = 0.15
SEEDS = range(3)


def as_long_as(vectors: Tensor, original: Tensor) -> Tensor:
    """Rescale each layer's vector to the length of the original, so a push is equally strong."""
    return vectors / vectors.norm(dim=-1, keepdim=True) * original.norm(dim=-1, keepdim=True)


def main() -> None:
    bench = Workbench()
    references = bench.decoder.references
    clips = bench.clips("practice", split="calibration")
    quiet = clips.where(condition="clean")

    untouched = lean(bench, quiet, (), references)
    changes = {
        steer: lean(bench, quiet, (steer,), references) - untouched
        for layer in range(bench.model.dims.n_text_layer)
        for steer in (Steer(layer, strength) for strength in STRENGTHS)
    }
    save("steering_screen", {str(steer): change for steer, change in changes.items()})
    usable = [s for s, change in changes.items() if change.hearing > -MAX_HEARING_LOSS]
    best = max(usable, key=lambda s: changes[s].toward_mistakes)
    strength = min(2.0, max(1.0, best.strength))
    print(f"best layer {best.layer}, controls at strength {strength}")

    with operate(bench.model, (), references):
        shifts = grammar_shifts(bench, clips)
    ordered = [shifts[pair] for pair in spread_over_categories(clips.clips)]
    true = references.grammar_direction

    def along(vectors: Tensor) -> Design:
        measured: References = replace(references, grammar_direction=vectors)
        return Design((Steer(best.layer, strength),), references=measured)

    designs = {f"strength {s}": Design((Steer(best.layer, s),)) for s in STRENGTHS}
    designs |= {f"from {n} pairs": along(direction(ordered[:n])) for n in (2, 4, 8, 16)}
    controls = {}
    for seed in SEEDS:
        noise = torch.randn(true.shape, generator=torch.Generator().manual_seed(seed))
        controls[f"random direction, seed {seed}"] = along(as_long_as(noise, true))
        shuffled = direction(ordered, shuffle_seed=seed)
        controls[f"shuffled labels, seed {seed}"] = along(as_long_as(shuffled, true))
    sweep(bench, "steering", designs, controls)


if __name__ == "__main__":
    main()
