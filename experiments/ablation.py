"""Which attention heads and MLP blocks push toward correct grammar?

    python -m experiments.ablation

Each one is muted alone and ranked by how far the model then leans toward the spoken mistake. The top
ones are muted for real, next to random heads from the same layers as a control.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import TypeVar

from verbatim_whisper import Head, MuteHeads, MuteMLP, Operation

from .decoding import Design
from .margins import Lean, lean
from .measure import KINDS
from .sweep import sweep
from .workbench import Workbench, save

Part = TypeVar("Part", Head, MuteMLP)

MAX_HEARING_LOSS = 0.05
MAX_MLP_HEARING_LOSS = 0.2


def screen(bench: Workbench, operations: Mapping[Part, Operation]) -> dict[Part, Lean]:
    """The change in lean from each operation alone, on clips without noise."""
    clips = bench.clips("practice", split="calibration", condition="clean")
    references = bench.decoder.references
    untouched = lean(bench, clips, (), references)
    return {
        part: lean(bench, clips, (operation,), references) - untouched
        for part, operation in operations.items()
    }


def look_alikes(heads: Sequence[Head], heads_per_layer: int, seed: int) -> tuple[Head, ...]:
    """As many random other heads, from the same layers and of the same kind."""
    rng = random.Random(seed)
    picked: list[Head] = []
    for head in heads:
        others = [Head(head.layer, head.kind, i) for i in range(heads_per_layer)]
        picked.append(rng.choice([h for h in others if h not in heads and h not in picked]))
    return tuple(picked)


def main() -> None:
    bench = Workbench()
    dims = bench.model.dims
    layers = range(dims.n_text_layer)
    heads = [Head(la, kind, i) for la in layers for kind in KINDS for i in range(dims.n_text_head)]

    by_head = screen(bench, {head: MuteHeads((head,)) for head in heads})
    by_mlp = screen(bench, {block: block for block in map(MuteMLP, layers)})
    save(
        "ablation_screen",
        {str(part): change for part, change in (*by_head.items(), *by_mlp.items())},
    )

    suspects = sorted(
        (h for h, change in by_head.items() if change.hearing > -MAX_HEARING_LOSS),
        key=lambda h: -by_head[h].toward_mistakes,
    )
    blocks = sorted(
        (m for m, change in by_mlp.items() if change.hearing > -MAX_MLP_HEARING_LOSS),
        key=lambda m: -by_mlp[m].toward_mistakes,
    )
    designs = {f"top {n} heads": Design((MuteHeads(tuple(suspects[:n])),)) for n in (1, 4, 8, 16)}
    designs |= {str(block): Design((block,)) for block in blocks[:2]}
    controls = {
        f"{n} random heads, seed {seed}": Design(
            (MuteHeads(look_alikes(suspects[:n], dims.n_text_head, seed)),)
        )
        for n in (4, 8)
        for seed in range(3)
    }
    sweep(bench, "ablation", designs, controls)


if __name__ == "__main__":
    main()
