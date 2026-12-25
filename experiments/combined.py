"""Stack the surgeries that worked, take the stack apart, and test it once on unseen sentences.

Run it with

    python -m experiments.combined stacks      # practice sentences, both kinds
    python -m experiments.combined controls    # remove or swap one part at a time
    python -m experiments.combined final       # the sealed and fresh sets, with 95% intervals
"""

from __future__ import annotations

import sys
from dataclasses import replace

from verbatim_whisper import GENTLE, STRONG, BoostAudio, MuteMLP, Steer
from verbatim_whisper.metrics import Limits, confidence

from .decoding import Design, Gate, SubtractPrior
from .workbench import Workbench, save, show

WITH_WORD_RULE = Design(STRONG, SubtractPrior(0.5, within=1), Gate(plausible=2, word_forms=6))
STACKS = {
    "gentle": Design(GENTLE),
    "gentle + steering": Design((*GENTLE, Steer(7, 2))),
    "weaker boost, stronger steering": Design((MuteMLP(9), BoostAudio(1.25, 6), Steer(7, 4))),
    "gentle + stronger steering": Design((*GENTLE, Steer(7, 4))),
    "strong": Design(STRONG),
    "gentle, gated": Design(GENTLE, gate=Gate(plausible=4)),
    "strong, gated": Design(STRONG, gate=Gate(plausible=4)),
    "strong + habit removal": Design(STRONG, SubtractPrior(0.25, within=0.5)),
    "strong + habit removal + word rule": WITH_WORD_RULE,
}
FINALISTS = ("gentle", "strong + habit removal", "strong + habit removal + word rule")


def controls() -> dict[str, Design]:
    full = WITH_WORD_RULE
    muted, boost, steer = STRONG
    parts = {
        "full design": full,
        "without the muted MLP": replace(full, operations=(boost, steer)),
        "without the audio boost": replace(full, operations=(muted, steer)),
        "without steering": replace(full, operations=(muted, boost)),
        "without habit removal": replace(full, prior=None),
        "without any surgery": replace(full, operations=()),
    }
    swaps = {
        f"MLP {layer} instead of 9": replace(full, operations=(MuteMLP(layer), boost, steer))
        for layer in (6, 7, 8, 10)
    }
    return {**parts, **swaps}


def compare(bench: Workbench, name: str, sets: tuple[str, ...], designs: dict[str, Design]) -> None:
    results: dict[str, dict[str, object]] = {}
    for clip_set in sets:
        clips = bench.clips(clip_set)
        plain = bench.score(clips, Design()).rates()
        print(clip_set)
        show("untouched", plain)
        results[clip_set] = {"untouched": plain}
        for label, design in designs.items():
            rates = bench.score(clips, design).rates()
            show(label, rates, plain)
            results[clip_set][label] = rates
            save(name, results)


def final(bench: Workbench) -> None:
    results: dict[str, dict[str, object]] = {}
    for clip_set in ("sealed", "learner_sealed", "learner_fresh"):
        clips = bench.clips(clip_set)
        plain = bench.score(clips, Design())
        print(clip_set)
        show("untouched", plain.rates())
        results[clip_set] = {"untouched": {"rates": plain.rates(), "interval": confidence(plain)}}
        for label in FINALISTS:
            scores = bench.score(clips, STACKS[label])
            show(label, scores.rates(), plain.rates())
            results[clip_set][label] = {
                "rates": scores.rates(),
                "interval": confidence(scores),
                "change": confidence(scores, plain),
                "breaks": Limits().broken(scores.rates(), plain.rates()),
            }
            save("final", results)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) == 2 else ""
    if stage == "stacks":
        compare(Workbench(), "stacks", ("practice", "learner_practice"), STACKS)
    elif stage == "controls":
        compare(Workbench(), "controls", ("practice",), controls())
    elif stage == "final":
        final(Workbench())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
