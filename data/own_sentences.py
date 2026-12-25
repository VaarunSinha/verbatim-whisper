"""Build speech from the sentence pairs written for this project.

    python -m data.own_sentences

practice_pairs.tsv: 96 pairs, 12 kinds of mistake. Three pairs of each kind are for calibration
                    (measuring averages, choosing settings), the other five for comparing methods.
sealed_pairs.tsv:   96 different pairs, run once, after every setting was frozen.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from .speech import Pair, build

HERE = Path(__file__).parent
AUDIO = HERE / "audio"

PRACTICE_VOICES = ("Rishi", "Tara", "Aman", "Samantha")
SEALED_VOICES = ("Rishi", "Aman", "Moira", "Tessa")
CALIBRATION_PER_CATEGORY = 3
SPLIT_SEED = 7
SEALED_FIRST_ID = 500


def _rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def practice_pairs() -> list[Pair]:
    rows = _rows("practice_pairs.tsv")
    by_category: defaultdict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_category[row["category"]].append(index)
    rng = random.Random(SPLIT_SEED)
    calibration = {
        index
        for members in by_category.values()
        for index in rng.sample(members, CALIBRATION_PER_CATEGORY)
    }
    return [
        Pair(id=index, split="calibration" if index in calibration else "test", **row)
        for index, row in enumerate(rows)
    ]


def sealed_pairs() -> list[Pair]:
    rows = _rows("sealed_pairs.tsv")
    return [
        Pair(id=SEALED_FIRST_ID + index, split="sealed", **row) for index, row in enumerate(rows)
    ]


# The noise names keep the spelling they had when the experiments were first run ("snr5" is pink
# noise at 5 dB), so that a rebuild draws the same noise.
def main() -> None:
    build(
        AUDIO / "practice",
        practice_pairs(),
        voices_for=lambda pair: PRACTICE_VOICES,
        noise="pink",
        noise_seed=lambda pair, voice: f"{pair.id}{voice.lower()}snr5",
    )
    build(
        AUDIO / "sealed",
        sealed_pairs(),
        voices_for=lambda pair: SEALED_VOICES,
        noise="pink",
        noise_seed=lambda pair, voice: f"sealed_mine{pair.id}{voice}snr5",
    )


if __name__ == "__main__":
    main()
