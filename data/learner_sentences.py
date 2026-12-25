"""Build speech from mistakes that real English learners wrote (Write & Improve, Cambridge).

    python -m data.learner_sentences path/to/wi+locness/m2

Get the corpus yourself: https://www.cl.cam.ac.uk/research/nl/bea2019st/ ("W&I+LOCNESS v2.1"). Its
licence allows non-commercial research and education only, so no sentence from it is in this
repository, and `data/learner/` is git-ignored. Please cite Yannakoudakis et al. (2018).

A sentence is used if it has 4 to 14 words and exactly one annotated error, of a grammatical type.
Half of them, chosen by hash, are only ever used for final tests.
"""

from __future__ import annotations

import hashlib
import random
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from verbatim_whisper.metrics import words

from .speech import Pair, build

LEARNER = Path(__file__).parent / "learner"
FILES = ("ABC.train", "A.dev", "B.dev", "C.dev")
GRAMMATICAL_TYPES = frozenset(
    {"DET", "PREP", "VERB:TENSE", "VERB:FORM", "VERB:SVA", "VERB:INFL", "NOUN:NUM", "NOUN:INFL"}
)
WORDS_ALLOWED = range(4, 15)
PLAIN_TEXT = re.compile(r"[A-Za-z' ,.!?-]+")

PRACTICE_VOICES = ("Rishi", "Daniel", "Tara", "Karen")
TEST_VOICES = ("Aman", "Moira", "Tessa", "Samantha")


@dataclass(frozen=True)
class Sentence:
    category: str
    wrong: str
    right: str

    @property
    def for_testing(self) -> bool:
        return int(hashlib.sha256(self.wrong.encode()).hexdigest(), 16) % 2 == 0


def detokenize(tokens: Sequence[str]) -> str:
    text = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", " ".join(tokens))
    return re.sub(r" ([.,!?;:])", r"\1", text).strip()


def parse(block: str) -> Sentence | None:
    """One M2 block, if it holds a single grammatical error and is easy to read aloud."""
    source, *annotations = block.strip().split("\n")
    if not source.startswith("S "):
        return None
    edits = [a for a in annotations if a.startswith("A ") and "|||noop|||" not in a]
    if len(edits) != 1:
        return None
    span, kind, correction, *_ = edits[0][2:].split("|||")
    category = kind.partition(":")[2]
    if category not in GRAMMATICAL_TYPES:
        return None
    start, end = map(int, span.split())
    tokens = source[2:].split()
    wrong = detokenize(tokens)
    right = detokenize([*tokens[:start], *correction.split(), *tokens[end:]])
    right = right[:1].upper() + right[1:]
    readable = PLAIN_TEXT.fullmatch(wrong + right) and len(words(wrong)) in WORDS_ALLOWED
    if not readable or words(wrong) == words(right):
        return None
    return Sentence(category, wrong, right)


def sentences(folder: Path) -> Iterator[Sentence]:
    seen = set()
    for name in FILES:
        text = (folder / f"{name}.gold.bea19.m2").read_text(encoding="utf-8")
        for block in text.split("\n\n"):
            sentence = parse(block)
            if sentence and sentence.wrong not in seen:
                seen.add(sentence.wrong)
                yield sentence


def draw_sets(pool: Sequence[Sentence]) -> dict[str, list[Pair]]:
    """The learner sets of this project: disjoint, and the same on every run."""
    testing = [s for s in pool if s.for_testing]
    building = [s for s in pool if not s.for_testing]

    def without(candidates: Sequence[Sentence], *used: Sequence[Sentence]) -> list[Sentence]:
        texts = {text for group in used for s in group for text in (s.wrong, s.right)}
        return [s for s in candidates if s.wrong not in texts and s.right not in texts]

    # An earlier experiment (re-checking the transcript, docs/EXPERIMENTS.md) used these up.
    recheck = random.Random(7).sample(testing, 240)
    recheck_wrong = {s.wrong for s in recheck}
    sealed = random.Random(51).sample([s for s in testing if s.wrong not in recheck_wrong], 240)
    practice = random.Random(52).sample(building, 150)
    fresh = random.Random(53).sample(without(testing, recheck, sealed, practice), 240)

    def pairs(name: str, rows: Sequence[Sentence], first_id: int) -> list[Pair]:
        return [
            Pair(first_id + i, s.category, grammatical=s.right, ungrammatical=s.wrong, split=name)
            for i, s in enumerate(rows)
        ]

    return {
        "sealed": pairs("sealed", sealed, 1000),
        "practice": pairs("practice", practice, 2000),
        "fresh": pairs("fresh", fresh, 3000),
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)

    def voice_for(pair: Pair) -> list[str]:
        voices = PRACTICE_VOICES if pair.split == "practice" else TEST_VOICES
        return [voices[pair.id % len(voices)]]

    def noise_seed(pair: Pair, voice: str) -> str:
        return f"{pair.split}_learner{pair.id}{voice}babble5"

    for name, pairs in draw_sets(list(sentences(Path(sys.argv[1])))).items():
        build(LEARNER / name, pairs, voice_for, noise="babble", noise_seed=noise_seed)


if __name__ == "__main__":
    main()
