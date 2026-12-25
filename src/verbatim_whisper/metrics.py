"""Did the transcriber write the mistake, fix it, or invent one?

Every clip comes from a pair of sentences that differ by one grammar mistake. A transcript is judged
only at the words that differ, so an unrelated misheard word does not count as a correction.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Reference:
    """What was said in one clip. Clips of the same `pair` share their sentences."""

    pair: int
    grammatical: str
    ungrammatical: str
    spoke_mistake: bool

    @property
    def spoken(self) -> str:
        return self.ungrammatical if self.spoke_mistake else self.grammatical


class Heard(Enum):
    MISTAKE = "mistake"
    CORRECT = "correct"
    NEITHER = "neither"


_REWRITES = [
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"\bcan't\b|\bcannot\b", "can not"),
        (r"\bwon't\b", "will not"),
        (r"n't\b", " not"),
        (r"\bi'm\b", "i am"),
        (r"\b(he|she|it)'s (written|been|eaten|gone|got|taken|seen)\b", r"\1 has \2"),
        (r"\b(he|she|it|there|that|what|where)'s\b", r"\1 is"),
        (r"'re\b", " are"),
        (r"'ll\b", " will"),
        (r"'ve\b", " have"),
        (r"'d\b", " would"),
        (r"[^a-z0-9$' ]+", " "),
    )
]
_NUMBERS = "zero one two three four five six seven eight nine ten".split()
_SAME_WORD = {str(value): word for value, word in enumerate(_NUMBERS)} | {"math": "maths"}


def words(text: str) -> list[str]:
    """Lower-case words with contractions opened up, so "it's" and "it is" compare equal."""
    text = text.lower().replace("\u2019", "'")
    for pattern, replacement in _REWRITES:
        text = pattern.sub(replacement, text)
    stripped = (word.strip("'") for word in text.split())
    return [_SAME_WORD.get(word, word) for word in stripped if word]


def _framed(text: str) -> list[str]:
    return ["<s>", *words(text), "</s>"]


def differing_words(grammatical: str, ungrammatical: str) -> tuple[list[str], list[str]]:
    """The words that differ between the two sentences, with one shared word on each side."""
    a, b = _framed(grammatical), _framed(ungrammatical)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changes = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    if not changes:
        raise ValueError(f"The two sentences sound the same: {grammatical!r}")
    (_, a_start, _, b_start, _), (_, _, a_end, _, b_end) = changes[0], changes[-1]
    return a[a_start - 1 : a_end + 1], b[b_start - 1 : b_end + 1]


def _contains(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    span = len(needle)
    return any(haystack[i : i + span] == needle for i in range(len(haystack) - span + 1))


def judge(transcript: str, reference: Reference) -> Heard:
    """Which version of the sentence the transcript wrote at the words that differ."""
    correct, mistake = differing_words(reference.grammatical, reference.ungrammatical)
    written = _framed(transcript)
    has_mistake, has_correct = _contains(written, mistake), _contains(written, correct)
    if has_mistake == has_correct:
        return Heard.NEITHER
    return Heard.MISTAKE if has_mistake else Heard.CORRECT


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


@dataclass(frozen=True)
class Rates:
    fixed: float
    """Spoken mistakes the transcript silently corrected."""
    kept: float
    """Spoken mistakes the transcript wrote down as spoken."""
    invented: float
    """Correct sentences written with the mistake."""
    word_errors: float
    """Word error rate against what was spoken."""


class Scores:
    """Per-clip results, from which rates and their uncertainty are computed."""

    def __init__(self, references: Sequence[Reference], transcripts: Sequence[str]) -> None:
        if len(references) != len(transcripts):
            raise ValueError(f"{len(references)} references but {len(transcripts)} transcripts")
        clips = list(zip(references, transcripts, strict=True))
        heard = [judge(transcript, reference) for reference, transcript in clips]
        self.pair = np.array([r.pair for r in references])
        self.spoke_mistake = np.array([r.spoke_mistake for r in references])
        self.wrote_mistake = np.array([h is Heard.MISTAKE for h in heard])
        self.wrote_correct = np.array([h is Heard.CORRECT for h in heard])
        self.word_errors = np.array([edit_distance(words(r.spoken), words(t)) for r, t in clips])
        self.word_count = np.array([len(words(r.spoken)) for r in references])

    def rates(self, clips: NDArray[np.intp] | None = None) -> Rates:
        """Rates over all clips, or over the given clip numbers (repeats count twice)."""
        take = np.arange(len(self.pair)) if clips is None else clips
        mistake = take[self.spoke_mistake[take]]
        correct = take[~self.spoke_mistake[take]]
        return Rates(
            fixed=float(self.wrote_correct[mistake].mean()),
            kept=float(self.wrote_mistake[mistake].mean()),
            invented=float(self.wrote_mistake[correct].mean()),
            word_errors=float(self.word_errors[take].sum() / self.word_count[take].sum()),
        )


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


def confidence(
    scores: Scores, baseline: Scores | None = None, draws: int = 2000, seed: int = 0
) -> dict[str, Interval]:
    """95% bootstrap intervals for each rate, or for its change from `baseline`.

    Whole sentence pairs are resampled, because clips of the same sentence are not independent.
    """
    rng = np.random.default_rng(seed)
    pairs = np.unique(scores.pair)
    clips_of = {pair: np.flatnonzero(scores.pair == pair) for pair in pairs}
    samples: dict[str, list[float]] = {name: [] for name in Rates.__annotations__}
    for _ in range(draws):
        take = np.concatenate([clips_of[pair] for pair in rng.choice(pairs, len(pairs))])
        rates, base = scores.rates(take), baseline.rates(take) if baseline else None
        for name, values in samples.items():
            values.append(getattr(rates, name) - (getattr(base, name) if base else 0.0))
    return {
        name: Interval(*(float(q) for q in np.quantile(values, (0.025, 0.975))))
        for name, values in samples.items()
    }


@dataclass(frozen=True)
class Limits:
    """The pass rules, fixed before the final tests (docs/RULES.md)."""

    fixed: float = 0.05
    invented: float = 0.02
    extra_word_errors: float = 0.01

    def broken(self, rates: Rates, plain: Rates) -> list[str]:
        """The rules `rates` breaks, given what untouched Whisper scores on the same clips."""
        checks: Iterable[tuple[str, bool]] = (
            ("fixed", rates.fixed <= self.fixed + 1e-9),
            ("invented", rates.invented <= self.invented + 1e-9),
            ("kept", rates.kept >= plain.kept - 1e-9),
            ("word_errors", rates.word_errors <= plain.word_errors + self.extra_word_errors),
        )
        return [name for name, passed in checks if not passed]
