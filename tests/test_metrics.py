import numpy as np
import pytest

from verbatim_whisper.metrics import (
    Heard,
    Limits,
    Rates,
    Reference,
    Scores,
    confidence,
    differing_words,
    edit_distance,
    judge,
    words,
)

COOK = ("I will cook for my family.", "I will cook my family.")


def reference(spoke_mistake=True, pair=0, sentences=COOK):
    return Reference(pair, *sentences, spoke_mistake)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It's 3 o'clock!", ["it", "is", "three", "o'clock"]),
        ("She\u2019s gone; I can't, won't", "she has gone i can not will not".split()),
        ("They don't like maths.", "they do not like maths".split()),
        ("'Hello'", ["hello"]),
    ],
)
def test_words_ignores_spelling_choices(text, expected):
    assert words(text) == expected


def test_differing_words_keep_one_neighbour_each_side():
    assert differing_words(*COOK) == (["cook", "for", "my"], ["cook", "my"])


def test_identical_sentences_are_refused():
    with pytest.raises(ValueError, match="same"):
        differing_words("It is late.", "It's late.")


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("I will cook my family.", Heard.MISTAKE),
        ("I will cook for my family.", Heard.CORRECT),
        ("I will cook my dinner.", Heard.MISTAKE),  # misheard elsewhere: the mistake still counts
        ("I will book for my family.", Heard.NEITHER),
        ("", Heard.NEITHER),
    ],
)
def test_judge_looks_only_at_the_words_that_differ(transcript, expected):
    assert judge(transcript, reference()) is expected


@pytest.mark.parametrize(
    ("a", "b", "distance"), [("a b c", "a b c", 0), ("a b c", "a c", 1), ("", "a b", 2), ("a b", "c d e", 3)]
)  # fmt: skip
def test_edit_distance(a, b, distance):
    assert edit_distance(a.split(), b.split()) == distance


def test_rates_on_a_known_example():
    grammatical, ungrammatical = COOK
    scores = Scores(
        [reference(True), reference(True), reference(False), reference(False)],
        [ungrammatical, grammatical, grammatical, ungrammatical],
    )
    rates = scores.rates()
    assert (rates.fixed, rates.kept, rates.invented) == (0.5, 0.5, 0.5)
    assert rates.word_errors == pytest.approx(2 / 22)
    assert scores.rates(np.array([0, 2])) == Rates(fixed=0, kept=1, invented=0, word_errors=0)


def test_scores_need_one_transcript_per_clip():
    with pytest.raises(ValueError, match="1 references but 0"):
        Scores([reference()], [])


def test_confidence_interval_contains_the_rate_and_is_zero_against_itself():
    grammatical, ungrammatical = COOK
    references = [reference(spoke, pair) for pair in range(20) for spoke in (True, False)]
    transcripts = [grammatical if r.pair % 4 == 0 else r.spoken for r in references]
    scores = Scores(references, transcripts)
    interval = confidence(scores, draws=300)["fixed"]
    assert interval.low <= scores.rates().fixed <= interval.high
    assert interval.low < interval.high
    against_itself = confidence(scores, baseline=scores, draws=50)["fixed"]
    assert (against_itself.low, against_itself.high) == (0, 0)


def test_limits_name_every_broken_rule():
    plain = Rates(fixed=0.08, kept=0.8, invented=0.0, word_errors=0.05)
    assert Limits().broken(Rates(0.05, 0.8, 0.02, 0.06), plain) == []
    assert Limits().broken(Rates(0.06, 0.7, 0.03, 0.07), plain) == [
        "fixed", "invented", "kept", "word_errors",
    ]  # fmt: skip
