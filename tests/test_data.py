import numpy as np
import pytest

from data.learner_sentences import parse
from data.own_sentences import practice_pairs, sealed_pairs
from data.speech import mix, pink_noise, read_wav, seeded, write_wav


def test_my_sentences_are_split_without_overlap():
    practice, sealed = practice_pairs(), sealed_pairs()
    assert len(practice) == len(sealed) == 96
    assert {p.split for p in practice} == {"calibration", "test"}
    assert not {p.ungrammatical for p in practice} & {p.ungrammatical for p in sealed}


def test_every_pair_really_differs():
    assert all(p.grammatical != p.ungrammatical for p in practice_pairs() + sealed_pairs())


def test_noise_is_mixed_at_the_requested_level():
    rng = np.random.default_rng(0)
    speech, noise = pink_noise(16_000, rng) + 1, pink_noise(16_000, rng)
    added = mix(speech, noise, snr_db=5.0) - speech
    level = 10 * np.log10(np.mean(speech**2) / np.mean(added**2))
    assert level == pytest.approx(5.0, abs=0.01)


def test_noise_depends_only_on_its_name():
    first, again, other = (pink_noise(100, seeded(name)) for name in ("a", "a", "b"))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_sound_survives_a_round_trip_to_disk(tmp_path):
    samples = np.linspace(-0.9, 0.9, 1000, dtype=np.float32)
    write_wav(tmp_path / "a.wav", samples)
    assert np.allclose(read_wav(tmp_path / "a.wav"), samples, atol=1e-4)


def m2(source: str, *edits: str) -> str:
    return "\n".join([f"S {source}", *(f"A {e}|||REQUIRED|||-NONE-|||0" for e in edits)])


def test_a_corpus_sentence_is_corrected_where_its_annotation_says():
    sentence = parse(m2("He walk to the old station .", "1 2|||R:VERB:SVA|||walks"))
    assert sentence is not None
    assert (sentence.category, sentence.wrong, sentence.right) == (
        "VERB:SVA",
        "He walk to the old station.",
        "He walks to the old station.",
    )


@pytest.mark.parametrize(
    "block",
    [
        m2("He walks to the old station .", "-1 -1|||noop|||-NONE-"),
        m2("He walk to old station .", "1 2|||R:VERB:SVA|||walks", "3 3|||M:DET|||the"),
        m2("He walks to the old staton .", "5 6|||R:SPELL|||station"),
        m2("He walk .", "1 2|||R:VERB:SVA|||walks"),
    ],
    ids=["no mistake", "two mistakes", "not grammar", "too short"],
)
def test_unsuitable_corpus_sentences_are_skipped(block):
    assert parse(block) is None
