"""The learner corpus may not be redistributed, so nothing that could contain it may be published."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
RESULTS = sorted((ROOT / "results").glob("*.json"))
TRANSCRIPT_KEYS = {"hyps", "transcripts", "text", "reference", "grammatical", "ungrammatical"}


def keys_and_lists(value: object) -> Iterator[object]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from keys_and_lists(inner)
    elif isinstance(value, list):
        yield value
        for inner in value:
            yield from keys_and_lists(inner)


@pytest.mark.parametrize("path", RESULTS, ids=lambda path: path.stem)
def test_results_hold_numbers_not_transcripts(path: Path) -> None:
    for found in keys_and_lists(json.loads(path.read_text())):
        if isinstance(found, list):
            assert len(found) < 100, "a list this long is probably one entry per clip"
        else:
            assert found not in TRANSCRIPT_KEYS


def test_only_our_own_sentences_are_in_data() -> None:
    lists = {path.name for path in (ROOT / "data").glob("*.tsv")}
    assert lists == {"practice_pairs.tsv", "sealed_pairs.tsv"}
