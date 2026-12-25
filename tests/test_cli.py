import pytest

from verbatim_whisper.cli import main, mark_changes


@pytest.mark.parametrize(
    ("before", "after", "marked"),
    [
        ("He has been here", "He have been here", "He [have] been here"),
        ("I cook for my family", "I cook my family", "I cook my family"),
        ("", "new words", "[new words]"),
        ("same", "same", "same"),
    ],
)
def test_mark_changes(before, after, marked):
    assert mark_changes(before, after, "[", "]") == marked


def test_a_missing_file_is_reported_before_the_model_loads(capsys):
    with pytest.raises(SystemExit):
        main(["nowhere.wav"])
    assert "no such file: nowhere.wav" in capsys.readouterr().err
