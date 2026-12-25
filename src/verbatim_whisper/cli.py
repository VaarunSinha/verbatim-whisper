"""Transcribe a clip twice, with plain Whisper and after surgery, and mark what differs."""

from __future__ import annotations

import argparse
import difflib
import sys
from collections.abc import Sequence
from pathlib import Path

import whisper

from .model import load_model
from .presets import PRESETS
from .surgery import operate

BOLD, RESET = "\033[1;33m", "\033[0m"


def mark_changes(before: str, after: str, start: str = BOLD, end: str = RESET) -> str:
    """`after`, with every run of words that is not in `before` wrapped in `start` and `end`."""
    old, new = before.split(), after.split()
    pieces = []
    for kind, _, _, low, high in difflib.SequenceMatcher(None, old, new, False).get_opcodes():
        words = " ".join(new[low:high])
        if words:
            pieces.append(words if kind == "equal" else f"{start}{words}{end}")
    return " ".join(pieces)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="verbatim-whisper", description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path, help="audio files (anything ffmpeg reads)")
    parser.add_argument("--preset", choices=PRESETS, default="gentle")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best one available)")
    arguments = parser.parse_args(argv)
    if missing := [str(path) for path in arguments.audio if not path.is_file()]:
        parser.error(f"no such file: {', '.join(missing)}")

    model = load_model(device=arguments.device)
    highlight = (BOLD, RESET) if sys.stdout.isatty() else ("[", "]")

    def transcribe(path: Path) -> str:
        audio = whisper.load_audio(str(path))
        # temperature 0 alone: Whisper's retries would sample at random when it is unsure
        result = model.transcribe(
            audio, temperature=0.0, condition_on_previous_text=False, fp16=False
        )
        return str(result["text"]).strip()

    for path in arguments.audio:
        plain = transcribe(path)
        with operate(model, PRESETS[arguments.preset]):
            operated = transcribe(path)
        print(f"{path.name}\n  Plain     {plain}")
        print(f"  Operated  {mark_changes(plain, operated, *highlight)}\n")


if __name__ == "__main__":
    main()
