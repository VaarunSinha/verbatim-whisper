"""Time from audio file to text, one clip at a time. Run it with nothing else using the computer.

Run it with

    python -m experiments.latency
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from statistics import median, quantiles

import torch
import whisper

from data.speech import read_wav
from verbatim_whisper import operate

from .combined import FINALISTS, STACKS
from .decoding import Design
from .workbench import Workbench, save

PASSES = 3
EVERY = 16  # time one clip in this many


@torch.no_grad()
def milliseconds(bench: Workbench, path: Path, design: Design) -> float:
    start = time.perf_counter()
    wave = whisper.pad_or_trim(torch.from_numpy(read_wav(path)))
    mel = whisper.log_mel_spectrogram(wave).to(bench.model.device)
    with operate(bench.model, (), bench.decoder.references):
        audio = bench.model.encoder(mel[None])
    bench.decoder.transcribe(audio, design)  # returns text, so the GPU has finished
    return 1000 * (time.perf_counter() - start)


def main() -> None:
    bench = Workbench()
    paths = [Path(c.path) for c in bench.clips("practice", split="test").clips[::EVERY]]
    designs = {"untouched": Design(), **{name: STACKS[name] for name in FINALISTS}}
    for design in designs.values():
        milliseconds(bench, paths[0], design)  # warm up

    times: dict[str, list[float]] = {name: [] for name in designs}
    rng = random.Random(0)
    for _ in range(PASSES):
        for path in paths:
            # In a new order each time, so that a warming computer slows every design alike.
            for name in rng.sample(list(designs), len(designs)):
                times[name].append(milliseconds(bench, path, designs[name]))
            bench.free_memory()

    results = {}
    for name, taken in times.items():
        added = median(taken) - median(times["untouched"])
        results[name] = {
            "median_ms": median(taken),
            "p90_ms": quantiles(taken, n=10)[-1],
            "added_ms": added,
        }
        print(f"{name:40s} median {median(taken):5.0f} ms  added {added:+5.0f} ms")
    save("latency", results)


if __name__ == "__main__":
    main()
