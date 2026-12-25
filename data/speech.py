"""Turn sentence pairs into audio clips: a macOS voice reads them, then noise is mixed in.

The verbatim transcript of a clip is the text the voice was given. That is correct by construction
and has not been checked by ear.

macOS voices read the same sentence slightly differently each time, so clips built twice are not
identical. Expect scores to move by a clip or two.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from verbatim_whisper.metrics import Reference

SAMPLE_RATE = 16_000
NOISE_SNR_DB = 5.0
BABBLE_SPEAKERS = 6
SILENCE = 0.01  # samples quieter than this do not count towards the level of the speech

Samples = NDArray[np.float32]
Condition = Literal["clean", "pink", "babble"]


@dataclass(frozen=True)
class Pair:
    """Two sentences that differ by one grammar mistake."""

    id: int
    category: str
    grammatical: str
    ungrammatical: str
    split: str


@dataclass(frozen=True)
class Clip:
    """One recording of one sentence of a pair."""

    path: str
    pair: int
    category: str
    split: str
    voice: str
    condition: Condition
    grammatical: str
    ungrammatical: str
    spoke_mistake: bool

    @property
    def reference(self) -> Reference:
        return Reference(self.pair, self.grammatical, self.ungrammatical, self.spoke_mistake)


def read_wav(path: Path) -> Samples:
    with wave.open(str(path)) as file:
        if (file.getframerate(), file.getnchannels()) != (SAMPLE_RATE, 1):
            raise ValueError(f"{path} is not {SAMPLE_RATE} Hz mono")
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / np.float32(32768)


def write_wav(path: Path, samples: Samples) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def pink_noise(length: int, rng: np.random.Generator) -> Samples:
    spectrum = np.fft.rfft(rng.standard_normal(length))
    spectrum /= np.sqrt(np.maximum(np.arange(len(spectrum)), 1))
    noise = np.fft.irfft(spectrum, length)
    return np.asarray(noise, dtype=np.float32)


def babble(length: int, others: Sequence[Path], rng: np.random.Generator) -> Samples:
    """Several other clips talking at once."""
    noise = np.zeros(length, dtype=np.float32)
    for index in rng.choice(len(others), BABBLE_SPEAKERS, replace=False):
        shifted = np.roll(read_wav(others[index]), rng.integers(0, SAMPLE_RATE))
        noise += np.resize(shifted, length)
    return noise


def mix(speech: Samples, noise: Samples, snr_db: float = NOISE_SNR_DB) -> Samples:
    """Add `noise` so that the voiced part of `speech` is `snr_db` louder."""
    speech_power = np.mean(speech[np.abs(speech) > SILENCE] ** 2)
    gain = np.sqrt(speech_power / (10 ** (snr_db / 10) * np.mean(noise**2)))
    return speech + noise * gain


def seeded(text: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))


def say(voice: str, text: str, path: Path) -> None:
    command = [
        "say",
        "-v",
        voice,
        "-o",
        str(path),
        f"--data-format=LEI16@{SAMPLE_RATE}",
        "--",
        text,
    ]
    subprocess.run(command, check=True)


def build(
    folder: Path,
    pairs: Sequence[Pair],
    voices_for: Callable[[Pair], Sequence[str]],
    noise: Literal["pink", "babble"],
    noise_seed: Callable[[Pair, str], str],
) -> list[Clip]:
    """Make every clip that is missing from `folder` and write its manifest.

    Both sentences of a pair get the same noise, so only the words differ. `noise_seed` names that
    noise for a pair and a voice.
    """
    folder.mkdir(parents=True, exist_ok=True)

    def path_of(pair: Pair, spoke_mistake: bool, voice: str, condition: str) -> Path:
        side = "u" if spoke_mistake else "g"
        return folder / f"{pair.id:04d}_{side}_{voice.lower()}_{condition}.wav"

    recordings = [(p, side, v) for p in pairs for side in (False, True) for v in voices_for(p)]
    for pair, spoke_mistake, voice in recordings:
        path = path_of(pair, spoke_mistake, voice, "clean")
        if not path.exists():
            say(voice, pair.ungrammatical if spoke_mistake else pair.grammatical, path)

    every_clean = sorted(folder.glob("*_clean.wav"))
    clips = []
    for pair, spoke_mistake, voice in recordings:
        clean, noisy = (path_of(pair, spoke_mistake, voice, c) for c in ("clean", noise))
        if not noisy.exists():
            speech, rng = read_wav(clean), seeded(noise_seed(pair, voice))
            if noise == "pink":
                background = pink_noise(len(speech), rng)
            else:
                others = [c for c in every_clean if not c.name.startswith(f"{pair.id:04d}_")]
                background = babble(len(speech), others, rng)
            write_wav(noisy, mix(speech, background))
        versions: tuple[tuple[Path, Condition], ...] = ((clean, "clean"), (noisy, noise))
        for path, condition in versions:
            clips.append(
                Clip(
                    path=path.name,
                    pair=pair.id,
                    category=pair.category,
                    split=pair.split,
                    voice=voice,
                    condition=condition,
                    grammatical=pair.grammatical,
                    ungrammatical=pair.ungrammatical,
                    spoke_mistake=spoke_mistake,
                )
            )
    (folder / "manifest.json").write_text(json.dumps([asdict(clip) for clip in clips], indent=0))
    print(f"{folder.name}: {len(pairs)} sentence pairs, {len(clips)} clips")
    return clips


def load(folder: Path) -> list[Clip]:
    """The clips of a set made by `build`, with paths that can be opened."""
    rows = json.loads((folder / "manifest.json").read_text())
    return [Clip(**{**row, "path": str(folder / row["path"])}) for row in rows]
