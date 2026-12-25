"""What every experiment shares: the model, the clips, their encoder output, and scoring."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
import whisper
from numpy.typing import NDArray
from torch import Tensor
from whisper.tokenizer import Tokenizer, get_tokenizer

from data.speech import Clip, load, read_wav
from verbatim_whisper import References, load_model, operate
from verbatim_whisper.metrics import Limits, Rates, Scores
from verbatim_whisper.references import bundled

from .decoding import Decoder, Design

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
SETS = {
    "practice": ROOT / "data" / "audio" / "practice",
    "sealed": ROOT / "data" / "audio" / "sealed",
    "learner_practice": ROOT / "data" / "learner" / "practice",
    "learner_sealed": ROOT / "data" / "learner" / "sealed",
    "learner_fresh": ROOT / "data" / "learner" / "fresh",
}
ENCODE_BATCH = 8
DECODE_BATCH = 16  # Whisper caches about 110 MB of cross-attention per clip


@dataclass(frozen=True)
class ClipSet:
    """Clips and their encoder output. The features stay on disk until a slice is read."""

    clips: list[Clip]
    features: NDArray[np.float16]
    rows: NDArray[np.intp]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, part: slice) -> ClipSet:
        return ClipSet(self.clips[part], self.features, self.rows[part])

    def where(self, **wanted: str) -> ClipSet:
        """The clips whose fields have the given values, e.g. `where(condition="clean")`."""
        keep = [
            i for i, clip in enumerate(self.clips)
            if all(getattr(clip, field) == value for field, value in wanted.items())
        ]  # fmt: skip
        return ClipSet([self.clips[i] for i in keep], self.features, self.rows[keep])

    @property
    def audio(self) -> Tensor:
        return torch.from_numpy(np.array(self.features[self.rows]))


def _spectrogram(clip: Clip) -> torch.Tensor:
    """One clip at a time: Whisper scales a whole batch by its loudest sound."""
    wave = torch.from_numpy(read_wav(Path(clip.path)))
    return whisper.log_mel_spectrogram(whisper.pad_or_trim(wave))


class Workbench:
    def __init__(self, device: str | None = None) -> None:
        self.model = load_model(device=device, download_root=str(ROOT / "models"))
        self.tokenizer: Tokenizer = get_tokenizer(multilingual=False)

    @cached_property
    def decoder(self) -> Decoder:
        return Decoder(self.model, bundled())

    @property
    def no_references(self) -> References:
        """Placeholder measurements, for running the model with no operation in place."""
        dims = self.model.dims
        flat = torch.zeros(dims.n_text_layer, dims.n_text_state)
        heads = flat.view(dims.n_text_layer, dims.n_text_head, -1)
        return References(flat, {"attn": heads, "cross_attn": heads}, flat)

    def clips(self, name: str, **wanted: str) -> ClipSet:
        """A set by name, encoded on first use. Keyword arguments filter it."""
        folder = SETS[name]
        if not (folder / "manifest.json").exists():
            raise SystemExit(f"{folder} is missing. Build it first, see data/README.md.")
        clips = load(folder)
        path = CACHE / f"{name}.npy"
        if not path.exists():
            self._encode(clips, path)
        every = ClipSet(clips, np.load(path, mmap_mode="r"), np.arange(len(clips)))
        return every.where(**wanted) if wanted else every

    @torch.no_grad()
    def _encode(self, clips: Sequence[Clip], path: Path) -> None:
        print(f"encoding {len(clips)} clips into {path.name}")
        path.parent.mkdir(exist_ok=True)
        dims = self.model.dims
        shape = (len(clips), dims.n_audio_ctx, dims.n_audio_state)
        partial = path.with_suffix(".partial.npy")
        features: NDArray[np.float16] = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
            partial, mode="w+", dtype=np.float16, shape=shape
        )
        with operate(self.model, (), self.no_references):
            for start in range(0, len(clips), ENCODE_BATCH):
                spectrograms = [_spectrogram(c) for c in clips[start : start + ENCODE_BATCH]]
                encoded = self.model.encoder(torch.stack(spectrograms).to(self.model.device))
                features[start : start + len(encoded)] = encoded.half().cpu().numpy()
                self.free_memory()
        features.flush()  # type: ignore[attr-defined]
        partial.rename(path)

    def transcribe(self, clips: ClipSet, design: Design) -> list[str]:
        transcripts = []
        for start in range(0, len(clips), DECODE_BATCH):
            audio = clips[start : start + DECODE_BATCH].audio
            transcripts += self.decoder.transcribe(audio, design)
            self.free_memory()
        return transcripts

    def score(self, clips: ClipSet, design: Design) -> Scores:
        return Scores([c.reference for c in clips.clips], self.transcribe(clips, design))

    def free_memory(self) -> None:
        """Apple's allocator keeps every buffer it has handed out. Give them back."""
        if self.model.device.type == "mps" and torch.mps.driver_allocated_memory() > 6 * 2**30:
            torch.mps.empty_cache()


def show(name: str, rates: Rates, plain: Rates | None = None) -> None:
    verdict = ""
    if plain is not None:
        verdict = "breaks: " + ", ".join(b) if (b := Limits().broken(rates, plain)) else "passes"
    print(
        f"{name:44s} fixed {rates.fixed:6.2%}  kept {rates.kept:6.2%}  invented {rates.invented:5.2%}"
        f"  words wrong {rates.word_errors:5.2%}  {verdict}",
        flush=True,
    )


def save(name: str, results: Mapping[str, object]) -> None:
    """Write numbers to results/. Transcripts stay out: some come from a licensed corpus."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(results, indent=1, default=asdict) + "\n")
