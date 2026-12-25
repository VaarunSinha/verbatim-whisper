"""Run the decoder on a given sentence instead of letting it write one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from whisper.model import Whisper
from whisper.tokenizer import Tokenizer


def text_tokens(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(" " + text)


def first_difference(a: Sequence[int], b: Sequence[int]) -> int:
    """Where two token lists part ways. One must not simply continue the other."""
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


@dataclass(frozen=True)
class Batch:
    inputs: Tensor
    """(sentences, positions): the start token, a timestamp, the sentence, padding."""
    targets: Tensor
    """What each input position after the start token should predict."""
    real: Tensor
    """1 where a target is part of the sentence or its end, 0 for padding."""


def make_batch(tokenizer: Tokenizer, sentences: Sequence[list[int]], device: torch.device) -> Batch:
    width = max(map(len, sentences)) + 1
    inputs = torch.full((len(sentences), width + 1), tokenizer.eot)
    targets = torch.full((len(sentences), width), tokenizer.eot)
    real = torch.zeros(len(sentences), width)
    for row, sentence in enumerate(sentences):
        prompted = [tokenizer.sot, tokenizer.timestamp_begin, *sentence]
        inputs[row, : len(prompted)] = torch.tensor(prompted)
        targets[row, : len(sentence)] = torch.tensor(sentence)
        real[row, : len(sentence) + 1] = 1
    return Batch(inputs.to(device), targets.to(device), real.to(device))


@torch.no_grad()
def log_likelihood(
    model: Whisper, tokenizer: Tokenizer, audio: Tensor, sentences: Sequence[list[int]]
) -> Tensor:
    """log P(sentence | audio) for each row. A closing timestamp counts as ending the sentence."""
    batch = make_batch(tokenizer, sentences, model.device)
    logits = model.decoder(batch.inputs, audio.to(model.device).float())[:, 1:]
    log_probs = logits.log_softmax(-1)
    eot, first_timestamp = tokenizer.eot, tokenizer.timestamp_begin
    timestamps = log_probs[..., first_timestamp:].logsumexp(-1)
    log_probs[..., eot] = torch.logaddexp(log_probs[..., eot], timestamps)
    picked = log_probs.gather(-1, batch.targets[..., None])[..., 0]
    return (picked * batch.real).sum(-1).cpu()
