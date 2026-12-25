"""Greedy decoding with the surgeries in place, and two ways to intervene while choosing a word.

`whisper.decode` cannot run two versions of the decoder side by side, which `Gate` needs, so this is
its greedy path written out. With an empty design it gives the same transcripts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from whisper.decoding import ApplyTimestampRules, LogitFilter, SuppressBlank, SuppressTokens
from whisper.model import Whisper
from whisper.tokenizer import Tokenizer, get_tokenizer

from verbatim_whisper import Operation, References, operate

from .word_forms import WordForms

MAX_TOKENS = 24  # the longest sentence is 14 words; this only stops runaway loops
MAX_INITIAL_TIMESTAMP = 50  # one second, Whisper's default


@dataclass(frozen=True)
class SubtractPrior:
    """Subtract what the decoder would write if it heard nothing.

    The guess comes from the same decoder with the audio features zeroed. By default it only
    re-ranks words: whether to stop stays the choice of the model that hears the audio.
    """

    weight: float
    within: float | None = None
    """Only re-rank words within this log-probability of the best one."""
    every_token: bool = False
    """The textbook version: subtract from timestamps and the end token too."""


@dataclass(frozen=True)
class Gate:
    """Untouched Whisper lists the plausible words, the operated one chooses among them."""

    plausible: float
    """How far below its best word, in log-probability, untouched Whisper still lists a word."""
    word_forms: float | None = None
    """The same, but wider, for other grammatical forms of its best word."""


@dataclass(frozen=True)
class Design:
    """One configuration to test. The empty design is untouched Whisper."""

    operations: tuple[Operation, ...] = ()
    prior: SubtractPrior | None = None
    gate: Gate | None = None
    references: References | None = None
    """Measurements to use in place of the usual ones, for control experiments."""


class _Pass:
    """One decoder reading the sentence token by token, with its own cache."""

    def __init__(
        self, model: Whisper, audio: Tensor, operations: Sequence[Operation], references: References
    ) -> None:
        self._model, self._audio = model, audio
        self._operations, self._references = operations, references
        self._cache: dict[torch.nn.Module, Tensor] = {}

    def log_probs(self, tokens: Tensor) -> Tensor:
        """Log-probabilities of the token after `tokens`, which grew by one since the last call."""
        with operate(self._model, self._operations, self._references):
            # The cache hooks must be off whenever another pass uses the model.
            self._cache, hooks = self._model.install_kv_cache_hooks(self._cache)
            try:
                logits = self._model.decoder(tokens[:, -1:], self._audio, kv_cache=self._cache)
            finally:
                for hook in hooks:
                    hook.remove()
        return logits[:, -1].float().log_softmax(-1)

    def log_probs_unheard(self, tokens: Tensor) -> Tensor:
        """The same with zeroed audio features: the decoder's language habit alone.

        One zero frame is enough. Every frame gives the same key and value, so the output of
        cross-attention does not depend on how many there are.
        """
        silence = self._audio.new_zeros(len(tokens), 1, self._audio.shape[-1])
        with operate(self._model, self._operations, self._references):
            logits = self._model.decoder(tokens, silence)
        return logits[:, -1].float().log_softmax(-1)


class Decoder:
    def __init__(self, model: Whisper, references: References) -> None:
        self.model = model
        self.references = references
        self.tokenizer: Tokenizer = get_tokenizer(multilingual=False)
        self._word_forms = WordForms(self.tokenizer, model.dims.n_vocab)
        tok = self.tokenizer
        never = {*tok.non_speech_tokens, tok.transcribe, tok.translate, tok.sot, tok.sot_prev}
        never |= {tok.sot_lm, tok.no_speech}
        self._rules: list[LogitFilter] = [
            SuppressBlank(tok, sample_begin=1),
            SuppressTokens(sorted(never)),
            ApplyTimestampRules(tok, 1, MAX_INITIAL_TIMESTAMP),
        ]

    @torch.no_grad()
    def transcribe(self, audio: Tensor, design: Design) -> list[str]:
        """Transcripts for a batch of encoder outputs, shaped (clips, frames, width)."""
        audio = audio.to(self.model.device).float()
        references = design.references or self.references
        operated = _Pass(self.model, audio, design.operations, references)
        untouched = _Pass(self.model, audio, (), references) if design.gate else None

        eot = self.tokenizer.eot
        tokens = torch.full((len(audio), 1), self.tokenizer.sot, device=audio.device)
        finished = torch.zeros(len(audio), dtype=torch.bool, device=audio.device)
        for _ in range(MAX_TOKENS):
            if untouched and design.gate:
                chosen = self._choose_gated(tokens, operated, untouched, design.gate, design.prior)
            else:
                chosen = self._choose(tokens, operated, design.prior)
            chosen = torch.where(finished, eot, chosen)
            tokens = torch.cat([tokens, chosen[:, None]], dim=1)
            finished |= chosen == eot
            if finished.all():
                break
        return [self._text(row) for row in tokens[:, 1:].tolist()]

    def _text(self, tokens: list[int]) -> str:
        return self.tokenizer.decode([t for t in tokens if t < self.tokenizer.eot]).strip()

    def _apply_rules(self, scores: Tensor, tokens: Tensor) -> Tensor:
        scores = scores.clone()
        for rule in self._rules:
            rule.apply(scores, tokens)
        return scores

    def _choose(self, tokens: Tensor, operated: _Pass, prior: SubtractPrior | None) -> Tensor:
        heard = operated.log_probs(tokens)
        if prior is None:
            return self._apply_rules(heard, tokens).argmax(-1)
        habit = prior.weight * operated.log_probs_unheard(tokens)
        if prior.every_token:
            return self._apply_rules(heard - habit, tokens).argmax(-1)

        first_choice = self._apply_rules(heard, tokens).argmax(-1)
        eot = self.tokenizer.eot
        for rule in self._rules[:2]:  # the timestamp rule has no say in which word it is
            rule.apply(heard, tokens)
        words = heard[:, :eot]
        reranked = _keep_near_best(words - habit[:, :eot], by=words, within=prior.within)
        return torch.where(first_choice < eot, reranked.argmax(-1), first_choice)

    def _choose_gated(
        self,
        tokens: Tensor,
        operated: _Pass,
        untouched: _Pass,
        gate: Gate,
        prior: SubtractPrior | None,
    ) -> Tensor:
        plain = self._apply_rules(untouched.log_probs(tokens), tokens)
        scores = self._apply_rules(operated.log_probs(tokens), tokens)
        if prior:
            eot = self.tokenizer.eot
            scores = _keep_near_best(scores, by=scores, within=prior.within)
            scores[:, :eot] -= prior.weight * operated.log_probs_unheard(tokens)[:, :eot]

        best, first_choice = plain.max(-1, keepdim=True)
        listed = plain >= best - gate.plausible
        if gate.word_forms is not None:
            forms = [self._word_forms.alternatives(t) for t in first_choice[:, 0].tolist()]
            listed |= torch.stack(forms).to(plain.device) & (plain >= best - gate.word_forms)
        scores = scores.masked_fill(~listed, -math.inf)
        # The timestamp rule can leave no word that both allow. Then untouched Whisper decides.
        agreed = scores.max(-1).values.isfinite()
        return torch.where(agreed, scores.argmax(-1), first_choice[:, 0])


def _keep_near_best(scores: Tensor, by: Tensor, within: float | None) -> Tensor:
    """Rule out entries of `scores` whose value in `by` is more than `within` below the best."""
    if within is None:
        return scores
    return scores.masked_fill(by < by.max(-1, keepdim=True).values - within, -math.inf)
