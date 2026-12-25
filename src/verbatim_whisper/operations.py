"""The surgeries. Each one hooks into Whisper's text decoder and never changes a weight."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .references import AttentionKind, References


class Operation(Protocol):
    """One change to the decoder. `install` yields the hooks that make it."""

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]: ...


def _blocks(decoder: nn.Module) -> list[Any]:
    return list(decoder.blocks)  # type: ignore[arg-type]


def _scale_attention(
    decoder: nn.Module, kind: AttentionKind, factor: float, from_layer: int
) -> Iterator[RemovableHandle]:
    def scale(_module: nn.Module, _args: Any, output: tuple[Tensor, Any]) -> tuple[Tensor, Any]:
        attended, weights = output
        return attended * factor, weights

    for block in _blocks(decoder)[from_layer:]:
        yield getattr(block, kind).register_forward_hook(scale)


@dataclass(frozen=True)
class BoostAudio:
    """Turn up what the decoder hears: scale cross-attention output from `from_layer` upwards."""

    factor: float
    from_layer: int = 0

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]:
        return _scale_attention(decoder, "cross_attn", self.factor, self.from_layer)


@dataclass(frozen=True)
class DampText:
    """Turn down what the decoder has already written: scale self-attention output."""

    factor: float
    from_layer: int = 0

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]:
        return _scale_attention(decoder, "attn", self.factor, self.from_layer)


@dataclass(frozen=True)
class MuteMLP:
    """Replace one layer's MLP output with its average over speech.

    The average, not zero: zero is a value the later layers have never seen. `fraction` moves the
    output only part of the way.
    """

    layer: int
    fraction: float = 1.0

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]:
        mean = references.mlp_means[self.layer]

        def mute(_module: nn.Module, _args: Any, output: Tensor) -> Tensor:
            target = mean.to(output).expand_as(output)
            return output + self.fraction * (target - output)

        yield _blocks(decoder)[self.layer].mlp.register_forward_hook(mute)


@dataclass(frozen=True)
class Head:
    layer: int
    kind: AttentionKind
    index: int


@dataclass(frozen=True)
class MuteHeads:
    """Replace single attention heads with their average over speech."""

    heads: tuple[Head, ...]

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]:
        sites = sorted({(head.layer, head.kind) for head in self.heads})
        for layer, kind in sites:
            indices = [h.index for h in self.heads if (h.layer, h.kind) == (layer, kind)]
            attention = getattr(_blocks(decoder)[layer], kind)
            means = references.head_means[kind][layer]

            def mute(
                _module: nn.Module,
                args: tuple[Tensor, ...],
                indices: list[int] = indices,
                means: Tensor = means,
            ) -> tuple[Tensor]:
                joined = args[0].clone()
                per_head = joined.view(*joined.shape[:-1], len(means), -1)
                per_head[..., indices, :] = means[indices].to(joined)
                return (joined,)

            yield attention.out.register_forward_pre_hook(mute)


@dataclass(frozen=True)
class Steer:
    """Push the decoder's state after `layer` away from the direction that means "grammatical"."""

    layer: int
    strength: float

    def install(self, decoder: nn.Module, references: References) -> Iterator[RemovableHandle]:
        push = self.strength * references.grammar_direction[self.layer]

        def steer(_module: nn.Module, _args: Any, output: Tensor) -> Tensor:
            return output - push.to(output)

        yield _blocks(decoder)[self.layer].register_forward_hook(steer)
