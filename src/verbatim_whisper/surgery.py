"""Apply operations to a loaded Whisper model for the length of a `with` block."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext

from torch.utils.hooks import RemovableHandle
from whisper.model import Whisper, disable_sdpa

from .operations import Operation
from .references import References, bundled

SMALL_EN_VOCABULARY = 51864


@contextmanager
def operate(
    model: Whisper, operations: Sequence[Operation], references: References | None = None
) -> Iterator[Whisper]:
    """Run `model` with `operations` in place, and hand it back untouched.

    `references` default to the bundled ones, which only fit Whisper small.en.
    """
    if references is None:
        if model.dims.n_vocab != SMALL_EN_VOCABULARY or model.dims.n_text_layer != 12:
            raise ValueError(
                "The bundled measurements only fit Whisper small.en. "
                "Pass `references` measured on your model."
            )
        references = bundled()
    if references.shape != (model.dims.n_text_layer, model.dims.n_text_state):
        raise ValueError(f"References of shape {references.shape} do not fit this model.")

    # torch 2.11 on Apple GPUs silently returns wrong cross-attention for some short inputs when
    # the fused kernel is used. The plain path agrees with the CPU.
    exact_attention = disable_sdpa() if model.device.type == "mps" else nullcontext()

    handles: list[RemovableHandle] = []
    with exact_attention:
        try:
            for operation in operations:
                handles.extend(operation.install(model.decoder, references))
            yield model
        finally:
            for handle in handles:
                handle.remove()
