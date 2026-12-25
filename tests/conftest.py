import pytest
import torch
from whisper.model import ModelDimensions, Whisper

from verbatim_whisper.references import References

LAYERS, HEADS, WIDTH = 3, 2, 8


@pytest.fixture
def model() -> Whisper:
    """A tiny Whisper with random weights: every hook point, no download."""
    torch.manual_seed(0)
    dims = ModelDimensions(
        n_mels=80, n_audio_ctx=6, n_audio_state=WIDTH, n_audio_head=HEADS, n_audio_layer=1,
        n_vocab=30, n_text_ctx=16, n_text_state=WIDTH, n_text_head=HEADS, n_text_layer=LAYERS,
    )  # fmt: skip
    model = Whisper(dims).eval()
    for parameter in model.parameters():  # Whisper leaves some weights uninitialised
        torch.nn.init.normal_(parameter, std=0.5)
    return model


@pytest.fixture
def references() -> References:
    torch.manual_seed(1)
    return References(
        mlp_means=torch.randn(LAYERS, WIDTH),
        head_means={
            kind: torch.randn(LAYERS, HEADS, WIDTH // HEADS) for kind in ("attn", "cross_attn")
        },
        grammar_direction=torch.randn(LAYERS, WIDTH),
    )


@pytest.fixture
def run(model):
    tokens = torch.tensor([[1, 2, 3, 4]])
    audio = torch.randn(1, 6, WIDTH, generator=torch.Generator().manual_seed(2))
    return lambda: model.decoder(tokens, audio).detach()
