"""The experiments' decoder against Whisper's own, on a tiny random model with the real vocabulary."""

import pytest
import torch
import whisper
from whisper.model import ModelDimensions, Whisper

from experiments.decoding import MAX_TOKENS, Decoder, Design, Gate, SubtractPrior
from experiments.word_forms import WordForms
from verbatim_whisper import BoostAudio, MuteMLP

CLIPS = 6
FRAMES = 1500  # Whisper derives its timestamp limits from the length of the audio
OPERATIONS = (MuteMLP(1), BoostAudio(3.0))


@pytest.fixture
def decoder(references):
    torch.manual_seed(0)
    dims = ModelDimensions(
        n_mels=80, n_audio_ctx=FRAMES, n_audio_state=8, n_audio_head=2, n_audio_layer=1,
        n_vocab=51864, n_text_ctx=64, n_text_state=8, n_text_head=2, n_text_layer=3,
    )  # fmt: skip
    model = Whisper(dims).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.7)
    return Decoder(model, references)


@pytest.fixture
def audio():
    return torch.randn(CLIPS, FRAMES, 8, generator=torch.Generator().manual_seed(3))


def test_the_empty_design_is_whispers_own_greedy_decoding(decoder, audio):
    options = whisper.DecodingOptions(language="en", fp16=False, sample_len=MAX_TOKENS)
    expected = [result.text for result in whisper.decode(decoder.model, audio, options)]
    assert decoder.transcribe(audio, Design()) == expected
    assert len(set(expected)) > 1


def test_operations_change_the_transcript_and_leave_no_trace(decoder, audio):
    before = decoder.transcribe(audio, Design())
    assert decoder.transcribe(audio, Design(OPERATIONS)) != before
    assert decoder.transcribe(audio, Design()) == before


@pytest.mark.parametrize("every_token", [True, False])
def test_a_weightless_prior_changes_nothing(decoder, audio, every_token):
    design = Design(prior=SubtractPrior(0.0, every_token=every_token))
    assert decoder.transcribe(audio, design) == decoder.transcribe(audio, Design())


def test_a_prior_that_may_only_touch_the_best_word_changes_nothing(decoder, audio):
    design = Design(prior=SubtractPrior(5.0, within=0.0))
    assert decoder.transcribe(audio, design) == decoder.transcribe(audio, Design())


def test_a_closed_gate_leaves_the_choice_to_untouched_whisper(decoder, audio):
    closed = Design(OPERATIONS, gate=Gate(plausible=0.0))
    assert decoder.transcribe(audio, closed) == decoder.transcribe(audio, Design())


def test_an_open_gate_leaves_the_choice_to_the_operated_model(decoder, audio):
    wide_open = Design(OPERATIONS, gate=Gate(plausible=1e9))
    assert decoder.transcribe(audio, wide_open) == decoder.transcribe(audio, Design(OPERATIONS))


def test_word_forms_link_endings_and_small_words_but_not_unrelated_words(decoder):
    tokenizer = decoder.tokenizer
    forms = WordForms(tokenizer, decoder.model.dims.n_vocab)

    def linked(a: str, b: str) -> bool:
        (first,), (second,) = tokenizer.encode(a), tokenizer.encode(b)
        return bool(forms.alternatives(first)[second])

    assert linked(" walk", " walked")
    assert linked(" go", " goes")
    assert linked(" in", " on")
    assert not linked(" walk", " table")
    assert not linked(" school", " market")
