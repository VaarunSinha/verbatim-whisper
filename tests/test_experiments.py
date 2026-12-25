import torch

from data.speech import Clip
from experiments.ablation import look_alikes
from experiments.measure import direction, spread_over_categories
from experiments.steering import as_long_as
from experiments.sweep import pareto
from experiments.teacher_forcing import first_difference, log_likelihood, make_batch
from verbatim_whisper import Head
from verbatim_whisper.metrics import Rates


def test_pareto_keeps_every_design_that_is_best_at_something():
    rates = {
        "keeps most": Rates(fixed=0.05, kept=0.8, invented=0.02, word_errors=0.07),
        "fewest wrong words": Rates(fixed=0.1, kept=0.7, invented=0.02, word_errors=0.05),
        "worse than both": Rates(fixed=0.1, kept=0.6, invented=0.03, word_errors=0.08),
    }
    assert pareto(rates) == ["keeps most", "fewest wrong words"]


def test_first_difference():
    assert first_difference([5, 6, 7], [5, 9, 7]) == 1


def clip(pair: int, category: str) -> Clip:
    return Clip("", pair, category, "calibration", "", "clean", "", "", False)


def test_few_examples_still_cover_every_kind_of_mistake():
    clips = [clip(1, "a"), clip(1, "a"), clip(2, "a"), clip(3, "b"), clip(4, "b")]
    assert spread_over_categories(clips) == [1, 3, 2, 4]


def test_shuffled_labels_flip_shifts_but_keep_their_size():
    shifts = [torch.ones(2, 3) for _ in range(9)]
    assert torch.equal(direction(shifts), torch.ones(2, 3))
    assert direction(shifts, shuffle_seed=0).abs().max() < 1


def test_control_directions_push_as_hard_as_the_original():
    original, noise = torch.randn(3, 8) * 5, torch.randn(3, 8)
    assert torch.allclose(as_long_as(noise, original).norm(dim=1), original.norm(dim=1))


def test_control_heads_come_from_the_same_layers_and_are_never_the_suspects():
    suspects = [Head(2, "attn", 0), Head(2, "attn", 1), Head(5, "cross_attn", 3)]
    controls = look_alikes(suspects, heads_per_layer=12, seed=0)
    assert [(h.layer, h.kind) for h in controls] == [(h.layer, h.kind) for h in suspects]
    assert len(set(controls) | set(suspects)) == 6


class TinyTokenizer:
    eot, sot, timestamp_begin = 20, 21, 22


def test_padding_does_not_change_a_sentence_likelihood(model):
    audio = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(4))
    together = log_likelihood(model, TinyTokenizer, audio, [[1, 2], [3, 4, 5, 6]])
    alone = log_likelihood(model, TinyTokenizer, audio[:1], [[1, 2]])
    assert torch.allclose(together[0], alone[0], atol=1e-4)


def test_batches_ask_for_the_sentence_and_then_its_end():
    batch = make_batch(TinyTokenizer, [[1, 2], [3]], torch.device("cpu"))
    assert batch.inputs.tolist() == [[21, 22, 1, 2], [21, 22, 3, 20]]
    assert batch.targets.tolist() == [[1, 2, 20], [3, 20, 20]]
    assert batch.real.tolist() == [[1, 1, 1], [1, 1, 0]]
