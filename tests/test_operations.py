import pytest
import torch

from verbatim_whisper.operations import BoostAudio, DampText, Head, MuteHeads, MuteMLP, Steer
from verbatim_whisper.surgery import operate

EVERY_OPERATION = [
    BoostAudio(1.5, from_layer=1),
    DampText(0.5),
    MuteMLP(1),
    MuteMLP(2, fraction=0.5),
    MuteHeads((Head(0, "attn", 1), Head(2, "cross_attn", 0))),
    Steer(1, strength=2.0),
]


def output_of(module, run):
    seen = []
    handle = module.register_forward_hook(lambda _m, _a, output: seen.append(output))
    run()
    handle.remove()
    return seen[0]


@pytest.mark.parametrize("operation", EVERY_OPERATION, ids=lambda o: type(o).__name__)
def test_changes_the_output_and_leaves_no_trace(model, references, run, operation):
    before = run()
    with operate(model, [operation], references):
        assert not torch.allclose(run(), before)
    assert torch.equal(run(), before)


@pytest.mark.parametrize(
    "neutral",
    [BoostAudio(1.0), DampText(1.0), MuteMLP(1, fraction=0.0), MuteHeads(()), Steer(1, 0.0)],
    ids=lambda o: type(o).__name__,
)
def test_neutral_settings_change_nothing(model, references, run, neutral):
    before = run()
    with operate(model, [neutral], references):
        assert torch.equal(run(), before)


def test_hooks_are_removed_after_an_error(model, references, run):
    before = run()
    with pytest.raises(RuntimeError), operate(model, EVERY_OPERATION, references):
        raise RuntimeError
    assert torch.equal(run(), before)


def test_hooks_are_removed_when_an_operation_cannot_be_installed(model, references, run):
    before = run()
    with (
        pytest.raises(IndexError),
        operate(model, [BoostAudio(2.0), MuteMLP(99)], references),
    ):
        pass
    assert torch.equal(run(), before)


def test_boost_audio_scales_only_the_chosen_layers(model, references, run):
    layers = [block.cross_attn for block in model.decoder.blocks]
    before = output_of(layers[0], run)[0]
    with operate(model, [BoostAudio(1.5, from_layer=1)], references):
        assert torch.equal(output_of(layers[0], run)[0], before)
    first_boosted = output_of(layers[1], run)[0]
    with operate(model, [BoostAudio(1.5, from_layer=1)], references):
        assert torch.allclose(output_of(layers[1], run)[0], 1.5 * first_boosted)


def test_muted_mlp_returns_its_average(model, references, run):
    with operate(model, [MuteMLP(1)], references):
        out = output_of(model.decoder.blocks[1].mlp, run)
    assert torch.allclose(out, references.mlp_means[1].expand_as(out))


def test_muted_head_leaves_its_neighbour_alone(model, references, run):
    projection = model.decoder.blocks[0].attn.out
    seen = []

    def record():
        handle = projection.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
        run()
        handle.remove()

    record()
    with operate(model, [MuteHeads((Head(0, "attn", 1),))], references):
        record()
    before, after = (x.view(1, 4, 2, -1) for x in seen)
    assert torch.equal(after[:, :, 0], before[:, :, 0])
    assert torch.allclose(after[:, :, 1], references.head_means["attn"][0, 1].expand(1, 4, -1))


def test_steering_moves_against_the_grammar_direction(model, references, run):
    block = model.decoder.blocks[1]
    before = output_of(block, run)
    with operate(model, [Steer(1, 2.0)], references):
        after = output_of(block, run)
    assert torch.allclose(before - after, 2.0 * references.grammar_direction[1].expand_as(before),
                          atol=1e-5)  # fmt: skip


def test_operations_survive_the_cache_used_for_real_decoding(model, references):
    """Whisper decodes one token at a time with cached keys and values; the result must agree."""
    tokens = torch.tensor([[1, 2, 3, 4]])
    audio = torch.randn(1, 6, 8)
    with operate(model, EVERY_OPERATION, references), torch.no_grad():
        whole = model.decoder(tokens, audio)
        cache, hooks = model.install_kv_cache_hooks()
        steps = [model.decoder(tokens[:, i : i + 1], audio, kv_cache=cache) for i in range(4)]
        for hook in hooks:
            hook.remove()
    assert torch.allclose(torch.cat(steps, dim=1), whole, atol=1e-4)


def test_refuses_a_model_the_bundled_measurements_do_not_fit(model):
    with pytest.raises(ValueError, match=r"small\.en"), operate(model, [MuteMLP(1)]):
        pass


def test_refuses_references_of_the_wrong_size(model, references):
    smaller = type(references)(
        references.mlp_means[:2], references.head_means, references.grammar_direction[:2]
    )
    with pytest.raises(ValueError, match="do not fit"), operate(model, [], smaller):
        pass


def test_references_survive_saving(references, tmp_path):
    references.save(tmp_path / "r.npz")
    loaded = type(references).load(tmp_path / "r.npz")
    assert torch.equal(loaded.mlp_means, references.mlp_means)
    assert torch.equal(loaded.head_means["cross_attn"], references.head_means["cross_attn"])
    assert torch.equal(loaded.grammar_direction, references.grammar_direction)
