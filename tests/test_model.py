import pytest
import torch
import torch.nn.functional as F

from ml4fg.model import AdaLNModel, CrossAttnModel, Stem, build_keys, loss, weights_by_tf

N_TF = 40


def one_hot(r, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.one_hot(torch.randint(0, 4, (r, 1344), generator=g), 4).float()


def expression(m, seed=0, frac=0.4):
    g = torch.Generator().manual_seed(seed)
    on = torch.rand(m, N_TF, generator=g) < frac
    return torch.log1p(torch.rand(m, N_TF, generator=g) * 20) * on


@pytest.fixture
def model():
    torch.manual_seed(0)
    return CrossAttnModel(N_TF).eval()


def test_build_keys_layout():
    expr = torch.zeros(2, N_TF)
    expr[0, [3, 7]] = torch.tensor([1.5, 0.5])
    idx, bias = build_keys(expr)
    assert idx.shape == (2, 8)
    assert idx[0, :3].tolist() == [N_TF, 3, 7]
    assert bias[0, :3].tolist() == [0.0, 1.5, 0.5]
    assert torch.isinf(bias[0, 3:]).all() and (bias[0, 3:] < 0).all()
    assert idx[1, 0].item() == N_TF and bias[1, 0].item() == 0.0
    assert torch.isinf(bias[1, 1:]).all()


def test_build_keys_pads_to_multiple_of_8_with_all_expressed():
    idx, bias = build_keys(torch.ones(3, N_TF))
    assert idx.shape == (3, 48)
    assert sorted(idx[0, 1 : N_TF + 1].tolist()) == list(range(N_TF))
    assert torch.isfinite(bias[:, : N_TF + 1]).all() and torch.isinf(bias[:, N_TF + 1 :]).all()


def test_stem_gives_28_tokens():
    assert Stem()(one_hot(3)).shape == (3, 28, 128)


def test_stem_matches_scvi_scbasset_tower():
    from scvi.external.scbasset._module import ScBassetModule

    torch.manual_seed(0)
    ref = ScBassetModule(n_cells=2)
    stem = Stem()
    stem.blocks[0].load_state_dict(ref.stem.state_dict())
    for i in range(4):
        stem.blocks[i + 1].load_state_dict(ref.tower[i].state_dict())
    x = one_hot(4).transpose(1, 2)
    for train in (True, False):
        ref.train(train)
        stem.train(train)
        with torch.no_grad():
            want = ref.tower[:4](ref.stem(x))
            got = stem.blocks(x)
        assert got.shape == (4, 406, 28)
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_padded_keys_do_not_change_output(model):
    seq, expr = one_hot(5), expression(6)
    idx, bias = build_keys(expr)
    extra = 16
    idx_pad = torch.cat([idx, torch.randint(0, N_TF, (6, extra))], 1)
    bias_pad = torch.cat([bias, torch.full((6, extra), float("-inf"))], 1)
    with torch.no_grad():
        torch.testing.assert_close(model(seq, idx_pad, bias_pad), model(seq, idx, bias), rtol=1e-5, atol=1e-6)


def test_padding_other_units_does_not_change_a_unit(model):
    seq, expr = one_hot(5), expression(4)
    dense = expr.clone()
    dense[1:] = 1.0
    with torch.no_grad():
        alone = model(seq, *build_keys(expr[:1]))
        together = model(seq, *build_keys(dense))
    assert build_keys(expr[:1])[0].shape[1] < build_keys(dense)[0].shape[1]
    torch.testing.assert_close(together[:1], alone, rtol=1e-5, atol=1e-6)


def test_unit_with_no_expressed_tfs_is_finite(model):
    seq, expr = one_hot(5), expression(3)
    expr[1] = 0
    with torch.no_grad():
        out = model(seq, *build_keys(expr))
    assert torch.isfinite(out).all()
    with torch.no_grad():
        out = model(seq, *build_keys(torch.zeros(2, N_TF)))
    assert torch.isfinite(out).all()


def test_unit_with_no_expressed_tfs_has_finite_gradients():
    torch.manual_seed(0)
    model = CrossAttnModel(N_TF).train()
    out = model(one_hot(4), *build_keys(torch.zeros(2, N_TF)))
    loss(out, torch.full_like(out, 0.3)).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_shuffling_tf_order_does_not_change_output(model):
    seq, expr = one_hot(5), expression(4)
    idx, bias = build_keys(expr)
    g = torch.Generator().manual_seed(1)
    perm = torch.stack([torch.randperm(idx.shape[1], generator=g) for _ in range(idx.shape[0])])
    with torch.no_grad():
        torch.testing.assert_close(
            model(seq, idx.gather(1, perm), bias.gather(1, perm)), model(seq, idx, bias), rtol=1e-5, atol=1e-6
        )


def test_expression_changes_output(model):
    seq, expr = one_hot(5), expression(2)
    with torch.no_grad():
        a = model(seq, *build_keys(expr))
        b = model(seq, *build_keys(expr * 2))
    assert (a - b).abs().max() > 1e-4


@pytest.mark.parametrize("make", [lambda: CrossAttnModel(N_TF), lambda: AdaLNModel(N_TF)])
def test_stem_runs_once_per_region_per_batch(make):
    torch.manual_seed(0)
    model = make().train()
    calls = []
    model.stem.register_forward_hook(lambda mod, inp, out: calls.append(inp[0].shape[0]))
    seq, expr = one_hot(16), expression(64)
    inputs = build_keys(expr) if isinstance(model, CrossAttnModel) else (expr,)
    out = model(seq, *inputs)
    assert out.shape == (64, 16)
    assert calls == [16]


def test_adaln_starts_tf_independent_and_learns_dependence():
    torch.manual_seed(0)
    model = AdaLNModel(N_TF).eval()
    seq, expr = one_hot(4), expression(3)
    with torch.no_grad():
        out = model(seq, expr)
    torch.testing.assert_close(out[0], out[1])
    torch.nn.init.normal_(model.cond[-1].weight, std=0.1)
    with torch.no_grad():
        out = model(seq, expr)
    assert (out[0] - out[1]).abs().max() > 1e-4


def test_null_key_embedding_drives_zero_expressed_unit(model):
    seq = one_hot(5)
    keys = build_keys(torch.zeros(2, N_TF))
    with torch.no_grad():
        before = model(seq, *keys)
        model.tf_emb.weight[N_TF].add_(1.0)
        after = model(seq, *keys)
    assert (before - after).abs().max() > 1e-3


def test_raising_expression_raises_that_tfs_attention_weight(model):
    seq, expr = one_hot(3), expression(2)
    tf = int(expr[0].nonzero()[0])
    raised = expr.clone()
    raised[0, tf] += 1.0
    keys, keys_raised = build_keys(expr), build_keys(raised)
    assert torch.equal(keys[0], keys_raised[0])
    w = weights_by_tf(model.cross_attention(seq, *keys)[1][0], keys[0], N_TF)
    w_raised = weights_by_tf(model.cross_attention(seq, *keys_raised)[1][0], keys[0], N_TF)
    assert (w_raised[0, ..., tf] > w[0, ..., tf]).all()
    torch.testing.assert_close(w_raised[1], w[1])


def test_explicit_cross_attention_matches_sdpa(model):
    seq, expr = one_hot(4), expression(3)
    expr[2] = 0
    key_idx, key_bias = build_keys(expr)
    with torch.no_grad():
        want = model(seq, key_idx, key_bias)
    got, weights = model.cross_attention(seq, key_idx, key_bias)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    assert len(weights) == 4 and weights[0].shape == (3, 4, 4, 28, key_idx.shape[1])
    pad = torch.isinf(key_bias)[:, None, None, None, :].expand_as(weights[0])
    for w in weights:
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))
        assert (w[pad] == 0).all()
        by_tf = weights_by_tf(w, key_idx, N_TF)
        torch.testing.assert_close(by_tf.sum(-1), torch.ones_like(w[..., 0]))
        assert (by_tf[..., :N_TF][(expr == 0)[:, None, None, None, :].expand_as(by_tf[..., :N_TF])] == 0).all()
        torch.testing.assert_close(by_tf[2, ..., N_TF], torch.ones_like(by_tf[2, ..., N_TF]))


def test_cross_attention_refuses_train_mode(model):
    with pytest.raises(AssertionError, match="inference-only"):
        model.train().cross_attention(one_hot(2), *build_keys(expression(2)))


def test_dropout_changes_train_mode_outputs_and_leaves_eval_mode_alone():
    seq, idx, bias = one_hot(4), *build_keys(expression(6))
    torch.manual_seed(0)
    plain = CrossAttnModel(N_TF, n_layers=2)
    dropped = CrossAttnModel(N_TF, n_layers=2, dropout=0.2)
    dropped.load_state_dict(plain.state_dict())
    with torch.no_grad():
        assert torch.equal(plain.eval()(seq, idx, bias), dropped.eval()(seq, idx, bias))
        plain.train(), dropped.train()
        torch.manual_seed(1)
        a = dropped(seq, idx, bias)
        torch.manual_seed(2)
        b = dropped(seq, idx, bias)
        assert not torch.equal(a, plain(seq, idx, bias)) and not torch.equal(a, b)


def test_dropout_acts_on_every_residual_branch_and_not_on_the_stem():
    """At p = 1 every attention and feed-forward branch is zeroed, so the trunk passes the stem tokens through."""
    seq, idx, bias = one_hot(4), *build_keys(expression(6))
    torch.manual_seed(0)
    model = CrossAttnModel(N_TF, n_layers=2, dropout=1.0).train()
    with torch.no_grad():
        out = model(seq, idx, bias)
        tokens = model.stem(seq)
        expected = model.head(model.norm(tokens).mean(1)).squeeze(-1)
    torch.testing.assert_close(out, expected[None].expand(6, -1), rtol=0, atol=1e-6)
