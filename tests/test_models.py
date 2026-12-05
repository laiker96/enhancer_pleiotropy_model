import pytest
import torch

from enhancer_pleiotropy_model.data.regression import collate
from enhancer_pleiotropy_model.models import (ARCHITECTURES, MANUSCRIPT_READOUT, ConditionedCNNRegressor, load_classifier,
                                              load_regressor, make_classifier, make_regressor, set_unpadded)
from enhancer_pleiotropy_model.models.regressors import ATAC_SLICE, H3K27AC_SLICE
from enhancer_pleiotropy_model.training.common import atomic_torch_save
from enhancer_pleiotropy_model.training.losses import AlphaGenomeProfileLoss
from enhancer_pleiotropy_model.training.regressor import total_loss

PREVALENCE = [.3] * 8


def batch(n=2):
    torch.manual_seed(0)
    sequences = ["".join("ACGT"[i] for i in torch.randint(0, 4, (2048,)).tolist()) for _ in range(n)]
    return collate([(s, torch.zeros(32, 8), torch.zeros(24, 8)) for s in sequences])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_regressor_output_shapes(architecture):
    b = batch()
    model = make_regressor(architecture, {"atac": [1.0] * 8, "h3k27ac": [2.0] * 8}).eval()
    atac, h3 = model(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    assert atac.shape == (2, 32, 8) and h3.shape == (2, 24, 8)
    assert torch.all(atac >= 0) and torch.all(h3 >= 0)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_classifier_outputs_eight_logits(architecture):
    model = make_classifier(architecture, MANUSCRIPT_READOUT[architecture], 1, PREVALENCE).eval()
    assert model(batch()["one_hot"]).shape == (2, 8)


def test_manuscript_classifier_parameter_count():
    model = make_classifier("cnn", "assay_heads", 20260914, PREVALENCE)
    assert sum(p.numel() for p in model.parameters()) == 1_244_168


def test_scratch_and_pretrained_heads_start_identical(tmp_path):
    from enhancer_pleiotropy_model.constants import CONTEXTS
    regressor = make_regressor("cnn")
    scratch = make_classifier("cnn", "assay_heads", 5, PREVALENCE)
    atomic_torch_save({"architecture": "cnn", "contexts": list(CONTEXTS), "state_dict": regressor.state_dict()},
                      tmp_path / "parent.pt")
    pretrained = make_classifier("cnn", "assay_heads", 5, PREVALENCE, tmp_path / "parent.pt")
    assert torch.equal(scratch.head[0].weight, pretrained.head[0].weight)


def test_classifier_checkpoint_round_trip(tmp_path):
    model = make_classifier("attention", "new_head", 3, PREVALENCE).eval()
    atomic_torch_save({"kind": "classifier", "settings": {"architecture": "attention", "readout": "new_head"},
                       "state_dict": model.state_dict()}, tmp_path / "best_model.pt")
    loaded, _ = load_classifier(tmp_path / "best_model.pt")
    x = batch()["one_hot"]
    assert torch.allclose(model(x), loaded(x))


def test_assay_heads_rejected_for_dense():
    with pytest.raises(ValueError):
        make_classifier("dense", "assay_heads", 1, PREVALENCE)


def test_architecture_matches_docs_figure():
    """Every dimension drawn in docs/figures/best_model_architecture.svg."""
    model = make_classifier("cnn", "assay_heads", 1, PREVALENCE).eval()
    x = batch()["one_hot"]
    hidden, mask = x, torch.ones(2, 2048, dtype=torch.bool)
    shapes, kernels = [], []
    for block in model.convolutional_body.blocks:
        hidden, mask = block(hidden, mask)
        shapes.append(tuple(hidden.shape[1:][::-1]))
        kernels.append(block.convolution.kernel_size[0])
    assert shapes == [(1024, 96), (512, 128), (256, 160), (128, 192)]
    assert kernels == [15, 5, 5, 5]
    assert [b.conv.dilation[0] for b in model.transformer] == [1, 2, 4, 8, 16, 32]
    assert all(b.conv.kernel_size[0] == 3 for b in model.transformer)
    assert model.atac_features[1].out_features == model.h3k27ac_features[1].out_features == 384
    assert (model.head[0].in_features, model.head[0].out_features) == (1536, 8)


def _outputs_and_gradients(model, b, train):
    model.train(train)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(2)  # same dropout masks in both runs (EnhancerNet has fixed dropout)
    outputs = model(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    sum(o.square().mean() for o in outputs).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    buffers = {n: v.clone() for n, v in model.named_buffers()}
    return [o.detach() for o in outputs], grads, buffers


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("train", [True, False])
def test_unpadded_fast_path_matches_masked_path(architecture, train):
    """set_unpadded changes speed only: outputs, gradients and batch-norm statistics agree."""
    import copy
    torch.manual_seed(1)
    b = batch(4)
    masked = make_regressor(architecture, {"atac": [1.0] * 8, "h3k27ac": [2.0] * 8}, dropout=0.0, head_dropout=0.0)
    fast = set_unpadded(copy.deepcopy(masked))
    out_m, grad_m, buf_m = _outputs_and_gradients(masked, b, train)
    out_f, grad_f, buf_f = _outputs_and_gradients(fast, b, train)
    for m, f in zip(out_m, out_f):
        torch.testing.assert_close(f, m, rtol=1e-4, atol=1e-5)
    assert grad_m.keys() == grad_f.keys()
    for name in grad_m:
        torch.testing.assert_close(grad_f[name], grad_m[name], rtol=1e-3, atol=1e-6, msg=name)
    for name in buf_m:
        torch.testing.assert_close(buf_f[name], buf_m[name], rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("architecture", ["cnn", "attention"])
def test_unpadded_fast_path_classifier(architecture):
    import copy
    model = make_classifier(architecture, MANUSCRIPT_READOUT[architecture], 1, PREVALENCE).eval()
    fast = set_unpadded(copy.deepcopy(model))
    x = batch(3)["one_hot"]
    torch.testing.assert_close(fast(x), model(x), rtol=1e-4, atol=1e-5)


def _reference_conditioned_forward(model, one_hot, attention_mask):
    import torch.nn.functional as F

    def modulate(hidden, film):
        gain, bias = film(model.condition.weight).chunk(2, dim=-1)
        return hidden * (1 + gain[None, :, None]) + bias[None, :, None]

    blocks = model.convolutional_body.blocks
    hidden, mask = blocks[0](one_hot, attention_mask)
    if not model.stem_film:
        for block in blocks[1:]:
            hidden, mask = block(hidden, mask)
        hidden = hidden.transpose(1, 2).unsqueeze(1)
    else:
        batch, channels, positions = hidden.shape
        n_contexts = model.context_count
        hidden = hidden.reshape(batch, 1, channels, positions)
        mask = mask.repeat_interleave(n_contexts, dim=0)
        for film, block in zip(model.stem_film, blocks[1:], strict=True):
            conditioned = modulate(hidden.transpose(-1, -2), film).transpose(-1, -2)
            sequence = conditioned.reshape(batch * n_contexts, conditioned.shape[-2], conditioned.shape[-1])
            sequence, mask = block(sequence, mask)
            hidden = sequence.reshape(batch, n_contexts, sequence.shape[-2], sequence.shape[-1])
        hidden = hidden.transpose(-1, -2)

    batch, _, positions, width = hidden.shape
    n_contexts = model.context_count
    dilated_mask = mask if model.stem_film else mask.repeat_interleave(n_contexts, dim=0)
    for film, block in zip(model.film, model.transformer, strict=True):
        conditioned = modulate(hidden, film)
        sequence = conditioned.reshape(batch * n_contexts, positions, width)
        hidden = block(sequence, dilated_mask).reshape(batch, n_contexts, positions, width)

    atac = hidden[:, :, ATAC_SLICE]
    h3 = hidden[:, :, H3K27AC_SLICE]
    pool = model.h3k27ac_output_pool_size
    h3 = h3.reshape(batch, n_contexts, h3.shape[2] // pool, pool, width).mean(dim=3)
    atac = F.softplus(model.atac_head(atac).squeeze(-1).transpose(1, 2))
    h3 = F.softplus(model.h3k27ac_head(h3).squeeze(-1).transpose(1, 2))
    return model._unscale((atac, h3))


@pytest.mark.parametrize("condition_stem", [False, True])
@pytest.mark.parametrize("train", [False, True])
def test_conditioned_cnn_matches_reference(condition_stem, train):
    import copy
    import numpy as np

    torch.manual_seed(7)
    scaling = {"atac": [1.2] * 8, "h3k27ac": [1.8] * 8}
    model = ConditionedCNNRegressor(scaling, condition_stem=condition_stem, dropout=0.0, head_dropout=0.0)
    ref = set_unpadded(copy.deepcopy(model), False)
    model.train(train)
    ref.train(train)

    b = batch(2)
    x = torch.cat((b["one_hot"], b["one_hot"].flip((1, 2))))
    m = torch.cat((b["attention_mask"], b["attention_mask"].flip(1)))
    targets = (torch.rand(len(x), 32, 8), torch.rand(len(x), 24, 8))
    criteria = tuple(AlphaGenomeProfileLoss(np.array(scaling[a], np.float32), bins=bins, auxiliary_weight=1.0)
                     for a, bins in (("atac", 32), ("h3k27ac", 24)))

    model.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    out_fast = model(x, m, m, m)
    out_ref = _reference_conditioned_forward(ref, x, m)
    for f, r in zip(out_fast, out_ref, strict=True):
        torch.testing.assert_close(f, r, rtol=1e-4, atol=1e-5)

    def combined_loss(preds):
        loss, _ = total_loss(preds, targets, criteria)
        half = len(x) // 2
        cons = sum((torch.log1p(p[:half]) - torch.log1p(p[half:].flip(1))).abs().mean() for p in preds)
        return loss + 0.5 * cons

    loss_fast = combined_loss(out_fast)
    loss_ref = combined_loss(out_ref)
    torch.testing.assert_close(loss_fast, loss_ref, rtol=1e-4, atol=1e-5)
    loss_fast.backward()
    loss_ref.backward()
    for (name, p_fast), (_, p_ref) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        assert (p_fast.grad is None) == (p_ref.grad is None), name
        if p_fast.grad is not None:
            torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=1e-3, atol=1e-6, msg=name)
    for (name, b_fast), (_, b_ref) in zip(model.named_buffers(), ref.named_buffers(), strict=True):
        torch.testing.assert_close(b_fast, b_ref, rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("condition_stem", [False, True])
def test_conditioned_cnn_context_subsampling(condition_stem):
    import numpy as np

    torch.manual_seed(11)
    scaling = {"atac": np.linspace(1.0, 2.0, 8).tolist(), "h3k27ac": np.linspace(1.2, 2.5, 8).tolist()}
    model = ConditionedCNNRegressor(scaling, condition_stem=condition_stem, dropout=0.0, head_dropout=0.0).eval()
    b = batch(2)
    full_a, full_h = model(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])

    ctx_1d = torch.tensor([0, 3, 5, 7])
    sub_a, sub_h = model(b["one_hot"], contexts=ctx_1d)
    torch.testing.assert_close(sub_a, full_a[:, :, ctx_1d], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sub_h, full_h[:, :, ctx_1d], rtol=1e-5, atol=1e-6)

    ctx_2d = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
    sub_a2, sub_h2 = model(b["one_hot"], contexts=ctx_2d)
    for row in range(2):
        torch.testing.assert_close(sub_a2[row], full_a[row, :, ctx_2d[row]], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sub_h2[row], full_h[row, :, ctx_2d[row]], rtol=1e-5, atol=1e-6)


def test_conditioned_cnn_make_and_load_round_trip(tmp_path):
    from enhancer_pleiotropy_model.constants import CONTEXTS

    torch.manual_seed(23)
    scaling = {"atac": [1.0] * 8, "h3k27ac": [1.5] * 8}
    model_kwargs = {"width_scale": 1.5, "condition_stem": False, "assay_interaction": "h3_to_atac",
                    "assay_interaction_layers": 2}
    model = make_regressor("conditioned_cnn", scaling, **model_kwargs).eval()
    assert model.convolution_filters == (144, 192, 240, 288)
    assert model.assay_interaction == "h3_to_atac"
    path = tmp_path / "best_model.pt"
    atomic_torch_save({"kind": "regressor", "architecture": "conditioned_cnn", "contexts": list(CONTEXTS),
                       "model_kwargs": model_kwargs, "output_scaling": scaling,
                       "state_dict": model.state_dict()}, path)
    loaded, checkpoint = load_regressor(path)
    loaded.eval()
    assert checkpoint["architecture_name"] == "conditioned_cnn"
    assert loaded.convolution_filters == (144, 192, 240, 288)
    assert loaded.assay_interaction == "h3_to_atac"
    b = batch(2)
    ref_a, ref_h = model(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    got_a, got_h = loaded(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    torch.testing.assert_close(got_a, ref_a)
    torch.testing.assert_close(got_h, ref_h)

    with pytest.raises(ValueError):
        make_regressor("dense", scaling, width_scale=1.5)
    with pytest.raises(ValueError):
        make_regressor("cnn", scaling, assay_interaction="h3_to_atac")

    model.train()
    criteria = tuple(AlphaGenomeProfileLoss(np.array(scaling[a], np.float32), bins=bins, auxiliary_weight=1.0)
                     for a, bins in (("atac", 32), ("h3k27ac", 24)))
    for ctx in (ctx_1d, ctx_2d):
        model.zero_grad(set_to_none=True)
        preds = model(b["one_hot"], contexts=ctx)
        targets = (torch.rand_like(preds[0]), torch.rand_like(preds[1]))
        loss, _ = total_loss(preds, targets, criteria, contexts=ctx)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())


def test_conditioned_cnn_wider_filters():
    torch.manual_seed(13)
    scaling = {"atac": [1.0] * 8, "h3k27ac": [1.5] * 8}
    model = ConditionedCNNRegressor(scaling, condition_stem=False, convolution_filters=(144, 192, 240, 288))
    b = batch(2)
    atac, h3 = model(b["one_hot"])
    assert atac.shape == (2, 32, 8) and h3.shape == (2, 24, 8)
    (atac.sum() + h3.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("assay_interaction", ["h3_to_atac", "bidirectional"])
def test_conditioned_cnn_assay_interaction(assay_interaction):
    import numpy as np

    torch.manual_seed(17)
    scaling = {"atac": np.linspace(1.0, 2.0, 8).tolist(), "h3k27ac": np.linspace(1.2, 2.5, 8).tolist()}
    model = ConditionedCNNRegressor(
        scaling, condition_stem=False, convolution_filters=(144, 192, 240, 288),
        assay_interaction=assay_interaction, dropout=0.0, head_dropout=0.0)
    b = batch(2)
    atac, h3 = model(b["one_hot"])
    assert atac.shape == (2, 32, 8) and h3.shape == (2, 24, 8)
    assert torch.isfinite(atac).all() and torch.isfinite(h3).all()
    (atac.sum() + h3.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    blocks = list(model.h3_from_atac) + list(model.atac_from_h3)
    assert blocks
    for block in blocks:
        max_dist = (block.relative_bias.num_embeddings - 1) // 2
        idx = block.relative_indices
        assert torch.equal(idx.flip((0, 1)), 2 * max_dist - idx)

    model.eval()
    full_a, full_h = model(b["one_hot"])
    ctx_1d = torch.tensor([0, 3, 5, 7])
    sub_a, sub_h = model(b["one_hot"], contexts=ctx_1d)
    torch.testing.assert_close(sub_a, full_a[:, :, ctx_1d], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sub_h, full_h[:, :, ctx_1d], rtol=1e-5, atol=1e-6)

    ctx_2d = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
    sub_a2, sub_h2 = model(b["one_hot"], contexts=ctx_2d)
    for row in range(2):
        torch.testing.assert_close(sub_a2[row], full_a[row, :, ctx_2d[row]], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sub_h2[row], full_h[row, :, ctx_2d[row]], rtol=1e-5, atol=1e-6)


def test_conditioned_cnn_make_and_load_round_trip(tmp_path):
    from enhancer_pleiotropy_model.constants import CONTEXTS

    torch.manual_seed(23)
    scaling = {"atac": [1.0] * 8, "h3k27ac": [1.5] * 8}
    model_kwargs = {"width_scale": 1.5, "condition_stem": False, "assay_interaction": "h3_to_atac",
                    "assay_interaction_layers": 2}
    model = make_regressor("conditioned_cnn", scaling, **model_kwargs).eval()
    assert model.convolution_filters == (144, 192, 240, 288)
    assert model.assay_interaction == "h3_to_atac"
    path = tmp_path / "best_model.pt"
    atomic_torch_save({"kind": "regressor", "architecture": "conditioned_cnn", "contexts": list(CONTEXTS),
                       "model_kwargs": model_kwargs, "output_scaling": scaling,
                       "state_dict": model.state_dict()}, path)
    loaded, checkpoint = load_regressor(path)
    loaded.eval()
    assert checkpoint["architecture_name"] == "conditioned_cnn"
    assert loaded.convolution_filters == (144, 192, 240, 288)
    assert loaded.assay_interaction == "h3_to_atac"
    b = batch(2)
    ref_a, ref_h = model(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    got_a, got_h = loaded(b["one_hot"], b["attention_mask"], b["atac_target_mask"], b["h3k27ac_target_mask"])
    torch.testing.assert_close(got_a, ref_a)
    torch.testing.assert_close(got_h, ref_h)

    with pytest.raises(ValueError):
        make_regressor("dense", scaling, width_scale=1.5)
    with pytest.raises(ValueError):
        make_regressor("cnn", scaling, assay_interaction="h3_to_atac")
