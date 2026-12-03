import pytest
import torch

from enhancer_pleiotropy_model.data.regression import collate
from enhancer_pleiotropy_model.models import (ARCHITECTURES, MANUSCRIPT_READOUT, load_classifier, make_classifier,
                                              make_regressor, set_unpadded)
from enhancer_pleiotropy_model.training.common import atomic_torch_save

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
