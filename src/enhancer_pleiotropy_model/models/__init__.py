"""Model construction and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch

from ..constants import CONTEXTS
from .classifiers import MANUSCRIPT_READOUT, READOUTS, classifier_class
from .enhancernet import EnhancerNetAttentionRegressor, EnhancerNetCNNRegressor
from .layers import set_unpadded
from .regressors import (FILTERS, AttentionRegressor, CNNRegressor, ConditionedCNNRegressor, DenseRegressor)

REGRESSORS = {"cnn": CNNRegressor, "attention": AttentionRegressor, "dense": DenseRegressor,
              "enhancernet_cnn": EnhancerNetCNNRegressor,
              "enhancernet_attention": EnhancerNetAttentionRegressor,
              "conditioned_cnn": ConditionedCNNRegressor}
ARCHITECTURES = ("cnn", "attention", "dense", "enhancernet_cnn", "enhancernet_attention")
REGRESSOR_ARCHITECTURES = tuple(REGRESSORS)

# Architecture names stored in checkpoints written by the original research code.
_LEGACY_REGRESSOR_NAMES = {
    "v4_dilated_cnn_profile_regressor_v1": "cnn",
    "enformer_like_dense_atac_h3k27ac_profile_regressor_v1": "attention",
    "v4_flatten_dense_profile_regressor_v1": "dense",
    "v4_enhancernet_cnn_profile_regressor_v1": "enhancernet_cnn",
    "v4_enhancernet_attention_profile_regressor_v1": "enhancernet_attention",
}
_LEGACY_READOUTS = {"retained_assay_hidden_v1": "assay_heads", "legacy": "new_head"}

__all__ = ["ARCHITECTURES", "REGRESSOR_ARCHITECTURES", "READOUTS", "MANUSCRIPT_READOUT", "ConditionedCNNRegressor",
           "make_regressor", "load_regressor", "make_classifier", "load_classifier", "use_interleaved_dilation",
           "set_unpadded"]


def use_interleaved_dilation(model, enabled: bool = True):
    """Compute dilated convolutions in interleaved form (inference and attribution only)."""
    from .layers import DilatedBlock
    for module in model.modules():
        if isinstance(module, DilatedBlock):
            module.interleaved = enabled
    return model


def make_regressor(architecture: str, output_scaling: dict | None = None, dropout: float = .1,
                   head_dropout: float = .1, *, width_scale: float = 1.0,
                   convolution_filters: tuple[int, ...] | list[int] | None = None,
                   condition_stem: bool = False, assay_interaction: str = "none",
                   assay_interaction_layers: int = 2):
    if architecture not in REGRESSORS:
        raise ValueError(f"Unknown architecture {architecture!r}; choose from {REGRESSOR_ARCHITECTURES}")
    if convolution_filters is not None:
        filters = tuple(int(v) for v in convolution_filters)
    elif width_scale != 1.0:
        filters = tuple(int(round(f * float(width_scale))) for f in FILTERS)
    else:
        filters = None
    extra = {}
    if architecture == "conditioned_cnn":
        extra.update(condition_stem=condition_stem, assay_interaction=assay_interaction,
                     assay_interaction_layers=assay_interaction_layers)
        if filters is not None:
            extra["convolution_filters"] = filters
    else:
        if condition_stem or assay_interaction != "none":
            raise ValueError("condition_stem and assay_interaction require architecture='conditioned_cnn'")
        if filters is not None:
            if architecture not in ("cnn", "attention"):
                raise ValueError(f"convolution_filters/width_scale not supported for {architecture!r}")
            extra["convolution_filters"] = filters
    return REGRESSORS[architecture](context_count=len(CONTEXTS), dropout=dropout, head_dropout=head_dropout,
                                    output_scaling=output_scaling, **extra)


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_regressor(path: Path):
    """Return ``(model, checkpoint)`` for a regressor ``best_model.pt``."""
    checkpoint = _load(path)
    meta = checkpoint["architecture"]
    if isinstance(meta, dict):  # original research checkpoints
        architecture = _LEGACY_REGRESSOR_NAMES[meta["name"]]
        scaling = meta.get("output_scaling")
    else:
        architecture, scaling = meta, checkpoint.get("output_scaling")
    if tuple(checkpoint["contexts"]) != CONTEXTS:
        raise ValueError(f"{path}: unexpected context order")
    model_kwargs = dict(checkpoint.get("model_kwargs") or {})
    model = make_regressor(architecture, scaling, **model_kwargs)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    checkpoint["architecture_name"] = architecture
    return model, checkpoint


def make_classifier(architecture: str, readout: str, seed: int, prevalence, parent: Path | None = None):
    """Build a classifier; ``parent`` is a regressor checkpoint (None trains from scratch).

    The encoder is built (or loaded) after ``torch.manual_seed(seed)`` and the new
    head after ``torch.manual_seed(seed + 100000)``, so paired scratch and
    pretrained runs start from identical head weights. The output bias is set to
    the logit of the training prevalence of each context.
    """
    torch.manual_seed(seed)
    regressor = make_regressor(architecture) if parent is None else load_regressor(parent)[0]
    if parent is not None and not isinstance(regressor, REGRESSORS[architecture]):
        raise ValueError(f"{parent} is not a {architecture} regressor")
    torch.manual_seed(seed + 100000)
    model = classifier_class(architecture, readout)(regressor)
    prevalence = torch.as_tensor(prevalence, dtype=torch.float32)
    if not torch.all((prevalence > 0) & (prevalence < 1)):
        raise ValueError("Every context needs positive and negative training examples")
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.logit(prevalence))
    return model


def load_classifier(path: Path):
    """Return ``(model, checkpoint)`` for a classifier ``best_model.pt``."""
    checkpoint = _load(path)
    settings = checkpoint["settings"]
    architecture = settings["architecture"]
    readout = settings.get("readout") or _LEGACY_READOUTS[settings["training"].get("readout", "legacy")]
    model = classifier_class(architecture, readout)(make_regressor(architecture))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    checkpoint["architecture_name"], checkpoint["readout"] = architecture, readout
    return model.eval(), checkpoint
