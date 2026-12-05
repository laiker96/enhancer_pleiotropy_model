"""ATAC/H3K27ac profile regressors (the pretraining task).

Every regressor reads 2,048 bp of one-hot DNA and predicts, for the eight
contexts, ATAC in 32 x 16-bp bins over the central 512 bp and H3K27ac in
24 x 64-bp bins over the central 1,536 bp, in normalized signal units.

Architectures (``ARCHITECTURES``):

* ``cnn`` - convolutional stem + six dilated residual convolutions (manuscript model)
* ``attention`` - convolutional stem + four relative-position transformer blocks
* ``dense`` - convolutional stem + flatten + two dense layers
* ``enhancernet_cnn`` / ``enhancernet_attention`` - see :mod:`.enhancernet`

Subclasses build the parent's layers before replacing them. That consumes the
same random numbers as the original implementation, so a given seed yields the
initialisation used in the manuscript.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..constants import ATAC_BINS, CONTEXTS, H3K27AC_BINS, H3K27AC_OUTPUT_POOL_SIZE, INPUT_BP
from .layers import (AssayCrossAttentionBlock, ConvolutionalStem, DilatedBlock, RelativeTransformerBlock,
                     downsample_mask, inverse_soft_clip, profile_head, set_unpadded, soft_clip)

FILTERS = (96, 128, 160, 192)
KERNELS = (15, 5, 5, 5)
DILATIONS = (1, 2, 4, 8, 16, 32)
TRANSFORMER_LAYERS, TRANSFORMER_HEADS, TRANSFORMER_FEEDFORWARD = 4, 8, 768
ATAC_SLICE = slice(48, 80)         # stem positions (16 bp each) covering the central 512 bp
H3K27AC_SLICE = slice(16, 112)     # stem positions covering the central 1,536 bp
ASSAY_INTERACTIONS = ("none", "h3_to_atac", "bidirectional")


class AttentionRegressor(nn.Module):
    """Convolutional stem, relative-position transformer and two profile heads."""

    unpadded = False  # fast path for unpadded 2,048-bp inputs, see layers.set_unpadded

    def __init__(self, context_count: int = len(CONTEXTS), dropout: float = 0.1, head_dropout: float = 0.1,
                 h3k27ac_output_pool_size: int = H3K27AC_OUTPUT_POOL_SIZE,
                 output_scaling: dict[str, list[float]] | None = None,
                 convolution_filters: tuple[int, ...] = FILTERS) -> None:
        super().__init__()
        self.convolution_filters, self.convolution_kernels = tuple(convolution_filters), KERNELS
        self.context_count = context_count
        self.h3k27ac_output_pool_size = h3k27ac_output_pool_size
        self.output_scaling = None
        if output_scaling is not None:
            # Predictions are made in scaled units, soft_clip(signal / training nonzero mean).
            self.output_scaling = {}
            for assay, values in output_scaling.items():
                means = torch.as_tensor(values, dtype=torch.float32)
                self.register_buffer(f"{assay}_output_means", means)
                self.output_scaling[assay] = means.tolist()
        dimension = self.convolution_filters[-1]
        self.convolutional_body = ConvolutionalStem(dropout, self.convolution_filters, KERNELS)
        self.transformer = nn.ModuleList(
            RelativeTransformerBlock(dimension, TRANSFORMER_HEADS, TRANSFORMER_FEEDFORWARD, dropout)
            for _ in range(TRANSFORMER_LAYERS))
        self.atac_head = profile_head(dimension, context_count, head_dropout)
        self.h3k27ac_decoder = nn.ModuleList()  # kept empty for checkpoint compatibility
        self.h3k27ac_head = profile_head(dimension, context_count, head_dropout)

    @staticmethod
    def _initialize_head_means(head: nn.Sequential, means) -> None:
        """Set the final bias so that softplus(bias) equals the training mean."""
        bias = head[-1].bias
        means = torch.as_tensor(means, dtype=bias.dtype, device=bias.device).clamp_min(1e-4)
        with torch.no_grad():
            bias.copy_(torch.where(means > 20, means, torch.log(torch.expm1(means))))

    def initialize_output_means(self, atac_means: np.ndarray, h3k27ac_means: np.ndarray) -> None:
        if self.output_scaling is not None:
            atac_means, h3k27ac_means = (
                soft_clip(torch.as_tensor(values) / torch.tensor(self.output_scaling[assay])).numpy()
                for assay, values in (("atac", atac_means), ("h3k27ac", h3k27ac_means)))
        self._initialize_head_means(self.atac_head, atac_means)
        self._initialize_head_means(self.h3k27ac_head, h3k27ac_means)

    def _unscale(self, outputs):
        if self.output_scaling is None:
            return outputs
        return tuple(inverse_soft_clip(values) * getattr(self, f"{assay}_output_means")
                     for assay, values in zip(("atac", "h3k27ac"), outputs, strict=True))

    def encode(self, one_hot: torch.Tensor, attention_mask: torch.Tensor, atac_target_mask: torch.Tensor):
        """Stem + sequence mixer -> [batch, 128, 192] latent positions."""
        hidden, mask, pooled_atac = self.convolutional_body(one_hot, attention_mask, atac_target_mask)
        hidden = hidden.transpose(1, 2)
        for block in self.transformer:
            hidden = block(hidden, mask)
        return hidden, mask, pooled_atac

    def forward(self, one_hot, attention_mask, atac_target_mask, h3k27ac_target_mask):
        hidden, mask, pooled_atac = self.encode(one_hot, attention_mask, atac_target_mask)
        if self.unpadded:
            if one_hot.shape[-1] != INPUT_BP:
                raise ValueError("The unpadded fast path needs 2,048-bp inputs")
            atac, h3 = hidden[:, ATAC_SLICE], hidden[:, H3K27AC_SLICE]
            pool = self.h3k27ac_output_pool_size
            h3 = h3.reshape(len(h3), h3.shape[1] // pool, pool, h3.shape[2]).mean(dim=2)
            return self._unscale((F.softplus(self.atac_head(atac)), F.softplus(self.h3k27ac_head(h3))))
        pooled_h3 = downsample_mask(h3k27ac_target_mask, len(FILTERS)) & mask
        atac = hidden[pooled_atac].reshape(len(hidden), -1, hidden.shape[-1])
        h3 = hidden[pooled_h3].reshape(len(hidden), -1, hidden.shape[-1])
        pool = self.h3k27ac_output_pool_size
        h3 = h3.reshape(len(h3), h3.shape[1] // pool, pool, h3.shape[2]).mean(dim=2)
        return self._unscale((F.softplus(self.atac_head(atac)), F.softplus(self.h3k27ac_head(h3))))


class CNNRegressor(AttentionRegressor):
    """Same stem and heads; six dilated convolutions (d = 1..32) replace attention."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.transformer = nn.ModuleList(
            DilatedBlock(d, dimension=self.convolution_filters[-1], dropout=kwargs.get("dropout", .1))
            for d in DILATIONS)

    def encode(self, one_hot: torch.Tensor, attention_mask: torch.Tensor, atac_target_mask: torch.Tensor):
        if self.unpadded:
            hidden = one_hot
            for block in self.convolutional_body.blocks:
                hidden, _ = block(hidden, None)
            for block in self.transformer:
                hidden = block.forward_ncl(hidden)
            return hidden.transpose(1, 2), None, None
        return super().encode(one_hot, attention_mask, atac_target_mask)


class ConditionedCNNRegressor(CNNRegressor):
    """Tissue-conditioned CNN regressor with FiLM modulation in dilated (and optional stem) blocks."""

    eval_batch_size = 32

    def __init__(self, output_scaling: dict[str, list[float]] | None = None,
                 condition_stem: bool = False, assay_interaction: str = "none",
                 assay_interaction_layers: int = 2, **kwargs) -> None:
        if assay_interaction not in ASSAY_INTERACTIONS:
            raise ValueError(f"Unknown assay_interaction {assay_interaction!r}; expected {ASSAY_INTERACTIONS}")
        if assay_interaction_layers < 1:
            raise ValueError("assay_interaction_layers must be >= 1")
        super().__init__(output_scaling=output_scaling, **kwargs)
        width = self.convolution_filters[-1]
        head_dropout = kwargs.get("head_dropout", 0.1)
        self.assay_interaction = assay_interaction
        self.assay_interaction_layers = assay_interaction_layers
        self.condition = nn.Embedding(self.context_count, 32)
        self.film = self.make_film([width] * len(self.transformer))
        self.atac_head = profile_head(width, 1, head_dropout)
        self.h3k27ac_head = profile_head(width, 1, head_dropout)
        self.stem_film = self.make_film(self.convolution_filters[:-1] if condition_stem else ())
        self.h3_from_atac = nn.ModuleList()
        self.atac_from_h3 = nn.ModuleList()
        if assay_interaction != "none":
            atac_len = ATAC_SLICE.stop - ATAC_SLICE.start
            atac_pos = tuple(2 * (ATAC_SLICE.start + i) + 1 for i in range(atac_len))
            pool = self.h3k27ac_output_pool_size
            h3_len = (H3K27AC_SLICE.stop - H3K27AC_SLICE.start) // pool
            h3_pos = tuple(2 * H3K27AC_SLICE.start + (2 * i + 1) * pool for i in range(h3_len))
            heads = 8 if width % 8 == 0 else (4 if width % 4 == 0 else 1)
            dropout = kwargs.get("dropout", 0.1)
            self.h3_from_atac = nn.ModuleList(
                AssayCrossAttentionBlock(width, h3_pos, atac_pos, heads=heads, dropout=dropout)
                for _ in range(assay_interaction_layers))
            if assay_interaction == "bidirectional":
                self.atac_from_h3 = nn.ModuleList(
                    AssayCrossAttentionBlock(width, atac_pos, h3_pos, heads=heads, dropout=dropout)
                    for _ in range(assay_interaction_layers))
        set_unpadded(self)

    def make_film(self, widths) -> nn.ModuleList:
        layers = nn.ModuleList(nn.Linear(self.condition.embedding_dim, 2 * width) for width in widths)
        for layer in layers:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        return layers

    @staticmethod
    def modulate_ncl(hidden: torch.Tensor, film: nn.Linear, context_weights: torch.Tensor) -> torch.Tensor:
        gain, bias = film(context_weights).chunk(2, dim=-1)
        if context_weights.ndim == 2:
            return hidden * (1 + gain[None, :, :, None]) + bias[None, :, :, None]
        return hidden * (1 + gain.unsqueeze(-1)) + bias.unsqueeze(-1)

    def initialize_output_means(self, atac_means: np.ndarray, h3k27ac_means: np.ndarray) -> None:
        for assay, means, head in (("atac", atac_means, self.atac_head),
                                   ("h3k27ac", h3k27ac_means, self.h3k27ac_head)):
            values = torch.as_tensor(means, dtype=torch.float32, device=head[-1].bias.device)
            if self.output_scaling is not None:
                values = soft_clip(values / getattr(self, f"{assay}_output_means"))
            self._initialize_head_means(head, values.mean().reshape(1))

    def _unscale(self, outputs, contexts=None):
        if self.output_scaling is None:
            return outputs
        scaled = []
        for assay, values in zip(("atac", "h3k27ac"), outputs, strict=True):
            means = getattr(self, f"{assay}_output_means")
            if contexts is not None:
                means = means[contexts]
                if means.ndim == 2:
                    means = means.unsqueeze(1)
            scaled.append(inverse_soft_clip(values) * means)
        return tuple(scaled)

    def encode_stem(self, one_hot: torch.Tensor, attention_mask: torch.Tensor | None = None,
                    context_weights: torch.Tensor | None = None) -> torch.Tensor:
        if context_weights is None:
            context_weights = self.condition.weight
        blocks = self.convolutional_body.blocks
        hidden, _ = blocks[0](one_hot, None)
        if not self.stem_film:
            for block in blocks[1:]:
                hidden, _ = block(hidden, None)
            return hidden.unsqueeze(1)

        batch = hidden.shape[0]
        n_contexts = context_weights.shape[-2]
        hidden = hidden.unsqueeze(1)
        for film, block in zip(self.stem_film, blocks[1:], strict=True):
            conditioned = self.modulate_ncl(hidden, film, context_weights)
            sequence = conditioned.reshape(batch * n_contexts, conditioned.shape[2], conditioned.shape[3])
            sequence, _ = block(sequence, None)
            hidden = sequence.reshape(batch, n_contexts, sequence.shape[1], sequence.shape[2])
        return hidden

    def forward(self, one_hot, attention_mask=None, atac_target_mask=None, h3k27ac_target_mask=None, contexts=None):
        context_weights = self.condition.weight if contexts is None else self.condition.weight[contexts]
        n_contexts = context_weights.shape[-2]
        hidden = self.encode_stem(one_hot, attention_mask, context_weights)
        batch, _, width, positions = hidden.shape
        for film, block in zip(self.film, self.transformer, strict=True):
            conditioned = self.modulate_ncl(hidden, film, context_weights)
            sequence = conditioned.reshape(batch * n_contexts, width, positions)
            hidden = block.forward_ncl(sequence).reshape(batch, n_contexts, width, positions)

        atac = hidden[..., ATAC_SLICE].transpose(-1, -2)
        h3 = hidden[..., H3K27AC_SLICE]
        pool = self.h3k27ac_output_pool_size
        h3 = h3.reshape(batch, n_contexts, width, h3.shape[-1] // pool, pool).mean(dim=-1).transpose(-1, -2)
        if self.assay_interaction != "none":
            atac_flat = atac.reshape(batch * n_contexts, atac.shape[2], width)
            h3_flat = h3.reshape(batch * n_contexts, h3.shape[2], width)
            if self.assay_interaction == "h3_to_atac":
                for block in self.h3_from_atac:
                    h3_flat = block(h3_flat, atac_flat)
            else:
                for h3_block, atac_block in zip(self.h3_from_atac, self.atac_from_h3, strict=True):
                    h3_next = h3_block(h3_flat, atac_flat)
                    atac_next = atac_block(atac_flat, h3_flat)
                    h3_flat, atac_flat = h3_next, atac_next
                atac = atac_flat.reshape(batch, n_contexts, atac.shape[2], width)
            h3 = h3_flat.reshape(batch, n_contexts, h3.shape[2], width)
        atac = F.softplus(self.atac_head(atac).squeeze(-1).transpose(1, 2))
        h3 = F.softplus(self.h3k27ac_head(h3).squeeze(-1).transpose(1, 2))
        return self._unscale((atac, h3), contexts=contexts)


class DenseRegressor(AttentionRegressor):
    """Same stem; all 128 x 192 latent values are flattened into two dense layers."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        dropout = kwargs.get("dropout", .1)
        self.transformer = nn.ModuleList()
        self.dense = nn.Sequential(
            nn.Linear(128 * 192, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.atac_head = nn.Sequential(nn.Linear(256, ATAC_BINS * self.context_count))
        self.h3k27ac_head = nn.Sequential(nn.Linear(256, H3K27AC_BINS * self.context_count))

    def initialize_output_means(self, atac_means, h3k27ac_means) -> None:
        for assay, means, bins in (("atac", atac_means, ATAC_BINS), ("h3k27ac", h3k27ac_means, H3K27AC_BINS)):
            values = torch.as_tensor(means)
            if self.output_scaling is not None:
                values = soft_clip(values / torch.tensor(self.output_scaling[assay]))
            self._initialize_head_means(getattr(self, f"{assay}_head"), values.repeat(bins))

    def forward(self, one_hot, attention_mask, atac_target_mask, h3k27ac_target_mask):
        if one_hot.shape[1:] != (4, INPUT_BP):
            raise ValueError("The dense model requires unpadded 2,048-bp inputs")
        hidden, mask, _ = self.convolutional_body(one_hot, attention_mask, atac_target_mask)
        representation = self.dense((hidden.transpose(1, 2) * mask.unsqueeze(-1)).flatten(1))
        outputs = tuple(F.softplus(getattr(self, f"{assay}_head")(representation)).reshape(
            len(one_hot), bins, self.context_count)
            for assay, bins in (("atac", ATAC_BINS), ("h3k27ac", H3K27AC_BINS)))
        return self._unscale(outputs)
