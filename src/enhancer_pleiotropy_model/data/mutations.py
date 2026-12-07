"""On-the-fly DNA sequence mutations and dataset for teacher-student distillation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..constants import ATAC_TARGET_BP, H3K27AC_TARGET_BP
from .regression import EpochShuffleSampler, Window, one_hot, reverse_complement

VALID_SV_TYPES = frozenset({"deletion", "insertion", "inversion"})
_BASE_CODES = np.frombuffer(b"ACGT", dtype=np.uint8)


@dataclass(frozen=True)
class MutationConfig:
    """AlphaGenome-style stochastic DNA edits applied during distillation."""

    substitution_rate: float = 0.04
    sv_probability: float = 0.25
    sv_min_bp: int = 1
    sv_max_bp: int = 20
    sv_types: tuple[str, ...] = ("deletion", "insertion", "inversion")
    sv_margin_bp: int = 256
    clean_probability: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.substitution_rate <= 1.0:
            raise ValueError("substitution_rate must be in [0, 1]")
        if not 0.0 <= self.sv_probability <= 1.0:
            raise ValueError("sv_probability must be in [0, 1]")
        if not 0.0 <= self.clean_probability <= 1.0:
            raise ValueError("clean_probability must be in [0, 1]")
        if self.sv_min_bp < 1 or self.sv_max_bp < self.sv_min_bp:
            raise ValueError("Require 1 <= sv_min_bp <= sv_max_bp")
        if self.sv_margin_bp < 0:
            raise ValueError("sv_margin_bp must be >= 0")
        sv_types = tuple(self.sv_types)
        if not sv_types and self.sv_probability > 0:
            raise ValueError("sv_types must be non-empty when sv_probability > 0")
        invalid = set(sv_types) - VALID_SV_TYPES
        if invalid:
            raise ValueError(f"Unsupported sv_types: {sorted(invalid)}")
        object.__setattr__(self, "sv_types", sv_types)

    @classmethod
    def from_dict(cls, raw: dict | None) -> MutationConfig:
        if not raw:
            return cls()
        kwargs = {}
        for field in ("substitution_rate", "sv_probability", "clean_probability"):
            if field in raw and raw[field] is not None:
                kwargs[field] = float(raw[field])
        for field in ("sv_min_bp", "sv_max_bp", "sv_margin_bp"):
            if field in raw and raw[field] is not None:
                kwargs[field] = int(raw[field])
        if "sv_types" in raw and raw["sv_types"] is not None:
            kwargs["sv_types"] = tuple(str(v) for v in raw["sv_types"])
        return cls(**kwargs)


def _random_bases(length: int, rng: np.random.Generator) -> str:
    if length <= 0:
        return ""
    return _BASE_CODES[rng.integers(0, 4, size=length)].tobytes().decode("ascii")


def _apply_deletion(seq: str, pos: int, sv_len: int, left_flank: str, right_flank: str,
                    rng: np.random.Generator) -> str:
    """Delete ``seq[pos : pos + sv_len]`` and restore window length using split-safe flanks."""
    core = seq[:pos] + seq[pos + sv_len:]
    left_u, right_u = left_flank.upper(), right_flank.upper()
    need_left = sv_len // 2
    need_right = sv_len - need_left
    take_left = left_u[-need_left:] if need_left else ""
    take_right = right_u[:need_right] if need_right else ""

    rem = sv_len - len(take_left) - len(take_right)
    if rem > 0 and len(left_u) > len(take_left):
        extra = min(rem, len(left_u) - len(take_left))
        take_left = left_u[-(len(take_left) + extra):]
        rem -= extra
    if rem > 0 and len(right_u) > len(take_right):
        extra = min(rem, len(right_u) - len(take_right))
        take_right = right_u[:len(take_right) + extra]
        rem -= extra
    if rem > 0:
        take_right = take_right + _random_bases(rem, rng)
    return take_left + core + take_right


def mutate_sequence(sequence: str, rng: np.random.Generator, cfg: MutationConfig, *,
                    left_flank: str = "", right_flank: str = "") -> str:
    """Apply stochastic SVs (indel/inversion) and random ACGT substitutions, preserving length."""
    seq = sequence.upper()
    target_len = len(seq)
    if target_len == 0 or (cfg.clean_probability > 0 and rng.random() < cfg.clean_probability):
        return seq

    if cfg.sv_probability > 0 and rng.random() < cfg.sv_probability and target_len >= 3:
        max_len = min(cfg.sv_max_bp, max(1, target_len - 2))
        min_len = min(cfg.sv_min_bp, max_len)
        sv_len = int(rng.integers(min_len, max_len + 1))
        sv_type = cfg.sv_types[int(rng.integers(0, len(cfg.sv_types)))]
        margin = min(cfg.sv_margin_bp, max(0, (target_len - sv_len) // 2))
        hi = max(margin + 1, target_len - margin - sv_len + 1)
        pos = int(rng.integers(margin, hi))
        if sv_type == "deletion":
            seq = _apply_deletion(seq, pos, sv_len, left_flank, right_flank, rng)
        elif sv_type == "insertion":
            expanded = seq[:pos] + _random_bases(sv_len, rng) + seq[pos:]
            trim_left = sv_len // 2
            seq = expanded[trim_left:len(expanded) - (sv_len - trim_left)]
        else:
            seq = seq[:pos] + reverse_complement(seq[pos:pos + sv_len]) + seq[pos + sv_len:]

    if cfg.substitution_rate > 0:
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
        eligible = (arr == 65) | (arr == 67) | (arr == 71) | (arr == 84)  # preserve N / ambiguous codes
        mask = eligible & (rng.random(target_len) < cfg.substitution_rate)
        n_mut = int(mask.sum())
        if n_mut > 0:
            arr[mask] = _BASE_CODES[rng.integers(0, 4, size=n_mut)]
        seq = arr.tobytes().decode("ascii")

    if len(seq) != target_len:
        raise AssertionError(f"Mutation altered sequence length from {target_len} to {len(seq)}")
    return seq


class DistillationDataset(Dataset):
    """Shifted, reverse-complemented, and mutated sequences without experimental target I/O."""

    def __init__(self, windows: Sequence[Window], *, tracks=None,
                 split_intervals: dict[str, list[tuple[int, int, str]]] | None = None,
                 max_shift: int = 0, rc_probability: float = 0.5,
                 mutation: MutationConfig | None = None, seed: int = 0) -> None:
        if max_shift < 0:
            raise ValueError("max_shift must be >= 0")
        if max_shift > 0 and tracks is None:
            raise ValueError("max_shift > 0 requires tracks")
        if tracks is not None and split_intervals is None:
            raise ValueError("split_intervals is required when tracks is provided")
        self.windows = windows
        self.tracks = tracks
        self.max_shift = int(max_shift)
        self.rc_probability = float(rc_probability)
        self.mutation = mutation
        self.seed = int(seed)
        self.epoch = 0

        self.region_lo = np.zeros(len(windows), dtype=np.int64)
        self.region_hi = np.zeros(len(windows), dtype=np.int64)
        self.lowest = np.zeros(len(windows), dtype=np.int64)
        self.highest = np.zeros(len(windows), dtype=np.int64)
        if tracks is not None:
            assert split_intervals is not None
            for index, window in enumerate(windows):
                matches = [(lo, hi) for lo, hi, split in split_intervals.get(window.chrom, ())
                           if split == window.split and lo <= window.start and window.end <= hi]
                if len(matches) != 1:
                    raise ValueError(f"{window.identifier}: not inside exactly one {window.split} region")
                lo, hi = matches[0]
                self.region_lo[index] = lo
                self.region_hi[index] = hi
                self.lowest[index] = max(-self.max_shift, lo - window.start)
                self.highest[index] = min(self.max_shift, hi - window.end)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.windows)

    def shift(self, index: int) -> int:
        if not self.max_shift:
            return 0
        digest = hashlib.sha256(f"shift\t{self.seed}\t{self.epoch}\t{index}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") % (2 * self.max_shift + 1) - self.max_shift
        return int(min(max(value, self.lowest[index]), self.highest[index]))

    def _reverse(self, index: int) -> bool:
        if self.rc_probability <= 0:
            return False
        digest = hashlib.sha256(f"rc\t{self.seed}\t{self.epoch}\t{index}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.rc_probability

    def _mutation_rng(self, index: int) -> np.random.Generator:
        digest = hashlib.sha256(f"mutate\t{self.seed}\t{self.epoch}\t{index}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def __getitem__(self, index: int) -> str:
        window = self.windows[index]
        offset = self.shift(index) if self.tracks is not None else 0
        need_flanks = self.mutation is not None and self.mutation.sv_probability > 0
        left_flank = right_flank = ""

        if self.tracks is not None and (offset != 0 or need_flanks):
            start, end = window.start + offset, window.end + offset
            pad = self.mutation.sv_max_bp if need_flanks else 0
            flank_lo = max(int(self.region_lo[index]), start - pad)
            flank_hi = min(int(self.region_hi[index]), end + pad)
            span = self.tracks.sequence(window.chrom, flank_lo, flank_hi)
            core_lo = start - flank_lo
            core_hi = core_lo + (end - start)
            left_flank = span[:core_lo]
            sequence = span[core_lo:core_hi]
            right_flank = span[core_hi:]
        else:
            sequence = window.sequence

        if self.mutation is not None:
            sequence = mutate_sequence(sequence, self._mutation_rng(index), self.mutation,
                                       left_flank=left_flank, right_flank=right_flank)
        if self._reverse(index):
            sequence = reverse_complement(sequence)
        return sequence


def collate_sequences(sequences: Sequence[str]) -> dict[str, torch.Tensor]:
    """Batch unlabelled sequence strings into the tensor layout regressors expect."""
    x = one_hot(sequences)
    length = x.shape[-1]
    mask = torch.ones((len(sequences), length), dtype=torch.bool)
    atac_mask, h3_mask = torch.zeros_like(mask), torch.zeros_like(mask)
    atac_start, h3_start = (length - ATAC_TARGET_BP) // 2, (length - H3K27AC_TARGET_BP) // 2
    atac_mask[:, atac_start:atac_start + ATAC_TARGET_BP] = True
    h3_mask[:, h3_start:h3_start + H3K27AC_TARGET_BP] = True
    return {"one_hot": x, "attention_mask": mask,
            "atac_target_mask": atac_mask, "h3k27ac_target_mask": h3_mask}


def make_distill_loader(dataset: DistillationDataset, *, batch_size: int, epoch: int, seed: int,
                        start_batch: int = 0, pin_memory: bool = False, num_workers: int = 0) -> DataLoader:
    dataset.set_epoch(epoch)
    sampler = EpochShuffleSampler(len(dataset), seed, epoch, min(start_batch * batch_size, len(dataset)))
    kwargs = {"prefetch_factor": 2} if num_workers > 0 else {}
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=num_workers,
                      pin_memory=pin_memory, collate_fn=collate_sequences, drop_last=False, **kwargs)
