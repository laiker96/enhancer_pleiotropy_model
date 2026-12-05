"""Evaluate a trained v2 regressor strictly on the held-out test split of a prepared fold."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from enhancer_pleiotropy_model.constants import (
    ATAC_TARGET_BP, CONTEXTS, H3K27AC_OUTPUT_POOL_SIZE, H3K27AC_TARGET_BP, INPUT_BP, SOURCE_BIN_BP,
)
from enhancer_pleiotropy_model.data.regression import load_profiles, one_hot, pool_adjacent, read_windows
from enhancer_pleiotropy_model.data.tracks import Tracks
from enhancer_pleiotropy_model.io import sha256_file, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.training.common import resolve_device
from enhancer_pleiotropy_model.training.regression_metrics import assay_metrics, scientific_composite
from enhancer_pleiotropy_model.training.regressor import autocast

GROUPS = {
    "discs": ("ead", "hid", "wid"),
    "neural": ("ab", "lb"),
    "embryo": ("e5", "e13"),
    "ovary": ("o",),
}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def _predict_sequences(model: torch.nn.Module, sequences: list[str], device: torch.device,
                       batch_size: int, amp: str, strand: str = "avg") -> tuple[np.ndarray, np.ndarray]:
    mask = torch.ones((1, INPUT_BP), dtype=torch.bool, device=device)
    out_a, out_h = [], []
    for start in range(0, len(sequences), batch_size):
        seqs = sequences[start:start + batch_size]
        x = one_hot(seqs).to(device)
        m = mask.expand(len(x), -1)
        with autocast(device, amp):
            if strand == "avg":
                fa, fh = model(x, m, m, m)
                ra, rh = model(x.flip((1, 2)), m, m, m)
                pa = 0.5 * (fa + ra.flip(1))
                ph = 0.5 * (fh + rh.flip(1))
            elif strand == "fwd":
                pa, ph = model(x, m, m, m)
            elif strand == "rc":
                ra, rh = model(x.flip((1, 2)), m, m, m)
                pa, ph = ra.flip(1), rh.flip(1)
            else:
                raise ValueError(f"Unknown strand mode {strand!r}")
        out_a.append(pa.float().cpu().numpy())
        out_h.append(ph.float().cpu().numpy())
    return np.concatenate(out_a), np.concatenate(out_h)


def _per_context_and_groups(predictions: tuple[np.ndarray, np.ndarray],
                            targets: tuple[np.ndarray, np.ndarray],
                            regulatory: np.ndarray) -> dict:
    out = {}
    for assay, pred, obs in zip(("atac", "h3k27ac"), predictions, targets, strict=True):
        wp = np.log1p(np.maximum(pred, 0.0).mean(axis=1))
        wy = np.log1p(obs.mean(axis=1))
        bp = np.log1p(np.maximum(pred, 0.0))
        by = np.log1p(obs)
        contexts = {
            ctx: {
                "r_all": _pearson(wy[:, i], wp[:, i]),
                "r_regulatory": _pearson(wy[regulatory, i], wp[regulatory, i]),
                "r_profile": _pearson(by[:, :, i].ravel(), bp[:, :, i].ravel()),
            }
            for i, ctx in enumerate(CONTEXTS)
        }
        groups = {}
        for group, members in GROUPS.items():
            gi = [CONTEXTS.index(c) for c in members]
            oi = [i for i in range(len(CONTEXTS)) if i not in gi]
            sy = wy[regulatory][:, gi].mean(axis=1) - wy[regulatory][:, oi].mean(axis=1)
            sp = wp[regulatory][:, gi].mean(axis=1) - wp[regulatory][:, oi].mean(axis=1)
            gsig = wy[regulatory][:, gi].mean(axis=1)
            eligible = np.where(gsig > np.median(gsig))[0]
            top = eligible[np.argsort(-sy[eligible])[:300]]
            slope = float(np.polyfit(sy[top], sp[top], 1)[0]) if len(top) > 10 else float("nan")
            groups[group] = {
                "r_specificity": _pearson(sy, sp),
                "top300_frac_pred_positive": float((sp[top] > 0).mean()) if len(top) else float("nan"),
                "top300_measured_spec_median": float(np.median(sy[top])) if len(top) else float("nan"),
                "top300_pred_spec_median": float(np.median(sp[top])) if len(top) else float("nan"),
                "top300_slope": slope,
            }
        out[assay] = {
            "contexts": contexts,
            "groups": groups,
            "tissue_pattern_r": float(np.nanmean([
                _pearson(wy[j] - wy[j].mean(), wp[j] - wp[j].mean())
                for j in np.where(regulatory)[0] if wy[j].std() > 0
            ])),
        }
    return out


def _stability(model: torch.nn.Module, windows, tracks_dir: Path | None,
               device: torch.device, batch_size: int, amp: str, limit: int) -> dict:
    if not len(windows):
        return {}
    idx = np.linspace(0, len(windows) - 1, min(limit, len(windows)), dtype=int)
    seqs = [windows[i].sequence for i in idx]
    wm = lambda p: np.log1p(np.maximum(p, 0.0).mean(axis=1))
    fwd = _predict_sequences(model, seqs, device, batch_size, amp, strand="fwd")
    rc = _predict_sequences(model, seqs, device, batch_size, amp, strand="rc")
    result: dict = {
        "n_windows": len(idx),
        "rc_gap": {assay: float(np.median(np.abs(wm(fwd[i]) - wm(rc[i]))))
                   for i, assay in enumerate(("atac", "h3k27ac"))},
    }
    if tracks_dir is None:
        return result
    tracks = Tracks(tracks_dir, CONTEXTS)
    eligible = [windows[i] for i in idx
                if windows[i].start - 16 >= 0 and windows[i].end + 16 <= tracks.lengths[windows[i].chrom]]
    if not eligible:
        return result
    base = _predict_sequences(model, [w.sequence for w in eligible], device, batch_size, amp, strand="fwd")
    for shift in (-16, -8, 8, 16):
        shifted_seqs = [tracks.sequence(w.chrom, w.start + shift, w.end + shift) for w in eligible]
        pred = _predict_sequences(model, shifted_seqs, device, batch_size, amp, strand="fwd")
        result[f"shift_{shift}"] = {assay: float(np.median(np.abs(wm(pred[i]) - wm(base[i]))))
                                    for i, assay in enumerate(("atac", "h3k27ac"))}
    for assay in ("atac", "h3k27ac"):
        d8 = 0.5 * (result["shift_-8"][assay] + result["shift_8"][assay])
        d16 = 0.5 * (result["shift_-16"][assay] + result["shift_16"][assay])
        result[f"phase_ratio_{assay}"] = d8 / d16 if d16 > 0 else float("nan")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="prepared fold regression directory")
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    parser.add_argument("--tracks", type=Path, help="optional shared base-resolution tracks for shift stability")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32", "none"), default="bf16")
    parser.add_argument("--stability-windows", type=int, default=4000)
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    amp = "no" if args.precision in ("fp32", "none") or device.type != "cuda" else args.precision
    model, ckpt = load_regressor(args.checkpoint)
    set_unpadded(model)
    model = model.to(device).eval()

    windows_path = args.data / "windows.tsv.gz"
    windows_sha = sha256_file(windows_path)
    expected_sha = ckpt.get("windows_sha256")
    if expected_sha is not None and windows_sha != expected_sha:
        raise ValueError(f"{args.data} windows.tsv.gz sha256 ({windows_sha}) != checkpoint ({expected_sha})")

    windows = read_windows(windows_path)
    counts = {split: len(items) for split, items in windows.items()}
    atac_prof, _ = load_profiles(args.data / "profiles" / "atac", windows_path, counts)
    h3_prof, _ = load_profiles(args.data / "profiles" / "h3k27ac", windows_path, counts)

    test_windows = windows["test"]
    test_seqs = [w.sequence for w in test_windows]
    regulatory = np.asarray([w.source != "genomic_background" for w in test_windows], dtype=bool)
    background = ~regulatory
    target_a = np.asarray(atac_prof["test"], dtype=np.float32)
    target_h = np.stack([
        pool_adjacent(np.asarray(h3_prof["test"][i], dtype=np.float32), H3K27AC_OUTPUT_POOL_SIZE)
        for i in range(len(test_windows))
    ])

    pred_a, pred_h = _predict_sequences(model, test_seqs, device, args.batch_size, amp, strand="avg")
    metrics = {
        "atac": assay_metrics(target_a, pred_a, regulatory),
        "h3k27ac": assay_metrics(target_h, pred_h, regulatory),
    }
    test_score = float(scientific_composite(metrics))
    bg_rmse = {}
    for assay, pred, obs in zip(("atac", "h3k27ac"), (pred_a, pred_h), (target_a, target_h), strict=True):
        err = np.log1p(np.maximum(pred[background], 0.0).mean(axis=1)) - np.log1p(obs[background].mean(axis=1))
        bg_rmse[assay] = float(np.sqrt(np.mean(err ** 2)))

    by_context = _per_context_and_groups((pred_a, pred_h), (target_a, target_h), regulatory)
    stab = _stability(model, test_windows, args.tracks, device, args.batch_size, amp, args.stability_windows)

    report = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "architecture": ckpt.get("architecture_name"),
        "model_kwargs": ckpt.get("model_kwargs") or {},
        "checkpoint_epoch": ckpt.get("epoch"),
        "validation_score": ckpt.get("validation_score"),
        "windows_sha256": windows_sha,
        "test_chroms": sorted({w.chrom for w in test_windows}),
        "n_test_windows": len(test_windows),
        "n_regulatory": int(regulatory.sum()),
        "n_background": int(background.sum()),
        "test_score": test_score,
        "background_log1p_rmse": bg_rmse,
        "assay_metrics": metrics,
        "by_context": by_context,
        "stability": stab,
    }
    write_json(args.output, report)

    print(
        f"EVAL {args.data} test_chroms={report['test_chroms']} n={len(test_windows):,} "
        f"test_score={test_score:.4f} "
        f"ATAC(r={metrics['atac']['window_mean']['macro']['pearson']:.4f}, "
        f"prof={metrics['atac']['dense_profile']['macro']['pearson']:.4f}, "
        f"tiss={metrics['atac']['tissue_pattern']['mean_pearson']:.4f}, bg_rmse={bg_rmse['atac']:.4f}) "
        f"H3(r={metrics['h3k27ac']['window_mean']['macro']['pearson']:.4f}, "
        f"prof={metrics['h3k27ac']['dense_profile']['macro']['pearson']:.4f}, "
        f"tiss={metrics['h3k27ac']['tissue_pattern']['mean_pearson']:.4f}, bg_rmse={bg_rmse['h3k27ac']:.4f}) "
        f"rc_gap=({stab['rc_gap']['atac']:.4f}, {stab['rc_gap']['h3k27ac']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
