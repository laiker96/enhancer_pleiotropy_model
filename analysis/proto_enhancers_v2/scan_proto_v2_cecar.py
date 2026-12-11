"""Model v2 out-of-fold proto-enhancer screen on cecar GPU (RTX 4070 / bf16).

Runs three out-of-fold stages using the four cross-fitting regressors and their
joint_cross_ctx_sat enhancers_plus_background_1to1 calibrators:
  A. Score all four held-out classification test splits -> thresholds_v2_background.json
  B. Score inactive master DHSs (primed tier) -> dhs_scores_v2.tsv.gz
  C. Score 1-kb/100-bp dm6 genome windows (closed tier) -> genome/<chrom>.npz + scan.json
"""

from __future__ import annotations

from contextlib import nullcontext
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from enhancer_pleiotropy_model.constants import ATAC_BINS, CONTEXTS, H3K27AC_BINS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, read_fasta, read_json, sha256_file, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import apply_calibrator, predict_regressor_codes
from enhancer_pleiotropy_model.training.classifier import one_hot

EXP = Path(__file__).resolve().parent
ATLAS = EXP / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
GENOME_FA = ATLAS / "reference/dm6.fa"
BLACKLIST_BED = ATLAS / "reference/dm6.blacklist.bed"
OUT = EXP / "proto_v2"

FOLD_OF_CHROM = {
    "chr2L": "fold_chr2L_chr4",
    "chr4": "fold_chr2L_chr4",
    "chr2R": "fold_chr2R_chr3L",
    "chr3L": "fold_chr2R_chr3L",
    "chr3R": "fold_chr3R",
    "chrX": "fold_chrX",
}
CHROMS = ("chr2L", "chr2R", "chr3L", "chr3R", "chr4", "chrX")
FOLDS = ("fold_chr2L_chr4", "fold_chr2R_chr3L", "fold_chr3R", "fold_chrX")


@torch.inference_mode()
def predict_tracks_cuda(
    model: torch.nn.Module,
    codes: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward/RC-averaged ATAC and H3K27ac track predictions on GPU."""
    set_unpadded(model)
    model = model.to(device).eval()
    n = len(codes)
    out_a = np.empty((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    out_h = np.empty((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)
    mask_base = torch.ones((1, INPUT_BP), dtype=torch.bool, device=device)
    amp = torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = one_hot(codes[start:end], device)
        m = mask_base.expand(len(x), -1)
        with amp:
            fa, fh = model(x, m, m, m)
            ra, rh = model(x.flip((1, 2)), m, m, m)
            pa = 0.5 * (fa + ra.flip(1))
            ph = 0.5 * (fh + rh.flip(1))
        out_a[start:end] = pa.float().cpu().numpy()
        out_h[start:end] = ph.float().cpu().numpy()
    return out_a, out_h


def windows_for(sequence: str, window: int, step: int, blacklist: IntervalIndex | None) -> tuple[np.ndarray, np.ndarray]:
    codes = LOOKUP[np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)]
    usable = codes <= 3
    cumulative = np.concatenate(([0], np.cumsum(usable)))
    half = INPUT_BP // 2
    centres = np.arange(half, len(codes) - half, step, dtype=np.int64)
    if not len(centres):
        return centres, codes
    left = centres - half
    keep = (cumulative[left + INPUT_BP] - cumulative[left]) == INPUT_BP
    if blacklist is not None:
        wh = window // 2
        keep &= ~np.fromiter(
            (blacklist.overlaps(int(c) - wh, int(c) + wh) for c in centres),
            bool, len(centres),
        )
    return centres[keep], codes


def load_fold_models(device: torch.device) -> tuple[dict, dict]:
    models, cals = {}, {}
    for fold in FOLDS:
        ckpt = EXP / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        cal_path = ckpt.parent / "regressor_calibration.json"
        cal = read_json(cal_path)["enhancers_plus_background_1to1"]
        model, _ = load_regressor(ckpt)
        set_unpadded(model)
        models[fold] = model.to(device).eval()
        cals[fold] = cal
        print(f"Loaded {fold}: feature_set={cal['feature_set']} (l2={cal['l2']})", flush=True)
    return models, cals


def unit_check_bf16(models: dict, cals: dict, device: torch.device, amp_dtype: torch.dtype) -> None:
    fold = "fold_chr3R"
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 4, size=(16, INPUT_BP), dtype=np.uint8)
    pa_ref, ph_ref = predict_regressor_codes(models[fold], codes, torch.device("cpu"), batch_size=8)
    models[fold].to(device)
    pa_gpu, ph_gpu = predict_tracks_cuda(models[fold], codes, device, batch_size=8, amp_dtype=amp_dtype)
    da = float(np.max(np.abs(pa_ref - pa_gpu)))
    dh = float(np.max(np.abs(ph_ref - ph_gpu)))
    p_ref = apply_calibrator(pa_ref, ph_ref, cals[fold])
    p_gpu = apply_calibrator(pa_gpu, ph_gpu, cals[fold])
    dp = float(np.max(np.abs(p_ref - p_gpu)))
    print(f"Unit check GPU({amp_dtype}) vs CPU fp32: max|Δatac|={da:.4f}, max|Δh3|={dh:.4f}, max|Δp|={dp:.5f}", flush=True)
    assert da < 0.05 and dh < 0.05 and dp < 0.01, f"Precision check failed: da={da}, dh={dh}, dp={dp}"


def part_a_enhancer_thresholds(models: dict, cals: dict, device: torch.device, batch_size: int, amp_dtype: torch.dtype) -> dict:
    print("\n=== Part A: Out-of-fold catalogue enhancer reference thresholds ===", flush=True)
    t0 = time.perf_counter()
    all_ids, all_chrom, all_summit, all_fold, all_labels, all_p = [], [], [], [], [], []
    per_fold_medians = {}

    for fold in FOLDS:
        npz = np.load(OUT / f"test_splits/{fold}_test.npz", allow_pickle=False)
        ids = npz["ids"]
        chrom = npz["chrom"]
        summit = npz["summit"]
        labels = npz["labels"].astype(bool)
        codes = npz["sequence"]
        pa, ph = predict_tracks_cuda(models[fold], codes, device, batch_size=batch_size, amp_dtype=amp_dtype)
        p = apply_calibrator(pa, ph, cals[fold])
        per_fold_medians[fold] = {
            c: float(np.median(p[labels[:, i], i])) if labels[:, i].any() else float("nan")
            for i, c in enumerate(CONTEXTS)
        }
        all_ids.append(ids)
        all_chrom.append(chrom)
        all_summit.append(summit)
        all_fold.append(np.full(len(ids), fold))
        all_labels.append(labels.astype(np.uint8))
        all_p.append(p)
        print(f"  {fold}: n={len(ids)} test enhancers", flush=True)

    ids_cat = np.concatenate(all_ids)
    chrom_cat = np.concatenate(all_chrom)
    summit_cat = np.concatenate(all_summit)
    fold_cat = np.concatenate(all_fold)
    labels_cat = np.concatenate(all_labels).astype(bool)
    p_cat = np.concatenate(all_p)
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame({
        "id": ids_cat,
        "chrom": chrom_cat,
        "summit": summit_cat,
        "heldout_fold": fold_cat,
    })
    for i, c in enumerate(CONTEXTS):
        df[f"label_{c}"] = labels_cat[:, i].astype(np.uint8)
    for i, c in enumerate(CONTEXTS):
        df[f"p_{c}"] = p_cat[:, i]
    df["observed_breadth"] = labels_cat.sum(1)
    df["predicted_breadth"] = p_cat.sum(1)
    df.to_csv(OUT / "enhancer_scores_v2_oof.tsv.gz", sep="\t", index=False)

    summary = {
        "n": int(len(ids_cat)),
        "device": str(device),
        "seconds": round(elapsed, 1),
        "population": "enhancers_plus_background_1to1",
        "feature_sets": {f: cals[f]["feature_set"] for f in FOLDS},
        "windows_per_second": round(len(ids_cat) / max(elapsed, 1e-6), 1),
        "contexts": {},
        "per_fold_medians": per_fold_medians,
        "median_predicted_breadth_all": float(np.median(p_cat.sum(1))),
        "median_observed_breadth": float(np.median(labels_cat.sum(1))),
    }
    for i, c in enumerate(CONTEXTS):
        act_p = p_cat[labels_cat[:, i], i]
        med = float(np.median(act_p))
        summary["contexts"][c] = {
            "median_p_active_enhancers": med,
            "median_p_active_enhancers_test": med,  # 100% out-of-fold across all 6 arms
            "median_p_all_enhancers": float(np.median(p_cat[:, i])),
            "q25_p_active": float(np.quantile(act_p, 0.25)),
            "q75_p_active": float(np.quantile(act_p, 0.75)),
            "prevalence": float(labels_cat[:, i].mean()),
            "positives": int(labels_cat[:, i].sum()),
        }
    write_json(OUT / "thresholds_v2_background.json", summary)
    print("Thresholds (OOF active medians):", {c: round(summary["contexts"][c]["median_p_active_enhancers_test"], 4) for c in CONTEXTS}, flush=True)
    return summary


def part_b_primed_dhs(models: dict, cals: dict, genome: dict[str, str], device: torch.device, batch_size: int, amp_dtype: torch.dtype) -> None:
    print("\n=== Part B: Out-of-fold inactive master DHS scoring (primed tier) ===", flush=True)
    bed = OUT / "dhs_candidates.bed"
    by_fold: dict[str, list] = {f: [] for f in FOLDS}
    skipped = 0
    half = INPUT_BP // 2

    with open(bed) as f:
        for fields in csv.reader(f, delimiter="\t"):
            if not fields or fields[0].startswith(("#", "track", "browser")):
                continue
            chrom, start, end = fields[0], int(fields[1]), int(fields[2])
            name = fields[3]
            centre = int(fields[4])
            fold = FOLD_OF_CHROM.get(chrom)
            if fold is None or chrom not in genome:
                skipped += 1
                continue
            left = centre - half
            if left < 0 or left + INPUT_BP > len(genome[chrom]):
                skipped += 1
                continue
            seq = genome[chrom][left : left + INPUT_BP].upper().encode("ascii")
            codes = LOOKUP[np.frombuffer(seq, dtype=np.uint8)]
            if (codes > 3).any():
                skipped += 1
                continue
            by_fold[fold].append((name, chrom, start, end, centre, codes))

    pieces = []
    t0 = time.perf_counter()
    for fold in FOLDS:
        items = by_fold[fold]
        if not items:
            continue
        codes = np.stack([x[5] for x in items])
        pa, ph = predict_tracks_cuda(models[fold], codes, device, batch_size=batch_size, amp_dtype=amp_dtype)
        p = apply_calibrator(pa, ph, cals[fold])
        atac_mean = np.maximum(pa, 0.0).mean(axis=1)
        h3_mean = np.maximum(ph, 0.0).mean(axis=1)
        df = pd.DataFrame([(x[0], x[1], x[2], x[3], x[4]) for x in items], columns=["id", "chrom", "start", "end", "centre"])
        df["heldout_fold"] = fold
        for i, c in enumerate(CONTEXTS):
            df[f"p_{c}"] = p[:, i]
        df["predicted_breadth"] = p.sum(1)
        for i, c in enumerate(CONTEXTS):
            df[f"atac_mean_{c}"] = atac_mean[:, i]
            df[f"h3_mean_{c}"] = h3_mean[:, i]
        pieces.append(df)
        print(f"  {fold}: scored {len(items)} inactive DHSs", flush=True)

    full = pd.concat(pieces, ignore_index=True)
    full.to_csv(OUT / "dhs_scores_v2.tsv.gz", sep="\t", index=False)
    print(f"Scored {len(full)} DHSs (skipped {skipped}) in {time.perf_counter() - t0:.1f}s -> dhs_scores_v2.tsv.gz", flush=True)


def part_c_genome_scan(models: dict, cals: dict, genome: dict[str, str], device: torch.device, batch_size: int, amp_dtype: torch.dtype) -> None:
    print("\n=== Part C: Out-of-fold 1-kb / 100-bp dm6 genome scan (closed tier) ===", flush=True)
    genome_dir = OUT / "genome"
    genome_dir.mkdir(parents=True, exist_ok=True)
    intervals = read_bed_intervals(BLACKLIST_BED)

    counts = {}
    t_all = time.perf_counter()
    half = INPUT_BP // 2
    block = max(batch_size, 8192)

    for chrom in CHROMS:
        fold = FOLD_OF_CHROM[chrom]
        model = models[fold]
        cal = cals[fold]
        bl = IntervalIndex(intervals.get(chrom, []))
        centres, codes = windows_for(genome[chrom], window=1000, step=100, blacklist=bl)
        n = len(centres)
        probs = np.empty((n, len(CONTEXTS)), dtype=np.float32)
        atac_m = np.empty((n, len(CONTEXTS)), dtype=np.float32)
        h3_m = np.empty((n, len(CONTEXTS)), dtype=np.float32)

        t0 = time.perf_counter()
        for start in range(0, n, block):
            chunk = centres[start : start + block]
            offsets = (chunk - half)[:, None] + np.arange(INPUT_BP)[None]
            pa, ph = predict_tracks_cuda(model, codes[offsets], device, batch_size=batch_size, amp_dtype=amp_dtype)
            probs[start : start + len(chunk)] = apply_calibrator(pa, ph, cal)
            atac_m[start : start + len(chunk)] = np.maximum(pa, 0.0).mean(axis=1)
            h3_m[start : start + len(chunk)] = np.maximum(ph, 0.0).mean(axis=1)

        np.savez_compressed(
            genome_dir / f"{chrom}.npz",
            centre=centres,
            p=probs.astype(np.float16),
            atac_mean=atac_m.astype(np.float16),
            h3_mean=h3_m.astype(np.float16),
        )
        dt = time.perf_counter() - t0
        counts[chrom] = int(n)
        print(f"  {chrom} ({fold}): {n:>8d} windows in {dt / 60:5.2f} min ({n / dt:6.0f} win/s)", flush=True)

    scan_meta = {
        "window": 1000,
        "step": 100,
        "input_bp": INPUT_BP,
        "contexts": list(CONTEXTS),
        "population": "enhancers_plus_background_1to1",
        "folds": {f: {
            "checkpoint": f"runs_v2/{f}/regressors/conditioned_cnn/best_model.pt",
            "checkpoint_sha256": sha256_file(EXP / f"runs_v2/{f}/regressors/conditioned_cnn/best_model.pt"),
            "calibration_sha256": sha256_file(EXP / f"runs_v2/{f}/regressors/conditioned_cnn/regressor_calibration.json"),
            "feature_set": cals[f]["feature_set"],
        } for f in FOLDS},
        "chrom_to_fold": FOLD_OF_CHROM,
        "genome": str(GENOME_FA),
        "blacklist": str(BLACKLIST_BED),
        "device": f"{device} ({amp_dtype})",
        "windows": counts,
        "total_windows": int(sum(counts.values())),
        "minutes": round((time.perf_counter() - t_all) / 60, 2),
    }
    write_json(genome_dir / "scan.json", scan_meta)
    print(f"DONE genome scan: {scan_meta['total_windows']:,} windows in {scan_meta['minutes']} min", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device={device}, amp_dtype={amp_dtype}", flush=True)

    models, cals = load_fold_models(device)
    unit_check_bf16(models, cals, device, amp_dtype)
    part_a_enhancer_thresholds(models, cals, device, batch_size=512, amp_dtype=amp_dtype)

    genome, _ = read_fasta(GENOME_FA)
    part_b_primed_dhs(models, cals, genome, device, batch_size=512, amp_dtype=amp_dtype)
    part_c_genome_scan(models, cals, genome, device, batch_size=512, amp_dtype=amp_dtype)


if __name__ == "__main__":
    main()
