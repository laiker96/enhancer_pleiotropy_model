"""Phase 2A: Zero-leakage held-out fold and distilled student inference on dm6 variant benchmarks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/Users/i_laiker/Downloads/model_pleiotropy/repo/src")
from enhancer_pleiotropy_model.constants import ATAC_BINS, CONTEXTS, H3K27AC_BINS, INPUT_BP
from enhancer_pleiotropy_model.io import read_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import apply_calibrator, predict_regressor_codes

BASE_DIR = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/variant_validation")
PROC_DIR = BASE_DIR / "processed"
RES_DIR = BASE_DIR / "results"
CACHE_DIR = RES_DIR / "cache"
RUNS_V2 = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/runs_v2")

FOLDS = ("fold_chr2L_chr4", "fold_chr2R_chr3L", "fold_chr3R", "fold_chrX")


def one_hot_safe(codes: np.ndarray, device: torch.device) -> torch.Tensor:
    """Encode uint8 DNA codes [B, 2048] -> [B, 4, 2048] float32, with N (4) as all zeros."""
    t = torch.as_tensor(codes, dtype=torch.long, device=device)
    oh = torch.zeros((t.shape[0], 4, t.shape[1]), dtype=torch.float32, device=device)
    valid = t < 4
    if valid.any():
        b_idx, p_idx = torch.nonzero(valid, as_tuple=True)
        oh[b_idx, t[b_idx, p_idx], p_idx] = 1.0
    return oh


@torch.inference_mode()
def predict_codes_safe(
    model: torch.nn.Module,
    codes: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Forward/reverse-complement averaged track predictions, N-safe and progress-logged."""
    set_unpadded(model)
    model = model.to(device).eval()
    mask_base = torch.ones((1, INPUT_BP), dtype=torch.bool, device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    n = len(codes)
    out_a = np.empty((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    out_h = np.empty((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)

    t0 = time.time()
    next_log = 256
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = one_hot_safe(codes[start:end], device)
        m = mask_base.expand(len(x), -1)
        with amp:
            fa, fh = model(x, m, m, m)
            ra, rh = model(x.flip((1, 2)), m, m, m)
            pa = 0.5 * (fa + ra.flip(1))
            ph = 0.5 * (fh + rh.flip(1))
        out_a[start:end] = pa.float().cpu().numpy()
        out_h[start:end] = ph.float().cpu().numpy()
        if end >= next_log or end == n:
            elapsed = max(time.time() - t0, 1e-6)
            rate = end / elapsed
            eta = (n - end) / max(rate, 1e-6)
            print(f"[{label}] {end}/{n} ({rate:.2f} seq/s, ETA {eta/60:.1f}m)", flush=True)
            next_log += 256
    return out_a, out_h


def verify_against_repo_helper(device: torch.device) -> None:
    ckpt = RUNS_V2 / "fold_chrX/regressors/conditioned_cnn/best_model.pt"
    model, _ = load_regressor(ckpt)
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 4, size=(8, INPUT_BP), dtype=np.uint8)
    pa_ref, ph_ref = predict_regressor_codes(model, codes, device, batch_size=4)
    pa_new, ph_new = predict_codes_safe(model, codes, device, batch_size=4, label="verify")
    diff_a = float(np.max(np.abs(pa_ref - pa_new)))
    diff_h = float(np.max(np.abs(ph_ref - ph_new)))
    print(f"Unit check vs predict_regressor_codes: max_abs_diff atac={diff_a:.2e}, h3={diff_h:.2e}", flush=True)
    assert diff_a < 1e-5 and diff_h < 1e-5, f"Mismatch: atac={diff_a}, h3={diff_h}"

    # Verify N-handling does not raise and yields finite output
    codes_n = codes[:2].copy()
    codes_n[:, :10] = 4
    pa_n, ph_n = predict_codes_safe(model, codes_n, device, batch_size=2, label="verify_N")
    assert np.isfinite(pa_n).all() and np.isfinite(ph_n).all()


def run_benchmark(benchmark: str, model_kind: str, batch_size: int, num_threads: int | None) -> None:
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    device = torch.device("cpu")
    print(f"Running benchmark={benchmark}, model={model_kind}, batch_size={batch_size}, threads={torch.get_num_threads()}", flush=True)

    verify_against_repo_helper(device)

    npz_map = {
        "huynh2023_supp2": "huynh2023_supp2_seqs.npz",
        "deepstarr": "deepstarr_unique_seqs.npz",
        "flochlay_atac": "flochlay_atac_seqs.npz",
        "flochlay_h3k27ac": "flochlay_h3k27ac_seqs.npz",
    }
    npz_name = npz_map[benchmark]
    data = np.load(PROC_DIR / npz_name, allow_pickle=False)
    codes = data["codes"]
    folds = data["folds"]
    n_total = len(codes)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    all_atac = np.empty((n_total, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    all_h3 = np.empty((n_total, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)
    all_p = np.empty((n_total, len(CONTEXTS)), dtype=np.float32) if model_kind == "fold_heldout" else None

    student_model = None
    if model_kind == "student":
        ckpt = RUNS_V2 / "all_genome/student/conditioned_cnn/best_model.pt"
        student_model, _ = load_regressor(ckpt)

    for fold in FOLDS:
        mask = folds == fold
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            continue
        cache_path = CACHE_DIR / f"{benchmark}_{model_kind}_{fold}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            if len(cached["indices"]) == len(idxs) and np.array_equal(cached["indices"], idxs):
                print(f"[{benchmark}:{model_kind}:{fold}] loaded {len(idxs)} cached predictions", flush=True)
                all_atac[idxs] = cached["atac"]
                all_h3[idxs] = cached["h3"]
                if all_p is not None:
                    all_p[idxs] = cached["p_cal"]
                continue

        if model_kind == "fold_heldout":
            ckpt = RUNS_V2 / fold / "regressors/conditioned_cnn/best_model.pt"
            cal_path = ckpt.parent / "regressor_calibration.json"
            cal = read_json(cal_path)["enhancers_plus_background_1to1"]
            model, _ = load_regressor(ckpt)
            atac, h3 = predict_codes_safe(model, codes[idxs], device, batch_size=batch_size, label=f"{benchmark}:{fold}")
            p_cal = apply_calibrator(atac, h3, cal).astype(np.float32)
            np.savez_compressed(cache_path, indices=idxs, atac=atac, h3=h3, p_cal=p_cal)
            all_atac[idxs] = atac
            all_h3[idxs] = h3
            all_p[idxs] = p_cal
        else:
            atac, h3 = predict_codes_safe(student_model, codes[idxs], device, batch_size=batch_size, label=f"{benchmark}:student:{fold}")
            np.savez_compressed(cache_path, indices=idxs, atac=atac, h3=h3)
            all_atac[idxs] = atac
            all_h3[idxs] = h3

    out_path = RES_DIR / f"{benchmark}_{model_kind}_preds.npz"
    save_kw = {"atac": all_atac, "h3": all_h3, "folds": folds}
    if all_p is not None:
        save_kw["p_cal"] = all_p
    np.savez_compressed(out_path, **save_kw)
    print(f"SAVED {out_path} (n={n_total})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=["huynh2023_supp2", "deepstarr", "flochlay_atac", "flochlay_h3k27ac"])
    parser.add_argument("--model", required=True, choices=["fold_heldout", "student"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    run_benchmark(args.benchmark, args.model, args.batch_size, args.threads)


if __name__ == "__main__":
    main()
