"""Benchmark WT H3K27ac Integrated Gradients (before any pioneer insertion)
head-to-head against the Real-Enhancer Non-Pioneer Motif Score and the
`h3_from_atac` Open-Gate Probe across a stratified 120-locus cohort.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from memelite import fimo
from memelite.io import read_meme
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta_screen"))
from run_delta_screen_v2 import encode, log
from run_dual_attribution_v2 import _run_quadrature

from enhancer_pleiotropy_model.attribution import dinucleotide_shuffle, one_hot, seed_for
from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.io import read_fasta, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded

PIONEER_EXCLUDE = {"Trl", "grh", "Clamp", "vfl"}


def ig_wt_h3_single_ctx(
    model: torch.nn.Module,
    codes: np.ndarray,
    ctx_idx: int,
    ref_seed_key: str,
    device: torch.device,
    n_refs: int = 3,
    steps: int = 32,
    seed: int = 20260916,
) -> tuple[np.ndarray, dict]:
    x_t = one_hot(codes[None], device).expand(n_refs, -1, -1)
    refs_np = np.stack(
        [dinucleotide_shuffle(codes, seed_for(seed, ref_seed_key, r)) for r in range(n_refs)]
    )
    b_t = one_hot(refs_np, device)

    def target_fn(inp: torch.Tensor) -> torch.Tensor:
        m = torch.ones((inp.shape[0], INPUT_BP), dtype=torch.bool, device=device)
        _, fh = model(inp, m, m, m)
        _, rh = model(inp.flip((1, 2)), m, m, m)
        pred = 0.5 * (fh + rh.flip(1))
        return pred[:, :, ctx_idx].mean(dim=1)

    with torch.no_grad():
        fx = target_fn(x_t[:1]).repeat(n_refs)
        fb = target_fn(b_t)
        target_diff = fx - fb

    actual_per_ref, _ = _run_quadrature(target_fn, x_t, b_t, steps, device)
    delta = actual_per_ref.sum(dim=1) - target_diff
    abs_delta = delta.abs().cpu().numpy()
    abs_diff = target_diff.abs().cpu().numpy()
    passes = abs_delta <= (0.002 + 0.05 * abs_diff)

    retries = {}
    for retry_steps in (48, 64, 96, 128):
        bad_idx = np.flatnonzero(~passes)
        if not len(bad_idx):
            break
        retries[retry_steps] = int(len(bad_idx))
        idx_t = torch.as_tensor(bad_idx, device=device, dtype=torch.long)
        act_re, _ = _run_quadrature(target_fn, x_t[idx_t], b_t[idx_t], retry_steps, device)
        actual_per_ref[idx_t] = act_re
        delta = actual_per_ref.sum(dim=1) - target_diff
        abs_delta = delta.abs().cpu().numpy()
        passes = abs_delta <= (0.002 + 0.05 * abs_diff)

    diag = {
        "max_abs_delta": float(abs_delta.max()),
        "max_rel_delta": float((abs_delta / np.maximum(abs_diff, 1e-8)).max()),
        "all_refs_pass": bool(passes.all()),
        "n_refs_passed": int(passes.sum()),
        "n_refs": int(n_refs),
        "retries": retries,
    }
    return actual_per_ref.mean(dim=0).cpu().numpy(), diag


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def evaluate_predictors(df: pd.DataFrame) -> dict:
    predictors = [
        "motif_enh_score_pos",
        "wt_ig_h3_sum",
        "wt_ig_h3_pos_mass",
        "wt_ig_h3_top50_pos",
        "wt_ig_h3_motif_pos_sum",
        "open_gate_max_delta",
    ]
    targets = [
        "d_h3_ogctx_GA8_5",
        "d_h3_ogctx_grh",
        "d_h3_ogctx_Zelda2x",
        "d_h3_max_any_pioneer",
        "d_h3_ogctx_UAS",
    ]
    out = {}
    for pred in predictors:
        x = df[pred].to_numpy(dtype=float)
        out[pred] = {}
        for tgt in targets:
            y = df[tgt].to_numpy(dtype=float)
            sp = spearmanr(x, y)
            y_045 = (y >= 0.45).astype(int)
            y_q75 = (y >= np.percentile(y, 75)).astype(int)
            out[pred][tgt] = {
                "spearman_r": float(sp.statistic),
                "p_value": float(sp.pvalue),
                "auroc_ge_045": safe_auroc(y_045, x),
                "n_pos_045": int(y_045.sum()),
                "auroc_top_q25": safe_auroc(y_q75, x),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is False")
    device = torch.device(args.device)

    root = Path("/Users/i_laiker/Downloads/model_pleiotropy")
    repo = root / "repo"
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    out_dir = repo / "analysis/proto_enhancers_v2/h3_gate_probe"

    bench = pd.read_csv(out_dir / "benchmark_multi_pioneer.tsv.gz", sep="\t")

    # Build stratified ~120-locus cohort (40 Top Open-Gate + 40 Rand200 + 40 Top GA-H3)
    rng = np.random.default_rng(20260916)
    picked_ids: list[str] = []
    stratum_map: dict[str, str] = {}

    t50_og = bench[bench["in_top50_opengate"]].sort_values("open_gate_max_delta", ascending=False).head(40)
    for cid in t50_og["id"]:
        picked_ids.append(cid)
        stratum_map[cid] = "top40_opengate"

    r_pool = bench[bench["in_rand200"] & ~bench["id"].isin(picked_ids)]
    r_idx = rng.choice(len(r_pool), size=min(40, len(r_pool)), replace=False)
    for cid in r_pool.iloc[r_idx]["id"]:
        picked_ids.append(cid)
        stratum_map[cid] = "rand40_closed"

    t50_ga = bench[bench["in_top50_ga_h3"] & ~bench["id"].isin(picked_ids)].sort_values("d_h3_approx", ascending=False).head(40)
    for cid in t50_ga["id"]:
        picked_ids.append(cid)
        stratum_map[cid] = "top40_ga_h3"

    sub = bench[bench["id"].isin(picked_ids)].drop_duplicates("id").copy().reset_index(drop=True)
    sub["ig_stratum"] = sub["id"].map(stratum_map)
    log(f"Stratified IG cohort: {len(sub)} unique loci ({sub['ig_stratum'].value_counts().to_dict()}).")

    dm6, _ = read_fasta(atlas / "reference/dm6.fa")
    models = {}
    for fold in sorted(sub["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        m = m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[fold] = m

    codes_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in sub.itertuples()])

    # Scan central 1 kb once for JASPAR motif base masks
    all_motifs = read_meme(str(root / "motifs/JASPAR2024_CORE_insects.meme"))
    all_keys = list(all_motifs.keys())
    oh_1kb = torch.nn.functional.one_hot(torch.as_tensor(codes_wt[:, 524:1524].astype(np.int64)), 4).permute(0, 2, 1).float()
    fimo_hits = fimo(all_motifs, oh_1kb, threshold=1e-4, dim=0)
    motif_masks = np.zeros((len(sub), 1000), dtype=bool)
    leaks = 0
    for m_key, hdf in zip(all_keys, fimo_hits):
        if not len(hdf):
            continue
        if m_key.split()[-1] in PIONEER_EXCLUDE:
            leaks += len(hdf)
            continue
        for _, h in hdf.iterrows():
            s0, e0 = max(0, int(h["start"])), min(1000, int(h["end"]))
            motif_masks[int(h["sequence_name"]), s0:e0] = True
    assert leaks == 0, f"Pioneer leaks detected: {leaks}"

    n = len(sub)
    ig_sums = np.zeros(n, dtype=np.float32)
    ig_pos_mass = np.zeros(n, dtype=np.float32)
    ig_top50_pos = np.zeros(n, dtype=np.float32)
    ig_motif_pos = np.zeros(n, dtype=np.float32)
    all_diags = []

    log(f"Computing 32-step GL WT H3K27ac IG x 3 refs on {n} loci on {device}...")
    t0 = time.perf_counter()
    for i, r in enumerate(sub.itertuples()):
        ctx_idx = CONTEXTS.index(r.open_gate_best_ctx)
        ig_vec, diag = ig_wt_h3_single_ctx(
            models[r.fold], codes_wt[i], ctx_idx, f"wt_h3_{r.id}", device, n_refs=3, steps=32
        )
        all_diags.append(diag)
        ig_1kb = ig_vec[524:1524]
        pos_1kb = np.maximum(ig_1kb, 0.0)
        ig_sums[i] = float(ig_1kb.sum())
        ig_pos_mass[i] = float(pos_1kb.sum())
        ig_top50_pos[i] = float(np.sort(pos_1kb)[-50:].sum())
        ig_motif_pos[i] = float(pos_1kb[motif_masks[i]].sum())
        if (i + 1) % 20 == 0 or (i + 1) == n:
            n_ok = sum(1 for d in all_diags if d["all_refs_pass"])
            log(f"  [{i+1:3d}/{n}] elapsed={time.perf_counter() - t0:.1f}s | passing={n_ok}/{i+1}")

    sub["wt_ig_h3_sum"] = ig_sums
    sub["wt_ig_h3_pos_mass"] = ig_pos_mass
    sub["wt_ig_h3_top50_pos"] = ig_top50_pos
    sub["wt_ig_h3_motif_pos_sum"] = ig_motif_pos
    sub.to_csv(out_dir / "wt_h3_ig_benchmark.tsv.gz", sep="\t", index=False)

    n_pass_loci = sum(1 for d in all_diags if d["all_refs_pass"])
    n_pass_refs = sum(d["n_refs_passed"] for d in all_diags)
    n_tot_refs = sum(d["n_refs"] for d in all_diags)
    summary = {
        "n_loci": int(n),
        "strata_counts": sub["ig_stratum"].value_counts().to_dict(),
        "completeness": {
            "all_refs_pass": bool(n_pass_loci == n),
            "loci_passed": int(n_pass_loci),
            "refs_passed": int(n_pass_refs),
            "refs_total": int(n_tot_refs),
            "max_abs_delta": max(d["max_abs_delta"] for d in all_diags),
            "max_rel_delta": max(d["max_rel_delta"] for d in all_diags),
        },
        "pioneer_motif_leaks": 0,
        "stratified_all": evaluate_predictors(sub),
        "rand_stratum_only": evaluate_predictors(sub[sub["in_rand200"]]),
    }
    write_json(out_dir / "wt_h3_ig_summary.json", summary)
    log(
        f"Done. Refs passed={n_pass_refs}/{n_tot_refs} | "
        f"Stratified Spearman r predicting max_any_pioneer: "
        f"motif={summary['stratified_all']['motif_enh_score_pos']['d_h3_max_any_pioneer']['spearman_r']:.3f}, "
        f"ig_sum={summary['stratified_all']['wt_ig_h3_sum']['d_h3_max_any_pioneer']['spearman_r']:.3f}, "
        f"ig_pos={summary['stratified_all']['wt_ig_h3_pos_mass']['d_h3_max_any_pioneer']['spearman_r']:.3f}, "
        f"open_gate={summary['stratified_all']['open_gate_max_delta']['d_h3_max_any_pioneer']['spearman_r']:.3f}"
    )


if __name__ == "__main__":
    main()
