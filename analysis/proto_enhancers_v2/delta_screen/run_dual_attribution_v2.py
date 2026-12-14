"""Base-resolution ATAC and H3K27ac Integrated Gradients attribution and JASPAR TF
discovery on the top 12 strict Dual ATAC+H3K27ac Counterfactual (GA)8.5 proto-enhancers.

For each of the top 12 loci (`dual_proto_enhancers.tsv.gz`):
  - Uses its strictly held-out fold `conditioned_cnn` regressor (`set_unpadded(model)`).
  - Evaluates 4 forward/RC-averaged targets across that locus's dual-active context(s):
      1. `ig_atac_wt`:  mean predicted ATAC (32 bins) on WT sequence
      2. `ig_atac_ga`:  mean predicted ATAC (32 bins) on WT + central 17 bp (GA)8.5 (+ strand)
      3. `ig_h3_wt`:    mean predicted H3K27ac (24 bins) on WT sequence
      4. `ig_h3_ga`:    mean predicted H3K27ac (24 bins) on WT + central 17 bp (GA)8.5 (+ strand)
  - Uses 48-step Gauss-Legendre quadrature x 5 dinucleotide-shuffled references,
    with adaptive 64-step retry for any reference failing completeness
    (`|delta| <= 0.002 + 0.05 * |target_diff|`).
  - Quantifies flanking non-pioneer synergy ([524:1016] + [1033:1524] vs [1016:1033]).
  - Scans central 1,000 bp WT sequences against all 286 JASPAR2024 insect PWMs
    (p < 1e-4), verifies zero Trl/grh/Clamp/vfl leaks, and ranks intact flanking TFs
    unlocked for H3K27ac (`delta_ig_h3`, `ig_h3_ga`) and ATAC (`delta_ig_atac`, `ig_atac_ga`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from memelite import fimo
from memelite.io import read_meme
import numpy as np
import pandas as pd
import torch

from enhancer_pleiotropy_model.attribution import _quadrature, dinucleotide_shuffle, one_hot, seed_for
from enhancer_pleiotropy_model.constants import ATAC_BINS, CONTEXTS, H3K27AC_BINS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import read_fasta, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import predict_regressor_codes

GA8_5 = "GAGAGAGAGAGAGAGAG"
CTR_LO = INPUT_BP // 2 - len(GA8_5) // 2   # 1016
CTR_HI = CTR_LO + len(GA8_5)               # 1033


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode(seq: str) -> np.ndarray:
    arr = LOOKUP[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    return np.where(arr > 3, 0, arr).astype(np.uint8)


def place_replace(wild: np.ndarray, motif: np.ndarray, offset: int = 0) -> np.ndarray:
    centre = INPUT_BP // 2 + offset
    begin = centre - len(motif) // 2
    out = wild.copy()
    out[begin : begin + len(motif)] = motif
    return out


def select_top12(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_featured"] = out["tss_in_05_10kb"].astype(bool) & (out["matched_tss_contexts_ga"] >= 1)
    out = out.sort_values(["is_featured", "dual_score"], ascending=[False, False]).reset_index(drop=True)
    return out.head(min(12, len(out))).reset_index(drop=True)


def _run_quadrature(
    target_fn,
    x_sub: torch.Tensor,
    b_sub: torch.Tensor,
    steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    nodes_np, weights_np = _quadrature(steps)
    nodes = torch.as_tensor(nodes_np, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights_np, device=device, dtype=torch.float32)
    diff_sub = x_sub - b_sub
    n_sub = x_sub.shape[0]
    integrated = torch.zeros_like(x_sub)
    step_group = max(1, 20 // n_sub)
    for begin in range(0, steps, step_group):
        alpha = nodes[begin : begin + step_group]
        w = weights[begin : begin + step_group]
        pts = (
            (b_sub[None] + alpha[:, None, None, None] * diff_sub[None])
            .flatten(0, 1)
            .detach()
            .requires_grad_(True)
        )
        scores = target_fn(pts)
        grad = torch.autograd.grad(scores.sum(), pts)[0]
        grad = grad.reshape(len(alpha), n_sub, 4, INPUT_BP)
        integrated += (grad * w[:, None, None, None]).sum(dim=0)
    hyp = integrated - (integrated * b_sub).sum(dim=1, keepdim=True)
    actual = (hyp * x_sub).sum(dim=1)
    return actual, hyp


def integrated_gradients_assay(
    model: torch.nn.Module,
    codes: np.ndarray,
    ctx_mask: np.ndarray,
    assay: str,
    ref_seed_key: str,
    device: torch.device,
    n_refs: int = 5,
    steps: int = 48,
    seed: int = 20260916,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute actual [2048] and hypothetical [4, 2048] IG for ATAC or H3K27ac."""
    assert assay in ("atac", "h3k27ac")
    ctx_t = torch.as_tensor(ctx_mask, device=device, dtype=torch.bool)
    x_t = one_hot(codes[None], device).expand(n_refs, -1, -1)
    refs_np = np.stack(
        [dinucleotide_shuffle(codes, seed_for(seed, ref_seed_key, r)) for r in range(n_refs)]
    )
    b_t = one_hot(refs_np, device)

    def target_fn(inp: torch.Tensor) -> torch.Tensor:
        m = torch.ones((inp.shape[0], INPUT_BP), dtype=torch.bool, device=device)
        fa, fh = model(inp, m, m, m)
        ra, rh = model(inp.flip((1, 2)), m, m, m)
        pred = 0.5 * (fa + ra.flip(1)) if assay == "atac" else 0.5 * (fh + rh.flip(1))
        return pred[:, :, ctx_t].mean(dim=(1, 2))

    with torch.no_grad():
        fx = target_fn(x_t[:1]).repeat(n_refs)
        fb = target_fn(b_t)
        target_diff = fx - fb

    actual_per_ref, hypothetical = _run_quadrature(target_fn, x_t, b_t, steps, device)
    delta = actual_per_ref.sum(dim=1) - target_diff
    abs_delta = delta.abs().cpu().numpy()
    abs_diff = target_diff.abs().cpu().numpy()
    passes = abs_delta <= (0.002 + 0.05 * abs_diff)

    n_retried_64 = 0
    n_retried_96 = 0
    n_retried_128 = 0
    for retry_steps in (64, 96, 128):
        bad_idx = np.flatnonzero(~passes)
        if not len(bad_idx):
            break
        if retry_steps == 64:
            n_retried_64 = int(len(bad_idx))
        elif retry_steps == 96:
            n_retried_96 = int(len(bad_idx))
        else:
            n_retried_128 = int(len(bad_idx))
        idx_t = torch.as_tensor(bad_idx, device=device, dtype=torch.long)
        act_re, hyp_re = _run_quadrature(target_fn, x_t[idx_t], b_t[idx_t], retry_steps, device)
        actual_per_ref[idx_t] = act_re
        hypothetical[idx_t] = hyp_re
        delta = actual_per_ref.sum(dim=1) - target_diff
        abs_delta = delta.abs().cpu().numpy()
        passes = abs_delta <= (0.002 + 0.05 * abs_diff)

    diag = {
        "target_diff_mean": float(target_diff.mean().item()),
        "max_abs_delta": float(abs_delta.max()),
        "max_rel_delta": float((abs_delta / np.maximum(abs_diff, 1e-8)).max()),
        "all_refs_pass_completeness": bool(passes.all()),
        "n_refs_passed": int(passes.sum()),
        "n_refs": int(n_refs),
        "n_refs_retried_64": n_retried_64,
        "n_refs_retried_96": n_retried_96,
        "n_refs_retried_128": n_retried_128,
    }
    return actual_per_ref.mean(dim=0).cpu().numpy(), hypothetical.mean(dim=0).cpu().numpy(), diag


def _region_sums(vec: np.ndarray) -> tuple[float, float, float]:
    """Return (central_1kb_sum, motif_17bp_sum, flank_983bp_sum)."""
    c1k = float(vec[524:1524].sum())
    mot = float(vec[CTR_LO:CTR_HI].sum())
    flk = float(vec[524:CTR_LO].sum() + vec[CTR_HI:1524].sum())
    return c1k, mot, flk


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
    v2_dir = repo / "analysis/proto_enhancers_v2"
    out_dir = v2_dir / "delta_screen"

    th = json.loads((v2_dir / "moderate/thresholds_moderate_v2.json").read_text())["contexts"]
    q50 = np.array([th[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)

    df_all = pd.read_csv(out_dir / "dual_proto_enhancers.tsv.gz", sep="\t")
    df = select_top12(df_all)
    n = len(df)
    log(f"Selected top {n} strict dual ATAC+H3K27ac proto-enhancers for Integrated Gradients on {device}.")

    dm6, _ = read_fasta(atlas / "reference/dm6.fa")
    models = {}
    for fold in sorted(df["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        m = m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[fold] = m

    ga_codes = encode(GA8_5)
    ids = df["id"].tolist()
    codes_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in df.itertuples()])
    codes_ga = np.stack([place_replace(codes_wt[i], ga_codes, 0) for i in range(n)])

    ig_atac_wt = np.zeros((n, INPUT_BP), dtype=np.float32)
    ig_atac_ga = np.zeros((n, INPUT_BP), dtype=np.float32)
    ig_h3_wt = np.zeros((n, INPUT_BP), dtype=np.float32)
    ig_h3_ga = np.zeros((n, INPUT_BP), dtype=np.float32)
    hyp_h3_ga = np.zeros((n, 4, INPUT_BP), dtype=np.float32)
    atac_wt = np.zeros((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    atac_ga = np.zeros((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    h3_wt = np.zeros((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)
    h3_ga = np.zeros((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)

    locus_diag = []
    t0 = time.perf_counter()
    for i, r in enumerate(df.itertuples()):
        cid = r.id
        model = models[r.fold]
        ctx_mask = np.array(
            [
                (float(getattr(r, f"ga_p_{c}")) >= q50[j]) and (float(getattr(r, f"delta_h3_mean_ga_{c}")) >= 0.45)
                for j, c in enumerate(CONTEXTS)
            ],
            dtype=bool,
        )
        if not ctx_mask.any():
            ctx_mask = np.array([c == r.best_dual_ctx for c in CONTEXTS], dtype=bool)
        dual_ctxs = [c for j, c in enumerate(CONTEXTS) if ctx_mask[j]]

        aw, hw = predict_regressor_codes(model, codes_wt[i : i + 1], device, batch_size=1)
        ag, hg = predict_regressor_codes(model, codes_ga[i : i + 1], device, batch_size=1)
        atac_wt[i], h3_wt[i] = aw[0], hw[0]
        atac_ga[i], h3_ga[i] = ag[0], hg[0]

        a_w, _, da_w = integrated_gradients_assay(model, codes_wt[i], ctx_mask, "atac", f"dual_{cid}_atac", device)
        a_g, _, da_g = integrated_gradients_assay(model, codes_ga[i], ctx_mask, "atac", f"dual_{cid}_atac_GA", device)
        h_w, _, dh_w = integrated_gradients_assay(model, codes_wt[i], ctx_mask, "h3k27ac", f"dual_{cid}_h3", device)
        h_g, hh_g, dh_g = integrated_gradients_assay(model, codes_ga[i], ctx_mask, "h3k27ac", f"dual_{cid}_h3_GA", device)

        ig_atac_wt[i] = a_w
        ig_atac_ga[i] = a_g
        ig_h3_wt[i] = h_w
        ig_h3_ga[i] = h_g
        hyp_h3_ga[i] = hh_g

        a_w1k, a_wmot, a_wflk = _region_sums(a_w)
        a_g1k, a_gmot, a_gflk = _region_sums(a_g)
        h_w1k, h_wmot, h_wflk = _region_sums(h_w)
        h_g1k, h_gmot, h_gflk = _region_sums(h_g)

        a_flk_syn = a_gflk - a_wflk
        h_flk_syn = h_gflk - h_wflk
        a_tot_gain = a_g1k - a_w1k
        h_tot_gain = h_g1k - h_w1k

        locus_diag.append({
            "id": cid,
            "chrom": r.chrom,
            "centre": int(r.centre),
            "gene": str(r.nearest_gene_name),
            "tss_distance_bp": int(r.tss_distance_bp),
            "matched_tss_contexts_ga": int(r.matched_tss_contexts_ga),
            "best_dual_ctx": str(r.best_dual_ctx),
            "dual_contexts": dual_ctxs,
            "fold": str(r.fold),
            "atac_center_wt_dual": float(atac_wt[i, 12:20, ctx_mask].mean()),
            "atac_center_ga_dual": float(atac_ga[i, 12:20, ctx_mask].mean()),
            "h3_mean_wt_dual": float(h3_wt[i, :, ctx_mask].mean()),
            "h3_mean_ga_dual": float(h3_ga[i, :, ctx_mask].mean()),
            "atac_ig_wt_1kb": a_w1k,
            "atac_ig_ga_1kb": a_g1k,
            "atac_ig_motif_wt": a_wmot,
            "atac_ig_motif_ga": a_gmot,
            "atac_flank_ig_wt": a_wflk,
            "atac_flank_ig_ga": a_gflk,
            "atac_flank_synergy_delta": a_flk_syn,
            "atac_flank_fraction_of_ga_gain": float(a_flk_syn / a_tot_gain) if abs(a_tot_gain) > 1e-6 else None,
            "h3_ig_wt_1kb": h_w1k,
            "h3_ig_ga_1kb": h_g1k,
            "h3_ig_motif_wt": h_wmot,
            "h3_ig_motif_ga": h_gmot,
            "h3_flank_ig_wt": h_wflk,
            "h3_flank_ig_ga": h_gflk,
            "h3_flank_synergy_delta": h_flk_syn,
            "h3_flank_fraction_of_ga_gain": float(h_flk_syn / h_tot_gain) if abs(h_tot_gain) > 1e-6 else None,
            "completeness": {
                "atac_wt": da_w,
                "atac_ga": da_g,
                "h3_wt": dh_w,
                "h3_ga": dh_g,
            },
        })
        log(
            f"  [{i+1:2d}/{n}] {cid:15s} ({str(r.nearest_gene_name):12s}) ctx={','.join(dual_ctxs):6s} | "
            f"H3 flank: {h_wflk:+.3f}->{h_gflk:+.3f} (syn={h_flk_syn:+.3f}, motif={h_gmot:+.3f}) | "
            f"ATAC flank: {a_wflk:+.3f}->{a_gflk:+.3f} | "
            f"pass={all(d['all_refs_pass_completeness'] for d in (da_w, da_g, dh_w, dh_g))}"
        )

    log(f"Finished 4-target IG for {n} loci in {time.perf_counter() - t0:.1f}s.")

    # ---- Non-pioneer JASPAR TF motif scan across central 1 kb ----
    log("Scanning central 1,000 bp WT sequences with 286 JASPAR2024 insect PWMs (p < 1e-4)...")
    all_motifs = read_meme(str(root / "motifs/JASPAR2024_CORE_insects.meme"))
    names_286 = list(all_motifs.keys())
    codes_1kb = codes_wt[:, 524:1524]
    oh_1kb = torch.nn.functional.one_hot(torch.as_tensor(codes_1kb.astype(np.int64)), 4).permute(0, 2, 1).float()
    fimo_hits = fimo(all_motifs, oh_1kb, threshold=1e-4, dim=0)

    motif_rows = []
    for m_key, hdf in zip(names_286, fimo_hits):
        if not len(hdf):
            continue
        tf_name = m_key.split()[-1]
        pwm_id = m_key.split()[0]
        for _, h in hdf.iterrows():
            seq_idx = int(h["sequence_name"])
            s_2kb = int(h["start"]) + 524
            e_2kb = int(h["end"]) + 524
            overlaps_center = (e_2kb > CTR_LO) and (s_2kb < CTR_HI)

            hw_s = float(ig_h3_wt[seq_idx, s_2kb:e_2kb].sum())
            hg_s = float(ig_h3_ga[seq_idx, s_2kb:e_2kb].sum())
            aw_s = float(ig_atac_wt[seq_idx, s_2kb:e_2kb].sum())
            ag_s = float(ig_atac_ga[seq_idx, s_2kb:e_2kb].sum())
            motif_rows.append({
                "seq_idx": seq_idx,
                "id": ids[seq_idx],
                "tf": tf_name,
                "pwm_id": pwm_id,
                "start_2kb": s_2kb,
                "end_2kb": e_2kb,
                "offset_bp": int((s_2kb + e_2kb) // 2 - INPUT_BP // 2),
                "overlaps_inserted_ga": bool(overlaps_center),
                "strand": str(h.get("strand", "+")),
                "ig_h3_wt": hw_s,
                "ig_h3_ga": hg_s,
                "delta_ig_h3": hg_s - hw_s,
                "ig_atac_wt": aw_s,
                "ig_atac_ga": ag_s,
                "delta_ig_atac": ag_s - aw_s,
            })

    hits_df = pd.DataFrame(motif_rows)
    pioneer_leaks = hits_df[hits_df["tf"].isin(["Trl", "grh", "Clamp", "vfl"])] if len(hits_df) else pd.DataFrame()
    assert len(pioneer_leaks) == 0, f"Unexpected pioneer hits in central 1 kb: {pioneer_leaks}"
    flank_hits = hits_df[~hits_df["overlaps_inserted_ga"]].copy() if len(hits_df) else pd.DataFrame()
    log(
        f"Found {len(hits_df):,} total JASPAR hits across {n} loci "
        f"({len(flank_hits):,} intact flanking hits; 0 Trl/grh/Clamp/vfl leaks verified)."
    )

    per_locus_top_tfs = {}
    if len(flank_hits):
        for i, cid in enumerate(ids):
            sub = flank_hits[(flank_hits["seq_idx"] == i) & (flank_hits["ig_h3_ga"] > 0)].sort_values(
                ["delta_ig_h3", "ig_h3_ga"], ascending=[False, False]
            )
            kept = []
            for _, row in sub.iterrows():
                # Deduplicate overlapping hits of different/same TF within 6 bp for clean browser labels
                if all(abs(row["offset_bp"] - k["offset_bp"]) > 6 or row["tf"] != k["tf"] for k in kept):
                    kept.append({
                        "tf": row["tf"],
                        "pwm_id": row["pwm_id"],
                        "offset_bp": int(row["offset_bp"]),
                        "start_2kb": int(row["start_2kb"]),
                        "end_2kb": int(row["end_2kb"]),
                        "strand": row["strand"],
                        "ig_h3_wt": round(float(row["ig_h3_wt"]), 5),
                        "ig_h3_ga": round(float(row["ig_h3_ga"]), 5),
                        "delta_ig_h3": round(float(row["delta_ig_h3"]), 5),
                        "ig_atac_wt": round(float(row["ig_atac_wt"]), 5),
                        "ig_atac_ga": round(float(row["ig_atac_ga"]), 5),
                        "delta_ig_atac": round(float(row["delta_ig_atac"]), 5),
                    })
                if len(kept) >= 12:
                    break
            per_locus_top_tfs[cid] = kept
    else:
        for cid in ids:
            per_locus_top_tfs[cid] = []

    tf_agg = []
    if len(flank_hits):
        for tf_name, grp in flank_hits.groupby("tf"):
            pos_h3 = grp[grp["ig_h3_ga"] > 0]
            unlocked_h3 = grp[(grp["ig_h3_ga"] > 0) & (grp["delta_ig_h3"] > 0)]
            tf_agg.append({
                "tf": tf_name,
                "n_hits_flank": int(len(grp)),
                "n_loci_flank": int(grp["id"].nunique()),
                "n_hits_unlocked_h3": int(len(unlocked_h3)),
                "n_loci_unlocked_h3": int(unlocked_h3["id"].nunique()),
                "total_delta_ig_h3_pos": round(float(unlocked_h3["delta_ig_h3"].sum()), 5) if len(unlocked_h3) else 0.0,
                "total_ig_h3_ga_pos": round(float(pos_h3["ig_h3_ga"].sum()), 5) if len(pos_h3) else 0.0,
                "mean_delta_ig_h3": round(float(grp["delta_ig_h3"].mean()), 5),
                "mean_delta_ig_atac": round(float(grp["delta_ig_atac"].mean()), 5),
                "total_delta_ig_atac_pos": round(float(grp[grp["delta_ig_atac"] > 0]["delta_ig_atac"].sum()), 5),
            })
        tf_agg.sort(key=lambda x: (x["total_delta_ig_h3_pos"], x["total_ig_h3_ga_pos"]), reverse=True)

    np.savez_compressed(
        out_dir / "dual_attribution_top12.npz",
        ids=np.asarray(ids),
        codes_wt=codes_wt,
        codes_ga=codes_ga,
        ig_atac_wt=ig_atac_wt,
        ig_atac_ga=ig_atac_ga,
        ig_h3_wt=ig_h3_wt,
        ig_h3_ga=ig_h3_ga,
        hyp_h3_ga=hyp_h3_ga,
        atac_wt=atac_wt,
        atac_ga=atac_ga,
        h3_wt=h3_wt,
        h3_ga=h3_ga,
    )

    all_pass = all(
        d["completeness"][k]["all_refs_pass_completeness"]
        for d in locus_diag
        for k in ("atac_wt", "atac_ga", "h3_wt", "h3_ga")
    )
    comp_summary = {"all_refs_pass": all_pass}
    for k in ("atac_wt", "atac_ga", "h3_wt", "h3_ga"):
        comp_summary[f"max_abs_delta_{k}"] = max(d["completeness"][k]["max_abs_delta"] for d in locus_diag)
        comp_summary[f"max_rel_delta_{k}"] = max(d["completeness"][k]["max_rel_delta"] for d in locus_diag)
        comp_summary[f"total_retried_64_{k}"] = sum(d["completeness"][k]["n_refs_retried_64"] for d in locus_diag)

    cohort_synergy = {
        "median_h3_flank_ig_wt": float(np.median([d["h3_flank_ig_wt"] for d in locus_diag])),
        "median_h3_flank_ig_ga": float(np.median([d["h3_flank_ig_ga"] for d in locus_diag])),
        "median_h3_flank_synergy_delta": float(np.median([d["h3_flank_synergy_delta"] for d in locus_diag])),
        "median_h3_motif_ig_ga": float(np.median([d["h3_ig_motif_ga"] for d in locus_diag])),
        "median_h3_flank_fraction": float(
            np.median([d["h3_flank_fraction_of_ga_gain"] for d in locus_diag if d["h3_flank_fraction_of_ga_gain"] is not None])
        ),
        "median_atac_flank_ig_wt": float(np.median([d["atac_flank_ig_wt"] for d in locus_diag])),
        "median_atac_flank_ig_ga": float(np.median([d["atac_flank_ig_ga"] for d in locus_diag])),
        "median_atac_flank_synergy_delta": float(np.median([d["atac_flank_synergy_delta"] for d in locus_diag])),
        "median_atac_motif_ig_ga": float(np.median([d["atac_ig_motif_ga"] for d in locus_diag])),
        "median_atac_flank_fraction": float(
            np.median([d["atac_flank_fraction_of_ga_gain"] for d in locus_diag if d["atac_flank_fraction_of_ga_gain"] is not None])
        ),
    }

    write_json(out_dir / "dual_attribution_top12.json", {
        "n_candidates": n,
        "ig_params": {
            "steps": "48 (adaptive 64-step retry on failing refs)",
            "n_refs": 5,
            "quadrature": "Gauss-Legendre",
            "targets": ["atac_wt", "atac_ga", "h3k27ac_wt", "h3k27ac_ga"],
        },
        "completeness_summary": comp_summary,
        "pioneer_motif_leaks_verified_zero": 0,
        "cohort_flanking_synergy": cohort_synergy,
        "loci": locus_diag,
        "per_locus_top_unlocked_tfs": per_locus_top_tfs,
        "tf_unlocked_top40": tf_agg[:40],
    })
    log(
        f"Saved dual_attribution_top12.npz & .json | all_refs_pass={all_pass} | "
        f"median H3 flank syn={cohort_synergy['median_h3_flank_synergy_delta']:+.3f} "
        f"({100*cohort_synergy['median_h3_flank_fraction']:.1f}% of gain), "
        f"motif={cohort_synergy['median_h3_motif_ig_ga']:+.3f}"
    )


if __name__ == "__main__":
    main()
