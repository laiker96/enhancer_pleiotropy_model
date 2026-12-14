"""Base-resolution Integrated Gradients attribution and JASPAR TF motif discovery
on all 11 strict 2,048 bp Model v2 Moderate Closed-Tier proto-enhancers.

For each candidate:
  - Uses its strictly held-out fold `conditioned_cnn` regressor (`set_unpadded(model)`).
  - Target f(x) = forward/RC-averaged mean predicted ATAC across all 32 bins and
    across that candidate's active contexts (p_c >= q25[c] in run_moderate_v2).
  - Integrated Gradients with 16 Gauss-Legendre quadrature nodes x 5 dinucleotide-shuffled
    references on both Wild-Type (`ig_wt`) and `WT + central GA8_5` (`ig_ga`).
  - Scans central 1,000 bp WT sequences against all 286 JASPAR2024 insect PWMs
    (p < 1e-4) and ranks motifs by Integrated Gradients sum and mean.
"""
from __future__ import annotations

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


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode(seq: str) -> np.ndarray:
    arr = LOOKUP[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    return np.where(arr > 3, 0, arr).astype(np.uint8)


def place_replace(wild: np.ndarray, motif: np.ndarray, offset: int = 0) -> np.ndarray:
    centre = INPUT_BP // 2 + offset
    begin = centre - len(motif) // 2
    out = wild.copy()
    out[begin:begin + len(motif)] = motif
    return out


def _run_quadrature(
    target_fn,
    x_sub: torch.Tensor,
    b_sub: torch.Tensor,
    steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nodes_np, weights_np = _quadrature(steps)
    nodes = torch.as_tensor(nodes_np, device=device, dtype=torch.float32)
    weights = torch.as_tensor(weights_np, device=device, dtype=torch.float32)
    diff_sub = x_sub - b_sub
    n_sub = x_sub.shape[0]
    integrated = torch.zeros_like(x_sub)
    step_group = max(1, 20 // n_sub)
    for begin in range(0, steps, step_group):
        alpha = nodes[begin:begin + step_group]
        w = weights[begin:begin + step_group]
        pts = (b_sub[None] + alpha[:, None, None, None] * diff_sub[None]).flatten(0, 1).detach().requires_grad_(True)
        scores = target_fn(pts)
        grad = torch.autograd.grad(scores.sum(), pts)[0]
        grad = grad.reshape(len(alpha), n_sub, 4, INPUT_BP)
        integrated += (grad * w[:, None, None, None]).sum(dim=0)
    hyp = integrated - (integrated * b_sub).sum(dim=1, keepdim=True)
    actual = (hyp * x_sub).sum(dim=1)
    return actual, hyp, integrated


def integrated_gradients_atac(
    model: torch.nn.Module,
    codes: np.ndarray,
    ctx_mask: np.ndarray,
    ref_seed_key: str,
    device: torch.device,
    n_refs: int = 5,
    steps: int = 16,
    seed: int = 20260916,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute actual [2048] and hypothetical [4, 2048] IG with adaptive 48/64-step retry on failing refs."""
    ctx_t = torch.as_tensor(ctx_mask, device=device, dtype=torch.bool)
    x_t = one_hot(codes[None], device).expand(n_refs, -1, -1)  # [R, 4, L]
    refs_np = np.stack([dinucleotide_shuffle(codes, seed_for(seed, ref_seed_key, r)) for r in range(n_refs)])
    b_t = one_hot(refs_np, device)  # [R, 4, L]

    def target_fn(inp: torch.Tensor) -> torch.Tensor:
        m = torch.ones((inp.shape[0], INPUT_BP), dtype=torch.bool, device=device)
        fa, _ = model(inp, m, m, m)
        ra, _ = model(inp.flip((1, 2)), m, m, m)
        pa = 0.5 * (fa + ra.flip(1))
        return pa[:, :, ctx_t].mean(dim=(1, 2))  # [B]

    with torch.no_grad():
        fx = target_fn(x_t[:1]).repeat(n_refs)
        fb = target_fn(b_t)
        target_diff = fx - fb

    actual_per_ref, hypothetical, _ = _run_quadrature(target_fn, x_t, b_t, steps, device)
    delta = actual_per_ref.sum(dim=1) - target_diff
    abs_delta = delta.abs().cpu().numpy()
    abs_diff = target_diff.abs().cpu().numpy()
    passes = abs_delta <= (0.002 + 0.05 * abs_diff)

    n_retried_48 = 0
    n_retried_64 = 0
    for retry_steps in (48, 64):
        bad_idx = np.flatnonzero(~passes)
        if not len(bad_idx):
            break
        if retry_steps == 48:
            n_retried_48 = int(len(bad_idx))
        else:
            n_retried_64 = int(len(bad_idx))
        idx_t = torch.as_tensor(bad_idx, device=device, dtype=torch.long)
        act_re, hyp_re, _ = _run_quadrature(target_fn, x_t[idx_t], b_t[idx_t], retry_steps, device)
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
        "n_refs_retried_48": n_retried_48,
        "n_refs_retried_64": n_retried_64,
    }
    return actual_per_ref.mean(dim=0).cpu().numpy(), hypothetical.mean(dim=0).cpu().numpy(), diag


def main() -> None:
    root = Path("/Users/i_laiker/Downloads/model_pleiotropy")
    repo = root / "repo"
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    mod_dir = repo / "analysis/proto_enhancers_v2/moderate"
    device = torch.device("cpu")

    th = json.loads((mod_dir / "thresholds_moderate_v2.json").read_text())["contexts"]
    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)

    df = pd.read_csv(mod_dir / "proto_enhancers_annotated.tsv.gz", sep="\t")
    assert len(df) == 11, len(df)
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")

    log("Loading 4 held-out v2 fold models...")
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
    n = len(df)
    ids = df["id"].tolist()
    codes_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024:int(r.centre) + 1024]) for r in df.itertuples()])
    codes_ga = np.stack([place_replace(codes_wt[i], ga_codes, 0) for i in range(n)])

    ig_wt = np.zeros((n, INPUT_BP), dtype=np.float32)
    ig_ga = np.zeros((n, INPUT_BP), dtype=np.float32)
    hyp_wt = np.zeros((n, 4, INPUT_BP), dtype=np.float32)
    atac_wt = np.zeros((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    atac_ga = np.zeros((n, ATAC_BINS, len(CONTEXTS)), dtype=np.float32)
    h3_wt = np.zeros((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)
    h3_ga = np.zeros((n, H3K27AC_BINS, len(CONTEXTS)), dtype=np.float32)

    locus_diag = []
    log("Computing Integrated Gradients (16 GL steps x 5 refs) for WT & +GA8_5 on all 11 candidates...")
    for i, r in enumerate(df.itertuples()):
        cid = r.id
        fold = r.fold
        model = models[fold]
        ctx_mask = np.array([float(getattr(r, f"p_{c}")) >= q25[j] for j, c in enumerate(CONTEXTS)], dtype=bool)
        active_ctxs = [c for j, c in enumerate(CONTEXTS) if ctx_mask[j]]

        aw, hw = predict_regressor_codes(model, codes_wt[i:i + 1], device, batch_size=1)
        ag, hg = predict_regressor_codes(model, codes_ga[i:i + 1], device, batch_size=1)
        atac_wt[i], h3_wt[i] = aw[0], hw[0]
        atac_ga[i], h3_ga[i] = ag[0], hg[0]

        actual_w, hyp_w, diag_w = integrated_gradients_atac(
            model, codes_wt[i], ctx_mask, cid, device, n_refs=5, steps=16, seed=20260916
        )
        actual_g, _, diag_g = integrated_gradients_atac(
            model, codes_ga[i], ctx_mask, f"{cid}_GA8_5", device, n_refs=5, steps=16, seed=20260916
        )
        ig_wt[i] = actual_w
        hyp_wt[i] = hyp_w
        ig_ga[i] = actual_g

        locus_diag.append({
            "id": cid,
            "gene": str(r.nearest_gene_name),
            "tss_distance_bp": int(r.tss_distance_bp),
            "matched_tss_contexts": int(r.matched_tss_contexts),
            "fold": fold,
            "active_contexts": active_ctxs,
            "wt_atac_mean_active": float(atac_wt[i, :, ctx_mask].mean()),
            "ga_atac_mean_active": float(atac_ga[i, :, ctx_mask].mean()),
            "wt_atac_center_active": float(atac_wt[i, 12:20, ctx_mask].mean()),
            "ga_atac_center_active": float(atac_ga[i, 12:20, ctx_mask].mean()),
            "wt_ig_central1kb_sum": float(actual_w[524:1524].sum()),
            "ga_ig_central1kb_sum": float(actual_g[524:1524].sum()),
            "ga_ig_motif_footprint_sum": float(actual_g[1024 - 8:1024 + 9].sum()),
            "ga_ig_flank_sum": float(actual_g[524:1024 - 8].sum() + actual_g[1024 + 9:1524].sum()),
            "wt_ig_flank_sum": float(actual_w[524:1024 - 8].sum() + actual_w[1024 + 9:1524].sum()),
            "completeness_wt": diag_w,
            "completeness_ga": diag_g,
        })
        log(
            f"  [{i+1:2d}/11] {cid:15s} ({str(r.nearest_gene_name):14s}) | active={','.join(active_ctxs)} | "
            f"WT->GA centerATAC: {locus_diag[-1]['wt_atac_center_active']:.2f}->{locus_diag[-1]['ga_atac_center_active']:.2f} | "
            f"max|delta| wt={diag_w['max_abs_delta']:.4f} (rel={100*diag_w['max_rel_delta']:.2f}%)"
        )

    # ---- Non-pioneer TF motif discovery across all 286 JASPAR insect PWMs ----
    log("Scanning central 1,000 bp WT sequences with all 286 JASPAR2024 insect PWMs (p < 1e-4)...")
    all_motifs = read_meme(str(root / "motifs/JASPAR2024_CORE_insects.meme"))
    names_286 = list(all_motifs.keys())
    codes_1kb = codes_wt[:, 524:1524]
    oh_1kb = torch.nn.functional.one_hot(torch.as_tensor(codes_1kb.astype(np.int64)), 4).permute(0, 2, 1).float()
    fimo_hits = fimo(all_motifs, oh_1kb, threshold=1e-4, dim=0)

    motif_hits_rows = []
    for m_idx, (m_key, hdf) in enumerate(zip(names_286, fimo_hits)):
        if not len(hdf):
            continue
        tf_name = m_key.split()[-1]
        pwm_id = m_key.split()[0]
        for _, h in hdf.iterrows():
            seq_idx = int(h["sequence_name"])
            s_1kb = int(h["start"])
            e_1kb = int(h["end"])
            s_2kb = s_1kb + 524
            e_2kb = e_1kb + 524
            ig_slice = ig_wt[seq_idx, s_2kb:e_2kb]
            ig_sum = float(ig_slice.sum())
            ig_mean = float(ig_slice.mean())
            motif_hits_rows.append({
                "seq_idx": seq_idx,
                "id": ids[seq_idx],
                "tf": tf_name,
                "pwm_id": pwm_id,
                "start_2kb": s_2kb,
                "end_2kb": e_2kb,
                "offset_bp": int((s_2kb + e_2kb) // 2 - 1024),
                "strand": str(h.get("strand", "+")),
                "score": float(h["score"]),
                "p_value": float(h["p-value"]) if "p-value" in h else float(h.get("pvalue", np.nan)),
                "ig_sum": ig_sum,
                "ig_mean": ig_mean,
            })

    hits_df = pd.DataFrame(motif_hits_rows)
    pioneer_leaks = hits_df[hits_df["tf"].isin(["Trl", "grh", "Clamp", "vfl"])] if len(hits_df) else pd.DataFrame()
    assert len(pioneer_leaks) == 0, f"Unexpected pioneer hits in central 1kb: {pioneer_leaks}"
    log(f"Found {len(hits_df):,} total JASPAR hits across 11 loci (0 Trl/grh/Clamp/vfl leaks verified).")

    # Per-locus top positive TF motifs (deduplicated at overlapping positions or keeping highest ig_sum per TF+pos)
    per_locus_top_tfs = {}
    if len(hits_df):
        for i, cid in enumerate(ids):
            sub = hits_df[(hits_df["seq_idx"] == i) & (hits_df["ig_sum"] > 0)].sort_values("ig_sum", ascending=False)
            # Deduplicate overlapping hits within 5 bp to avoid near-identical TF paralog duplicates dominating top-8
            kept = []
            for _, row in sub.iterrows():
                if all(abs(row["offset_bp"] - k["offset_bp"]) > 5 or row["tf"] != k["tf"] for k in kept):
                    kept.append({
                        "tf": row["tf"],
                        "pwm_id": row["pwm_id"],
                        "offset_bp": int(row["offset_bp"]),
                        "start_2kb": int(row["start_2kb"]),
                        "end_2kb": int(row["end_2kb"]),
                        "strand": row["strand"],
                        "ig_sum": round(float(row["ig_sum"]), 5),
                        "ig_mean": round(float(row["ig_mean"]), 5),
                    })
                if len(kept) >= 12:
                    break
            per_locus_top_tfs[cid] = kept
    else:
        for cid in ids:
            per_locus_top_tfs[cid] = []

    # Aggregate TF summary across all 11 candidates (for positive-attribution hits & all hits)
    tf_agg = []
    if len(hits_df):
        for tf_name, grp in hits_df.groupby("tf"):
            pos_grp = grp[grp["ig_sum"] > 0]
            tf_agg.append({
                "tf": tf_name,
                "n_hits_total": int(len(grp)),
                "n_loci_total": int(grp["id"].nunique()),
                "n_hits_pos_ig": int(len(pos_grp)),
                "n_loci_pos_ig": int(pos_grp["id"].nunique()),
                "total_pos_ig_sum": round(float(pos_grp["ig_sum"].sum()), 5) if len(pos_grp) else 0.0,
                "mean_ig_sum": round(float(grp["ig_sum"].mean()), 5),
                "max_ig_sum": round(float(grp["ig_sum"].max()), 5),
            })
        tf_agg.sort(key=lambda x: (x["total_pos_ig_sum"], x["n_loci_pos_ig"]), reverse=True)

    np.savez_compressed(
        mod_dir / "attribution_strict11_v2.npz",
        ids=np.asarray(ids),
        codes_wt=codes_wt,
        ig_wt=ig_wt,
        ig_ga=ig_ga,
        hyp_wt=hyp_wt,
        atac_wt=atac_wt,
        atac_ga=atac_ga,
        h3_wt=h3_wt,
        h3_ga=h3_ga,
    )

    max_rel = max(d["completeness_wt"]["max_rel_delta"] for d in locus_diag)
    all_pass = all(d["completeness_wt"]["all_refs_pass_completeness"] and d["completeness_ga"]["all_refs_pass_completeness"] for d in locus_diag)

    write_json(mod_dir / "attribution_strict11_v2.json", {
        "n_candidates": n,
        "ig_params": {"steps": "16 (adaptive 48/64 retry on failing refs)", "n_refs": 5, "quadrature": "Gauss-Legendre", "target": "mean_forward_rc_atac_active_contexts"},
        "completeness_summary": {
            "all_refs_pass": all_pass,
            "max_abs_delta_wt": max(d["completeness_wt"]["max_abs_delta"] for d in locus_diag),
            "max_rel_delta_wt": max_rel,
            "max_abs_delta_ga": max(d["completeness_ga"]["max_abs_delta"] for d in locus_diag),
            "max_rel_delta_ga": max(d["completeness_ga"]["max_rel_delta"] for d in locus_diag),
        },
        "pioneer_motif_leaks_verified_zero": 0,
        "loci": locus_diag,
        "per_locus_top_tfs": per_locus_top_tfs,
        "tf_aggregate_top40": tf_agg[:40],
    })
    log("Saved attribution_strict11_v2.npz and attribution_strict11_v2.json.")


if __name__ == "__main__":
    main()
