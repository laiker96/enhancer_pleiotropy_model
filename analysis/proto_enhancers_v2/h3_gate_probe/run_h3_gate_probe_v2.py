"""Mechanistic probe of ConditionedCNNRegressor's unidirectional `h3_from_atac`
cross-attention gate (`assay_interaction = 'h3_to_atac'`, 2 layers).

Tests three linked questions across all 10,810 honest WT-closed, 2,048 bp
pioneer/Clamp/GAGAG-free dm6 windows:
  1. Architecture probe: Holding H3K27ac DNA tokens fixed at WT while swapping
     ATAC tokens to an out-of-fold open-enhancer template (`h3_from_atac` Open-Gate),
     does hidden flanking sequence potential predict which closed windows acetylate?
  2. Multi-pioneer validation: Do top Open-Gate-primed loci acetylate in sequence
     space across distinct pioneer families ((GA)8.5, grh, Zelda/2xZelda) vs UAS?
  3. Non-circular motif baseline: Does an independent Real-Enhancer Non-Pioneer
     JASPAR motif score also predict H3K27ac responsiveness?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from memelite import fimo
from memelite.io import read_meme
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta_screen"))
from run_delta_screen_v2 import (
    encode,
    eval_oof,
    log,
    merge_windows,
    place_replace,
    rc_codes,
)

from enhancer_pleiotropy_model.attribution import one_hot
from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, read_fasta, read_json, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.models.layers import inverse_soft_clip
from enhancer_pleiotropy_model.models.regressors import ATAC_SLICE, H3K27AC_SLICE

PIONEER_EXCLUDE = {"Trl", "grh", "Clamp", "vfl"}
MULTI_PIONEER_MOTIFS = {
    "GA8_5": "GAGAGAGAGAGAGAGAG",
    "grh": "AAACCAGTTT",
    "Zelda": "CAGGTAG",
    "Zelda2x": "CAGGTAGCGTCAGGTAG",
    "UAS": "CGGAGTACTGTCCTCCG",
}


def forward_trunk_tokens(
    model: torch.nn.Module, one_hot_x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run stem + FiLM-conditioned dilated blocks, returning pre-cross-attn tokens.

    Returns:
      atac_tokens: [B, n_contexts, 32, width]
      h3_tokens:   [B, n_contexts, 24, width]
    """
    context_weights = model.condition.weight
    n_contexts = context_weights.shape[-2]
    hidden = model.encode_stem(one_hot_x, None, context_weights)
    batch, _, width, positions = hidden.shape
    for film, block in zip(model.film, model.transformer, strict=True):
        conditioned = model.modulate_ncl(hidden, film, context_weights)
        sequence = conditioned.reshape(batch * n_contexts, width, positions)
        hidden = block.forward_ncl(sequence).reshape(batch, n_contexts, width, positions)

    atac = hidden[..., ATAC_SLICE].transpose(-1, -2)
    h3 = hidden[..., H3K27AC_SLICE]
    pool = model.h3k27ac_output_pool_size
    h3 = (
        h3.reshape(batch, n_contexts, width, h3.shape[-1] // pool, pool)
        .mean(dim=-1)
        .transpose(-1, -2)
    )
    return atac, h3


def decode_atac_tokens(model: torch.nn.Module, atac_tokens: torch.Tensor) -> torch.Tensor:
    """Decode pre-output ATAC tokens [B, n_ctx, 32, W] -> [B, 32, n_ctx]."""
    scaled = F.softplus(model.atac_head(atac_tokens).squeeze(-1).transpose(1, 2))
    if model.output_scaling is None:
        return scaled
    return inverse_soft_clip(scaled) * model.atac_output_means


def decode_h3_with_atac_tokens(
    model: torch.nn.Module,
    h3_tokens: torch.Tensor,
    atac_tokens: torch.Tensor,
) -> torch.Tensor:
    """Run `h3_from_atac` cross-attention + H3K27ac head + unscaling -> [B, 24, n_ctx]."""
    batch, n_contexts, n_h3, width = h3_tokens.shape
    if atac_tokens.shape[0] == 1 and batch > 1:
        atac_tokens = atac_tokens.expand(batch, -1, -1, -1)
    assert model.assay_interaction == "h3_to_atac", f"Unexpected assay_interaction={model.assay_interaction}"
    atac_flat = atac_tokens.reshape(batch * n_contexts, atac_tokens.shape[2], width)
    h3_flat = h3_tokens.reshape(batch * n_contexts, n_h3, width)
    for block in model.h3_from_atac:
        h3_flat = block(h3_flat, atac_flat)
    h3_out = h3_flat.reshape(batch, n_contexts, n_h3, width)
    h3_scaled = F.softplus(model.h3k27ac_head(h3_out).squeeze(-1).transpose(1, 2))
    if model.output_scaling is None:
        return h3_scaled
    return inverse_soft_clip(h3_scaled) * model.h3k27ac_output_means


def gate_unit_checks(models: dict, device: torch.device) -> None:
    fold = "fold_chr3R"
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 4, size=(8, INPUT_BP), dtype=np.uint8)

    m_cpu = models[fold].cpu().eval()
    x_cpu = one_hot(codes, torch.device("cpu"))
    mask_cpu = torch.ones((len(codes), INPUT_BP), dtype=torch.bool)
    with torch.no_grad():
        _, ref_h3_cpu = m_cpu(x_cpu, mask_cpu, mask_cpu, mask_cpu)
        at_cpu, ht_cpu = forward_trunk_tokens(m_cpu, x_cpu)
        dec_h3_cpu = decode_h3_with_atac_tokens(m_cpu, ht_cpu, at_cpu)
    err_cpu = float((dec_h3_cpu - ref_h3_cpu).abs().max().item())

    m_dev = m_cpu.to(device).eval()
    x_dev = one_hot(codes, device)
    mask_dev = torch.ones((len(codes), INPUT_BP), dtype=torch.bool, device=device)
    with torch.no_grad():
        _, ref_h3_dev = m_dev(x_dev, mask_dev, mask_dev, mask_dev)
        at_dev, ht_dev = forward_trunk_tokens(m_dev, x_dev)
        dec_h3_dev = decode_h3_with_atac_tokens(m_dev, ht_dev, at_dev)
    err_dev = float((dec_h3_dev - ref_h3_dev).abs().max().item())
    err_cross = float((dec_h3_dev.cpu() - dec_h3_cpu).abs().max().item())

    log(
        f"Gate decode unit check: max|diff_cpu|={err_cpu:.2e}, "
        f"max|diff_{device}|={err_dev:.2e}, max|cpu-{device}|={err_cross:.2e}"
    )
    assert err_cpu < 1e-4 and err_dev < 1e-4, f"Gate decode mismatch: cpu={err_cpu}, dev={err_dev}"
    assert err_cross < 1e-3, f"MPS vs CPU mismatch: {err_cross}"


def build_atac_templates(
    models: dict,
    p1: pd.DataFrame,
    dm6: dict[str, str],
    chrom_to_fold: dict[str, str],
    enh_dir: Path,
    device: torch.device,
    n_sample: int = 200,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Build strictly training-chrom Open-ATAC and Closed-ATAC templates per fold."""
    rng = np.random.default_rng(20260916)
    open_tpls: dict[str, torch.Tensor] = {}
    closed_tpls: dict[str, torch.Tensor] = {}
    stats = {}

    # Preload per-context active enhancer intervals
    enh_by_ctx = {
        c: read_bed_intervals(enh_dir / f"{c}.active_enhancers.bed") for c in CONTEXTS
    }

    for fold in sorted(models.keys()):
        model = models[fold].to(device).eval()
        train_chroms = {ch for ch, f in chrom_to_fold.items() if f != fold}

        width = model.convolution_filters[-1]
        open_t = torch.zeros((len(CONTEXTS), 32, width), dtype=torch.float32, device=device)

        for j, ctx in enumerate(CONTEXTS):
            centres = []
            for ch in sorted(train_chroms):
                clen = len(dm6.get(ch, ""))
                for s, e in enh_by_ctx[ctx].get(ch, []):
                    c0 = (s + e) // 2
                    if c0 - 1024 >= 0 and c0 + 1024 <= clen:
                        centres.append((ch, c0))
            idx = rng.choice(len(centres), size=min(n_sample, len(centres)), replace=False)
            codes_f = np.stack([encode(dm6[centres[k][0]][centres[k][1] - 1024 : centres[k][1] + 1024]) for k in idx])
            codes_r = (3 - codes_f[:, ::-1]).copy()
            tok_sum = torch.zeros((32, width), dtype=torch.float32, device=device)
            count = 0
            with torch.no_grad():
                for b0 in range(0, len(codes_f), 64):
                    af, _ = forward_trunk_tokens(model, one_hot(codes_f[b0 : b0 + 64], device))
                    ar, _ = forward_trunk_tokens(model, one_hot(codes_r[b0 : b0 + 64], device))
                    sym = 0.5 * (af[:, j] + ar[:, j].flip(1))
                    tok_sum += sym.sum(dim=0)
                    count += len(sym)
            open_t[j] = tok_sum / count

        # Closed template from honest closed training-chromosome windows
        sub_cl = p1[p1["chrom"].isin(train_chroms)]
        cl_pick = sub_cl.iloc[rng.choice(len(sub_cl), size=min(n_sample, len(sub_cl)), replace=False)]
        cl_f = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in cl_pick.itertuples()])
        cl_r = (3 - cl_f[:, ::-1]).copy()
        cl_sum = torch.zeros((len(CONTEXTS), 32, width), dtype=torch.float32, device=device)
        with torch.no_grad():
            for b0 in range(0, len(cl_f), 64):
                af, _ = forward_trunk_tokens(model, one_hot(cl_f[b0 : b0 + 64], device))
                ar, _ = forward_trunk_tokens(model, one_hot(cl_r[b0 : b0 + 64], device))
                cl_sum += (0.5 * (af + ar.flip(2))).sum(dim=0)
        closed_t = cl_sum / len(cl_f)

        with torch.no_grad():
            open_atac_val = decode_atac_tokens(model, open_t[None])[0].mean(dim=0)
            closed_atac_val = decode_atac_tokens(model, closed_t[None])[0].mean(dim=0)
        o_mean = float(open_atac_val.mean().item())
        c_mean = float(closed_atac_val.mean().item())
        stats[fold] = {
            "open_template_decoded_atac_mean": round(o_mean, 4),
            "closed_template_decoded_atac_mean": round(c_mean, 4),
            "open_per_ctx": {ctx: round(float(open_atac_val[j].item()), 3) for j, ctx in enumerate(CONTEXTS)},
        }
        assert o_mean > 3.0 and c_mean < 1.5, f"Template sanity check failed on {fold}: open={o_mean}, closed={c_mean}"
        open_tpls[fold] = open_t
        closed_tpls[fold] = closed_t
        log(f"  {fold} templates: decoded open ATAC mean={o_mean:.2f} vs closed={c_mean:.2f}")

    return open_tpls, closed_tpls, stats


def compute_enhancer_motif_weights(
    enh_bed: Path,
    merged_bg: pd.DataFrame,
    dm6: dict[str, str],
    meme_path: Path,
    blacklist_bed: Path,
    n_sample: int = 1000,
) -> tuple[dict, dict[str, float], list[dict]]:
    """Compute non-circular log2 odds enrichment weights on real enhancers vs closed bg."""
    rng = np.random.default_rng(20260916)
    bl_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(blacklist_bed).items()}
    enh_ivs = read_bed_intervals(enh_bed)
    enh_centres = []
    for ch, ivs in enh_ivs.items():
        clen = len(dm6.get(ch, ""))
        if not clen:
            continue
        bl = bl_idx.get(ch)
        for s, e in ivs:
            c0 = (s + e) // 2
            if c0 - 500 >= 0 and c0 + 500 <= clen and (bl is None or not bl.overlaps(c0 - 500, c0 + 500)):
                enh_centres.append((ch, c0))

    e_idx = rng.choice(len(enh_centres), size=min(n_sample, len(enh_centres)), replace=False)
    b_idx = rng.choice(len(merged_bg), size=min(n_sample, len(merged_bg)), replace=False)
    enh_codes = np.stack([encode(dm6[enh_centres[k][0]][enh_centres[k][1] - 500 : enh_centres[k][1] + 500]) for k in e_idx])
    bg_codes = np.stack([
        encode(dm6[merged_bg.iloc[k]["chrom"]][int(merged_bg.iloc[k]["centre"]) - 500 : int(merged_bg.iloc[k]["centre"]) + 500])
        for k in b_idx
    ])

    all_motifs = read_meme(str(meme_path))
    non_pioneer = {k: v for k, v in all_motifs.items() if k.split()[-1] not in PIONEER_EXCLUDE}
    keys = list(non_pioneer.keys())

    oh_enh = torch.nn.functional.one_hot(torch.as_tensor(enh_codes.astype(np.int64)), 4).permute(0, 2, 1).float()
    oh_bg = torch.nn.functional.one_hot(torch.as_tensor(bg_codes.astype(np.int64)), 4).permute(0, 2, 1).float()
    hits_e = fimo(non_pioneer, oh_enh, threshold=1e-4, dim=0)
    hits_b = fimo(non_pioneer, oh_bg, threshold=1e-4, dim=0)

    weights = {}
    top_rows = []
    ne, nb = len(enh_codes), len(bg_codes)
    for k, he, hb in zip(keys, hits_e, hits_b):
        re = (he["sequence_name"].nunique() if len(he) else 0) / ne
        rb = (hb["sequence_name"].nunique() if len(hb) else 0) / nb
        w = float(np.log2((re + 0.005) / (rb + 0.005)))
        weights[k] = w
        top_rows.append({"pwm": k, "tf": k.split()[-1], "rate_enh": round(re, 4), "rate_bg": round(rb, 4), "log2_enr": round(w, 4)})
    top_rows.sort(key=lambda r: r["log2_enr"], reverse=True)
    return all_motifs, weights, top_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is False")
    device = torch.device(args.device)

    root = Path("/Users/i_laiker/Downloads/model_pleiotropy")
    repo = root / "repo"
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    v2_dir = repo / "analysis/proto_enhancers_v2"
    delta_dir = v2_dir / "delta_screen"
    out_dir = v2_dir / "h3_gate_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = pd.read_csv(delta_dir / "pass1_all_windows.tsv.gz", sep="\t")
    p1["d_h3_approx"] = p1["ga_h3_mean_max"] - p1["wt_h3_mean_max"]
    chrom_to_fold = read_json(v2_dir / "genome/scan.json")["chrom_to_fold"]
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")

    log(f"Loading 4 held-out v2 fold regressors + calibrators (device={device})...")
    models, cals = {}, {}
    for fold in sorted(p1["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.eval()
        cals[fold] = read_json(ckpt.parent / "regressor_calibration.json")["enhancers_plus_background_1to1"]

    gate_unit_checks(models, device)

    log("Building per-fold training-chromosome Open-ATAC and Closed-ATAC templates...")
    enh_dir = atlas / "regulatory/enhancer_bed/genomic_background_q10"
    open_tpls, closed_tpls, tpl_stats = build_atac_templates(
        models, p1, dm6, chrom_to_fold, enh_dir, device, n_sample=200
    )

    # ---- Step 1.3: Score Open-Gate & Closed-Gate across all 10,810 closed windows ----
    log(f"Probing h3_from_atac Open-Gate across all {len(p1):,} honest closed windows on {device}...")
    t0 = time.perf_counter()
    n = len(p1)
    wt_codes = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in p1.itertuples()])
    folds_arr = p1["fold"].to_numpy()

    h3_wt_all = np.empty((n, len(CONTEXTS)), dtype=np.float32)
    h3_og_all = np.empty((n, len(CONTEXTS)), dtype=np.float32)
    h3_cg_all = np.empty((n, len(CONTEXTS)), dtype=np.float32)

    for fold in sorted(models.keys()):
        model = models[fold].to(device).eval()
        o_tpl = open_tpls[fold][None]
        c_tpl = closed_tpls[fold][None]
        idx = np.flatnonzero(folds_arr == fold)
        with torch.no_grad():
            for b0 in range(0, len(idx), args.batch_size):
                sub = idx[b0 : b0 + args.batch_size]
                cf = wt_codes[sub]
                cr = (3 - cf[:, ::-1]).copy()
                af, hf = forward_trunk_tokens(model, one_hot(cf, device))
                ar, hr = forward_trunk_tokens(model, one_hot(cr, device))

                hw = 0.5 * (decode_h3_with_atac_tokens(model, hf, af) + decode_h3_with_atac_tokens(model, hr, ar).flip(1))
                ho = 0.5 * (decode_h3_with_atac_tokens(model, hf, o_tpl) + decode_h3_with_atac_tokens(model, hr, o_tpl).flip(1))
                hc = 0.5 * (decode_h3_with_atac_tokens(model, hf, c_tpl) + decode_h3_with_atac_tokens(model, hr, c_tpl).flip(1))

                h3_wt_all[sub] = hw.mean(dim=1).cpu().numpy()
                h3_og_all[sub] = ho.mean(dim=1).cpu().numpy()
                h3_cg_all[sub] = hc.mean(dim=1).cpu().numpy()

    d_og = h3_og_all - h3_wt_all
    d_cg = h3_cg_all - h3_wt_all
    best_j = np.argmax(d_og, axis=1)
    og_max = d_og[np.arange(n), best_j]
    cg_max = d_cg.max(axis=1)
    best_ctx = [CONTEXTS[j] for j in best_j]
    log(f"Open-Gate probe finished in {time.perf_counter() - t0:.1f}s (median og_max={np.median(og_max):.3f}, p99={np.percentile(og_max, 99):.3f}, closed_gate med={np.median(cg_max):.3f}).")

    extra = {
        "open_gate_max_delta": og_max,
        "open_gate_best_ctx": best_ctx,
        "closed_gate_max_delta": cg_max,
    }
    for j, c in enumerate(CONTEXTS):
        extra[f"og_wt_h3_{c}"] = h3_wt_all[:, j]
        extra[f"og_h3_{c}"] = h3_og_all[:, j]
        extra[f"og_delta_h3_{c}"] = d_og[:, j]

    og_df = pd.concat([p1, pd.DataFrame(extra, index=p1.index)], axis=1)
    og_df.to_csv(out_dir / "open_gate_all_10810.tsv.gz", sep="\t", index=False)

    # Genome-wide & cohort comparisons
    dual18 = pd.read_csv(delta_dir / "dual_proto_enhancers.tsv.gz", sep="\t")
    delta85 = pd.read_csv(delta_dir / "delta_proto_enhancers.tsv.gz", sep="\t")
    dual_ids = set(dual18["id"])
    atac_only_ids = set(delta85["id"]) - dual_ids
    non_resp_mask = og_df["delta_breadth_ga"].abs() < 0.05

    merged_pool = merge_windows(og_df, "open_gate_max_delta", merge_bp=1000)
    sp_all = spearmanr(og_df["open_gate_max_delta"], og_df["d_h3_approx"])
    pr_all = pearsonr(og_df["open_gate_max_delta"], og_df["d_h3_approx"])
    sp_mrg = spearmanr(merged_pool["open_gate_max_delta"], merged_pool["d_h3_approx"])
    pr_mrg = pearsonr(merged_pool["open_gate_max_delta"], merged_pool["d_h3_approx"])

    vals_dual = og_df[og_df["id"].isin(dual_ids)]["open_gate_max_delta"].to_numpy()
    vals_aonly = og_df[og_df["id"].isin(atac_only_ids)]["open_gate_max_delta"].to_numpy()
    vals_nr = og_df[non_resp_mask]["open_gate_max_delta"].to_numpy()
    mwu_d_nr = mannwhitneyu(vals_dual, vals_nr, alternative="greater")
    mwu_d_ao = mannwhitneyu(vals_dual, vals_aonly, alternative="greater")
    log(
        f"Open-Gate vs real +(GA)8.5 dH3: 10,810 wins Spearman r={sp_all.statistic:.3f} (p={sp_all.pvalue:.2e}), "
        f"merged ({len(merged_pool):,}) r={sp_mrg.statistic:.3f} | "
        f"medians: Dual18={np.median(vals_dual):.3f} vs ATAC-only70={np.median(vals_aonly):.3f} (p={mwu_d_ao.pvalue:.2e}) vs NonResp={np.median(vals_nr):.3f} (p={mwu_d_nr.pvalue:.2e})"
    )

    # ---- Step 1.4: Benchmark cohorts + Independent motif score + Multi-pioneer validation ----
    top50_og_ids = set(merged_pool.head(50)["id"])
    rng = np.random.default_rng(20260916)
    rand200_idx = rng.choice(len(merged_pool), size=min(200, len(merged_pool)), replace=False)
    rand200_ids = set(merged_pool.iloc[rand200_idx]["id"])
    merged_by_gah3 = merge_windows(og_df, "d_h3_approx", merge_bp=1000)
    top50_gah3_ids = set(merged_by_gah3.head(50)["id"])

    keep_ids = top50_og_ids | rand200_ids | top50_gah3_ids | dual_ids
    bench = og_df[og_df["id"].isin(keep_ids)].drop_duplicates("id").copy().reset_index(drop=True)
    bench["in_top50_opengate"] = bench["id"].isin(top50_og_ids)
    bench["in_rand200"] = bench["id"].isin(rand200_ids)
    bench["in_top50_ga_h3"] = bench["id"].isin(top50_gah3_ids)
    bench["in_dual18"] = bench["id"].isin(dual_ids)
    log(f"Multi-pioneer benchmark union: {len(bench)} unique loci (top50_og={bench['in_top50_opengate'].sum()}, rand200={bench['in_rand200'].sum()}, top50_gah3={bench['in_top50_ga_h3'].sum()}, dual18={bench['in_dual18'].sum()}).")

    log("Computing non-circular Real-Enhancer Non-Pioneer Motif Score (1,000 active enhancers vs 1,000 random closed)...")
    all_motifs, pwm_weights, top_enh_pwms = compute_enhancer_motif_weights(
        enh_dir / "all.active_enhancers.bed",
        merged_pool,
        dm6,
        root / "motifs/JASPAR2024_CORE_insects.meme",
        atlas / "reference/dm6.blacklist.bed",
        n_sample=1000,
    )
    bench_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in bench.itertuples()])
    oh_1kb = torch.nn.functional.one_hot(torch.as_tensor(bench_wt[:, 524:1524].astype(np.int64)), 4).permute(0, 2, 1).float()
    all_keys = list(all_motifs.keys())
    hits_bench = fimo(all_motifs, oh_1kb, threshold=1e-4, dim=0)

    motif_pos = np.zeros(len(bench), dtype=np.float32)
    motif_signed = np.zeros(len(bench), dtype=np.float32)
    motif_cnt = np.zeros(len(bench), dtype=np.int32)
    pioneer_leaks = 0
    for m_key, hdf in zip(all_keys, hits_bench):
        if not len(hdf):
            continue
        tf = m_key.split()[-1]
        if tf in PIONEER_EXCLUDE:
            pioneer_leaks += len(hdf)
            continue
        w = pwm_weights[m_key]
        idx_hits = hdf["sequence_name"].to_numpy().astype(int)
        np.add.at(motif_signed, idx_hits, w)
        if w > 0:
            np.add.at(motif_pos, idx_hits, w)
        np.add.at(motif_cnt, idx_hits, 1)
    assert pioneer_leaks == 0, f"Unexpected pioneer motif leaks: {pioneer_leaks}"
    bench["motif_enh_score_pos"] = motif_pos
    bench["motif_enh_score_signed"] = motif_signed
    bench["motif_nonpioneer_hits"] = motif_cnt
    log("Zero Trl/grh/Clamp/vfl leaks verified across benchmark central 1 kb.")

    log(f"Running strand-averaged multi-pioneer mutagenesis (WT, GA8_5, grh, Zelda, Zelda2x, UAS) on {len(bench)} loci...")
    b_folds = bench["fold"].tolist()
    wt_p, wt_a, wt_h = eval_oof(bench_wt, b_folds, models, cals, device, args.batch_size)
    wt_b = wt_p.sum(axis=1)
    wt_ac = wt_a[:, 12:20, :].mean(axis=1)
    wt_hm = wt_h.mean(axis=1)
    wt_hp = wt_h.max(axis=1)

    og_ctx_idx = np.array([CONTEXTS.index(c) for c in bench["open_gate_best_ctx"]], dtype=np.int64)
    rows_idx = np.arange(len(bench))

    mp_cols: dict[str, np.ndarray] = {}
    for vname, mseq in MULTI_PIONEER_MOTIFS.items():
        mp = encode(mseq)
        mm = rc_codes(mp)
        cp = np.stack([place_replace(bench_wt[i], mp, 0) for i in range(len(bench))])
        cm = np.stack([place_replace(bench_wt[i], mm, 0) for i in range(len(bench))])
        pp, ap, hp = eval_oof(cp, b_folds, models, cals, device, args.batch_size)
        pm, am, hm = eval_oof(cm, b_folds, models, cals, device, args.batch_size)
        vp, va, vh = 0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm)

        dh3_all = vh.mean(axis=1) - wt_hm
        dh3_peak_all = vh.max(axis=1) - wt_hp
        dat_all = va[:, 12:20, :].mean(axis=1) - wt_ac

        mp_cols[f"d_h3_ogctx_{vname}"] = dh3_all[rows_idx, og_ctx_idx]
        mp_cols[f"d_h3_max_{vname}"] = dh3_all.max(axis=1)
        mp_cols[f"d_h3_peak_ogctx_{vname}"] = dh3_peak_all[rows_idx, og_ctx_idx]
        mp_cols[f"d_atac_ogctx_{vname}"] = dat_all[rows_idx, og_ctx_idx]
        mp_cols[f"d_atac_max_{vname}"] = dat_all.max(axis=1)
        mp_cols[f"d_breadth_{vname}"] = vp.sum(axis=1) - wt_b

    bench = pd.concat([bench, pd.DataFrame(mp_cols, index=bench.index)], axis=1)
    bench["d_h3_max_any_pioneer"] = np.maximum.reduce([
        bench["d_h3_max_GA8_5"], bench["d_h3_max_grh"], bench["d_h3_max_Zelda2x"]
    ])
    bench["d_h3_ogctx_best_other_pioneer"] = np.maximum(
        bench["d_h3_ogctx_grh"], bench["d_h3_ogctx_Zelda2x"]
    )
    bench["is_pioneer_agnostic_h3"] = (
        (bench["d_h3_max_GA8_5"] >= 0.45)
        & ((bench["d_h3_max_grh"] >= 0.45) | (bench["d_h3_max_Zelda2x"] >= 0.45))
        & (bench["d_h3_max_UAS"] < 0.25)
    )
    bench.to_csv(out_dir / "benchmark_multi_pioneer.tsv.gz", sep="\t", index=False)

    # Cohort comparison stats: Top 50 Open-Gate vs Random 200
    t50 = bench[bench["in_top50_opengate"]]
    r200 = bench[bench["in_rand200"]]
    primed_vs_rand = {}
    for vname in MULTI_PIONEER_MOTIFS:
        a = t50[f"d_h3_ogctx_{vname}"].to_numpy()
        b = r200[f"d_h3_ogctx_{vname}"].to_numpy()
        mwu = mannwhitneyu(a, b, alternative="greater")
        primed_vs_rand[vname] = {
            "top50_og_median": float(np.median(a)),
            "top50_og_mean": float(np.mean(a)),
            "rand200_median": float(np.median(b)),
            "rand200_mean": float(np.mean(b)),
            "mwu_p_value": float(mwu.pvalue),
            "frac_top50_ge_045": float(np.mean(a >= 0.45)),
            "frac_rand200_ge_045": float(np.mean(b >= 0.45)),
        }

    # Unbiased rand200 predictor correlations (Motif vs Open-Gate)
    rand_corr = {}
    for pred in ("open_gate_max_delta", "motif_enh_score_pos", "motif_enh_score_signed"):
        rand_corr[pred] = {}
        for tgt in ("d_h3_ogctx_GA8_5", "d_h3_ogctx_grh", "d_h3_ogctx_Zelda2x", "d_h3_max_any_pioneer", "d_h3_ogctx_UAS"):
            sp = spearmanr(r200[pred], r200[tgt])
            rand_corr[pred][tgt] = {"spearman_r": float(sp.statistic), "p_value": float(sp.pvalue)}

    top_pioneer_agnostic = bench[bench["is_pioneer_agnostic_h3"]].sort_values("d_h3_max_any_pioneer", ascending=False).head(15)
    agnostic_list = [
        {
            "id": r.id,
            "open_gate_delta": round(float(r.open_gate_max_delta), 3),
            "open_gate_ctx": r.open_gate_best_ctx,
            "in_top50_opengate": bool(r.in_top50_opengate),
            "in_dual18": bool(r.in_dual18),
            "d_h3_max_GA8_5": round(float(r.d_h3_max_GA8_5), 3),
            "d_h3_max_grh": round(float(r.d_h3_max_grh), 3),
            "d_h3_max_Zelda2x": round(float(r.d_h3_max_Zelda2x), 3),
            "d_h3_max_UAS": round(float(r.d_h3_max_UAS), 3),
        }
        for r in top_pioneer_agnostic.itertuples()
    ]

    summary = {
        "templates": tpl_stats,
        "all_10810_probe": {
            "n_windows": int(n),
            "n_merged_1kb": int(len(merged_pool)),
            "open_gate_median": float(np.median(og_max)),
            "open_gate_p90": float(np.percentile(og_max, 90)),
            "open_gate_p99": float(np.percentile(og_max, 99)),
            "open_gate_max": float(np.max(og_max)),
            "closed_gate_median": float(np.median(cg_max)),
            "closed_gate_p99": float(np.percentile(cg_max, 99)),
            "corr_vs_ga_dh3_all_10810": {"spearman_r": float(sp_all.statistic), "p_value": float(sp_all.pvalue), "pearson_r": float(pr_all.statistic)},
            "corr_vs_ga_dh3_merged": {"spearman_r": float(sp_mrg.statistic), "p_value": float(sp_mrg.pvalue), "pearson_r": float(pr_mrg.statistic)},
            "cohort_medians": {
                "dual18": {"n": int(len(vals_dual)), "median": float(np.median(vals_dual)), "iqr": [float(np.percentile(vals_dual, 25)), float(np.percentile(vals_dual, 75))]},
                "atac_only70": {"n": int(len(vals_aonly)), "median": float(np.median(vals_aonly)), "iqr": [float(np.percentile(vals_aonly, 25)), float(np.percentile(vals_aonly, 75))]},
                "non_responder": {"n": int(len(vals_nr)), "median": float(np.median(vals_nr)), "iqr": [float(np.percentile(vals_nr, 25)), float(np.percentile(vals_nr, 75))]},
                "mwu_dual_vs_atac_only_p": float(mwu_d_ao.pvalue),
                "mwu_dual_vs_non_resp_p": float(mwu_d_nr.pvalue),
            },
        },
        "benchmark": {
            "n_total": int(len(bench)),
            "n_pioneer_agnostic_h3": int(bench["is_pioneer_agnostic_h3"].sum()),
            "n_top50_opengate_pioneer_agnostic": int(t50["is_pioneer_agnostic_h3"].sum()),
            "n_rand200_pioneer_agnostic": int(r200["is_pioneer_agnostic_h3"].sum()),
            "top_enriched_active_enhancer_pwms": top_enh_pwms[:25],
            "top50_opengate_vs_rand200": primed_vs_rand,
            "rand200_unbiased_correlations": rand_corr,
            "top_pioneer_agnostic_loci": agnostic_list,
        },
    }
    write_json(out_dir / "gate_probe_summary.json", summary)
    log(
        f"Done. Wrote {out_dir / 'gate_probe_summary.json'} | "
        f"Top50 OG pioneer-agnostic={int(t50['is_pioneer_agnostic_h3'].sum())}/50 vs "
        f"Rand200={int(r200['is_pioneer_agnostic_h3'].sum())}/200"
    )


if __name__ == "__main__":
    main()
