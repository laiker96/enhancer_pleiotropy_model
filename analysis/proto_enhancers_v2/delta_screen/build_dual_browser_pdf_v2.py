"""Build a synchronized 10 kb genome browser + H3K27ac Integrated Gradients PDF atlas
for the top 12 strict Dual (ATAC + H3K27ac) Counterfactual (GA)8.5 proto-enhancers.

Reuses the identical 100 bp-step overlapping-window signal processing kernel from
`build_delta_browser_pdf_v2.py` across Observed and Predicted (WT, +(GA)8.5, +UAS)
tracks, and pairs each 10 kb browser locus with its base-resolution H3K27ac Integrated
Gradients profile (+-300 bp) and JASPAR-unlocked flanking TF motif annotations.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_delta_browser_pdf_v2 import (
    BAND_TINT,
    CHARCOAL,
    CREAM,
    LGRAY,
    MOTIF_GA,
    MOTIF_UAS,
    OCHRE,
    RUST,
    SAGE,
    SLATE,
    draw_gtf_track,
    encode,
    extract_obs_windows,
    load_gtf_for_windows,
    log,
    overlap_average_tracks,
    rc_codes,
)
from run_dual_attribution_v2 import select_top12

from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.io import read_bed_intervals, read_fasta
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import predict_regressor_codes


def compute_tiled_tracks(root: Path, delta_dir: Path, device: torch.device) -> Path:
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    bw_dir = atlas / "regulatory/normalized_mean_bigwig"
    repo = root / "repo"

    df = select_top12(pd.read_csv(delta_dir / "dual_proto_enhancers.tsv.gz", sep="\t"))
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")

    log(f"Loading 4 held-out v2 fold conditioned_cnn regressors (device={device})...")
    models = {}
    for fold in sorted(df["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.eval()

    bw_atac = {c: pyBigWig.open(str(bw_dir / f"{c}.atac.mean.background_tmm.bw")) for c in CONTEXTS}
    bw_h3 = {c: pyBigWig.open(str(bw_dir / f"{c}.h3k27ac.mean.background_tmm.bw")) for c in CONTEXTS}

    n = len(df)
    disp_bins = 1000
    arrs = {
        k: np.zeros((n, disp_bins, len(CONTEXTS)), dtype=np.float32)
        for k in ("obs_atac", "wt_atac", "ga_atac", "uas_atac", "obs_h3", "wt_h3", "ga_h3", "uas_h3")
    }
    reg_starts = np.zeros(n, dtype=np.int64)
    reg_ends = np.zeros(n, dtype=np.int64)
    min_cov_atac, min_cov_h3 = [], []

    ga_p, ga_m = encode(MOTIF_GA), rc_codes(encode(MOTIF_GA))
    uas_p, uas_m = encode(MOTIF_UAS), rc_codes(encode(MOTIF_UAS))

    for idx, row in enumerate(df.itertuples()):
        chrom = row.chrom
        c0 = int(row.centre)
        cseq = dm6[chrom]
        clen = len(cseq)
        reg_start = max(0, c0 - 5000)
        reg_end = min(clen, c0 + 5000)
        reg_starts[idx] = reg_start
        reg_ends[idx] = reg_end

        centres = np.arange(reg_start - 800, reg_end + 801, 100, dtype=np.int64)
        centres = centres[(centres - INPUT_BP // 2 >= 0) & (centres + INPUT_BP // 2 <= clen)]
        log(f"  [{idx+1:2d}/{n}] {row.id:15s} ({row.nearest_gene_name}) | {chrom}:{reg_start:,}-{reg_end:,} | {len(centres)} windows...")

        buf_lo = int(centres.min()) - INPUT_BP // 2
        buf_hi = int(centres.max()) + INPUT_BP // 2
        wt_buf = encode(cseq[buf_lo:buf_hi])

        def windows_from_buf(buf: np.ndarray) -> np.ndarray:
            return np.stack(
                [buf[(int(w) - INPUT_BP // 2 - buf_lo) : (int(w) + INPUT_BP // 2 - buf_lo)] for w in centres]
            )

        obs_a_win = extract_obs_windows(bw_atac, chrom, centres, 512, 16)
        obs_h_win = extract_obs_windows(bw_h3, chrom, centres, 1536, 64)

        model = models[row.fold]
        wt_codes = windows_from_buf(wt_buf)
        wt_a_win, wt_h_win = predict_regressor_codes(model, wt_codes, device, batch_size=64)

        def eval_motif_tiled(mp: np.ndarray, mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mlen = len(mp)
            ed0 = c0 - mlen // 2
            ed1 = ed0 + mlen
            ov_idx = np.flatnonzero(((centres + INPUT_BP // 2) > ed0) & ((centres - INPUT_BP // 2) < ed1))

            buf_p = wt_buf.copy()
            buf_p[ed0 - buf_lo : ed1 - buf_lo] = mp
            buf_m = wt_buf.copy()
            buf_m[ed0 - buf_lo : ed1 - buf_lo] = mm

            ap, hp = predict_regressor_codes(model, windows_from_buf(buf_p)[ov_idx], device, batch_size=64)
            am, hm = predict_regressor_codes(model, windows_from_buf(buf_m)[ov_idx], device, batch_size=64)

            out_a = wt_a_win.copy()
            out_h = wt_h_win.copy()
            out_a[ov_idx] = 0.5 * (ap + am)
            out_h[ov_idx] = 0.5 * (hp + hm)
            return out_a, out_h

        ga_a_win, ga_h_win = eval_motif_tiled(ga_p, ga_m)
        uas_a_win, uas_h_win = eval_motif_tiled(uas_p, uas_m)

        for name, win_v, tbp, bbp in (
            ("obs_atac", obs_a_win, 512, 16),
            ("wt_atac", wt_a_win, 512, 16),
            ("ga_atac", ga_a_win, 512, 16),
            ("uas_atac", uas_a_win, 512, 16),
            ("obs_h3", obs_h_win, 1536, 64),
            ("wt_h3", wt_h_win, 1536, 64),
            ("ga_h3", ga_h_win, 1536, 64),
            ("uas_h3", uas_h_win, 1536, 64),
        ):
            binned, cov = overlap_average_tracks(centres, win_v, tbp, bbp, reg_start, reg_end, display_bin_bp=10)
            arrs[name][idx] = binned
            if tbp == 512:
                assert cov >= 5, f"ATAC coverage {cov} < 5 at {row.id}"
                min_cov_atac.append(cov)
            else:
                assert cov >= 15, f"H3K27ac coverage {cov} < 15 at {row.id}"
                min_cov_h3.append(cov)

    for bw in list(bw_atac.values()) + list(bw_h3.values()):
        bw.close()

    cache_path = delta_dir / "browser_tracks_dual_top12.npz"
    np.savez_compressed(
        cache_path,
        ids=np.asarray(df["id"].tolist()),
        chroms=np.asarray(df["chrom"].tolist()),
        centres=df["centre"].to_numpy(dtype=np.int64),
        reg_starts=reg_starts,
        reg_ends=reg_ends,
        display_bin_bp=np.asarray(10),
        min_cov_atac=np.asarray(min(min_cov_atac)),
        min_cov_h3=np.asarray(min(min_cov_h3)),
        **arrs,
    )
    log(f"Cached {cache_path} (min overlap coverage: ATAC={min(min_cov_atac)}x, H3K27ac={min(min_cov_h3)}x).")
    return cache_path


def _pick_non_overlapping_labels(tf_list: list[dict], max_labels: int = 4) -> list[dict]:
    """Select unlocked flanking TF labels inside [-290, +290] that stay legible."""
    in_win = [
        t for t in tf_list
        if (-285 <= int(t["offset_bp"]) <= 285) and (float(t["delta_ig_h3"]) > 0.005) and (float(t["ig_h3_ga"]) > 0.0)
    ]
    in_win.sort(key=lambda t: (float(t["delta_ig_h3"]), float(t["ig_h3_ga"])), reverse=True)
    picked: list[dict] = []
    for t in in_win:
        # Enforce at least 48 bp spacing from previously kept labels so text stays readable
        if all(abs(int(t["offset_bp"]) - int(k["offset_bp"])) >= 48 for k in picked):
            picked.append(t)
        if len(picked) >= max_labels:
            break
    return picked


def render_pdf(root: Path, mod_dir: Path, delta_dir: Path, cache_path: Path) -> Path:
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    df = select_top12(pd.read_csv(delta_dir / "dual_proto_enhancers.tsv.gz", sep="\t"))
    th = json.loads((mod_dir / "thresholds_moderate_v2.json").read_text())["contexts"]
    dual_summary = json.loads((delta_dir / "dual_summary.json").read_text())
    attr_json = json.loads((delta_dir / "dual_attribution_top12.json").read_text())
    attr_npz = np.load(delta_dir / "dual_attribution_top12.npz")

    npz = np.load(cache_path)
    npz_ids = list(npz["ids"])
    attr_ids = list(attr_npz["ids"])
    assert list(df["id"]) == attr_ids, "ID ordering mismatch between top-12 dataframe and attribution npz"

    min_cov_a = int(npz["min_cov_atac"])
    min_cov_h = int(npz["min_cov_h3"])
    attr_by_id = {d["id"]: d for d in attr_json["loci"]}
    tfs_by_id = attr_json["per_locus_top_unlocked_tfs"]

    dhs_raw = read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed")
    windows = [
        (r.chrom, int(npz["reg_starts"][npz_ids.index(r.id)]), int(npz["reg_ends"][npz_ids.index(r.id)]))
        for r in df.itertuples()
    ]
    log("Loading GTF RefSeq transcripts for top 12 dual proto-enhancer windows...")
    gtf_by_win = load_gtf_for_windows(atlas / "reference/dm6.ncbiRefSeq.gtf.gz", windows)

    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    q50 = np.array([th[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)
    pdf_path = delta_dir / "proto_enhancers_v2_dual_ga_browser.pdf"

    n = len(df)
    syn_stat = attr_json["cohort_flanking_synergy"]
    brk = dual_summary["passing_breakdown"]

    log(f"Rendering {n + 1}-page Dual ATAC+H3K27ac browser + IG PDF -> {pdf_path}...")
    with PdfPages(pdf_path) as pdf:
        # ---- Page 1: Overview & Table ----
        fig = plt.figure(figsize=(14.5, 9.2), facecolor="white")
        ax0 = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax0.axis("off")

        ax0.text(
            0.0, 0.975,
            "Model v2 Dual (ATAC + H3K27ac) Counterfactual (GA)8.5 Proto-Enhancers",
            fontsize=19.5, fontweight="bold", color=CHARCOAL, va="top",
        )
        ax0.text(
            0.0, 0.930,
            f"{brk['n_passing']} Strict Dual Hits from 10,810 Honest WT-Closed Pioneer-Free Windows (Top {n} Shown with Base-Resolution H3K27ac IG)",
            fontsize=11.8, color=SLATE, va="top",
        )

        methods_txt = (
            "DUAL ATAC + H3K27ac COUNTERFACTUAL SELECTION & INTEGRATED GRADIENTS SUMMARY\n"
            f"• Same-Context Dual Activation ({brk['n_passing']}/300 shortlisted): Honest closed WT (p<q25 all 8 ctx, ATAC_c<2.0, H3_mean<2.0, 0 DHS, 2 kb pioneer/Clamp/GAGAG-free)\n"
            f"  gains BOTH ATAC (med dATAC_c=+{brk['median_dual_delta_atac_ga']:.2f}) AND H3K27ac (med dH3_mean=+{brk['median_dual_delta_h3_mean_ga']:.2f}, "
            f"dH3_peak=+{brk['median_dual_delta_h3_peak_ga']:.2f}) vs flat controls (+UAS med dH3={brk['median_dual_delta_h3_mean_uas']:+.2f}).\n"
            f"• 48-Step Gauss-Legendre IG (240/240 refs pass={attr_json['completeness_summary']['all_refs_pass']}, 0 JASPAR pioneer leaks): Across top 12 dual loci, flanking\n"
            f"  non-pioneer DNA carries med ΔIG_H3=+{syn_stat['median_h3_flank_synergy_delta']:.3f} ({100*syn_stat['median_h3_flank_fraction']:.1f}% of central-1kb H3 gain) vs +{syn_stat['median_h3_motif_ig_ga']:.3f} inside (GA)8.5.\n"
            f"• Identical 100 bp Tiled Signal Processing: Observed (background_tmm.bw) and Predicted (WT, +(GA)8.5, +UAS strand-avg) use min {min_cov_a}x ATAC / {min_cov_h}x H3 overlap/bp."
        )
        ax0.add_patch(
            patches.FancyBboxPatch((0.0, 0.72), 1.0, 0.185, boxstyle="round,pad=0.012",
                                   facecolor=CREAM, edgecolor=LGRAY, linewidth=1.0)
        )
        ax0.text(0.015, 0.892, methods_txt, fontsize=8.3, color=CHARCOAL, va="top", linespacing=1.40)

        col_labels = [
            "Page", "Locus (dm6)", "Gene (TSS)", "Dual Ctx",
            "Breadth\nWT->+GA->+UAS", "Dual dATACc\n(+GA / +UAS)", "Dual dH3m\n(+GA / +UAS)",
            "H3 Flank Syn\n(WT -> +GA)", "Top Unlocked Flank TFs",
        ]
        tbl_rows, row_colors = [], []
        for i, r in enumerate(df.itertuples()):
            ad = attr_by_id[r.id]
            d_ctxs = ",".join(ad["dual_contexts"])
            tfs = _pick_non_overlapping_labels(tfs_by_id.get(r.id, []), max_labels=3)
            tf_str = ", ".join(f"{t['tf']}({t['delta_ig_h3']:+.2f})" for t in tfs[:2]) if tfs else "—"
            uas_da = float(getattr(r, f"uas_atac_center_{r.best_dual_ctx}") - getattr(r, f"wt_atac_center_{r.best_dual_ctx}"))
            tbl_rows.append([
                f"p. {i+2}" + (" *" if r.is_featured else ""),
                r.id,
                f"{r.nearest_gene_name}\n({int(r.tss_distance_bp):,} bp)",
                d_ctxs,
                f"{r.wt_breadth:.2f} -> {r.ga_breadth:.2f} -> {r.uas_breadth:.2f}",
                f"+{r.dual_delta_atac_ga:.2f} / {uas_da:+.2f}",
                f"+{r.dual_delta_h3_mean_ga:.2f} / {r.dual_delta_h3_mean_uas:+.2f}",
                f"{ad['h3_flank_ig_wt']:+.2f} -> {ad['h3_flank_ig_ga']:+.2f}",
                tf_str,
            ])
            row_colors.append(["#F5ECE6"] * len(col_labels) if r.is_featured else ["white"] * len(col_labels))

        col_widths = [0.055, 0.112, 0.105, 0.068, 0.148, 0.115, 0.115, 0.125, 0.157]
        tbl = ax0.table(
            cellText=tbl_rows, colLabels=col_labels, cellColours=row_colors,
            colColours=[CHARCOAL] * len(col_labels), colWidths=col_widths,
            loc="center", cellLoc="center", bbox=[0.0, 0.055, 1.0, 0.635],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.3)
        for (ri, ci), cell in tbl.get_celld().items():
            cell.set_edgecolor(LGRAY)
            cell.set_linewidth(0.6)
            if ri == 0:
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            else:
                cell.get_text().set_color(CHARCOAL)
                if ci in (1, 2):
                    cell.get_text().set_fontweight("bold")

        ax0.text(
            0.0, 0.015,
            "* Featured 0.5-10 kb matched open TSS  |  Generated by build_dual_browser_pdf_v2.py  |  Palette: charcoal / rust / sage / ochre / slate",
            fontsize=8.0, color=SLATE,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Pages 2..N+1 ----
        sp_map = {"simulans": "sim", "persimilis": "per", "virilis": "vir", "pseudoobscura": "pse"}
        ig_x = np.arange(-300, 301)  # 601 bp centered at 1024 -> indices [724:1325]

        for i, r in enumerate(df.itertuples()):
            cid = r.id
            nidx = npz_ids.index(cid)
            ad = attr_by_id[cid]
            chrom = str(r.chrom)
            c0 = int(r.centre)
            ws, we = int(npz["reg_starts"][nidx]), int(npz["reg_ends"][nidx])
            x_bp = ws + np.arange(1000) * 10 + 5

            dual_ctxs = ad["dual_contexts"]
            act_mask = np.array([c in dual_ctxs for c in CONTEXTS], dtype=bool)
            ctx_desc = ",".join(dual_ctxs)
            q50_mask = np.array([getattr(r, f"ga_p_{c}") >= th[c]["q50_active"] for c in CONTEXTS], dtype=bool)

            obs_a = npz["obs_atac"][nidx][:, act_mask].mean(axis=1)
            wt_a = npz["wt_atac"][nidx][:, act_mask].mean(axis=1)
            ga_a = npz["ga_atac"][nidx][:, act_mask].mean(axis=1)
            uas_a = npz["uas_atac"][nidx][:, act_mask].mean(axis=1)

            obs_h = npz["obs_h3"][nidx][:, act_mask].mean(axis=1)
            wt_h = npz["wt_h3"][nidx][:, act_mask].mean(axis=1)
            ga_h = npz["ga_h3"][nidx][:, act_mask].mean(axis=1)
            uas_h = npz["uas_h3"][nidx][:, act_mask].mean(axis=1)

            ymax_atac = max(3.5, 1.12 * float(max(obs_a.max(), wt_a.max(), ga_a.max(), uas_a.max())))
            ymax_h3 = max(3.0, 1.12 * float(max(obs_h.max(), wt_h.max(), ga_h.max(), uas_h.max())))

            fig = plt.figure(figsize=(14.5, 9.2), facecolor="white")
            gs_main = fig.add_gridspec(1, 2, width_ratios=[2.08, 1.04], left=0.055, right=0.975,
                                       top=0.885, bottom=0.065, wspace=0.17)
            gs_left = gs_main[0, 0].subgridspec(6, 1, height_ratios=[0.78, 0.34, 1.0, 1.0, 1.0, 1.0], hspace=0.22)
            gs_right = gs_main[0, 1].subgridspec(3, 1, height_ratios=[0.95, 1.25, 1.0], hspace=0.38)

            tier_tag = "FEATURED DUAL + MATCHED TSS" if r.is_featured else "STRICT DUAL ATAC+H3K27ac"
            fig.text(
                0.055, 0.96,
                f"[{i+1}/{n}]  {cid}   |   Nearest gene: {r.nearest_gene_name} ({int(r.tss_distance_bp):,} bp away, strand {r.nearest_strand})",
                fontsize=13.5, fontweight="bold", color=CHARCOAL, va="top",
            )
            fig.text(
                0.055, 0.928,
                f"Region {chrom}:{ws:,}-{we:,} (10 kb)   |   Fold: {r.fold}   |   Dual ctx: {ctx_desc} (best={r.best_dual_ctx}, post-GA >=q50: {int(r.ga_n_ctx_ge_q50)}/8)   |   "
                f"Matched open TSS: {int(r.matched_tss_contexts_ga)} (total {int(r.tss_open_contexts)}/8)   |   Repeat 1kb: {100*r.repeat_frac_1kb:.1f}%",
                fontsize=8.4, color=SLATE, va="top",
            )
            fig.text(
                0.975, 0.96, f"Page {i+2}  •  {tier_tag}",
                fontsize=9.0, fontweight="bold", color=RUST if r.is_featured else SLATE, ha="right", va="top",
            )

            # Track 1: GTF
            ax_gtf = fig.add_subplot(gs_left[0, 0])
            ax_gtf.axvspan(c0 - 500, c0 + 500, color=BAND_TINT, alpha=0.85, zorder=0)
            ax_gtf.axvline(c0, color=RUST, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
            draw_gtf_track(ax_gtf, gtf_by_win.get(f"{chrom}:{ws}-{we}", []), ws, we, str(r.nearest_gene_name))
            ax_gtf.set_title("1. RefSeq Genes (dm6.ncbiRefSeq.gtf) — proto-enhancer 1 kb window shaded, centre dashed",
                             fontsize=8.4, fontweight="bold", color=CHARCOAL, loc="left", pad=3)

            # Track 2: Master DHS
            ax_dhs = fig.add_subplot(gs_left[1, 0], sharex=ax_gtf)
            ax_dhs.axvspan(c0 - 500, c0 + 500, color=BAND_TINT, alpha=0.85, zorder=0)
            ax_dhs.axvline(c0, color=RUST, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
            ax_dhs.spines["top"].set_visible(False)
            ax_dhs.spines["right"].set_visible(False)
            ax_dhs.spines["left"].set_visible(False)
            ax_dhs.spines["bottom"].set_color(SLATE)
            ax_dhs.set_yticks([])
            ax_dhs.set_ylim(0, 1)
            ax_dhs.tick_params(axis="x", labelbottom=False, length=2, color=SLATE)
            chrom_dhs = [iv for iv in dhs_raw.get(chrom, []) if iv[1] >= ws and iv[0] <= we]
            for ds, de in chrom_dhs:
                x0, x1 = max(ws, ds), min(we, de)
                ax_dhs.add_patch(
                    patches.Rectangle((x0, 0.20), max(15, x1 - x0), 0.60,
                                      facecolor=CHARCOAL, edgecolor=CHARCOAL, linewidth=0.4, zorder=3)
                )
            ax_dhs.set_title(f"2. Master DHS Atlas — {len(chrom_dhs)} DHSs in 10 kb (0 overlapping proto-enhancer)",
                             fontsize=8.4, fontweight="bold", color=CHARCOAL, loc="left", pad=2)

            def format_sig(ax: plt.Axes, ymax: float, ylabel: str, title: str, show_x: bool = False) -> None:
                ax.axvspan(c0 - 500, c0 + 500, color=BAND_TINT, alpha=0.75, zorder=0)
                ax.axvline(c0, color=RUST, linestyle="--", linewidth=0.8, alpha=0.55, zorder=1)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color(SLATE)
                ax.spines["bottom"].set_color(SLATE)
                ax.set_ylim(0, ymax)
                ax.set_ylabel(ylabel, fontsize=8.0, color=CHARCOAL)
                ax.tick_params(colors=CHARCOAL, labelsize=7.8)
                ax.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
                ax.set_axisbelow(True)
                ax.set_title(title, fontsize=8.4, fontweight="bold", color=CHARCOAL, loc="left", pad=2)
                if not show_x:
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ticks = np.linspace(ws, we, 6, dtype=int)
                    ax.set_xticks(ticks)
                    ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=8.0)
                    ax.set_xlabel(f"{chrom} position (bp)", fontsize=8.8, color=CHARCOAL)

            # Track 3: ATAC Obs vs WT
            ax_a1 = fig.add_subplot(gs_left[2, 0], sharex=ax_gtf)
            format_sig(ax_a1, ymax_atac, "ATAC",
                       f"3. ATAC — Observed (real) vs Predicted WT (mean over dual ctx: {ctx_desc}; 100 bp overlap avg)")
            ax_a1.fill_between(x_bp, 0, obs_a, color=SLATE, alpha=0.32, label="Observed (real)")
            ax_a1.plot(x_bp, obs_a, color=SLATE, linewidth=0.9, alpha=0.85)
            ax_a1.plot(x_bp, wt_a, color=CHARCOAL, linewidth=1.45, label="Predicted WT (OOF)")
            ax_a1.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=2)

            # Track 4: ATAC Post-Insertion
            ax_a2 = fig.add_subplot(gs_left[3, 0], sharex=ax_gtf)
            format_sig(ax_a2, ymax_atac, "ATAC",
                       "4. ATAC — Predicted After Insertion: WT vs +(GA)8.5 vs +UAS control (same y-axis)")
            ax_a2.plot(x_bp, wt_a, color=CHARCOAL, linestyle="--", linewidth=1.1, alpha=0.8, label="WT")
            ax_a2.plot(x_bp, uas_a, color=OCHRE, linewidth=1.25, alpha=0.9, label="+UAS")
            ax_a2.fill_between(x_bp, wt_a, ga_a, where=ga_a >= wt_a, color=RUST, alpha=0.16)
            ax_a2.plot(x_bp, ga_a, color=RUST, linewidth=1.55, label="+(GA)8.5")
            ax_a2.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=3)

            # Track 5: H3K27ac Obs vs WT
            ax_h1 = fig.add_subplot(gs_left[4, 0], sharex=ax_gtf)
            format_sig(ax_h1, ymax_h3, "H3K27ac",
                       f"5. H3K27ac — Observed (real) vs Predicted WT (mean over dual ctx: {ctx_desc}; 100 bp overlap avg)")
            ax_h1.fill_between(x_bp, 0, obs_h, color=SLATE, alpha=0.32, label="Observed (real)")
            ax_h1.plot(x_bp, obs_h, color=SLATE, linewidth=0.9, alpha=0.85)
            ax_h1.plot(x_bp, wt_h, color=CHARCOAL, linewidth=1.45, label="Predicted WT (OOF)")
            ax_h1.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=2)

            # Track 6: H3K27ac Post-Insertion
            ax_h2 = fig.add_subplot(gs_left[5, 0], sharex=ax_gtf)
            format_sig(ax_h2, ymax_h3, "H3K27ac",
                       "6. H3K27ac — Predicted After Insertion: WT vs +(GA)8.5 vs +UAS control (same y-axis)",
                       show_x=True)
            ax_h2.plot(x_bp, wt_h, color=CHARCOAL, linestyle="--", linewidth=1.1, alpha=0.8, label="WT")
            ax_h2.plot(x_bp, uas_h, color=OCHRE, linewidth=1.25, alpha=0.9, label="+UAS")
            ax_h2.fill_between(x_bp, wt_h, ga_h, where=ga_h >= wt_h, color=SAGE, alpha=0.22)
            ax_h2.plot(x_bp, ga_h, color=SAGE, linewidth=1.65, label="+(GA)8.5")
            ax_h2.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=3)

            # ---- Right 1: Classifier Probability Before & After ----
            ax_r1 = fig.add_subplot(gs_right[0, 0])
            ax_r1.spines["top"].set_visible(False)
            ax_r1.spines["right"].set_visible(False)
            ax_r1.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r1.set_axisbelow(True)
            xc = np.arange(len(CONTEXTS))
            bw = 0.25
            p_wt = np.array([getattr(r, f"wt_p_{c}") for c in CONTEXTS])
            p_ga = np.array([getattr(r, f"ga_p_{c}") for c in CONTEXTS])
            p_uas = np.array([getattr(r, f"uas_p_{c}") for c in CONTEXTS])
            ax_r1.bar(xc - bw, p_wt, width=bw * 0.92, color=SLATE, edgecolor=CHARCOAL, linewidth=0.4, label=f"WT ({r.wt_breadth:.2f})")
            ax_r1.bar(xc, p_ga, width=bw * 0.92, color=RUST, edgecolor=CHARCOAL, linewidth=0.4, label=f"+GA ({r.ga_breadth:.2f})")
            ax_r1.bar(xc + bw, p_uas, width=bw * 0.92, color=OCHRE, edgecolor=CHARCOAL, linewidth=0.4, label=f"+UAS ({r.uas_breadth:.2f})")
            for j in range(len(CONTEXTS)):
                ax_r1.plot([j - 0.40, j + 0.40], [q25[j], q25[j]], color=CHARCOAL, linestyle=":", linewidth=0.9)
                ax_r1.plot([j - 0.40, j + 0.40], [q50[j], q50[j]], color=CHARCOAL, linestyle="-", linewidth=0.9)
            ax_r1.set_ylim(0, 1.22)
            ax_r1.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax_r1.set_xticks(xc)
            lbls = []
            for c, m in zip(CONTEXTS, q50_mask):
                if c in dual_ctxs:
                    lbls.append(f"[{c}]")
                elif m:
                    lbls.append(f"{c}*")
                else:
                    lbls.append(c)
            ax_r1.set_xticklabels(lbls, fontsize=7.6, color=CHARCOAL)
            ax_r1.set_ylabel("Calibrated p_c", fontsize=8.0, color=CHARCOAL)
            ax_r1.tick_params(labelsize=7.5)
            ax_r1.set_title("Classifier Score ([ctx] = dual ATAC+H3, dotted q25, solid q50)", fontsize=8.2, fontweight="bold", color=CHARCOAL, loc="left")
            ax_r1.legend(frameon=False, fontsize=7.0, loc="upper right", ncol=3)

            # ---- Right 2: H3K27ac Integrated Gradients (+-300 bp) ----
            ax_r2 = fig.add_subplot(gs_right[1, 0])
            ax_r2.spines["top"].set_visible(False)
            ax_r2.spines["right"].set_visible(False)
            ax_r2.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r2.set_axisbelow(True)

            ig_w = attr_npz["ig_h3_wt"][i, 724:1325]
            ig_g = attr_npz["ig_h3_ga"][i, 724:1325]
            ax_r2.axvspan(-8.5, 8.5, color=BAND_TINT, alpha=0.9, zorder=0)
            ax_r2.axvline(-8.5, color=RUST, linestyle=":", linewidth=0.75, alpha=0.8)
            ax_r2.axvline(8.5, color=RUST, linestyle=":", linewidth=0.75, alpha=0.8)
            ax_r2.axhline(0.0, color=CHARCOAL, linewidth=0.65, alpha=0.7)

            ax_r2.plot(ig_x, ig_w, color=SLATE, linewidth=0.85, alpha=0.85, label="WT IG(H3)")
            pos_g = np.maximum(ig_g, 0.0)
            neg_g = np.minimum(ig_g, 0.0)
            ax_r2.fill_between(ig_x, 0.0, pos_g, color=SAGE, alpha=0.35)
            ax_r2.plot(ig_x, ig_g, color=SAGE, linewidth=1.05, label="+(GA)8.5 IG(H3)")
            ax_r2.fill_between(ig_x, 0.0, neg_g, color=OCHRE, alpha=0.22)

            ymin_ig = float(min(ig_w.min(), ig_g.min(), -0.005)) * 1.32
            ymax_raw = float(max(ig_w.max(), ig_g.max(), 0.02))
            ymax_ig = ymax_raw * 1.50
            ax_r2.set_xlim(-300, 300)
            ax_r2.set_ylim(ymin_ig, ymax_ig)

            # Label top unlocked flanking TFs with clean vertical tier staggering & edge-safe alignment
            picked_tfs = _pick_non_overlapping_labels(tfs_by_id.get(cid, []), max_labels=4)
            tiers = [0.96, 0.81, 0.96, 0.81]
            for ti, tfrec in enumerate(sorted(picked_tfs, key=lambda x: int(x["offset_bp"]))):
                off = int(tfrec["offset_bp"])
                s_rel = int(tfrec["start_2kb"]) - INPUT_BP // 2
                e_rel = int(tfrec["end_2kb"]) - INPUT_BP // 2
                ax_r2.axvspan(s_rel, e_rel, color=RUST, alpha=0.14, zorder=1)
                idx_s = max(0, s_rel + 300)
                idx_e = min(len(ig_g), e_rel + 300)
                local_pk = float(ig_g[idx_s:idx_e].max()) if idx_e > idx_s else 0.0
                y_txt = ymin_ig + tiers[ti % len(tiers)] * (ymax_ig - ymin_ig)
                if off <= -200:
                    ha, tx = "left", max(-292, off)
                elif off >= 200:
                    ha, tx = "right", min(292, off)
                else:
                    ha, tx = "center", off
                ax_r2.annotate(
                    f"{tfrec['tf']} ({tfrec['delta_ig_h3']:+.2f})",
                    xy=(off, max(0.0, local_pk)),
                    xytext=(tx, y_txt),
                    ha=ha, va="top",
                    fontsize=6.8, fontweight="bold", color=RUST,
                    arrowprops=dict(arrowstyle="-", color=RUST, linewidth=0.65, shrinkA=0, shrinkB=2),
                    clip_on=True,
                )

            ax_r2.set_xlabel("Offset from (GA)8.5 centre (bp)", fontsize=7.8, color=CHARCOAL)
            ax_r2.set_ylabel("H3K27ac IG", fontsize=8.0, color=CHARCOAL)
            ax_r2.tick_params(labelsize=7.5)
            ax_r2.set_title(
                f"H3K27ac Integrated Gradients (±300 bp) | Flank: {ad['h3_flank_ig_wt']:+.2f}->{ad['h3_flank_ig_ga']:+.2f}",
                fontsize=8.2, fontweight="bold", color=CHARCOAL, loc="left",
            )
            ax_r2.legend(frameon=False, fontsize=6.9, loc="lower right", ncol=2)

            # ---- Right 3: Zoomed +-500 bp H3K27ac Core ----
            ax_r3 = fig.add_subplot(gs_right[2, 0])
            ax_r3.spines["top"].set_visible(False)
            ax_r3.spines["right"].set_visible(False)
            ax_r3.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r3.set_axisbelow(True)
            zmask = np.abs(x_bp - c0) <= 550
            zx = x_bp[zmask] - c0
            ax_r3.fill_between(zx, 0, obs_h[zmask], color=SLATE, alpha=0.25, label="Obs")
            ax_r3.plot(zx, wt_h[zmask], color=CHARCOAL, linewidth=1.25, label="WT")
            ax_r3.plot(zx, uas_h[zmask], color=OCHRE, linewidth=1.25, label="+UAS")
            ax_r3.fill_between(zx, wt_h[zmask], ga_h[zmask], where=ga_h[zmask] >= wt_h[zmask], color=SAGE, alpha=0.18)
            ax_r3.plot(zx, ga_h[zmask], color=SAGE, linewidth=1.65, label="+(GA)8.5")
            ax_r3.axvline(0, color=RUST, linestyle=":", linewidth=0.8)
            ax_r3.set_xlim(-500, 500)
            ax_r3.set_ylim(0, max(3.0, 1.24 * float(max(obs_h[zmask].max(), wt_h[zmask].max(), ga_h[zmask].max(), uas_h[zmask].max()))))
            ax_r3.set_xlabel("Offset from centre (bp)", fontsize=7.8, color=CHARCOAL)
            ax_r3.set_ylabel("H3K27ac", fontsize=8.0, color=CHARCOAL)
            ax_r3.tick_params(labelsize=7.5)
            ax_r3.set_title(
                f"Zoomed ±500 bp Core H3K27ac (dH3m={r.dual_delta_h3_mean_ga:+.2f}, pk={r.dual_delta_h3_peak_ga:+.2f})",
                fontsize=8.2, fontweight="bold", color=CHARCOAL, loc="left",
            )
            ax_r3.legend(frameon=False, fontsize=6.9, loc="upper right", ncol=2)

            og = ",".join(sp_map[x] for x in str(getattr(r, "orthologs_with_gaga", "")).split(",") if x and x != "nan") or "none"
            o5 = ",".join(sp_map[x] for x in str(getattr(r, "orthologs_with_gagag_5bp", "")).split(",") if x and x != "nan") or "none"
            fig.text(
                0.055, 0.015,
                f"In-vivo max: ATAC={r.obs_atac_max_any:.2f}, H3K27ac={r.obs_h3_max_any:.2f}   |   "
                f"Dual ctx ({r.best_dual_ctx}): dATACc=+{r.dual_delta_atac_ga:.2f}, dH3_mean=+{r.dual_delta_h3_mean_ga:.2f} (UAS {r.dual_delta_h3_mean_uas:+.2f})   |   "
                f"H3 IG motif={ad['h3_ig_motif_ga']:+.2f}, flank syn={ad['h3_flank_synergy_delta']:+.2f}   |   Ortholog GAGA: {og} (5bp: {o5})",
                fontsize=7.5, color=SLATE,
            )

            pdf.savefig(fig)
            plt.close(fig)

    log(f"Finished writing {pdf_path} ({pdf_path.stat().st_size:,} bytes).")
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/Users/i_laiker/Downloads/model_pleiotropy"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    mod_dir = args.root / "repo/analysis/proto_enhancers_v2/moderate"
    delta_dir = args.root / "repo/analysis/proto_enhancers_v2/delta_screen"
    cache_path = delta_dir / "browser_tracks_dual_top12.npz"

    if not args.plot_only:
        if args.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is False")
        device = torch.device(args.device)
        cache_path = compute_tiled_tracks(args.root, delta_dir, device)
    if not args.compute_only:
        render_pdf(args.root, mod_dir, delta_dir, cache_path)


if __name__ == "__main__":
    main()
