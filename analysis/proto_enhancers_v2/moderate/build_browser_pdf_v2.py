"""Build a synchronized 12-page genome browser PDF atlas for the 11 strict
2,048 bp Model v2 Moderate Closed-Tier proto-enhancers.

Guarantees identical 100 bp-step overlapping-window signal processing for BOTH:
  - Observed ATAC (32 x 16 bp bins over 512 bp) & H3K27ac (24 x 64 bp bins over 1,536 bp)
    extracted from atlas `normalized_mean_bigwig/*.background_tmm.bw`
  - Predicted ATAC & H3K27ac (WT, +(GA)8.5, and +Grh) from each locus's strictly
    held-out 4-fold `conditioned_cnn` regressor (fwd/RC strand-averaged).

Usage:
  python build_browser_pdf_v2.py                 # compute tracks + render PDF
  python build_browser_pdf_v2.py --compute-only  # only compute & cache .npz
  python build_browser_pdf_v2.py --plot-only     # render PDF from cached .npz
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import re
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig
import torch

from enhancer_pleiotropy_model.constants import ATAC_BINS, CONTEXTS, H3K27AC_BINS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, read_fasta
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import predict_regressor_codes

# Palette (strictly non-blue)
CHARCOAL = "#222222"
RUST = "#B84A39"
OCHRE = "#C68B2C"
SAGE = "#3E6B5C"
SLATE = "#6E6A63"
PLUM = "#7B4B6A"
LGRAY = "#D5D2CD"
CREAM = "#F8F6F2"
BAND_TINT = "#EFE7D6"

MOTIF_GA = "GAGAGAGAGAGAGAGAG"  # 17 bp
MOTIF_GRH = "AAACCAGTTT"        # 10 bp
RE_GENE_NAME = re.compile(r'gene_name "([^"]+)"')
RE_TX_ID = re.compile(r'transcript_id "([^"]+)"')
RE_GENE_ID = re.compile(r'gene_id "([^"]+)"')


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode(seq: str) -> np.ndarray:
    arr = LOOKUP[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    return np.where(arr > 3, 0, arr).astype(np.uint8)


def rc_codes(codes: np.ndarray) -> np.ndarray:
    return (3 - codes[::-1]).astype(np.uint8)


def order_candidates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_featured"] = (
        df["tss_in_05_10kb"]
        & (df["matched_tss_contexts"] >= 1)
        & (df["repeat_frac_1kb"] < 0.20)
    )
    df = df.sort_values(
        ["is_featured", "predicted_breadth"], ascending=[False, False]
    ).reset_index(drop=True)
    return df


def extract_obs_windows(
    bw_handles: dict[str, pyBigWig.pyBigWig],
    chrom: str,
    centres: np.ndarray,
    target_bp: int,
    bin_bp: int,
) -> np.ndarray:
    """Identical per-window cumulative-sum 16-bp / 64-bp bin-mean extraction as profiles.py."""
    half = target_bp // 2
    n_bins = target_bp // bin_bp
    starts = centres - half
    lo = int(starts.min())
    hi = int(starts.max()) + target_bp
    out = np.empty((len(centres), n_bins, len(CONTEXTS)), dtype=np.float32)

    for j, c in enumerate(CONTEXTS):
        bw = bw_handles[c]
        size = bw.chroms(chrom)
        if size is None or lo < 0 or hi > size:
            raise ValueError(f"{chrom}:{lo}-{hi} out of bounds for bigWig {c}")
        vals = np.asarray(bw.values(chrom, lo, hi, numpy=True), dtype=np.float64)
        vals = np.nan_to_num(vals, nan=0.0)
        cum = np.empty(len(vals) + 1, dtype=np.float64)
        cum[0] = 0.0
        np.cumsum(vals, out=cum[1:])
        rel = starts - lo
        for b in range(n_bins):
            left = rel + b * bin_bp
            out[:, b, j] = ((cum[left + bin_bp] - cum[left]) / bin_bp).astype(np.float32)
    return out


def overlap_average_tracks(
    centres: np.ndarray,
    win_vals: np.ndarray,
    target_bp: int,
    bin_bp: int,
    reg_start: int,
    reg_end: int,
    display_bin_bp: int = 10,
) -> tuple[np.ndarray, int]:
    """Accumulate and average overlapping window bin values onto [reg_start, reg_end), then bin cleanly."""
    L = reg_end - reg_start
    acc = np.zeros((L, win_vals.shape[2]), dtype=np.float64)
    cnt = np.zeros(L, dtype=np.int32)
    half = target_bp // 2
    n_bins = target_bp // bin_bp
    for i, w in enumerate(centres):
        w0 = int(w) - half
        for b in range(n_bins):
            b0 = max(reg_start, w0 + b * bin_bp) - reg_start
            b1 = min(reg_end, w0 + (b + 1) * bin_bp) - reg_start
            if b1 > b0:
                acc[b0:b1] += win_vals[i, b]
                cnt[b0:b1] += 1
    min_cov = int(cnt.min())
    avg = acc / np.maximum(cnt[:, None], 1)
    trim = (L // display_bin_bp) * display_bin_bp
    binned = avg[:trim].reshape(trim // display_bin_bp, display_bin_bp, win_vals.shape[2]).mean(axis=1)
    return binned.astype(np.float32), min_cov


def compute_tiled_tracks(root: Path, mod_dir: Path) -> Path:
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    bw_dir = atlas / "regulatory/normalized_mean_bigwig"
    repo = root / "repo"
    device = torch.device("cpu")

    df = order_candidates(pd.read_csv(mod_dir / "proto_enhancers_annotated.tsv.gz", sep="\t"))
    assert len(df) == 11, len(df)
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")

    log("Loading 4 held-out v2 fold conditioned_cnn regressors...")
    models = {}
    for fold in sorted(df["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.to(device).eval()

    bw_atac = {c: pyBigWig.open(str(bw_dir / f"{c}.atac.mean.background_tmm.bw")) for c in CONTEXTS}
    bw_h3 = {c: pyBigWig.open(str(bw_dir / f"{c}.h3k27ac.mean.background_tmm.bw")) for c in CONTEXTS}

    n = len(df)
    disp_bins = 1000  # 10,000 bp / 10 bp display bin
    arrs = {k: np.zeros((n, disp_bins, len(CONTEXTS)), dtype=np.float32)
            for k in ("obs_atac", "wt_atac", "ga_atac", "grh_atac", "obs_h3", "wt_h3", "ga_h3", "grh_h3")}
    reg_starts = np.zeros(n, dtype=np.int64)
    reg_ends = np.zeros(n, dtype=np.int64)
    min_cov_atac, min_cov_h3 = [], []

    motif_ga_p = encode(MOTIF_GA)
    motif_ga_m = rc_codes(motif_ga_p)
    motif_grh_p = encode(MOTIF_GRH)
    motif_grh_m = rc_codes(motif_grh_p)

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
        n_win = len(centres)

        log(f"  [{idx+1:2d}/11] {row.id:15s} ({row.nearest_gene_name:14s}) | {chrom}:{reg_start:,}-{reg_end:,} | {n_win} windows...")

        # Slice chromosome once for speed
        buf_lo = int(centres.min()) - INPUT_BP // 2
        buf_hi = int(centres.max()) + INPUT_BP // 2
        wt_buf = encode(cseq[buf_lo:buf_hi])

        def windows_from_buf(buf: np.ndarray) -> np.ndarray:
            return np.stack([buf[(int(w) - INPUT_BP // 2 - buf_lo):(int(w) + INPUT_BP // 2 - buf_lo)] for w in centres])

        # Observed ATAC & H3K27ac
        obs_a_win = extract_obs_windows(bw_atac, chrom, centres, 512, 16)
        obs_h_win = extract_obs_windows(bw_h3, chrom, centres, 1536, 64)

        # Predicted WT ATAC & H3K27ac
        model = models[row.fold]
        wt_codes = windows_from_buf(wt_buf)
        wt_a_win, wt_h_win = predict_regressor_codes(model, wt_codes, device, batch_size=32)

        def eval_motif_tiled(m_p: np.ndarray, m_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mlen = len(m_p)
            ed0 = c0 - mlen // 2
            ed1 = ed0 + mlen
            ov_mask = ((centres + INPUT_BP // 2) > ed0) & ((centres - INPUT_BP // 2) < ed1)
            ov_idx = np.flatnonzero(ov_mask)

            buf_p = wt_buf.copy()
            buf_p[ed0 - buf_lo:ed1 - buf_lo] = m_p
            buf_m = wt_buf.copy()
            buf_m[ed0 - buf_lo:ed1 - buf_lo] = m_m

            codes_p = windows_from_buf(buf_p)[ov_idx]
            codes_m = windows_from_buf(buf_m)[ov_idx]
            ap, hp = predict_regressor_codes(model, codes_p, device, batch_size=32)
            am, hm = predict_regressor_codes(model, codes_m, device, batch_size=32)

            out_a = wt_a_win.copy()
            out_h = wt_h_win.copy()
            out_a[ov_idx] = 0.5 * (ap + am)
            out_h[ov_idx] = 0.5 * (hp + hm)
            return out_a, out_h

        ga_a_win, ga_h_win = eval_motif_tiled(motif_ga_p, motif_ga_m)
        grh_a_win, grh_h_win = eval_motif_tiled(motif_grh_p, motif_grh_m)

        # Identical overlap-averaging across Observed, WT, +(GA)8.5, +Grh
        for name, win_v, tbp, bbp in (
            ("obs_atac", obs_a_win, 512, 16),
            ("wt_atac", wt_a_win, 512, 16),
            ("ga_atac", ga_a_win, 512, 16),
            ("grh_atac", grh_a_win, 512, 16),
            ("obs_h3", obs_h_win, 1536, 64),
            ("wt_h3", wt_h_win, 1536, 64),
            ("ga_h3", ga_h_win, 1536, 64),
            ("grh_h3", grh_h_win, 1536, 64),
        ):
            binned, cov = overlap_average_tracks(centres, win_v, tbp, bbp, reg_start, reg_end, display_bin_bp=10)
            arrs[name][idx] = binned
            if tbp == 512:
                assert cov >= 4, f"ATAC coverage too low ({cov}) at {row.id}"
                min_cov_atac.append(cov)
            else:
                assert cov >= 10, f"H3K27ac coverage too low ({cov}) at {row.id}"
                min_cov_h3.append(cov)

    for bw in list(bw_atac.values()) + list(bw_h3.values()):
        bw.close()

    cache_path = mod_dir / "browser_tracks_strict11_v2.npz"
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


def load_gtf_for_windows(gtf_path: Path, windows: list[tuple[str, int, int]]) -> dict[str, list[dict]]:
    """Parse dm6.ncbiRefSeq.gtf.gz once and keep longest canonical transcript per gene overlapping any window."""
    win_by_chrom = defaultdict(list)
    for c, s, e in windows:
        win_by_chrom[c].append((s, e))

    # Collect transcripts overlapping any target window
    tx_info: dict[tuple[str, str, str], dict] = {}
    with gzip.open(gtf_path, "rt") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feat, s_str, e_str, _, strand, _, attrs = parts
            if chrom not in win_by_chrom or feat not in ("transcript", "exon", "CDS"):
                continue
            s0 = int(s_str) - 1
            e0 = int(e_str)
            # Quick coordinate filter for transcripts / features near windows
            if not any(e0 >= ws - 250000 and s0 <= we + 250000 for ws, we in win_by_chrom[chrom]):
                continue
            m_tx = RE_TX_ID.search(attrs)
            if not m_tx:
                continue
            tx_id = m_tx.group(1)
            m_gn = RE_GENE_NAME.search(attrs) or RE_GENE_ID.search(attrs)
            gname = m_gn.group(1) if m_gn else tx_id
            key = (chrom, gname, tx_id)
            rec = tx_info.setdefault(key, {
                "chrom": chrom, "gene": gname, "tx_id": tx_id, "strand": strand,
                "start": 10**10, "end": -1, "exons": [], "cds": [],
            })
            if feat == "transcript":
                rec["start"] = min(rec["start"], s0)
                rec["end"] = max(rec["end"], e0)
            elif feat == "exon":
                rec["exons"].append((s0, e0))
                rec["start"] = min(rec["start"], s0)
                rec["end"] = max(rec["end"], e0)
            elif feat == "CDS":
                rec["cds"].append((s0, e0))

    # Pick longest transcript per gene per window
    per_win: dict[str, list[dict]] = defaultdict(list)
    for key, rec in tx_info.items():
        if rec["end"] <= rec["start"] or not rec["exons"]:
            rec["exons"] = [(rec["start"], rec["end"])]
        rec["span"] = rec["end"] - rec["start"]

    for idx, (chrom, ws, we) in enumerate(windows):
        best_per_gene: dict[str, dict] = {}
        for (_, gname, _), rec in tx_info.items():
            if rec["chrom"] != chrom:
                continue
            if rec["end"] < ws or rec["start"] > we:
                continue
            prev = best_per_gene.get(gname)
            if prev is None or rec["span"] > prev["span"]:
                best_per_gene[gname] = rec
        per_win[f"{chrom}:{ws}-{we}"] = sorted(best_per_gene.values(), key=lambda r: (r["start"], -r["span"]))
    return per_win


def draw_gtf_track(ax: plt.Axes, transcripts: list[dict], ws: int, we: int, nearest_gene: str) -> None:
    ax.set_xlim(ws, we)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(SLATE)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelbottom=False, length=2, color=SLATE)

    if not transcripts:
        ax.set_ylim(0, 1)
        ax.text(0.5, 0.5, f"No RefSeq transcript overlapping this 10 kb window (nearest TSS: {nearest_gene})",
                transform=ax.transAxes, ha="center", va="center", fontsize=8.0, color=SLATE, style="italic")
        return

    # Pack onto rows cleanly (leave horizontal padding for gene name labels)
    rows_end: list[int] = []
    placed = []
    pad = int(0.08 * (we - ws))
    for tx in transcripts:
        s_vis = max(ws, tx["start"])
        e_vis = min(we, tx["end"])
        row_idx = None
        for r_i, rend in enumerate(rows_end):
            if s_vis >= rend + pad:
                row_idx = r_i
                rows_end[r_i] = e_vis
                break
        if row_idx is None:
            row_idx = len(rows_end)
            rows_end.append(e_vis)
        placed.append((row_idx, tx))

    n_rows = max(1, len(rows_end))
    ax.set_ylim(-0.85, n_rows - 0.1)
    ax.invert_yaxis()

    for row_idx, tx in placed:
        is_near = tx["gene"] == nearest_gene
        col = RUST if is_near else CHARCOAL
        s_vis = max(ws, tx["start"])
        e_vis = min(we, tx["end"])
        # Intron line
        ax.plot([s_vis, e_vis], [row_idx, row_idx], color=col, linewidth=1.1, zorder=2)
        # Directional strand chevrons along intron
        n_chev = max(2, int((e_vis - s_vis) / 700))
        marker = ">" if tx["strand"] == "+" else "<"
        xs_c = np.linspace(s_vis + 150, e_vis - 150, n_chev) if (e_vis - s_vis) > 400 else [(s_vis + e_vis) / 2]
        ax.scatter(xs_c, [row_idx] * len(xs_c), marker=marker, s=11, color=col, linewidths=0.4, zorder=3)
        # Exons & CDS
        for es, ee in tx["exons"]:
            if ee < ws or es > we:
                continue
            x0, x1 = max(ws, es), min(we, ee)
            ax.add_patch(patches.Rectangle((x0, row_idx - 0.16), max(12, x1 - x0), 0.32,
                                           facecolor=col, edgecolor=col, linewidth=0.3, alpha=0.65, zorder=4))
        for cs, ce in tx["cds"]:
            if ce < ws or cs > we:
                continue
            x0, x1 = max(ws, cs), min(we, ce)
            ax.add_patch(patches.Rectangle((x0, row_idx - 0.25), max(12, x1 - x0), 0.50,
                                           facecolor=col, edgecolor=col, linewidth=0.4, zorder=5))
        # Label (clamp away from edges so names never clip)
        mid_x = 0.5 * (s_vis + e_vis)
        margin = 0.085 * (we - ws)
        if mid_x < ws + margin:
            lx, ha = max(ws + 40, s_vis), "left"
        elif mid_x > we - margin:
            lx, ha = min(we - 40, e_vis), "right"
        else:
            lx, ha = mid_x, "center"
        lbl = f"{tx['gene']} ({tx['strand']})"
        ax.text(lx, row_idx - 0.28, lbl, ha=ha, va="bottom", fontsize=7.5,
                fontweight="bold" if is_near else "normal", color=col, clip_on=True)


def render_pdf(root: Path, mod_dir: Path, cache_path: Path) -> Path:
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    df = order_candidates(pd.read_csv(mod_dir / "proto_enhancers_annotated.tsv.gz", sep="\t"))
    central = pd.read_csv(mod_dir / "mutagenesis_central_v2.tsv.gz", sep="\t")
    th = json.loads((mod_dir / "thresholds_moderate_v2.json").read_text())["contexts"]
    attr = json.loads((mod_dir / "attribution_strict11_v2.json").read_text())
    tfs_by_id = attr["per_locus_top_tfs"]

    npz = np.load(cache_path)
    npz_ids = list(npz["ids"])
    min_cov_a = int(npz["min_cov_atac"])
    min_cov_h = int(npz["min_cov_h3"])

    dhs_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed").items()}
    dhs_raw = read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed")

    windows = [(r.chrom, int(npz["reg_starts"][npz_ids.index(r.id)]), int(npz["reg_ends"][npz_ids.index(r.id)]))
               for r in df.itertuples()]
    log("Loading GTF RefSeq transcripts for the 11 windows...")
    gtf_by_win = load_gtf_for_windows(atlas / "reference/dm6.ncbiRefSeq.gtf.gz", windows)

    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    q50 = np.array([th[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)
    pdf_path = mod_dir / "proto_enhancers_v2_browser.pdf"

    def sub_row(cid: str, var: str):
        m = (central["id"] == cid) & (central["variant"] == var)
        return central[m].iloc[0]

    log(f"Rendering 12-page genome browser PDF -> {pdf_path}...")
    with PdfPages(pdf_path) as pdf:
        # ---- Page 1: Cover & Overview Table ----
        fig = plt.figure(figsize=(14.5, 9.2), facecolor="white")
        ax0 = fig.add_axes([0.04, 0.04, 0.92, 0.92])
        ax0.axis("off")

        ax0.text(0.0, 0.97, "Model v2 Moderate Closed-Tier Proto-Enhancers",
                 fontsize=20, fontweight="bold", color=CHARCOAL, va="top")
        ax0.text(0.0, 0.925, "Synchronized 10 kb Genome Browser & Pioneer-Motif Activation Atlas (11 Strict 2,048 bp Candidates)",
                 fontsize=12.5, color=SLATE, va="top")

        # Methods box
        methods_txt = (
            "IDENTICAL SIGNAL PROCESSING & METHODOLOGY SUMMARY\n"
            f"• Scoring & Calibration: Strictly out-of-fold 4-fold conditioned_cnn regressors + joint_cross_ctx_sat calibrators (2,048 bp input, fwd/RC averaged).\n"
            f"• Pioneer-Free Filter (2,048 bp, both strands): Closed outside all master DHSs, ATAC < 2.16 & H3K27ac < 2.66 in all 8 contexts; 0 Trl/grh/Clamp/vfl (p < 1e-4), 0 (GA)n >= 8 bp, 0 GAGAG/CTCTC.\n"
            f"• Identical 100 bp-Step Tiled Track Processing: Observed (atlas background_tmm.bw) and Predicted (WT, +(GA)8.5, +Grh) ATAC (32 x 16 bp) and H3K27ac (24 x 64 bp)\n"
            f"  profiles are extracted on the identical 100 bp-step sliding window grid across each 10 kb locus and overlap-averaged with the exact same accumulation kernel\n"
            f"  (minimum overlap coverage: {min_cov_a}x ATAC, {min_cov_h}x H3K27ac per bp; 10 bp display bins), plotted on locked y-axes across pre- and post-pioneer panels.\n"
            f"• Highlighted rows (pages 2-7): 6 context-matched open-TSS loci within 0.5-10 kb of TSS (< 20% softmasked repeats); remaining 5 loci on pages 8-12."
        )
        ax0.add_patch(patches.FancyBboxPatch((0.0, 0.72), 1.0, 0.175, boxstyle="round,pad=0.012",
                                             facecolor=CREAM, edgecolor=LGRAY, linewidth=1.0))
        ax0.text(0.015, 0.88, methods_txt, fontsize=8.8, color=CHARCOAL, va="top", linespacing=1.45)

        # Cohort table
        col_labels = ["Page", "Locus (dm6)", "Nearest Gene", "TSS Dist", "Act Ctx", "mTSS",
                      "WT Breadth", "+(GA)8.5 b", "+Grh b", "Ortholog GAGA / 5bp", "Featured Tier"]
        tbl_rows = []
        row_colors = []
        sp_map = {"simulans": "sim", "persimilis": "per", "virilis": "vir", "pseudoobscura": "pse"}
        for i, r in enumerate(df.itertuples()):
            r_wt = sub_row(r.id, "WT")
            r_ga = sub_row(r.id, "GA8_5")
            r_gr = sub_row(r.id, "grh")
            act = [c for c in CONTEXTS if getattr(r, f"p_{c}") >= th[c]["q25_active"]]
            og = ",".join(sp_map[x] for x in str(r.orthologs_with_gaga).split(",") if x and x != "nan") or "—"
            o5 = ",".join(sp_map[x] for x in str(r.orthologs_with_gagag_5bp).split(",") if x and x != "nan") or "—"
            tier = "0.5-10 kb matched TSS" if r.is_featured else ("<500 bp" if r.tss_distance_bp < 500 else ("TSS closed" if r.matched_tss_contexts == 0 else ">10 kb"))
            tbl_rows.append([
                f"p. {i+2}", r.id, str(r.nearest_gene_name), f"{int(r.tss_distance_bp):,} bp",
                f"{len(act)} ({','.join(act)})", f"{int(r.matched_tss_contexts)}",
                f"{r_wt['predicted_breadth']:.2f}",
                f"{r_ga['predicted_breadth']:.2f} ({r_ga['delta_breadth']:+.2f})",
                f"{r_gr['predicted_breadth']:.2f} ({r_gr['delta_breadth']:+.2f})",
                f"{og} / {o5}", tier,
            ])
            row_colors.append(["#F5ECE6"] * len(col_labels) if r.is_featured else ["white"] * len(col_labels))

        col_widths = [0.045, 0.115, 0.105, 0.075, 0.135, 0.045, 0.075, 0.105, 0.105, 0.095, 0.10]
        tbl = ax0.table(
            cellText=tbl_rows, colLabels=col_labels, cellColours=row_colors,
            colColours=[CHARCOAL] * len(col_labels), colWidths=col_widths,
            loc="center", cellLoc="center", bbox=[0.0, 0.06, 1.0, 0.62],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.6)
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

        ax0.text(0.0, 0.015, "Generated by build_browser_pdf_v2.py  |  Branch: model-v2  |  Palette: charcoal / rust / sage / ochre / slate",
                 fontsize=8.0, color=SLATE)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Pages 2-12: One Browser Page per Candidate ----
        for i, r in enumerate(df.itertuples()):
            cid = r.id
            nidx = npz_ids.index(cid)
            chrom = str(r.chrom)
            c0 = int(r.centre)
            ws = int(npz["reg_starts"][nidx])
            we = int(npz["reg_ends"][nidx])
            x_bp = ws + np.arange(1000) * 10 + 5

            act_mask = np.array([getattr(r, f"p_{c}") >= th[c]["q25_active"] for c in CONTEXTS], dtype=bool)
            act_ctxs = [c for c, m in zip(CONTEXTS, act_mask) if m]

            # Mean over active (>= q25) contexts using identically tiled 100bp-averaged arrays
            obs_a = npz["obs_atac"][nidx][:, act_mask].mean(axis=1)
            wt_a = npz["wt_atac"][nidx][:, act_mask].mean(axis=1)
            ga_a = npz["ga_atac"][nidx][:, act_mask].mean(axis=1)
            grh_a = npz["grh_atac"][nidx][:, act_mask].mean(axis=1)

            obs_h = npz["obs_h3"][nidx][:, act_mask].mean(axis=1)
            wt_h = npz["wt_h3"][nidx][:, act_mask].mean(axis=1)
            ga_h = npz["ga_h3"][nidx][:, act_mask].mean(axis=1)
            grh_h = npz["grh_h3"][nidx][:, act_mask].mean(axis=1)

            ymax_atac = max(3.5, 1.12 * float(max(obs_a.max(), wt_a.max(), ga_a.max(), grh_a.max())))
            ymax_h3 = max(3.5, 1.12 * float(max(obs_h.max(), wt_h.max(), ga_h.max(), grh_h.max())))

            fig = plt.figure(figsize=(14.5, 9.2), facecolor="white")
            # Outer layout: top header, left 6 tracks, right 3 panels
            gs_main = fig.add_gridspec(1, 2, width_ratios=[2.12, 1.0], left=0.055, right=0.975,
                                       top=0.885, bottom=0.065, wspace=0.17)
            gs_left = gs_main[0, 0].subgridspec(6, 1, height_ratios=[0.78, 0.34, 1.0, 1.0, 1.0, 1.0], hspace=0.22)
            gs_right = gs_main[0, 1].subgridspec(3, 1, height_ratios=[1.05, 1.0, 1.12], hspace=0.40)

            # Header banner
            tier_tag = "FEATURED 0.5-10 kb MATCHED TSS" if r.is_featured else "SECONDARY STRICT 2,048 bp"
            fig.text(0.055, 0.96, f"[{i+1}/11]  {cid}   |   Nearest gene: {r.nearest_gene_name} ({int(r.tss_distance_bp):,} bp away, strand {r.nearest_strand})",
                     fontsize=13.5, fontweight="bold", color=CHARCOAL, va="top")
            fig.text(
                0.055, 0.928,
                f"Region {chrom}:{ws:,}-{we:,} (10 kb)   |   Fold: {r.fold}   |   Active (>=q25): {','.join(act_ctxs)} ({len(act_ctxs)} ctx)   |   "
                f"Matched open TSS: {int(r.matched_tss_contexts)} (open total {int(r.tss_open_contexts)}/8)   |   Repeat 1kb/2kb: {100*r.repeat_frac_1kb:.1f}% / {100*r.repeat_frac_2kb:.1f}%",
                fontsize=8.7, color=SLATE, va="top",
            )
            fig.text(0.975, 0.96, f"Page {i+2}  •  {tier_tag}", fontsize=9.0, fontweight="bold",
                     color=RUST if r.is_featured else SLATE, ha="right", va="top")

            # Track 1: GTF Genes
            ax_gtf = fig.add_subplot(gs_left[0, 0])
            ax_gtf.axvspan(c0 - 500, c0 + 500, color=BAND_TINT, alpha=0.85, zorder=0)
            ax_gtf.axvline(c0, color=RUST, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
            txs = gtf_by_win.get(f"{chrom}:{ws}-{we}", [])
            draw_gtf_track(ax_gtf, txs, ws, we, str(r.nearest_gene_name))
            ax_gtf.set_title("1. RefSeq Genes (dm6.ncbiRefSeq.gtf) — proto-enhancer 1 kb window shaded, centre dashed",
                             fontsize=8.5, fontweight="bold", color=CHARCOAL, loc="left", pad=3)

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
                ax_dhs.add_patch(patches.Rectangle((x0, 0.20), max(15, x1 - x0), 0.60,
                                                   facecolor=CHARCOAL, edgecolor=CHARCOAL, linewidth=0.4, zorder=3))
            ax_dhs.set_title(f"2. Master DHS Atlas (known open chromatin peaks) — {len(chrom_dhs)} DHSs in 10 kb (0 overlapping proto-enhancer)",
                             fontsize=8.5, fontweight="bold", color=CHARCOAL, loc="left", pad=2)

            def format_signal_ax(ax: plt.Axes, ymax: float, ylabel: str, title: str, show_x: bool = False) -> None:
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
                ax.set_title(title, fontsize=8.5, fontweight="bold", color=CHARCOAL, loc="left", pad=2)
                if not show_x:
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ticks = np.linspace(ws, we, 6, dtype=int)
                    ax.set_xticks(ticks)
                    ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=8.0)
                    ax.set_xlabel(f"{chrom} position (bp)", fontsize=8.8, color=CHARCOAL)

            # Track 3: ATAC Obs vs WT
            ax_a1 = fig.add_subplot(gs_left[2, 0], sharex=ax_gtf)
            format_signal_ax(ax_a1, ymax_atac, "ATAC",
                             f"3. ATAC — Observed (real) vs Predicted WT (mean over active ctx: {','.join(act_ctxs)}; 100 bp overlap avg)")
            ax_a1.fill_between(x_bp, 0, obs_a, color=SLATE, alpha=0.32, label="Observed (real BigWig)")
            ax_a1.plot(x_bp, obs_a, color=SLATE, linewidth=0.9, alpha=0.85)
            ax_a1.plot(x_bp, wt_a, color=CHARCOAL, linewidth=1.45, label="Predicted WT (OOF)")
            ax_a1.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)

            # Track 4: ATAC Post-Pioneer
            ax_a2 = fig.add_subplot(gs_left[3, 0], sharex=ax_gtf)
            format_signal_ax(ax_a2, ymax_atac, "ATAC",
                             "4. ATAC — Predicted After Central Pioneer Motif Insertion (same y-axis & 100 bp overlap avg)")
            ax_a2.plot(x_bp, wt_a, color=CHARCOAL, linestyle="--", linewidth=1.1, alpha=0.8, label="Predicted WT")
            ax_a2.fill_between(x_bp, wt_a, ga_a, where=ga_a >= wt_a, color=RUST, alpha=0.14)
            ax_a2.plot(x_bp, ga_a, color=RUST, linewidth=1.45, label="+(GA)8.5")
            ax_a2.fill_between(x_bp, wt_a, grh_a, where=grh_a >= wt_a, color=SAGE, alpha=0.14)
            ax_a2.plot(x_bp, grh_a, color=SAGE, linewidth=1.45, label="+Grh")
            ax_a2.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=3)

            # Track 5: H3K27ac Obs vs WT
            ax_h1 = fig.add_subplot(gs_left[4, 0], sharex=ax_gtf)
            format_signal_ax(ax_h1, ymax_h3, "H3K27ac",
                             f"5. H3K27ac — Observed (real) vs Predicted WT (mean over active ctx; 100 bp overlap avg)")
            ax_h1.fill_between(x_bp, 0, obs_h, color=SLATE, alpha=0.32, label="Observed (real BigWig)")
            ax_h1.plot(x_bp, obs_h, color=SLATE, linewidth=0.9, alpha=0.85)
            ax_h1.plot(x_bp, wt_h, color=CHARCOAL, linewidth=1.45, label="Predicted WT (OOF)")
            ax_h1.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)

            # Track 6: H3K27ac Post-Pioneer
            ax_h2 = fig.add_subplot(gs_left[5, 0], sharex=ax_gtf)
            format_signal_ax(ax_h2, ymax_h3, "H3K27ac",
                             "6. H3K27ac — Predicted After Central Pioneer Motif Insertion (same y-axis & 100 bp overlap avg)",
                             show_x=True)
            ax_h2.plot(x_bp, wt_h, color=CHARCOAL, linestyle="--", linewidth=1.1, alpha=0.8, label="Predicted WT")
            ax_h2.fill_between(x_bp, wt_h, ga_h, where=ga_h >= wt_h, color=RUST, alpha=0.14)
            ax_h2.plot(x_bp, ga_h, color=RUST, linewidth=1.45, label="+(GA)8.5")
            ax_h2.fill_between(x_bp, wt_h, grh_h, where=grh_h >= wt_h, color=SAGE, alpha=0.14)
            ax_h2.plot(x_bp, grh_h, color=SAGE, linewidth=1.45, label="+Grh")
            ax_h2.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=3)

            # ---- Right Panel 1: Per-context Classifier Score Before & After ----
            ax_r1 = fig.add_subplot(gs_right[0, 0])
            ax_r1.spines["top"].set_visible(False)
            ax_r1.spines["right"].set_visible(False)
            ax_r1.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r1.set_axisbelow(True)
            r_wt = sub_row(cid, "WT")
            r_ga = sub_row(cid, "GA8_5")
            r_gr = sub_row(cid, "grh")
            xc = np.arange(len(CONTEXTS))
            bw = 0.25
            p_wt = np.array([r_wt[f"p_{c}"] for c in CONTEXTS])
            p_ga = np.array([r_ga[f"p_{c}"] for c in CONTEXTS])
            p_gr = np.array([r_gr[f"p_{c}"] for c in CONTEXTS])
            ax_r1.bar(xc - bw, p_wt, width=bw * 0.92, color=SLATE, edgecolor=CHARCOAL, linewidth=0.4, label=f"WT (b={r_wt['predicted_breadth']:.2f})")
            ax_r1.bar(xc, p_ga, width=bw * 0.92, color=RUST, edgecolor=CHARCOAL, linewidth=0.4, label=f"+(GA)8.5 ({r_ga['predicted_breadth']:.2f})")
            ax_r1.bar(xc + bw, p_gr, width=bw * 0.92, color=SAGE, edgecolor=CHARCOAL, linewidth=0.4, label=f"+Grh ({r_gr['predicted_breadth']:.2f})")
            for j in range(len(CONTEXTS)):
                ax_r1.plot([j - 0.40, j + 0.40], [q25[j], q25[j]], color=CHARCOAL, linestyle=":", linewidth=1.0)
                ax_r1.plot([j - 0.40, j + 0.40], [q50[j], q50[j]], color=CHARCOAL, linestyle="-", linewidth=1.0)
            ax_r1.set_ylim(0, 1.05)
            ax_r1.set_xticks(xc)
            ax_r1.set_xticklabels([f"{c}*" if m else c for c, m in zip(CONTEXTS, act_mask)], fontsize=8.0, color=CHARCOAL)
            ax_r1.set_ylabel("Calibrated p_c", fontsize=8.2, color=CHARCOAL)
            ax_r1.tick_params(labelsize=7.8)
            ax_r1.set_title("Classifier Score Before & After (ticks: dotted q25, solid q50)", fontsize=8.6, fontweight="bold", color=CHARCOAL, loc="left")
            ax_r1.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=1)

            # ---- Right Panel 2: All-variant Breadth Comparison ----
            ax_r2 = fig.add_subplot(gs_right[1, 0])
            ax_r2.spines["top"].set_visible(False)
            ax_r2.spines["right"].set_visible(False)
            ax_r2.grid(axis="x", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r2.set_axisbelow(True)
            v_order = ["WT", "GA8_5", "grh", "Clamp", "Trl_9bp", "Zelda", "UAS", "GA_blocked", "shuffled"]
            v_lbls = ["WT", "+(GA)8.5", "+Grh", "+Clamp", "+Trl 9bp", "+Zelda", "+UAS ctrl", "+G9A8 blk", "+Shuffled"]
            v_cols = [SLATE, RUST, SAGE, OCHRE, "#9E5B40", PLUM, LGRAY, "#8C877E", "#B8B4AE"]
            b_vals = [float(sub_row(cid, v)["predicted_breadth"]) for v in v_order]
            yv = np.arange(len(v_order))
            ax_r2.barh(yv, b_vals, height=0.68, color=v_cols, edgecolor=CHARCOAL, linewidth=0.4)
            ax_r2.invert_yaxis()
            ax_r2.set_yticks(yv)
            ax_r2.set_yticklabels(v_lbls, fontsize=7.6, color=CHARCOAL)
            xmax_b = max(4.0, max(b_vals) * 1.24)
            ax_r2.set_xlim(0, xmax_b)
            for yi, val in enumerate(b_vals):
                ax_r2.text(val + 0.08, yi, f"{val:.2f}", va="center", ha="left", fontsize=7.2, color=CHARCOAL)
            ax_r2.set_xlabel("Predicted breadth (sum p_c across 8 contexts)", fontsize=8.0, color=CHARCOAL)
            ax_r2.tick_params(labelsize=7.6)
            ax_r2.set_title("Classifier Breadth Across All Motifs & Controls", fontsize=8.6, fontweight="bold", color=CHARCOAL, loc="left")

            # ---- Right Panel 3: Zoomed +-500 bp ATAC + Attribution/Ortholog Box ----
            ax_r3 = fig.add_subplot(gs_right[2, 0])
            ax_r3.spines["top"].set_visible(False)
            ax_r3.spines["right"].set_visible(False)
            ax_r3.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
            ax_r3.set_axisbelow(True)
            zmask = np.abs(x_bp - c0) <= 550
            zx = x_bp[zmask] - c0
            ax_r3.fill_between(zx, 0, obs_a[zmask], color=SLATE, alpha=0.25, label="Obs")
            ax_r3.plot(zx, wt_a[zmask], color=CHARCOAL, linewidth=1.25, label="WT")
            ax_r3.plot(zx, ga_a[zmask], color=RUST, linewidth=1.45, label="+(GA)8.5")
            ax_r3.plot(zx, grh_a[zmask], color=SAGE, linewidth=1.45, label="+Grh")
            ax_r3.axvline(0, color=CHARCOAL, linestyle=":", linewidth=0.7)
            ax_r3.set_xlim(-500, 500)
            ax_r3.set_ylim(0, ymax_atac)
            ax_r3.set_xlabel("Offset from centre (bp)", fontsize=8.0, color=CHARCOAL)
            ax_r3.set_ylabel("ATAC (active ctx)", fontsize=8.0, color=CHARCOAL)
            ax_r3.tick_params(labelsize=7.6)
            ax_r3.set_title("Zoomed ±500 bp Proto-Enhancer Core (ATAC)", fontsize=8.6, fontweight="bold", color=CHARCOAL, loc="left")
            ax_r3.legend(frameon=False, fontsize=7.0, loc="upper right", ncol=2)

            # Bottom metadata line for this locus (top WT IG motifs + orthologs + observed maxima)
            top4_tfs = ", ".join(f"{m['tf']}({m['offset_bp']:+d}bp:{m['ig_sum']:+.2f})" for m in tfs_by_id.get(cid, [])[:4]) or "none"
            og = ",".join(sp_map[x] for x in str(r.orthologs_with_gaga).split(",") if x and x != "nan") or "none"
            o5 = ",".join(sp_map[x] for x in str(r.orthologs_with_gagag_5bp).split(",") if x and x != "nan") or "none"
            fig.text(
                0.055, 0.015,
                f"In-vivo max ATAC={r.atac_max_any:.2f}, H3K27ac={r.h3k27ac_max_any:.2f} (trained_neg={bool(r.trained_negative)})   |   "
                f"Top WT IG motifs: {top4_tfs}   |   Ortholog GAGA: {og} (5bp: {o5})",
                fontsize=7.6, color=SLATE,
            )

            pdf.savefig(fig)
            plt.close(fig)

    log(f"Finished writing {pdf_path} ({pdf_path.stat().st_size:,} bytes).")
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/Users/i_laiker/Downloads/model_pleiotropy"))
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    mod_dir = args.root / "repo/analysis/proto_enhancers_v2/moderate"
    cache_path = mod_dir / "browser_tracks_strict11_v2.npz"

    if not args.plot_only:
        cache_path = compute_tiled_tracks(args.root, mod_dir)
    if not args.compute_only:
        render_pdf(args.root, mod_dir, cache_path)


if __name__ == "__main__":
    main()
