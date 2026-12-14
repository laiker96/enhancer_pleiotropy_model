"""Generate publication-quality Step 2 figures (mutagenesis + attribution)
for the Model v2 Moderate-Prediction Closed-Tier proto-enhancer screen.
"""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enhancer_pleiotropy_model.constants import CONTEXTS

# Restrained scientific palette (no bright blue)
CHARCOAL = "#222222"
RUST = "#B84A39"
OCHRE = "#C68B2C"
SAGE = "#3E6B5C"
SLATE = "#6E6A63"
LGRAY = "#D5D2CD"
BG_CREAM = "#FAFAF8"

VARIANT_ORDER = ["GA8_5", "Trl_9bp", "Clamp", "grh", "Zelda", "UAS", "GA_blocked", "shuffled"]
VARIANT_LABELS = ["(GA)8.5", "Trl 9bp", "Clamp", "Grh", "Zelda", "UAS ctrl", "G9A8 blk", "Shuffled"]


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.tick_params(colors=CHARCOAL, labelsize=8.5)
    ax.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_mutagenesis_figure(mod_dir: Path) -> None:
    central = pd.read_csv(mod_dir / "mutagenesis_central_v2.tsv.gz", sep="\t")
    pos_df = pd.read_csv(mod_dir / "mutagenesis_positional_v2.tsv.gz", sep="\t")
    summary = json.loads((mod_dir / "mutagenesis_summary_v2.json").read_text())

    fig = plt.figure(figsize=(15.0, 9.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.25, 1.0], hspace=0.34, wspace=0.25)

    # Panel A (top-left): Central motif replacement delta_breadth
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a)
    x = np.arange(len(VARIANT_ORDER))
    w = 0.25
    cohorts = [
        ("strict_2kb", "Strict 2 kb (n=11)", RUST, central["is_strict_2kb"]),
        ("moderate_1kb", "Moderate 1 kb (n=44)", OCHRE, central["cohort"].isin(["strict_2kb", "moderate_1kb_only"])),
        ("matched_null_2kb", "Matched null 2 kb (n=44)", SLATE, central["cohort"] == "matched_null_2kb"),
    ]
    for k, (cname, label, col, mask) in enumerate(cohorts):
        meds, q25s, q75s = [], [], []
        sub = central[mask]
        for v in VARIANT_ORDER:
            vals = sub[sub["variant"] == v]["delta_breadth"].to_numpy()
            meds.append(np.median(vals))
            q25s.append(np.percentile(vals, 25))
            q75s.append(np.percentile(vals, 75))
        meds = np.asarray(meds)
        yerr = np.vstack([meds - np.asarray(q25s), np.asarray(q75s) - meds])
        xpos = x + (k - 1) * w
        ax_a.bar(xpos, meds, width=w * 0.92, color=col, alpha=0.88, edgecolor=CHARCOAL, linewidth=0.5, label=label)
        ax_a.errorbar(xpos, meds, yerr=yerr, fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=2.5)
    ax_a.axhline(0.0, color=CHARCOAL, linewidth=0.8)
    ax_a.axvline(4.5, color=SLATE, linestyle="--", linewidth=0.8, alpha=0.7)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(VARIANT_LABELS, rotation=20, ha="right")
    ax_a.set_ylabel("Median Δ predicted breadth (sum Δp)", fontsize=9.5, color=CHARCOAL)
    ax_a.set_title("A. Central pioneer-motif insertion (median & IQR)", fontsize=10.5, fontweight="bold", color=CHARCOAL, loc="left")
    ax_a.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel B (top-right): Central delta_atac_center comparison
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b)
    for k, (cname, label, col, mask) in enumerate(cohorts):
        meds, q25s, q75s = [], [], []
        sub = central[mask]
        for v in VARIANT_ORDER:
            vals = sub[sub["variant"] == v]["delta_atac_center"].to_numpy()
            meds.append(np.median(vals))
            q25s.append(np.percentile(vals, 25))
            q75s.append(np.percentile(vals, 75))
        meds = np.asarray(meds)
        yerr = np.vstack([meds - np.asarray(q25s), np.asarray(q75s) - meds])
        xpos = x + (k - 1) * w
        ax_b.bar(xpos, meds, width=w * 0.92, color=col, alpha=0.88, edgecolor=CHARCOAL, linewidth=0.5, label=label)
        ax_b.errorbar(xpos, meds, yerr=yerr, fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=2.5)
    ax_b.axhline(0.0, color=CHARCOAL, linewidth=0.8)
    ax_b.axvline(4.5, color=SLATE, linestyle="--", linewidth=0.8, alpha=0.7)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(VARIANT_LABELS, rotation=20, ha="right")
    ax_b.set_ylabel("Median Δ central ATAC (central 128 bp)", fontsize=9.5, color=CHARCOAL)
    ax_b.set_title("B. Central chromatin opening (predicted ΔATAC)", fontsize=10.5, fontweight="bold", color=CHARCOAL, loc="left")

    # Panel C (bottom-left): Positional scan (-500..+500 bp)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c)
    offsets = sorted(pos_df["offset"].unique())
    curves = [
        ("Strict 2 kb + (GA)8.5", pos_df["is_strict_2kb"] & (pos_df["variant"] == "GA8_5"), RUST, "-", "o"),
        ("Matched null 2 kb + (GA)8.5", (pos_df["cohort"] == "matched_null_2kb") & (pos_df["variant"] == "GA8_5"), OCHRE, "--", "s"),
        ("Strict 2 kb + UAS ctrl", pos_df["is_strict_2kb"] & (pos_df["variant"] == "UAS"), SLATE, "-", "^"),
        ("Matched null 2 kb + UAS ctrl", (pos_df["cohort"] == "matched_null_2kb") & (pos_df["variant"] == "UAS"), LGRAY, ":", "d"),
    ]
    for label, mask, col, ls, mk in curves:
        sub = pos_df[mask]
        meds = [sub[sub["offset"] == o]["delta_breadth"].median() for o in offsets]
        q25 = [sub[sub["offset"] == o]["delta_breadth"].quantile(0.25) for o in offsets]
        q75 = [sub[sub["offset"] == o]["delta_breadth"].quantile(0.75) for o in offsets]
        ax_c.fill_between(offsets, q25, q75, color=col, alpha=0.14)
        ax_c.plot(offsets, meds, color=col if col != LGRAY else CHARCOAL, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=label)
    ax_c.axhline(0.0, color=CHARCOAL, linewidth=0.8)
    ax_c.axvline(0.0, color=SLATE, linestyle=":", linewidth=0.8)
    ax_c.set_xticks(offsets)
    ax_c.set_xlabel("Insertion offset from window centre (bp)", fontsize=9.5, color=CHARCOAL)
    ax_c.set_ylabel("Median Δ predicted breadth", fontsize=9.5, color=CHARCOAL)
    ax_c.set_title("C. Positional dependence across 1 kb (-500 to +500 bp)", fontsize=10.5, fontweight="bold", color=CHARCOAL, loc="left")
    ax_c.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel D (bottom-right): Per-context mean delta_p heatmap (moderate_1kb, n=44)
    ax_d = fig.add_subplot(gs[1, 1])
    dp_mat = summary["context_specificity"]["moderate_1kb"]["mean_delta_p"]
    arr = np.array([[dp_mat[v][c] for c in CONTEXTS] for v in VARIANT_ORDER], dtype=np.float64)
    vmax = max(0.05, float(np.abs(arr).max()))
    cmap = LinearSegmentedColormap.from_list("sage_cream_rust", [SAGE, "#F7F5F2", RUST])
    im = ax_d.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax_d.set_xticks(np.arange(len(CONTEXTS)))
    ax_d.set_xticklabels(CONTEXTS, fontsize=8.5, color=CHARCOAL)
    ax_d.set_yticks(np.arange(len(VARIANT_ORDER)))
    ax_d.set_yticklabels(VARIANT_LABELS, fontsize=8.5, color=CHARCOAL)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt_col = "white" if abs(val) > 0.60 * vmax else CHARCOAL
            ax_d.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, color=txt_col)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.045, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Mean Δp (Moderate 1 kb, n=44)", fontsize=8.5, color=CHARCOAL)
    ax_d.set_title("D. Context-specific probability gains", fontsize=10.5, fontweight="bold", color=CHARCOAL, loc="left")

    fig.savefig(mod_dir / "fig_mutagenesis_v2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_attribution_figure(mod_dir: Path) -> None:
    df = pd.read_csv(mod_dir / "proto_enhancers_annotated.tsv.gz", sep="\t")
    attr_json = json.loads((mod_dir / "attribution_strict11_v2.json").read_text())
    npz = np.load(mod_dir / "attribution_strict11_v2.npz")

    ids_npz = list(npz["ids"])
    ig_wt = npz["ig_wt"]
    atac_wt = npz["atac_wt"]
    atac_ga = npz["atac_ga"]

    # Pick the 6 context-matched open-TSS 0.5-10 kb strict candidates (sorted by predicted_breadth)
    sel = df[df["tss_in_05_10kb"] & (df["matched_tss_contexts"] >= 1) & (df["repeat_frac_1kb"] < 0.20)].copy()
    sel = sel.sort_values("predicted_breadth", ascending=False).head(6)
    loci_by_id = {d["id"]: d for d in attr_json["loci"]}
    tfs_by_id = attr_json["per_locus_top_tfs"]

    nrows = len(sel)
    fig, axes = plt.subplots(nrows, 2, figsize=(14.5, 2.35 * nrows), facecolor="white",
                             gridspec_kw={"width_ratios": [1.0, 2.15], "hspace": 0.45, "wspace": 0.18})
    if nrows == 1:
        axes = axes[None, :]

    bin_x = np.arange(32) * 16 + 8 - 256  # 32 x 16 bp ATAC bins across central 512 bp (-256..+256)
    pos_x = np.arange(-300, 300)          # central 600 bp: indices 1024-300..1024+300

    for r_i, (_, row) in enumerate(sel.iterrows()):
        cid = row["id"]
        idx = ids_npz.index(cid)
        linfo = loci_by_id[cid]
        act_idxs = [CONTEXTS.index(c) for c in linfo["active_contexts"]]

        # Left column: 32-bin predicted ATAC profile (WT vs +GA8_5 averaged over active contexts)
        ax_l = axes[r_i, 0]
        style_ax(ax_l)
        wt_prof = atac_wt[idx][:, act_idxs].mean(axis=1)
        ga_prof = atac_ga[idx][:, act_idxs].mean(axis=1)
        ax_l.plot(bin_x, wt_prof, color=SLATE, linewidth=1.4, label="WT")
        ax_l.plot(bin_x, ga_prof, color=RUST, linewidth=1.7, label="+(GA)8.5")
        ax_l.fill_between(bin_x, wt_prof, ga_prof, where=ga_prof >= wt_prof, color=RUST, alpha=0.14)
        ax_l.axvline(0, color=CHARCOAL, linestyle=":", linewidth=0.7)
        ax_l.set_xlim(-256, 256)
        ax_l.set_ylabel("Pred. ATAC", fontsize=8, color=CHARCOAL)
        ax_l.set_title(
            f"{cid} ({row['nearest_gene_name']}, {int(row['tss_distance_bp'])} bp, b={row['predicted_breadth']:.2f})",
            fontsize=8.8, fontweight="bold", color=CHARCOAL, loc="left",
        )
        if r_i == 0:
            ax_l.legend(frameon=False, fontsize=7.5, loc="upper right")
        if r_i == nrows - 1:
            ax_l.set_xlabel("Position relative to centre (bp)", fontsize=8.5, color=CHARCOAL)

        # Right column: WT Integrated Gradients across -300..+300 bp + top JASPAR TF motifs
        ax_r = axes[r_i, 1]
        style_ax(ax_r)
        vals = ig_wt[idx][1024 - 300:1024 + 300]
        pos_mask = vals >= 0
        ax_r.vlines(pos_x[pos_mask], 0.0, vals[pos_mask], color=SAGE, linewidth=0.9, alpha=0.9)
        ax_r.vlines(pos_x[~pos_mask], vals[~pos_mask], 0.0, color=SLATE, linewidth=0.7, alpha=0.55)
        ax_r.axhline(0.0, color=CHARCOAL, linewidth=0.6)
        ax_r.axvline(0, color=OCHRE, linestyle="--", linewidth=0.8, alpha=0.7)

        ymax = max(float(vals.max()), 1e-4)
        ymin = min(float(vals.min()), -1e-5)
        span = ymax - ymin
        ax_r.set_ylim(ymin - 0.08 * span, ymax + 0.34 * span)
        ax_r.set_xlim(-300, 300)

        # Annotate top 4 positive JASPAR TF motifs inside [-285, +285]
        in_win = [m for m in tfs_by_id.get(cid, []) if -285 <= m["offset_bp"] <= 285]
        placed_x = []
        for m in in_win[:6]:
            ox = m["offset_bp"]
            # avoid horizontal overlap
            if any(abs(ox - px) < 52 for px in placed_x):
                continue
            placed_x.append(ox)
            local_max = float(vals[max(0, ox + 300 - 8):min(600, ox + 300 + 8)].max())
            ax_r.scatter([ox], [local_max + 0.03 * span], color=RUST, s=16, zorder=4)
            ax_r.text(ox, local_max + 0.07 * span, f"{m['tf']}\n({m['ig_sum']:+.3f})",
                      ha="center", va="bottom", fontsize=7.0, color=CHARCOAL,
                      bbox=dict(boxstyle="round,pad=0.15", facecolor=BG_CREAM, edgecolor=LGRAY, linewidth=0.6))
            if len(placed_x) >= 4:
                break

        ax_r.set_title(
            f"WT Integrated Gradients (active ctx: {','.join(linfo['active_contexts'])}, WT->GA centre ATAC: {linfo['wt_atac_center_active']:.2f}->{linfo['ga_atac_center_active']:.2f})",
            fontsize=8.5, color=CHARCOAL, loc="left",
        )
        if r_i == nrows - 1:
            ax_r.set_xlabel("WT sequence position relative to centre (bp)", fontsize=8.5, color=CHARCOAL)

    fig.savefig(mod_dir / "fig_attribution_v2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    mod_dir = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/proto_enhancers_v2/moderate")
    make_mutagenesis_figure(mod_dir)
    make_attribution_figure(mod_dir)
    print("Wrote fig_mutagenesis_v2.png and fig_attribution_v2.png")


if __name__ == "__main__":
    main()
