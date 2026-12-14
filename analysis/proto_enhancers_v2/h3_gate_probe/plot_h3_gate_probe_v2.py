"""Plot the 4-panel summary of the Model v2 `h3_from_atac` Open-Gate Probe,
WT H3K27ac IG Predictor Benchmark, and Multi-Pioneer Validation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHARCOAL = "#222222"
RUST = "#B84A39"
OCHRE = "#C68B2C"
SAGE = "#3E6B5C"
SLATE = "#6E6A63"
LGRAY = "#D5D2CD"
CREAM = "#F8F6F2"


def main() -> None:
    out_dir = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/proto_enhancers_v2/h3_gate_probe")
    delta_dir = out_dir.parent / "delta_screen"

    og_all = pd.read_csv(out_dir / "open_gate_all_10810.tsv.gz", sep="\t")
    bench = pd.read_csv(out_dir / "benchmark_multi_pioneer.tsv.gz", sep="\t")
    dual18 = pd.read_csv(delta_dir / "dual_proto_enhancers.tsv.gz", sep="\t")
    delta85 = pd.read_csv(delta_dir / "delta_proto_enhancers.tsv.gz", sep="\t")
    gate_sum = json.loads((out_dir / "gate_probe_summary.json").read_text())
    ig_sum = json.loads((out_dir / "wt_h3_ig_summary.json").read_text())

    dual_ids = set(dual18["id"])
    atac_only_ids = set(delta85["id"]) - dual_ids

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.075, wspace=0.22, hspace=0.32)

    fig.text(
        0.065, 0.965,
        "Model v2 Cross-Attention Gate (h3_from_atac) & Pre-Insertion Predictors of De Novo H3K27ac",
        fontsize=15.0, fontweight="bold", color=CHARCOAL, va="top",
    )
    fig.text(
        0.065, 0.935,
        "10,810 Honest WT-Closed Pioneer-Free Windows  |  Stratified 120-Locus IG Benchmark (360/360 Refs Pass)  |  3 Pioneer Families vs UAS",
        fontsize=9.6, color=SLATE, va="top",
    )

    # ---- Panel A: All 10,810 Windows Open-Gate vs Sequence +(GA)8.5 dH3 ----
    ax = axes[0, 0]
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    m_ao = og_all["id"].isin(atac_only_ids)
    m_d18 = og_all["id"].isin(dual_ids)
    m_bg = ~(m_ao | m_d18)

    ax.scatter(
        og_all.loc[m_bg, "d_h3_approx"],
        og_all.loc[m_bg, "open_gate_max_delta"],
        s=6, color=SLATE, alpha=0.20, edgecolors="none", rasterized=True,
        label=f"Honest closed pool (n={int(m_bg.sum()):,})",
    )
    ax.scatter(
        og_all.loc[m_ao, "d_h3_approx"],
        og_all.loc[m_ao, "open_gate_max_delta"],
        s=22, color=OCHRE, alpha=0.88, edgecolors=CHARCOAL, linewidths=0.35,
        label=f"ATAC-only delta (n={int(m_ao.sum())})",
    )
    ax.scatter(
        og_all.loc[m_d18, "d_h3_approx"],
        og_all.loc[m_d18, "open_gate_max_delta"],
        s=44, color=SAGE, alpha=0.95, edgecolors=CHARCOAL, linewidths=0.55, zorder=5,
        label=f"Strict Dual 18 (n={int(m_d18.sum())})",
    )
    cg_med = gate_sum["all_10810_probe"]["closed_gate_median"]
    og_med = gate_sum["all_10810_probe"]["open_gate_median"]
    ax.axhline(cg_med, color=CHARCOAL, linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(2.1, cg_med + 0.14, f"Closed-ATAC gate ctrl med = {cg_med:+.2f}", ha="left", fontsize=7.6, color=CHARCOAL)

    sp_r = gate_sum["all_10810_probe"]["corr_vs_ga_dh3_all_10810"]["spearman_r"]
    sp_p = gate_sum["all_10810_probe"]["corr_vs_ga_dh3_all_10810"]["p_value"]
    cm = gate_sum["all_10810_probe"]["cohort_medians"]
    txt_a = (
        f"Open-ATAC gate unlocks H3 broadly:\n"
        f"  Open med = +{og_med:.2f} (p99 = +{gate_sum['all_10810_probe']['open_gate_p99']:.2f})\n"
        f"  Corr vs +(GA)8.5 dH3: r = {sp_r:+.3f} (p = {sp_p:.2f})\n"
        f"  Dual18 ({cm['dual18']['median']:.2f}) > NonResp ({cm['non_responder']['median']:.2f}, p={cm['mwu_dual_vs_non_resp_p']:.2e})"
    )
    ax.text(
        0.025, 0.15, txt_a, transform=ax.transAxes, fontsize=7.6, color=CHARCOAL, va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CREAM, edgecolor=LGRAY, linewidth=0.8),
    )
    ax.set_ylim(-0.35, 6.55)
    ax.set_xlabel("Sequence-space +(GA)8.5 max ΔH3K27ac (d_h3_approx)", fontsize=8.8, color=CHARCOAL)
    ax.set_ylabel("Latent h3_from_atac Open-Gate ΔH3K27ac", fontsize=8.8, color=CHARCOAL)
    ax.set_title("A. Latent Cross-Attention Gate Across 10,810 Closed Windows", fontsize=10.2, fontweight="bold", color=CHARCOAL, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=1)

    # ---- Panel B: Head-to-Head Pre-Insertion Predictors (Spearman r) ----
    ax = axes[0, 1]
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color=CHARCOAL, linewidth=0.8)

    preds = [
        ("motif_enh_score_pos", "Enhancer Non-Pioneer Motifs", SLATE),
        ("wt_ig_h3_sum", "WT IG(H3) Signed Sum", OCHRE),
        ("wt_ig_h3_pos_mass", "WT IG(H3) Pos Mass", SAGE),
        ("wt_ig_h3_motif_pos_sum", "WT IG(H3) ∩ Motifs", "#7A5248"),
        ("open_gate_max_delta", "Open-Gate ΔH3 Probe", RUST),
    ]
    tgts = [
        ("d_h3_ogctx_GA8_5", "+(GA)8.5"),
        ("d_h3_ogctx_grh", "+grh"),
        ("d_h3_ogctx_Zelda2x", "+2xZelda"),
        ("d_h3_max_any_pioneer", "Max Any\nPioneer"),
        ("d_h3_ogctx_UAS", "+UAS\n(ctrl)"),
    ]
    x = np.arange(len(tgts))
    w = 0.155
    offsets = (np.arange(len(preds)) - (len(preds) - 1) / 2.0) * w
    for k, (pkey, plbl, pcol) in enumerate(preds):
        vals = [ig_sum["stratified_all"][pkey][tkey]["spearman_r"] for tkey, _ in tgts]
        pvals = [ig_sum["stratified_all"][pkey][tkey]["p_value"] for tkey, _ in tgts]
        ax.bar(x + offsets[k], vals, width=w * 0.9, color=pcol, edgecolor=CHARCOAL, linewidth=0.4, label=plbl)
        for bi, (val, pv) in enumerate(zip(vals, pvals)):
            if pv < 0.01 and abs(val) >= 0.20:
                ax.text(
                    x[bi] + offsets[k], val + (0.012 if val >= 0 else -0.015),
                    "**", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=7.5, fontweight="bold", color=CHARCOAL,
                )

    rand_m_r = ig_sum["rand_stratum_only"]["wt_ig_h3_motif_pos_sum"]["d_h3_max_any_pioneer"]["spearman_r"]
    rand_m_auc = ig_sum["rand_stratum_only"]["wt_ig_h3_motif_pos_sum"]["d_h3_max_any_pioneer"]["auroc_ge_045"]
    ax.text(
        0.985, 0.03,
        f"Unbiased Random Closed (n=44):\n"
        f"  WT IG(H3) ∩ Motifs -> Max Any Pioneer:\n"
        f"  r = {rand_m_r:+.3f} (p=0.040), AUROC = {rand_m_auc:.3f}\n"
        f"  (vs Motif score alone: r = +0.148, AUROC = 0.566)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=CREAM, edgecolor=LGRAY, linewidth=0.8),
    )
    ax.set_ylim(-0.42, 0.56)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tgts], fontsize=8.3, color=CHARCOAL)
    ax.set_ylabel("Spearman r vs Sequence ΔH3K27ac", fontsize=8.8, color=CHARCOAL)
    ax.set_title("B. Pre-Insertion Predictor Benchmark (Stratified 120 Loci; ** p<0.01)", fontsize=10.2, fontweight="bold", color=CHARCOAL, loc="left")
    ax.legend(frameon=False, fontsize=7.1, loc="upper right", ncol=2)

    # ---- Panel C: Top 50 Open-Gate Primed vs Random 200 Closed Across Pioneer Families ----
    ax = axes[1, 0]
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    v_order = [("GA8_5", "+(GA)8.5"), ("grh", "+grh"), ("Zelda2x", "+2xZelda"), ("Zelda", "+Zelda"), ("UAS", "+UAS ctrl")]
    xv = np.arange(len(v_order))
    bw = 0.34
    pvr = gate_sum["benchmark"]["top50_opengate_vs_rand200"]
    top_pct = [100.0 * pvr[v]["frac_top50_ge_045"] for v, _ in v_order]
    rnd_pct = [100.0 * pvr[v]["frac_rand200_ge_045"] for v, _ in v_order]

    ax.bar(xv - bw / 2, top_pct, width=bw * 0.92, color=SAGE, edgecolor=CHARCOAL, linewidth=0.5, label="Top 50 Open-Gate Primed")
    ax.bar(xv + bw / 2, rnd_pct, width=bw * 0.92, color=SLATE, edgecolor=CHARCOAL, linewidth=0.5, label="Random 200 Honest Closed")

    for i, (vkey, _) in enumerate(v_order):
        st = pvr[vkey]
        pv = st["mwu_p_value"]
        p_txt = f"p={pv:.1e}" if pv < 0.01 else f"p={pv:.2f}"
        top_y = max(top_pct[i], rnd_pct[i])
        ax.text(i - bw / 2, top_pct[i] + 0.6, f"{top_pct[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CHARCOAL)
        ax.text(i + bw / 2, rnd_pct[i] + 0.6, f"{rnd_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=SLATE)
        ax.text(i, top_y + 2.8, f"med {st['top50_og_median']:+.2f} vs {st['rand200_median']:+.2f}\n({p_txt})",
                ha="center", va="bottom", fontsize=7.0, color=RUST if pv < 0.01 else SLATE, fontweight="bold" if pv < 0.01 else "normal")

    ax.set_ylim(0, 35.5)
    ax.set_xticks(xv)
    ax.set_xticklabels([lbl for _, lbl in v_order], fontsize=8.5, color=CHARCOAL)
    ax.set_ylabel("% Loci Activated (ΔH3K27ac >= 0.45)", fontsize=8.8, color=CHARCOAL)
    ax.set_title("C. Multi-Pioneer Opening: Top 50 Open-Gate vs Random Closed", fontsize=10.2, fontweight="bold", color=CHARCOAL, loc="left")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # ---- Panel D: Cross-Pioneer Concordance (GA8_5 vs max(grh, 2xZelda)) ----
    ax = axes[1, 1]
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color=LGRAY, linestyle=":", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)

    best_other_max = np.maximum(bench["d_h3_max_grh"], bench["d_h3_max_Zelda2x"])
    bench = bench.assign(best_other_max=best_other_max)
    sub_r = bench[bench["in_rand200"] & ~bench["in_dual18"] & ~bench["in_top50_opengate"]]
    sub_og = bench[bench["in_top50_opengate"] & ~bench["in_dual18"]]
    sub_d = bench[bench["in_dual18"]]

    ax.scatter(sub_r["d_h3_max_GA8_5"], sub_r["best_other_max"], s=20, color=SLATE, alpha=0.55, label="Random 200 Closed")
    ax.scatter(sub_og["d_h3_max_GA8_5"], sub_og["best_other_max"], s=36, color=RUST, alpha=0.85, edgecolors=CHARCOAL, linewidths=0.45, label="Top 50 Open-Gate Primed")
    ax.scatter(sub_d["d_h3_max_GA8_5"], sub_d["best_other_max"], s=52, color=SAGE, alpha=0.95, edgecolors=CHARCOAL, linewidths=0.6, zorder=5, label="Strict Dual 18 Hits")

    ax.axvline(0.45, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(0.45, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.7)

    # Annotate top pioneer-agnostic examples cleanly with well-spaced offsets
    top_exs = [
        ("chr2R:23823724", "chr2R:23823724", (-48, 12)),
        ("chr2L:9347324", "chr2L:9347324", (-16, 12)),
        ("chr3R:19948424", "CG4783", (-18, 12)),
        ("chrX:16079624", "chrX:16079624", (-52, -16)),
        ("chr2R:11123224", "CR46420", (-12, -16)),
        ("chr3R:15183724", "Mf", (-24, 12)),
        ("chrX:20387624", "chrX:20387624", (10, 6)),
    ]
    by_id = bench.set_index("id")
    for lid, lbl, dxy in top_exs:
        if lid in by_id.index:
            rr = by_id.loc[lid]
            ax.annotate(
                lbl,
                xy=(float(rr["d_h3_max_GA8_5"]), float(rr["best_other_max"])),
                xytext=dxy, textcoords="offset points",
                fontsize=7.3, fontweight="bold", color=CHARCOAL,
                arrowprops=dict(arrowstyle="-", color=SLATE, linewidth=0.6),
            )

    n_ag = gate_sum["benchmark"]["n_pioneer_agnostic_h3"]
    ax.text(
        0.98, 0.97,
        f"Pioneer-agnostic quadrant:\n{n_ag} loci (GA>=0.45 &\n grh/2xZelda>=0.45, UAS<0.25)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=CREAM, edgecolor=LGRAY, linewidth=0.8),
    )
    ax.set_xlim(-0.08, 1.88)
    ax.set_xlabel("+(GA)8.5 max ΔH3K27ac", fontsize=8.8, color=CHARCOAL)
    ax.set_ylabel("max(+grh, +2xZelda) ΔH3K27ac", fontsize=8.8, color=CHARCOAL)
    ax.set_title("D. Pioneer-Agnostic De Novo H3K27ac Responders", fontsize=10.2, fontweight="bold", color=CHARCOAL, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    png_path = out_dir / "h3_gate_probe_summary.png"
    pdf_path = out_dir / "h3_gate_probe_summary.pdf"
    fig.savefig(png_path, dpi=220)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Wrote {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
