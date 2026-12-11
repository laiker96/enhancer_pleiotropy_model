"""Phase 2B (Benchmark 1): Evaluate Floc'hlay et al. (2021) F1 allelic imbalance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "/Users/i_laiker/Downloads/model_pleiotropy/repo/src")
from enhancer_pleiotropy_model.constants import CONTEXTS, CONTEXT_NAMES

BASE_DIR = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/variant_validation")
PROC_DIR = BASE_DIR / "processed"
RES_DIR = BASE_DIR / "results"
FIG_DIR = RES_DIR / "figures"

CTX_IDX = {c: i for i, c in enumerate(CONTEXTS)}
STAGES = ("24h", "68h", "1012h")
STAGE_LABELS = {"24h": "2–4 h (e5)", "68h": "6–8 h (mid)", "1012h": "10–12 h (e13)"}

# Zero-blue editorial palette
CHARCOAL = "#1F2428"
TERRACOTTA = "#C45A3B"
TEAL = "#2A7B76"
OCHRE = "#C8963E"
MUTED = "#6E7781"
SAND = "#E6E2DA"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": CHARCOAL,
    "axes.linewidth": 0.9,
    "axes.labelcolor": CHARCOAL,
    "xtick.color": CHARCOAL,
    "ytick.color": CHARCOAL,
    "text.color": CHARCOAL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})


def load_tsv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def boot_corr_ci(x: np.ndarray, y: np.ndarray, fn, n_boot: int = 1000, seed: int = 20260411) -> dict:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 5 or np.std(xv) == 0 or np.std(yv) == 0:
        return {"n": int(len(xv)), "est": 0.0, "pval": 1.0, "ci95": [0.0, 0.0]}
    stat, pval = fn(xv, yv)
    rng = np.random.default_rng(seed)
    n = len(xv)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val, _ = fn(xv[idx], yv[idx])
        boots[b] = val
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"n": int(n), "est": float(stat), "pval": float(pval), "ci95": [float(lo), float(hi)]}


def boot_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = 20260411) -> dict:
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    aucs = np.empty(n_boot, dtype=np.float64)
    aps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate((pi, ni))
        yt = np.concatenate((np.ones(len(pi)), np.zeros(len(ni))))
        ys = y_score[idx]
        aucs[b] = roc_auc_score(yt, ys)
        aps[b] = average_precision_score(yt, ys)
    return {
        "auroc": auroc,
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "auprc": auprc,
        "auprc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
    }


def sign_stats(pred: np.ndarray, obs: np.ndarray, min_abs_obs: float = 0.0) -> dict:
    m = np.isfinite(pred) & np.isfinite(obs) & (np.abs(obs) >= min_abs_obs) & (pred != 0) & (obs != 0)
    if m.sum() == 0:
        return {"n": 0, "acc": 0.0, "pval": 1.0}
    hits = int(np.sum((pred[m] > 0) == (obs[m] > 0)))
    n = int(m.sum())
    pval = float(binomtest(hits, n, 0.5, alternative="greater").pvalue)
    return {"n": n, "hits": hits, "acc": hits / n, "pval": pval}


def stage_matched_vec(mat: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Select e5 (24h), 0.5*(e5+e13) (68h), or e13 (1012h) from [N, 8] context deltas."""
    out = np.empty(len(times), dtype=np.float64)
    i5, i13 = CTX_IDX["e5"], CTX_IDX["e13"]
    for i, t in enumerate(times):
        if t == "24h":
            out[i] = mat[i, i5]
        elif t == "1012h":
            out[i] = mat[i, i13]
        else:
            out[i] = 0.5 * (mat[i, i5] + mat[i, i13])
    return out


def eval_assay(meta: list[dict], preds, assay: str) -> tuple[dict, dict]:
    mum_i = np.array([int(r["mum_seq_idx"]) for r in meta])
    dad_i = np.array([int(r["dad_seq_idx"]) for r in meta])
    times = np.array([r["time"] for r in meta])
    chroms = np.array([r["chrom"] for r in meta])
    folds = np.array([r["fold"] for r in meta])
    flocs = np.array([r["feature_loc"] for r in meta])
    n_snv = np.array([int(r["n_diff_snv_center"]) for r in meta])
    n_indel = np.array([int(r["n_diff_indel_center"]) for r in meta])
    tot_reads = np.array([int(r["tot_reads"]) for r in meta])
    padj = np.array([float(r["padj"]) for r in meta])
    abs_dev = np.array([float(r["obs_abs_dev"]) for r in meta])
    obs_fc = np.array([float(r["obs_log2fc"]) for r in meta])
    sel_grp = np.array([r["selection_group"] for r in meta])
    s8_cat = np.array([r["s8_cat"] for r in meta])
    s8_diff = np.array([float(r["s8_diff"]) for r in meta])

    la = np.log1p(np.maximum(preds["atac"], 0.0))
    lh = np.log1p(np.maximum(preds["h3"], 0.0))
    d_atac = la[dad_i].mean(axis=1) - la[mum_i].mean(axis=1)          # [N, 8]
    d_atac_max = np.log1p(np.maximum(preds["atac"][dad_i], 0.0).max(axis=1)) - np.log1p(np.maximum(preds["atac"][mum_i], 0.0).max(axis=1))
    d_h3 = lh[dad_i].mean(axis=1) - lh[mum_i].mean(axis=1)              # [N, 8]

    primary_mat = d_atac if assay == "atac" else d_h3
    pred_stage = stage_matched_vec(primary_mat, times)
    pred_emb_mean = 0.5 * (primary_mat[:, CTX_IDX["e5"]] + primary_mat[:, CTX_IDX["e13"]])
    pred_pan = primary_mat.mean(axis=1)
    pred_cross = stage_matched_vec(d_h3 if assay == "atac" else d_atac, times)

    sig_m = (padj <= 0.05) & (tot_reads >= 40)
    strong_m = sig_m & (np.abs(obs_fc) >= 0.5)
    auto_sig_m = sig_m & (chroms != "chrX")

    def suite(mask: np.ndarray) -> dict:
        return {
            "n": int(mask.sum()),
            "stage_matched_spearman": boot_corr_ci(pred_stage[mask], obs_fc[mask], spearmanr),
            "stage_matched_pearson": boot_corr_ci(pred_stage[mask], obs_fc[mask], pearsonr),
            "emb_mean_spearman": boot_corr_ci(pred_emb_mean[mask], obs_fc[mask], spearmanr),
            "pan_spearman": boot_corr_ci(pred_pan[mask], obs_fc[mask], spearmanr),
            "cross_assay_spearman": boot_corr_ci(pred_cross[mask], obs_fc[mask], spearmanr),
            "sign_all": sign_stats(pred_stage[mask], obs_fc[mask], 0.0),
            "sign_strong_0.5": sign_stats(pred_stage[mask], obs_fc[mask], 0.5),
            "sign_strong_1.0": sign_stats(pred_stage[mask], obs_fc[mask], 1.0),
        }

    out = {
        "n_obs": len(meta),
        "sig_all": suite(sig_m),
        "sig_autosomes": suite(auto_sig_m),
        "strong_0.5": suite(strong_m),
        "by_location": {
            "distal": suite(sig_m & (flocs == "distal")),
            "proximal": suite(sig_m & (flocs == "proximal")),
        },
        "by_variant_class": {
            "snv_only": suite(sig_m & (n_indel == 0)),
            "single_snv": suite(sig_m & (n_snv == 1) & (n_indel == 0)),
            "indel_containing": suite(sig_m & (n_indel >= 1)),
        },
        "by_fold": {},
        "stage_x_context": {},
        "imbalanced_vs_balanced": {},
        "cis_vs_trans": {},
    }

    if "p_cal" in preds:
        d_p = preds["p_cal"][dad_i] - preds["p_cal"][mum_i]
        p_stage = stage_matched_vec(d_p, times)
        out["sig_all"]["p_cal_stage_spearman"] = boot_corr_ci(p_stage[sig_m], obs_fc[sig_m], spearmanr)
        out["sig_all"]["p_cal_sign_strong_0.5"] = sign_stats(p_stage[sig_m], obs_fc[sig_m], 0.5)

    for fold in sorted(set(folds)):
        fm = sig_m & (folds == fold)
        out["by_fold"][fold] = {
            "n": int(fm.sum()),
            "stage_matched_spearman": float(spearmanr(pred_stage[fm], obs_fc[fm])[0]) if fm.sum() >= 5 else 0.0,
            "sign_strong_0.5": sign_stats(pred_stage[fm], obs_fc[fm], 0.5),
        }

    # 3 stages x 8 contexts matrix
    for st in STAGES:
        sm = sig_m & (times == st)
        row = {"n": int(sm.sum())}
        for j, ctx in enumerate(CONTEXTS):
            r, p = spearmanr(primary_mat[sm, j], obs_fc[sm])
            row[ctx] = {"spearman": float(r), "pval": float(p)}
        out["stage_x_context"][st] = row

    # Imbalanced vs balanced peak-line classification (aggregate max obs_abs_dev / min padj per pair or across obs)
    # Use strong imbalanced obs vs balanced control obs
    imb_obs = (sel_grp == "primary_imbalanced") & (padj <= 0.05) & (abs_dev >= 0.15) & (tot_reads >= 40)
    bal_obs = (sel_grp == "primary_balanced") & (padj >= 0.50) & (abs_dev <= 0.05) & (tot_reads >= 40)
    cls_m = imb_obs | bal_obs
    y_imb = imb_obs[cls_m].astype(int)
    abs_stage = np.abs(pred_stage[cls_m])
    abs_maxctx = np.abs(primary_mat[cls_m]).max(axis=1)
    for k, sv in (("abs_stage_matched", abs_stage), ("abs_max_all8", abs_maxctx)):
        iv = sv[y_imb == 1]
        bv = sv[y_imb == 0]
        _, pu = mannwhitneyu(iv, bv, alternative="two-sided")
        out["imbalanced_vs_balanced"][k] = {
            "n_imbalanced": int((y_imb == 1).sum()),
            "n_balanced": int((y_imb == 0).sum()),
            **boot_auc_ci(y_imb, sv),
            "imb_median": float(np.median(iv)),
            "bal_median": float(np.median(bv)),
            "median_fold": float(np.median(iv) / max(np.median(bv), 1e-12)),
            "mwu_pval": float(pu),
        }

    # Cis vs Trans vs Cons on vgn399 S8
    for cat in ("cis", "trans", "cistrans", "cons"):
        cm = (s8_cat == cat) & (s8_diff >= 2.0) & (tot_reads >= 40)
        if cm.sum() >= 5:
            out["cis_vs_trans"][cat] = {
                "n_obs": int(cm.sum()),
                "median_abs_pred": float(np.median(np.abs(pred_stage[cm]))),
                "median_abs_obs_fc": float(np.median(np.abs(obs_fc[cm]))),
                "signed_spearman": float(spearmanr(pred_stage[cm], obs_fc[cm])[0]),
            }

    return out, {"sig_m": sig_m, "pred_stage": pred_stage, "obs_fc": obs_fc}


def make_figure(atac_fh_eval, k27_fh_eval, atac_st_eval, k27_st_eval, atac_arr, k27_arr) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), constrained_layout=True)

    # Panel A: ATAC signed hexbin
    ax = axes[0, 0]
    m_a = atac_arr["sig_m"]
    xa, ya = atac_arr["pred_stage"][m_a], atac_arr["obs_fc"][m_a]
    hb1 = ax.hexbin(xa, ya, gridsize=40, mincnt=1, cmap="YlOrBr", bins="log")
    ax.axhline(0, color=MUTED, ls="--", lw=0.8)
    ax.axvline(0, color=MUTED, ls="--", lw=0.8)
    z = np.polyfit(xa, ya, 1)
    xs = np.linspace(xa.min(), xa.max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=CHARCOAL, lw=1.6)
    s = atac_fh_eval["sig_all"]
    sp = s["stage_matched_spearman"]
    pr = s["stage_matched_pearson"]
    sg = s["sign_strong_0.5"]
    ax.set_xlabel("Predicted Δ log1p(ATAC) [dad − mum, stage-matched]")
    ax.set_ylabel("Observed F1 ATAC log2(dad / mum)")
    ax.set_title(
        f"A. Embryonic ATAC Allelic Imbalance (n={sp['n']:,}, padj≤0.05)\n"
        f"Spearman ρ={sp['est']:.3f} [{sp['ci95'][0]:.3f}, {sp['ci95'][1]:.3f}], r={pr['est']:.3f}; "
        f"Sign(|FC|≥0.5): {sg['acc']*100:.1f}%",
        fontsize=9.5, fontweight="bold",
    )
    fig.colorbar(hb1, ax=ax, shrink=0.75, label="log10(count)")

    # Panel B: H3K27ac signed hexbin
    ax = axes[0, 1]
    m_k = k27_arr["sig_m"]
    xk, yk = k27_arr["pred_stage"][m_k], k27_arr["obs_fc"][m_k]
    hb2 = ax.hexbin(xk, yk, gridsize=40, mincnt=1, cmap="YlGn", bins="log")
    ax.axhline(0, color=MUTED, ls="--", lw=0.8)
    ax.axvline(0, color=MUTED, ls="--", lw=0.8)
    z2 = np.polyfit(xk, yk, 1)
    xs2 = np.linspace(xk.min(), xk.max(), 100)
    ax.plot(xs2, np.polyval(z2, xs2), color=CHARCOAL, lw=1.6)
    sk = k27_fh_eval["sig_all"]
    spk = sk["stage_matched_spearman"]
    prk = sk["stage_matched_pearson"]
    sgk = sk["sign_strong_0.5"]
    ax.set_xlabel("Predicted Δ log1p(H3K27ac) [dad − mum, stage-matched]")
    ax.set_ylabel("Observed F1 H3K27ac log2(dad / mum)")
    ax.set_title(
        f"B. Embryonic H3K27ac Allelic Imbalance (n={spk['n']:,}, padj≤0.05)\n"
        f"Spearman ρ={spk['est']:.3f} [{spk['ci95'][0]:.3f}, {spk['ci95'][1]:.3f}], r={prk['est']:.3f}; "
        f"Sign(|FC|≥0.5): {sgk['acc']*100:.1f}%",
        fontsize=9.5, fontweight="bold",
    )
    fig.colorbar(hb2, ax=ax, shrink=0.75, label="log10(count)")

    # Panel C: Stage x Context heatmap (3 ATAC rows + 3 K27ac rows x 8 contexts)
    ax = axes[1, 0]
    row_specs = [
        ("ATAC 2–4h", atac_fh_eval["stage_x_context"]["24h"]),
        ("ATAC 6–8h", atac_fh_eval["stage_x_context"]["68h"]),
        ("ATAC 10–12h", atac_fh_eval["stage_x_context"]["1012h"]),
        ("K27ac 2–4h", k27_fh_eval["stage_x_context"]["24h"]),
        ("K27ac 6–8h", k27_fh_eval["stage_x_context"]["68h"]),
        ("K27ac 10–12h", k27_fh_eval["stage_x_context"]["1012h"]),
    ]
    ctx_order = ["e5", "e13", "ab", "ead", "hid", "lb", "o", "wid"]
    mat = np.zeros((len(row_specs), len(ctx_order)))
    for i, (_, d) in enumerate(row_specs):
        for j, c in enumerate(ctx_order):
            mat[i, j] = d[c]["spearman"]
    im = ax.imshow(mat, cmap="YlOrBr", vmin=0.0, vmax=max(0.55, float(mat.max())))
    ax.axhline(2.5, color=CHARCOAL, lw=1.4)
    ax.set_xticks(range(len(ctx_order)))
    ax.set_xticklabels(ctx_order, fontsize=8.5)
    ax.set_yticks(range(len(row_specs)))
    ax.set_yticklabels([f"{lbl} (n={d['n']})" for lbl, d in row_specs], fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=CHARCOAL)
    ax.set_title("C. Stage × Context Specificity Heatmap (Spearman ρ)\nEmbryonic e5 / e13 match developmental stage & outrank adult tissues", fontsize=9.5, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.75)

    # Panel D: Stratified validation bars (ATAC vs H3K27ac across subgroups + student)
    ax = axes[1, 1]
    cats = ["All sig.", "Distal\nenh.", "Proximal\nprom.", "SNV-only", "Single\nSNV", "Indel-\ncontaining", "Student\n(all sig.)"]
    a_vals = [
        atac_fh_eval["sig_all"]["stage_matched_spearman"]["est"],
        atac_fh_eval["by_location"]["distal"]["stage_matched_spearman"]["est"],
        atac_fh_eval["by_location"]["proximal"]["stage_matched_spearman"]["est"],
        atac_fh_eval["by_variant_class"]["snv_only"]["stage_matched_spearman"]["est"],
        atac_fh_eval["by_variant_class"]["single_snv"]["stage_matched_spearman"]["est"],
        atac_fh_eval["by_variant_class"]["indel_containing"]["stage_matched_spearman"]["est"],
        atac_st_eval["sig_all"]["stage_matched_spearman"]["est"],
    ]
    k_vals = [
        k27_fh_eval["sig_all"]["stage_matched_spearman"]["est"],
        k27_fh_eval["by_location"]["distal"]["stage_matched_spearman"]["est"],
        k27_fh_eval["by_location"]["proximal"]["stage_matched_spearman"]["est"],
        k27_fh_eval["by_variant_class"]["snv_only"]["stage_matched_spearman"]["est"],
        k27_fh_eval["by_variant_class"]["single_snv"]["stage_matched_spearman"]["est"],
        k27_fh_eval["by_variant_class"]["indel_containing"]["stage_matched_spearman"]["est"],
        k27_st_eval["sig_all"]["stage_matched_spearman"]["est"],
    ]
    xb = np.arange(len(cats))
    w = 0.36
    ax.bar(xb - w / 2, a_vals, width=w, color=TERRACOTTA, edgecolor=CHARCOAL, label="ATAC-seq (stage-matched)")
    ax.bar(xb + w / 2, k_vals, width=w, color=TEAL, edgecolor=CHARCOAL, label="H3K27ac iChIP (stage-matched)")
    for xv, av, kv in zip(xb, a_vals, k_vals):
        ax.text(xv - w / 2, av + 0.012, f"{av:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xv + w / 2, kv + 0.012, f"{kv:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, max(max(a_vals), max(k_vals)) + 0.12)
    ax.set_ylabel("Signed Spearman ρ (predicted dad−mum vs observed)")
    ax.set_title("D. Stratified Performance: Enhancers, SNVs, Indels & Student", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.savefig(FIG_DIR / "fig3_flochlay2021_allelic_imbalance.png", dpi=220)
    plt.close(fig)


def write_summary_md(metrics: dict) -> None:
    a_fh = metrics["flochlay_atac"]["fold_heldout"]
    k_fh = metrics["flochlay_h3k27ac"]["fold_heldout"]
    a_st = metrics["flochlay_atac"]["student"]
    k_st = metrics["flochlay_h3k27ac"]["student"]

    lines = [
        "# Benchmark 1 Summary: Floc'hlay et al. (2021) Embryonic Allelic Imbalance",
        "",
        "Zero-leakage held-out chromosome fold regressors (`fold_heldout`, primary) and all-genome distilled student (`student`, secondary).",
        "",
        "## ATAC-seq (`flochlay_atac`)",
        f"- All significant (`padj <= 0.05`, n={a_fh['sig_all']['n']:,}): stage-matched Spearman $\\rho$ = **{a_fh['sig_all']['stage_matched_spearman']['est']:.4f}** (95% CI [{a_fh['sig_all']['stage_matched_spearman']['ci95'][0]:.4f}, {a_fh['sig_all']['stage_matched_spearman']['ci95'][1]:.4f}]), Pearson $r$ = **{a_fh['sig_all']['stage_matched_pearson']['est']:.4f}**; sign accuracy (`|log2FC| >= 0.5`) = **{a_fh['sig_all']['sign_strong_0.5']['acc']*100:.1f}%** (n={a_fh['sig_all']['sign_strong_0.5']['n']:,}, p={a_fh['sig_all']['sign_strong_0.5']['pval']:.2e})",
        f"- Distal vs Proximal $\\rho$: **{a_fh['by_location']['distal']['stage_matched_spearman']['est']:.4f}** vs **{a_fh['by_location']['proximal']['stage_matched_spearman']['est']:.4f}**",
        f"- SNV-only vs Indel-containing $\\rho$: **{a_fh['by_variant_class']['snv_only']['stage_matched_spearman']['est']:.4f}** vs **{a_fh['by_variant_class']['indel_containing']['stage_matched_spearman']['est']:.4f}**",
        f"- Imbalanced vs Balanced AUROC (`abs_stage_matched`): **{a_fh['imbalanced_vs_balanced']['abs_stage_matched']['auroc']:.4f}** (fold={a_fh['imbalanced_vs_balanced']['abs_stage_matched']['median_fold']:.2f}×, MWU p={a_fh['imbalanced_vs_balanced']['abs_stage_matched']['mwu_pval']:.2e})",
        f"- Student $\\rho$: **{a_st['sig_all']['stage_matched_spearman']['est']:.4f}**",
        "",
        "## H3K27ac iChIP (`flochlay_h3k27ac`)",
        f"- All significant (`padj <= 0.05`, n={k_fh['sig_all']['n']:,}): stage-matched Spearman $\\rho$ = **{k_fh['sig_all']['stage_matched_spearman']['est']:.4f}** (95% CI [{k_fh['sig_all']['stage_matched_spearman']['ci95'][0]:.4f}, {k_fh['sig_all']['stage_matched_spearman']['ci95'][1]:.4f}]), Pearson $r$ = **{k_fh['sig_all']['stage_matched_pearson']['est']:.4f}**; sign accuracy (`|log2FC| >= 0.5`) = **{k_fh['sig_all']['sign_strong_0.5']['acc']*100:.1f}%** (n={k_fh['sig_all']['sign_strong_0.5']['n']:,}, p={k_fh['sig_all']['sign_strong_0.5']['pval']:.2e})",
        f"- Distal vs Proximal $\\rho$: **{k_fh['by_location']['distal']['stage_matched_spearman']['est']:.4f}** vs **{k_fh['by_location']['proximal']['stage_matched_spearman']['est']:.4f}**",
        f"- SNV-only vs Indel-containing $\\rho$: **{k_fh['by_variant_class']['snv_only']['stage_matched_spearman']['est']:.4f}** vs **{k_fh['by_variant_class']['indel_containing']['stage_matched_spearman']['est']:.4f}**",
        f"- Imbalanced vs Balanced AUROC (`abs_stage_matched`): **{k_fh['imbalanced_vs_balanced']['abs_stage_matched']['auroc']:.4f}** (fold={k_fh['imbalanced_vs_balanced']['abs_stage_matched']['median_fold']:.2f}×, MWU p={k_fh['imbalanced_vs_balanced']['abs_stage_matched']['mwu_pval']:.2e})",
        f"- Student $\\rho$: **{k_st['sig_all']['stage_matched_spearman']['est']:.4f}**",
    ]
    (RES_DIR / "flochlay_summary.md").write_text("\n".join(lines))


def main():
    integrity = json.loads((PROC_DIR / "flochlay_integrity.json").read_text())
    atac_meta = load_tsv(PROC_DIR / "flochlay_atac_meta.tsv")
    k27_meta = load_tsv(PROC_DIR / "flochlay_h3k27ac_meta.tsv")

    atac_fh_p = np.load(RES_DIR / "flochlay_atac_fold_heldout_preds.npz")
    atac_st_p = np.load(RES_DIR / "flochlay_atac_student_preds.npz")
    k27_fh_p = np.load(RES_DIR / "flochlay_h3k27ac_fold_heldout_preds.npz")
    k27_st_p = np.load(RES_DIR / "flochlay_h3k27ac_student_preds.npz")

    atac_fh_eval, atac_arr = eval_assay(atac_meta, atac_fh_p, "atac")
    atac_st_eval, _ = eval_assay(atac_meta, atac_st_p, "atac")
    k27_fh_eval, k27_arr = eval_assay(k27_meta, k27_fh_p, "h3k27ac")
    k27_st_eval, _ = eval_assay(k27_meta, k27_st_p, "h3k27ac")

    metrics = {
        "integrity": integrity,
        "flochlay_atac": {"fold_heldout": atac_fh_eval, "student": atac_st_eval},
        "flochlay_h3k27ac": {"fold_heldout": k27_fh_eval, "student": k27_st_eval},
    }
    (RES_DIR / "flochlay_metrics.json").write_text(json.dumps(metrics, indent=2))
    make_figure(atac_fh_eval, k27_fh_eval, atac_st_eval, k27_st_eval, atac_arr, k27_arr)
    write_summary_md(metrics)
    print("WROTE flochlay_metrics.json, flochlay_summary.md, and fig3!", flush=True)


if __name__ == "__main__":
    main()
