"""Phase 2B: Statistical evaluation and zero-blue figure generation for variant benchmarks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, "/Users/i_laiker/Downloads/model_pleiotropy/repo/src")
from enhancer_pleiotropy_model.constants import CONTEXTS, CONTEXT_NAMES

BASE_DIR = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/variant_validation")
PROC_DIR = BASE_DIR / "processed"
RES_DIR = BASE_DIR / "results"
FIG_DIR = RES_DIR / "figures"

HUYNH_4 = ("ab", "o", "wid", "ead")
NON_HUYNH_4 = ("e13", "e5", "hid", "lb")
CTX_IDX = {c: i for i, c in enumerate(CONTEXTS)}
HUYNH_IDX = [CTX_IDX[c] for c in HUYNH_4]
NON_HUYNH_IDX = [CTX_IDX[c] for c in NON_HUYNH_4]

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


def compute_deepstarr_deltas(meta: list[dict], preds) -> dict:
    wt_idx = np.array([int(r["wt_seq_idx"]) for r in meta])
    mut_idx = np.array([int(r["mut_seq_idx"]) for r in meta])

    atac = np.maximum(preds["atac"], 0.0)
    h3 = np.maximum(preds["h3"], 0.0)
    log_a = np.log1p(atac)
    log_h = np.log1p(h3)

    # Central 256 bp covering 249-bp oligo: 16-bp bins [8:24)
    d_atac_center = log_a[mut_idx, 8:24, :].mean(axis=1) - log_a[wt_idx, 8:24, :].mean(axis=1)
    d_atac_all = log_a[mut_idx].mean(axis=1) - log_a[wt_idx].mean(axis=1)
    d_atac_max = np.log1p(atac[mut_idx].max(axis=1)) - np.log1p(atac[wt_idx].max(axis=1))
    d_h3_all = log_h[mut_idx].mean(axis=1) - log_h[wt_idx].mean(axis=1)

    out = {
        "delta_atac_center": d_atac_center,
        "delta_atac_all": d_atac_all,
        "delta_atac_max": d_atac_max,
        "delta_h3_all": d_h3_all,
    }
    if "p_cal" in preds:
        p_cal = preds["p_cal"]
        d_p = p_cal[mut_idx] - p_cal[wt_idx]
        out["delta_p_cal"] = d_p
        out["delta_breadth"] = d_p.sum(axis=1)
    return out


def eval_deepstarr_subset(meta: list[dict], preds, is_all_instances: bool) -> dict:
    deltas = compute_deepstarr_deltas(meta, preds)
    obs_dev = np.array([float(r["obs_dev_delta"]) for r in meta])
    obs_hk = np.array([float(r["obs_hk_delta"]) for r in meta])
    folds = np.array([r["fold"] for r in meta])
    groups = np.array([r["enhancer_group"] for r in meta])
    motifs = np.array([r["motif_mutated"] for r in meta])

    summary = {"n_pairs": len(meta), "pan_context": {}, "per_context": {}, "by_enhancer_group": {}, "by_fold": {}}

    # Pan-context correlations
    metric_keys = ["delta_atac_center", "delta_atac_all", "delta_atac_max", "delta_h3_all"]
    if "delta_p_cal" in deltas:
        metric_keys.append("delta_p_cal")

    for mk in metric_keys:
        pan = deltas[mk].mean(axis=1)
        summary["pan_context"][mk] = {
            "dev_spearman": boot_corr_ci(pan, obs_dev, spearmanr),
            "dev_pearson": boot_corr_ci(pan, obs_dev, pearsonr),
            "hk_spearman": boot_corr_ci(pan, obs_hk, spearmanr),
            "hk_pearson": boot_corr_ci(pan, obs_hk, pearsonr),
        }
    if "delta_breadth" in deltas:
        br = deltas["delta_breadth"]
        summary["pan_context"]["delta_breadth"] = {
            "dev_spearman": boot_corr_ci(br, obs_dev, spearmanr),
            "hk_spearman": boot_corr_ci(br, obs_hk, spearmanr),
        }

    # Per-context correlations (8 contexts)
    for j, ctx in enumerate(CONTEXTS):
        ctx_entry = {}
        for mk in metric_keys:
            v = deltas[mk][:, j]
            r_dev, p_dev = spearmanr(v, obs_dev, nan_policy="omit")
            r_hk, p_hk = spearmanr(v, obs_hk, nan_policy="omit")
            ctx_entry[mk] = {
                "dev_spearman": float(r_dev),
                "dev_pval": float(p_dev),
                "hk_spearman": float(r_hk),
                "hk_pval": float(p_hk),
            }
        summary["per_context"][ctx] = ctx_entry

    # By enhancer group (dev vs hk vs shared)
    pan_a = deltas["delta_atac_center"].mean(axis=1)
    for grp in sorted(set(groups)):
        gm = groups == grp
        if gm.sum() < 15:
            continue
        r_dev = float(spearmanr(pan_a[gm], obs_dev[gm], nan_policy="omit")[0])
        r_hk = float(spearmanr(pan_a[gm], obs_hk[gm], nan_policy="omit")[0])
        e5_dev = float(spearmanr(deltas["delta_atac_center"][gm, CTX_IDX["e5"]], obs_dev[gm], nan_policy="omit")[0])
        ab_hk = float(spearmanr(deltas["delta_atac_center"][gm, CTX_IDX["ab"]], obs_hk[gm], nan_policy="omit")[0])
        summary["by_enhancer_group"][grp] = {
            "n": int(gm.sum()),
            "pan_atac_dev_spearman": r_dev,
            "pan_atac_hk_spearman": r_hk,
            "e5_atac_dev_spearman": e5_dev,
            "ab_atac_hk_spearman": ab_hk,
        }

    # By held-out chromosome fold
    for fold in sorted(set(folds)):
        fm = folds == fold
        summary["by_fold"][fold] = {
            "n": int(fm.sum()),
            "pan_atac_dev_spearman": float(spearmanr(pan_a[fm], obs_dev[fm], nan_policy="omit")[0]),
            "pan_atac_hk_spearman": float(spearmanr(pan_a[fm], obs_hk[fm], nan_policy="omit")[0]),
        }

    # Negative-control separation & per-motif breakdown (all_instances)
    if is_all_instances:
        is_ctrl = np.char.startswith(motifs.astype(str), "ctrl_")
        real_vals = np.abs(pan_a[~is_ctrl])
        ctrl_vals = np.abs(pan_a[is_ctrl])
        stat_u, p_u = mannwhitneyu(real_vals, ctrl_vals, alternative="two-sided")

        # Classification of deleterious (obs_dev <= -1.0) vs neutral (|obs_dev| <= 0.25)
        cls_mask = np.isfinite(obs_dev) & ((obs_dev <= -1.0) | (np.abs(obs_dev) <= 0.25))
        y_del = (obs_dev[cls_mask] <= -1.0).astype(int)
        # Stronger drop -> lower (more negative) delta_atac_center, so score = -pan_a
        del_auroc = boot_auc_ci(y_del, -pan_a[cls_mask])

        summary["control_separation"] = {
            "n_real_motif": int((~is_ctrl).sum()),
            "n_ctrl": int(is_ctrl.sum()),
            "real_median_abs_delta_atac": float(np.median(real_vals)),
            "ctrl_median_abs_delta_atac": float(np.median(ctrl_vals)),
            "fold_enrichment_real_over_ctrl": float(np.median(real_vals) / max(np.median(ctrl_vals), 1e-12)),
            "mwu_pval": float(p_u),
            "deleterious_vs_neutral_classification": {
                "n_deleterious": int(y_del.sum()),
                "n_neutral": int((1 - y_del).sum()),
                **del_auroc,
            },
        }

        per_motif = {}
        for mot in sorted(set(motifs)):
            mm = motifs == mot
            valid_d = mm & np.isfinite(obs_dev)
            valid_h = mm & np.isfinite(obs_hk)
            per_motif[mot] = {
                "n": int(mm.sum()),
                "obs_dev_median": float(np.nanmedian(obs_dev[valid_d])) if valid_d.any() else None,
                "obs_hk_median": float(np.nanmedian(obs_hk[valid_h])) if valid_h.any() else None,
                "pred_pan_atac_median": float(np.median(pan_a[mm])),
                "dev_spearman": float(spearmanr(pan_a[valid_d], obs_dev[valid_d])[0]) if valid_d.sum() >= 10 else None,
                "hk_spearman": float(spearmanr(pan_a[valid_h], obs_hk[valid_h])[0]) if valid_h.sum() >= 10 else None,
            }
        summary["per_motif"] = per_motif

    return summary


def eval_huynh(meta: list[dict], preds) -> tuple[dict, dict]:
    ref_idx = np.array([int(r["ref_seq_idx"]) for r in meta])
    alt_idx = np.array([int(r["alt_seq_idx"]) for r in meta])
    y_causal = np.array([int(r["is_causal"]) for r in meta])
    cats = np.array([r["significant_category"] for r in meta])
    folds = np.array([r["fold"] for r in meta])
    dists = np.array([abs(int(r["signed_dist"])) for r in meta])

    atac = np.maximum(preds["atac"], 0.0)
    h3 = np.maximum(preds["h3"], 0.0)
    log_a = np.log1p(atac)
    log_h = np.log1p(h3)

    # Track deltas per context
    d_atac_all = log_a[alt_idx].mean(axis=1) - log_a[ref_idx].mean(axis=1)  # full 512bp [N, 8]
    abs_d_atac_all = np.abs(d_atac_all)
    # Signed bin-wise L2 over 512bp ATAC head
    l2_atac = np.sqrt(np.mean((log_a[alt_idx] - log_a[ref_idx]) ** 2, axis=1))  # [N, 8]
    d_h3_all = np.abs(log_h[alt_idx].mean(axis=1) - log_h[ref_idx].mean(axis=1))  # [N, 8]

    scores = {
        "max_abs_delta_atac_huynh4": abs_d_atac_all[:, HUYNH_IDX].max(axis=1),
        "mean_abs_delta_atac_huynh4": abs_d_atac_all[:, HUYNH_IDX].mean(axis=1),
        "max_l2_atac_huynh4": l2_atac[:, HUYNH_IDX].max(axis=1),
        "max_abs_delta_atac_nonhuynh4": abs_d_atac_all[:, NON_HUYNH_IDX].max(axis=1),
        "max_abs_delta_h3_huynh4": d_h3_all[:, HUYNH_IDX].max(axis=1),
        "max_abs_delta_atac_all8": abs_d_atac_all.max(axis=1),
    }
    if "p_cal" in preds:
        d_p = np.abs(preds["p_cal"][alt_idx] - preds["p_cal"][ref_idx])
        scores["max_abs_delta_p_huynh4"] = d_p[:, HUYNH_IDX].max(axis=1)

    res = {
        "n_causal": int(y_causal.sum()),
        "n_controls": int((1 - y_causal).sum()),
        "causal_vs_control": {},
        "by_fold": {},
        "by_distance": {},
        "interaction_vs_genotype": {},
    }

    for sk, sv in scores.items():
        c_vals = sv[y_causal == 1]
        n_vals = sv[y_causal == 0]
        _, p_u = mannwhitneyu(c_vals, n_vals, alternative="two-sided")
        auc_d = boot_auc_ci(y_causal, sv)
        res["causal_vs_control"][sk] = {
            **auc_d,
            "causal_median": float(np.median(c_vals)),
            "ctrl_median": float(np.median(n_vals)),
            "causal_mean": float(np.mean(c_vals)),
            "ctrl_mean": float(np.mean(n_vals)),
            "median_fold_enrichment": float(np.median(c_vals) / max(np.median(n_vals), 1e-12)),
            "mwu_pval": float(p_u),
        }

    primary = scores["max_abs_delta_atac_huynh4"]
    for fold in sorted(set(folds)):
        fm = folds == fold
        res["by_fold"][fold] = {
            "n_causal": int(y_causal[fm].sum()),
            "n_ctrl": int((1 - y_causal[fm]).sum()),
            "auroc": float(roc_auc_score(y_causal[fm], primary[fm])),
            "auprc": float(average_precision_score(y_causal[fm], primary[fm])),
        }

    for lo_d, hi_d in ((0, 50), (50, 100), (100, 150), (150, 260)):
        dm = (dists >= lo_d) & (dists < hi_d)
        label = f"{lo_d}-{min(hi_d, 250)}bp"
        if dm.sum() > 0 and y_causal[dm].sum() >= 5 and (1 - y_causal[dm]).sum() >= 5:
            c_sub = primary[dm & (y_causal == 1)]
            n_sub = primary[dm & (y_causal == 0)]
            res["by_distance"][label] = {
                "n_causal": int(len(c_sub)),
                "n_ctrl": int(len(n_sub)),
                "causal_median": float(np.median(c_sub)),
                "ctrl_median": float(np.median(n_sub)),
                "auroc": float(roc_auc_score(y_causal[dm], primary[dm])),
            }

    # Tissue specificity test: Interaction vs Genotype among causal SNPs across Huynh-4 tissues
    causal_mask = y_causal == 1
    h4_abs = abs_d_atac_all[causal_mask][:, HUYNH_IDX]
    std_h4 = h4_abs.std(axis=1)
    max_minus_med = h4_abs.max(axis=1) - np.median(h4_abs, axis=1)
    spec_ratio = h4_abs.max(axis=1) / (h4_abs.mean(axis=1) + 1e-5)

    inter_m = cats[causal_mask] == "Interaction"
    geno_m = cats[causal_mask] == "Genotype"
    for name, vec in (("std_huynh4", std_h4), ("max_minus_median_huynh4", max_minus_med), ("max_over_mean_huynh4", spec_ratio)):
        iv, gv = vec[inter_m], vec[geno_m]
        _, pu = mannwhitneyu(iv, gv, alternative="two-sided")
        res["interaction_vs_genotype"][name] = {
            "n_interaction": int(inter_m.sum()),
            "n_genotype": int(geno_m.sum()),
            "interaction_median": float(np.median(iv)),
            "genotype_median": float(np.median(gv)),
            "mwu_pval": float(pu),
        }

    return res, {"y_causal": y_causal, "primary": primary, "dists": dists, "cats_causal": cats[causal_mask], "std_h4": std_h4}


def make_figures(all_meta, ds_fh_preds, ds_st_preds, ds_fh_eval, huynh_fh_eval, huynh_st_eval, huynh_fh_arrays, huynh_meta) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 1: DeepSTARR Held-Out Variant Effects ---
    deltas_fh = compute_deepstarr_deltas(all_meta, ds_fh_preds)
    pan_a = deltas_fh["delta_atac_center"].mean(axis=1)
    obs_dev = np.array([float(r["obs_dev_delta"]) for r in all_meta])
    obs_hk = np.array([float(r["obs_hk_delta"]) for r in all_meta])
    valid_dev = np.isfinite(obs_dev)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    # Panel A: Hexbin scatter predicted ΔATAC vs observed dev_log2FC_wt_mut
    ax = axes[0]
    hb = ax.hexbin(pan_a[valid_dev], obs_dev[valid_dev], gridsize=40, mincnt=1, cmap="YlOrBr", bins="log")
    ax.axhline(0, color=MUTED, ls="--", lw=0.8)
    ax.axvline(0, color=MUTED, ls="--", lw=0.8)
    # Trend line
    z = np.polyfit(pan_a[valid_dev], obs_dev[valid_dev], 1)
    xs = np.linspace(pan_a[valid_dev].min(), pan_a[valid_dev].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=CHARCOAL, lw=1.6)
    sp = ds_fh_eval["pan_context"]["delta_atac_center"]["dev_spearman"]
    pr = ds_fh_eval["pan_context"]["delta_atac_center"]["dev_pearson"]
    ax.set_xlabel("Predicted pan-context Δ log1p(ATAC) [mut − WT]")
    ax.set_ylabel("Observed DeepSTARR Dev Δ log2FC [mut − WT]")
    ax.set_title(f"A. Held-Out Motif Ablation Effect (n={sp['n']:,})\nSpearman ρ={sp['est']:.3f} [{sp['ci95'][0]:.3f}, {sp['ci95'][1]:.3f}], r={pr['est']:.3f}", fontsize=10, fontweight="bold")
    cb = fig.colorbar(hb, ax=ax, shrink=0.75)
    cb.set_label("log10(count)")

    # Panel B: Per-motif median observed vs predicted delta
    ax = axes[1]
    pm = ds_fh_eval["per_motif"]
    mots = sorted(pm.keys(), key=lambda m: pm[m]["obs_dev_median"])
    x_m = np.array([pm[m]["pred_pan_atac_median"] for m in mots])
    y_m = np.array([pm[m]["obs_dev_median"] for m in mots])
    is_c = [m.startswith("ctrl_") for m in mots]
    ax.scatter(x_m[~np.array(is_c)], y_m[~np.array(is_c)], color=TEAL, s=65, edgecolor=CHARCOAL, lw=0.8, label="TF motifs")
    ax.scatter(x_m[np.array(is_c)], y_m[np.array(is_c)], color=TERRACOTTA, marker="D", s=65, edgecolor=CHARCOAL, lw=0.8, label="Negative controls")
    for m, xv, yv in zip(mots, x_m, y_m):
        lbl = m.replace(" (no Dref)", "*")
        dx, dy = (4, 3)
        if m == "ctrl_CCTTA":
            dx, dy = (-52, 4)
        elif m == "ctrl_GGGCT":
            dx, dy = (6, -5)
        elif m == "GATA":
            dx, dy = (-30, 6)
        elif m == "SREBP":
            dx, dy = (-36, 4)
        ax.annotate(lbl, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=CHARCOAL)
    ax.axhline(0, color=MUTED, ls=":", lw=0.8)
    ax.axvline(0, color=MUTED, ls=":", lw=0.8)
    motif_rho = spearmanr(x_m, y_m)[0]
    c_sep = ds_fh_eval["control_separation"]
    ax.set_xlabel("Median predicted Δ log1p(ATAC)")
    ax.set_ylabel("Median observed Dev Δ log2FC")
    ax.set_title(f"B. Per-Motif Family Alignment (16 families)\nFamily median ρ={motif_rho:.3f}; Del-vs-Neu AUROC={c_sep['deleterious_vs_neutral_classification']['auroc']:.3f}", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: Per-context Spearman heatmap (Dev & Hk x ATAC/H3K27ac/p_cal)
    ax = axes[2]
    cols = [
        ("delta_atac_center", "dev_spearman", "ATAC\n(Dev)"),
        ("delta_h3_all", "dev_spearman", "H3K27ac\n(Dev)"),
        ("delta_p_cal", "dev_spearman", "p_cal\n(Dev)"),
        ("delta_atac_center", "hk_spearman", "ATAC\n(Hk)"),
        ("delta_h3_all", "hk_spearman", "H3K27ac\n(Hk)"),
        ("delta_p_cal", "hk_spearman", "p_cal\n(Hk)"),
    ]
    mat = np.zeros((len(CONTEXTS), len(cols)), dtype=np.float64)
    for i, c in enumerate(CONTEXTS):
        for j, (mk, statk, _) in enumerate(cols):
            mat[i, j] = ds_fh_eval["per_context"][c][mk][statk]
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=max(0.65, float(mat.max())))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[2] for c in cols], fontsize=8)
    ax.set_yticks(range(len(CONTEXTS)))
    ax.set_yticklabels([f"{c} ({CONTEXT_NAMES[c]})" for c in CONTEXTS], fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=CHARCOAL)
    ax.set_title("C. Per-Context Spearman ρ Across Outputs\n(Held-out folds, DeepSTARR all-instances)", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.75)

    fig.savefig(FIG_DIR / "fig1_deepstarr_scatter_and_motifs.png", dpi=220)
    plt.close(fig)

    # --- Figure 2: Huynh 2023 caQTL + Held-Out vs Student Summary ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), constrained_layout=True)

    # Panel A: ROC Curve causal vs matched control
    ax = axes[0, 0]
    y_c = huynh_fh_arrays["y_causal"]
    s_fh = huynh_fh_arrays["primary"]
    s_nh4 = huynh_meta_nh4 = None
    # Recompute non-Huynh4 quick score from huynh preds for comparison curve
    huynh_preds_fh = np.load(RES_DIR / "huynh2023_supp2_fold_heldout_preds.npz")
    ref_i = np.array([int(r["ref_seq_idx"]) for r in huynh_meta])
    alt_i = np.array([int(r["alt_seq_idx"]) for r in huynh_meta])
    la = np.log1p(np.maximum(huynh_preds_fh["atac"], 0.0))
    abs_d = np.abs(la[alt_i].mean(axis=1) - la[ref_i].mean(axis=1))
    s_nh4 = abs_d[:, NON_HUYNH_IDX].max(axis=1)

    fpr1, tpr1, _ = roc_curve(y_c, s_fh)
    fpr2, tpr2, _ = roc_curve(y_c, s_nh4)
    h4_stat = huynh_fh_eval["causal_vs_control"]["max_abs_delta_atac_huynh4"]
    nh4_stat = huynh_fh_eval["causal_vs_control"]["max_abs_delta_atac_nonhuynh4"]
    ax.plot(fpr1, tpr1, color=TERRACOTTA, lw=2.2, label=f"Huynh 4 tissues (ab,o,wid,ead): AUROC={h4_stat['auroc']:.3f}")
    ax.plot(fpr2, tpr2, color=TEAL, lw=1.8, ls="--", label=f"Other 4 tissues: AUROC={nh4_stat['auroc']:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"A. Huynh supp2 Causal (414) vs 2:1 Matched Controls (828)\nAUROC={h4_stat['auroc']:.3f} [{h4_stat['auroc_ci95'][0]:.3f}, {h4_stat['auroc_ci95'][1]:.3f}], MWU p={h4_stat['mwu_pval']:.2e}", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel B: Distance-to-summit stratification
    ax = axes[0, 1]
    bins = list(huynh_fh_eval["by_distance"].keys())
    c_meds = [huynh_fh_eval["by_distance"][b]["causal_median"] for b in bins]
    n_meds = [huynh_fh_eval["by_distance"][b]["ctrl_median"] for b in bins]
    aucs_d = [huynh_fh_eval["by_distance"][b]["auroc"] for b in bins]
    xb = np.arange(len(bins))
    w = 0.36
    ax.bar(xb - w / 2, c_meds, width=w, color=TERRACOTTA, edgecolor=CHARCOAL, label="Causal SNPs median")
    ax.bar(xb + w / 2, n_meds, width=w, color=SAND, edgecolor=CHARCOAL, label="Matched controls median")
    for idx_b, (xv, yv, av) in enumerate(zip(xb, c_meds, aucs_d)):
        ax.text(xv, max(yv, n_meds[idx_b]) * 1.05, f"AUC\n{av:.2f}", ha="center", va="bottom", fontsize=7.5, color=CHARCOAL)
    ax.set_xticks(xb)
    ax.set_xticklabels(bins)
    ax.set_ylabel("Median max |Δ log1p(ATAC)| (Huynh 4)")
    ax.set_ylim(0, max(c_meds) * 1.28)
    ax.set_title("B. Effect Decay by Distance to Peak Summit", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel C: Interaction vs Genotype cross-tissue dispersion
    ax = axes[1, 0]
    cats_c = huynh_fh_arrays["cats_causal"]
    std_c = huynh_fh_arrays["std_h4"]
    inter_v = std_c[cats_c == "Interaction"]
    geno_v = std_c[cats_c == "Genotype"]
    bp = ax.boxplot([inter_v, geno_v], positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
    bp["boxes"][0].set_facecolor(TERRACOTTA)
    bp["boxes"][1].set_facecolor(TEAL)
    for b in bp["boxes"]:
        b.set_alpha(0.75)
        b.set_edgecolor(CHARCOAL)
    for m in bp["medians"]:
        m.set_color(CHARCOAL)
        m.set_linewidth(1.8)
    ig = huynh_fh_eval["interaction_vs_genotype"]["std_huynh4"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Interaction\n(n={ig['n_interaction']})", f"Genotype\n(n={ig['n_genotype']})"])
    ax.set_ylabel("Cross-tissue SD of |Δ log1p(ATAC)| across ab,o,wid,ead")
    ax.set_title(f"C. Tissue-Specific (Interaction) vs Shared (Genotype) QTLs\nMed: {ig['interaction_median']:.4f} vs {ig['genotype_median']:.4f} (MWU p={ig['mwu_pval']:.2e})", fontsize=9.5, fontweight="bold")

    # Panel D: Held-Out Fold vs Distilled Student Summary
    ax = axes[1, 1]
    labels = ["DeepSTARR all\n(Dev ρ)", "DeepSTARR all\n(Hk ρ)", "DeepSTARR all\n(Del-vs-Neu AUC)", "Huynh supp2\n(Causal AUC)"]
    fh_vals = [
        ds_fh_eval["pan_context"]["delta_atac_center"]["dev_spearman"]["est"],
        ds_fh_eval["pan_context"]["delta_atac_center"]["hk_spearman"]["est"],
        ds_fh_eval["control_separation"]["deleterious_vs_neutral_classification"]["auroc"],
        huynh_fh_eval["causal_vs_control"]["max_abs_delta_atac_huynh4"]["auroc"],
    ]
    st_eval = json.loads((RES_DIR / "phase2_metrics_tmp_student.json").read_text()) if (RES_DIR / "phase2_metrics_tmp_student.json").exists() else None
    # Pass student DeepSTARR directly in future if needed; compute here directly from ds_st_preds:
    ds_st_all_eval = eval_deepstarr_subset(all_meta, ds_st_preds, is_all_instances=True)
    st_vals = [
        ds_st_all_eval["pan_context"]["delta_atac_center"]["dev_spearman"]["est"],
        ds_st_all_eval["pan_context"]["delta_atac_center"]["hk_spearman"]["est"],
        ds_st_all_eval["control_separation"]["deleterious_vs_neutral_classification"]["auroc"],
        huynh_st_eval["causal_vs_control"]["max_abs_delta_atac_huynh4"]["auroc"],
    ]
    x4 = np.arange(len(labels))
    ax.bar(x4 - w / 2, fh_vals, width=w, color=CHARCOAL, label="Held-out fold ensemble (zero leakage)")
    ax.bar(x4 + w / 2, st_vals, width=w, color=OCHRE, edgecolor=CHARCOAL, label="All-genome distilled student")
    for xv, fv, sv in zip(x4, fh_vals, st_vals):
        ax.text(xv - w / 2, fv + 0.015, f"{fv:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xv + w / 2, sv + 0.015, f"{sv:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x4)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(max(fh_vals), max(st_vals)) + 0.14)
    ax.set_ylabel("Metric (ρ or AUROC)")
    ax.set_title("D. Held-Out Fold Regressors vs Distilled Student", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.savefig(FIG_DIR / "fig2_huynh2023_caqtl_enrichment.png", dpi=220)
    plt.close(fig)


def write_summary_md(metrics: dict) -> None:
    ds_all_fh = metrics["deepstarr_all_instances"]["fold_heldout"]
    ds_all_st = metrics["deepstarr_all_instances"]["student"]
    ds_ind_fh = metrics["deepstarr_indiv_instances"]["fold_heldout"]
    h_fh = metrics["huynh2023_supp2"]["fold_heldout"]
    h_st = metrics["huynh2023_supp2"]["student"]

    lines = [
        "# Variant Effect Validation Summary (Phase 2)",
        "",
        "Zero-leakage held-out chromosome fold regressors (`fold_heldout`, primary) and all-genome distilled student (`student`, secondary).",
        "",
        "## Benchmark 4: DeepSTARR Motif Mutagenesis (de Almeida et al., 2022)",
        "",
        f"- **`all_instances` (n={ds_all_fh['n_pairs']:,})**",
        f"  - Held-out Dev Spearman $\\rho$ (pan-context `Δlog1p_ATAC_center`): **{ds_all_fh['pan_context']['delta_atac_center']['dev_spearman']['est']:.4f}** (95% CI [{ds_all_fh['pan_context']['delta_atac_center']['dev_spearman']['ci95'][0]:.4f}, {ds_all_fh['pan_context']['delta_atac_center']['dev_spearman']['ci95'][1]:.4f}])",
        f"  - Held-out Hk Spearman $\\rho$: **{ds_all_fh['pan_context']['delta_atac_center']['hk_spearman']['est']:.4f}**",
        f"  - Held-out `Δp_cal` Dev / Hk Spearman $\\rho$: **{ds_all_fh['pan_context']['delta_p_cal']['dev_spearman']['est']:.4f}** / **{ds_all_fh['pan_context']['delta_p_cal']['hk_spearman']['est']:.4f}**",
        f"  - Real motif vs `ctrl_*` ablation median `|Δlog1p_ATAC|`: **{ds_all_fh['control_separation']['real_median_abs_delta_atac']:.4f}** vs **{ds_all_fh['control_separation']['ctrl_median_abs_delta_atac']:.4f}** (fold={ds_all_fh['control_separation']['fold_enrichment_real_over_ctrl']:.2f}×, MWU p={ds_all_fh['control_separation']['mwu_pval']:.2e})",
        f"  - Deleterious (`Δlog2FC <= -1.0`) vs neutral (`|Δlog2FC| <= 0.25`) AUROC: **{ds_all_fh['control_separation']['deleterious_vs_neutral_classification']['auroc']:.4f}**",
        f"  - Student Dev / Hk Spearman $\\rho$: **{ds_all_st['pan_context']['delta_atac_center']['dev_spearman']['est']:.4f}** / **{ds_all_st['pan_context']['delta_atac_center']['hk_spearman']['est']:.4f}**",
        f"- **`individual_instances` (n={ds_ind_fh['n_pairs']:,})**",
        f"  - Held-out Dev / Hk Spearman $\\rho$: **{ds_ind_fh['pan_context']['delta_atac_center']['dev_spearman']['est']:.4f}** / **{ds_ind_fh['pan_context']['delta_atac_center']['hk_spearman']['est']:.4f}**",
        "",
        "## Benchmark 3: Huynh et al. (2023) `supp2` Multi-Tissue SNPs (n=414 causal vs 828 matched controls)",
        "",
        f"- Held-out `max|Δlog1p_ATAC|` (Huynh-4 tissues `ab, o, wid, ead`) AUROC: **{h_fh['causal_vs_control']['max_abs_delta_atac_huynh4']['auroc']:.4f}** (95% CI [{h_fh['causal_vs_control']['max_abs_delta_atac_huynh4']['auroc_ci95'][0]:.4f}, {h_fh['causal_vs_control']['max_abs_delta_atac_huynh4']['auroc_ci95'][1]:.4f}]), MWU p={h_fh['causal_vs_control']['max_abs_delta_atac_huynh4']['mwu_pval']:.2e}, median enrichment **{h_fh['causal_vs_control']['max_abs_delta_atac_huynh4']['median_fold_enrichment']:.2f}×**",
        f"- Held-out non-Huynh-4 tissues AUROC: **{h_fh['causal_vs_control']['max_abs_delta_atac_nonhuynh4']['auroc']:.4f}**",
        f"- Held-out `max|Δp_cal|` (Huynh-4) AUROC: **{h_fh['causal_vs_control']['max_abs_delta_p_huynh4']['auroc']:.4f}**",
        f"- Student `max|Δlog1p_ATAC|` (Huynh-4) AUROC: **{h_st['causal_vs_control']['max_abs_delta_atac_huynh4']['auroc']:.4f}**",
        f"- `Interaction` (n={h_fh['interaction_vs_genotype']['std_huynh4']['n_interaction']}) vs `Genotype` (n={h_fh['interaction_vs_genotype']['std_huynh4']['n_genotype']}) cross-tissue SD median: **{h_fh['interaction_vs_genotype']['std_huynh4']['interaction_median']:.5f}** vs **{h_fh['interaction_vs_genotype']['std_huynh4']['genotype_median']:.5f}** (MWU p={h_fh['interaction_vs_genotype']['std_huynh4']['mwu_pval']:.3e})",
        "",
    ]
    (RES_DIR / "phase2_summary.md").write_text("\n".join(lines))


def main():
    integrity = json.loads((PROC_DIR / "phase1_integrity.json").read_text())
    huynh_meta = load_tsv(PROC_DIR / "huynh2023_supp2_meta.tsv")
    ds_all_meta = load_tsv(PROC_DIR / "deepstarr_all_meta.tsv")
    ds_indiv_meta = load_tsv(PROC_DIR / "deepstarr_indiv_meta.tsv")

    h_fh_preds = np.load(RES_DIR / "huynh2023_supp2_fold_heldout_preds.npz")
    h_st_preds = np.load(RES_DIR / "huynh2023_supp2_student_preds.npz")
    ds_fh_preds = np.load(RES_DIR / "deepstarr_fold_heldout_preds.npz")
    ds_st_preds = np.load(RES_DIR / "deepstarr_student_preds.npz")

    h_fh_eval, h_fh_arrays = eval_huynh(huynh_meta, h_fh_preds)
    h_st_eval, _ = eval_huynh(huynh_meta, h_st_preds)

    ds_all_fh = eval_deepstarr_subset(ds_all_meta, ds_fh_preds, is_all_instances=True)
    ds_all_st = eval_deepstarr_subset(ds_all_meta, ds_st_preds, is_all_instances=True)
    ds_ind_fh = eval_deepstarr_subset(ds_indiv_meta, ds_fh_preds, is_all_instances=False)
    ds_ind_st = eval_deepstarr_subset(ds_indiv_meta, ds_st_preds, is_all_instances=False)

    metrics = {
        "integrity": integrity,
        "huynh2023_supp2": {"fold_heldout": h_fh_eval, "student": h_st_eval},
        "deepstarr_all_instances": {"fold_heldout": ds_all_fh, "student": ds_all_st},
        "deepstarr_indiv_instances": {"fold_heldout": ds_ind_fh, "student": ds_ind_st},
    }
    (RES_DIR / "phase2_metrics.json").write_text(json.dumps(metrics, indent=2))
    make_figures(ds_all_meta, ds_fh_preds, ds_st_preds, ds_all_fh, h_fh_eval, h_st_eval, h_fh_arrays, huynh_meta)
    write_summary_md(metrics)
    print("WROTE phase2_metrics.json, phase2_summary.md, and figures!", flush=True)


if __name__ == "__main__":
    main()
