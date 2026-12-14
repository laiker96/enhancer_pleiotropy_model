"""Model v2 Counterfactual Dual (ATAC + H3K27ac) (GA)8.5 vs UAS Delta-Screen.

Selects honest WT-closed, 2,048 bp pioneer/Clamp/GAGAG-free windows where a single
central 17 bp (GA)8.5 motif jointly activates BOTH ATAC chromatin accessibility
AND H3K27ac histone acetylation in the same cellular context, while UAS, GA_blocked,
and dinucleotide-shuffled controls fail to induce either assay or classifier score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_delta_screen_v2 import (
    MOTIFS,
    annotate_orthologs,
    annotate_promoters,
    encode,
    eval_oof,
    log,
    merge_windows,
    mps_unit_check,
    place_replace,
    rc_codes,
)

from enhancer_pleiotropy_model.attribution import dinucleotide_shuffle, seed_for
from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.io import read_fasta, read_json, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shortlist", type=int, default=300)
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
    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    q50 = np.array([th[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)

    p1 = pd.read_csv(out_dir / "pass1_all_windows.tsv.gz", sep="\t")
    log(f"Loaded Pass 1 scores ({len(p1):,} windows) from pass1_all_windows.tsv.gz.")

    p1["d_h3_approx"] = p1["ga_h3_mean_max"] - p1["wt_h3_mean_max"]
    dual_mask = (p1["d_h3_approx"] >= 0.25) | (
        (p1["net_delta_breadth"] >= 0.30) & (p1["d_h3_approx"] >= 0.20)
    )
    cand_win = p1[dual_mask].copy()
    cand_win["merge_priority"] = cand_win["d_h3_approx"] + 0.5 * cand_win["net_delta_breadth"]
    merged = (
        merge_windows(cand_win, "merge_priority", merge_bp=1000)
        if len(cand_win)
        else pd.DataFrame()
    )
    log(
        f"Dual Pass 1 candidates: {len(cand_win):,} windows -> {len(merged):,} merged loci "
        f"(keeping top {args.shortlist})."
    )
    short = merged.head(args.shortlist).copy().reset_index(drop=True)

    # 100 random non-responder closed controls (identical sampling seed to run_delta_screen_v2.py)
    rng = np.random.default_rng(20260916)
    non_resp = p1[p1["delta_breadth_ga"].abs() < 0.05].copy()
    non_resp_merged = merge_windows(non_resp, "wt_breadth", merge_bp=1000)
    ctrl_100 = (
        non_resp_merged.iloc[
            rng.choice(len(non_resp_merged), size=min(100, len(non_resp_merged)), replace=False)
        ]
        .copy()
        .reset_index(drop=True)
    )

    log("Loading dm6.fa & 4 held-out fold conditioned_cnn regressors + calibrators...")
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")
    models, cals = {}, {}
    for fold in sorted(short["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.eval()
        cals[fold] = read_json(ckpt.parent / "regressor_calibration.json")["enhancers_plus_background_1to1"]

    mps_unit_check(models, cals, device)

    # ---- Pass 2: Strand-averaged WT, +(GA)8.5, +UAS, +GA_blocked, +shuffled ----
    log(f"Pass 2: Strand-averaged verification on top {len(short)} dual candidates on {device}...")
    t0 = time.perf_counter()
    sh_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024 : int(r.centre) + 1024]) for r in short.itertuples()])
    sh_folds = short["fold"].tolist()
    sh_ids = short["id"].tolist()

    wt_p2, wt_a2, wt_h2 = eval_oof(sh_wt, sh_folds, models, cals, device, args.batch_size)
    wt_ac2 = wt_a2[:, 12:20, :].mean(axis=1)  # [N, 8]
    wt_hm2 = wt_h2.mean(axis=1)  # [N, 8]
    wt_hp2 = wt_h2.max(axis=1)   # [N, 8]
    wt_b2 = wt_p2.sum(axis=1)

    res2 = {}
    for mname, mseq in MOTIFS.items():
        mp = encode(mseq)
        mm = rc_codes(mp)
        cp = np.stack([place_replace(sh_wt[i], mp, 0) for i in range(len(short))])
        cm = np.stack([place_replace(sh_wt[i], mm, 0) for i in range(len(short))])
        pp, ap, hp = eval_oof(cp, sh_folds, models, cals, device, args.batch_size)
        pm, am, hm = eval_oof(cm, sh_folds, models, cals, device, args.batch_size)
        res2[mname] = (0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm))

    shuf_p, shuf_m = [], []
    for i, cid in enumerate(sh_ids):
        win = sh_wt[i][INPUT_BP // 2 - 50 : INPUT_BP // 2 + 50]
        sc = dinucleotide_shuffle(win, seed_for(20260916, cid, 0))[:17]
        shuf_p.append(place_replace(sh_wt[i], sc, 0))
        shuf_m.append(place_replace(sh_wt[i], rc_codes(sc), 0))
    pp, ap, hp = eval_oof(np.stack(shuf_p), sh_folds, models, cals, device, args.batch_size)
    pm, am, hm = eval_oof(np.stack(shuf_m), sh_folds, models, cals, device, args.batch_size)
    res2["shuffled"] = (0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm))
    log(f"Pass 2 inference finished in {time.perf_counter() - t0:.1f}s.")

    # Accumulate all new columns in a dict to avoid pandas fragmentation
    base_cols = [
        "id", "chrom", "centre", "start", "end", "fold",
        "repeat_frac_1kb", "repeat_frac_2kb", "obs_atac_max_any", "obs_h3_max_any",
        "n_windows_in_cluster", "cluster_start", "cluster_end", "d_h3_approx", "merge_priority",
    ]
    out_sh = short[base_cols].copy()

    extra: dict[str, np.ndarray | list] = {
        "wt_breadth": wt_b2,
        "wt_atac_center_max": wt_ac2.max(axis=1),
        "wt_h3_mean_max": wt_hm2.max(axis=1),
        "wt_h3_peak_max": wt_hp2.max(axis=1),
        "wt_n_ctx_ge_q25": (wt_p2 >= q25[None, :]).sum(axis=1),
        "wt_n_ctx_ge_q50": (wt_p2 >= q50[None, :]).sum(axis=1),
    }
    for j, c in enumerate(CONTEXTS):
        extra[f"wt_p_{c}"] = wt_p2[:, j]
        extra[f"wt_atac_center_{c}"] = wt_ac2[:, j]
        extra[f"wt_h3_mean_{c}"] = wt_hm2[:, j]
        extra[f"wt_h3_peak_{c}"] = wt_hp2[:, j]

    summary_h3m: dict[str, np.ndarray] = {}
    summary_h3p: dict[str, np.ndarray] = {}
    summary_ac: dict[str, np.ndarray] = {}
    summary_p: dict[str, np.ndarray] = {}

    for vkey, prefix in (("GA8_5", "ga"), ("UAS", "uas"), ("GA_blocked", "blk"), ("shuffled", "shuf")):
        vp, va, vh = res2[vkey]
        vac = va[:, 12:20, :].mean(axis=1)
        vhm = vh.mean(axis=1)
        vhp = vh.max(axis=1)
        vb = vp.sum(axis=1)
        summary_p[prefix] = vp
        summary_ac[prefix] = vac
        summary_h3m[prefix] = vhm
        summary_h3p[prefix] = vhp

        extra[f"{prefix}_breadth"] = vb
        extra[f"delta_breadth_{prefix}"] = vb - wt_b2
        extra[f"{prefix}_atac_center_max"] = vac.max(axis=1)
        extra[f"delta_atac_center_max_{prefix}"] = (vac - wt_ac2).max(axis=1)
        extra[f"{prefix}_h3_mean_max"] = vhm.max(axis=1)
        extra[f"delta_h3_mean_max_{prefix}"] = (vhm - wt_hm2).max(axis=1)
        extra[f"{prefix}_h3_peak_max"] = vhp.max(axis=1)
        extra[f"delta_h3_peak_max_{prefix}"] = (vhp - wt_hp2).max(axis=1)
        extra[f"{prefix}_n_ctx_ge_q50"] = (vp >= q50[None, :]).sum(axis=1)
        for j, c in enumerate(CONTEXTS):
            extra[f"{prefix}_p_{c}"] = vp[:, j]
            extra[f"{prefix}_atac_center_{c}"] = vac[:, j]
            extra[f"{prefix}_h3_mean_{c}"] = vhm[:, j]
            extra[f"{prefix}_h3_peak_{c}"] = vhp[:, j]
            if prefix == "ga":
                extra[f"delta_h3_mean_ga_{c}"] = vhm[:, j] - wt_hm2[:, j]
                extra[f"delta_atac_center_ga_{c}"] = vac[:, j] - wt_ac2[:, j]

    # Select best_dual_ctx per locus (same-context ATAC + H3K27ac activation)
    d_ac_ga = summary_ac["ga"] - wt_ac2
    d_h3m_ga = summary_h3m["ga"] - wt_hm2
    d_h3p_ga = summary_h3p["ga"] - wt_hp2
    d_h3m_uas = summary_h3m["uas"] - wt_hm2
    d_h3m_blk = summary_h3m["blk"] - wt_hm2
    d_h3m_shuf = summary_h3m["shuf"] - wt_hm2

    n = len(short)
    best_ctx = []
    has_same_ctx = np.zeros(n, dtype=bool)
    dual_da = np.zeros(n, dtype=np.float32)
    dual_dh3m_ga = np.zeros(n, dtype=np.float32)
    dual_dh3p_ga = np.zeros(n, dtype=np.float32)
    dual_dh3m_uas = np.zeros(n, dtype=np.float32)
    dual_dh3m_blk = np.zeros(n, dtype=np.float32)
    dual_dh3m_shuf = np.zeros(n, dtype=np.float32)
    dual_ctxs_list = []

    for i in range(n):
        elig = (summary_p["ga"][i] >= q50) & (d_ac_ga[i] >= 1.5)
        if np.any(elig):
            has_same_ctx[i] = True
            masked_scores = np.where(elig, d_h3m_ga[i], -np.inf)
            j_best = int(np.argmax(masked_scores))
        else:
            j_best = int(np.argmax(d_h3m_ga[i]))
        best_ctx.append(CONTEXTS[j_best])
        dual_da[i] = d_ac_ga[i, j_best]
        dual_dh3m_ga[i] = d_h3m_ga[i, j_best]
        dual_dh3p_ga[i] = d_h3p_ga[i, j_best]
        dual_dh3m_uas[i] = d_h3m_uas[i, j_best]
        dual_dh3m_blk[i] = d_h3m_blk[i, j_best]
        dual_dh3m_shuf[i] = d_h3m_shuf[i, j_best]
        # Track all contexts where both q50 & strong ATAC+H3 gains happen simultaneously
        all_dual = [
            CONTEXTS[j]
            for j in range(len(CONTEXTS))
            if (summary_p["ga"][i, j] >= q50[j]) and (d_ac_ga[i, j] >= 1.5) and (d_h3m_ga[i, j] >= 0.45)
        ]
        dual_ctxs_list.append(",".join(all_dual))

    net_db = extra["delta_breadth_ga"] - extra["delta_breadth_uas"]
    max_ctrl_db = np.maximum.reduce([
        extra["delta_breadth_uas"],
        extra["delta_breadth_blk"],
        extra["delta_breadth_shuf"],
    ])
    db_minus_ctrl = extra["delta_breadth_ga"] - max_ctrl_db
    max_ctrl_h3 = np.maximum.reduce([dual_dh3m_uas, dual_dh3m_blk, dual_dh3m_shuf])
    dual_net_dh3 = dual_dh3m_ga - max_ctrl_h3
    dual_score = dual_dh3m_ga + 0.35 * net_db + 0.15 * dual_da

    extra.update({
        "net_delta_breadth": net_db,
        "delta_breadth_ga_minus_max_ctrl": db_minus_ctrl,
        "best_dual_ctx": best_ctx,
        "dual_active_ctxs": dual_ctxs_list,
        "has_same_ctx_dual": has_same_ctx,
        "dual_delta_atac_ga": dual_da,
        "dual_delta_h3_mean_ga": dual_dh3m_ga,
        "dual_delta_h3_peak_ga": dual_dh3p_ga,
        "dual_delta_h3_mean_uas": dual_dh3m_uas,
        "dual_delta_h3_mean_blk": dual_dh3m_blk,
        "dual_delta_h3_mean_shuf": dual_dh3m_shuf,
        "dual_net_delta_h3": dual_net_dh3,
        "dual_score": dual_score,
    })

    out_sh = pd.concat([out_sh, pd.DataFrame(extra, index=out_sh.index)], axis=1)

    # Strict Dual ATAC + H3K27ac Proto-Enhancer criteria
    m_honest = (
        (out_sh["wt_atac_center_max"] < 2.0)
        & (out_sh["wt_h3_mean_max"] < 2.0)
        & (out_sh["wt_n_ctx_ge_q25"] == 0)
    )
    m_dual_act = (
        out_sh["has_same_ctx_dual"]
        & (out_sh["dual_delta_h3_mean_ga"] >= 0.45)
        & (out_sh["dual_delta_h3_peak_ga"] >= 0.70)
        & (out_sh["delta_breadth_ga"] >= 0.60)
    )
    m_spec = (
        (out_sh["delta_breadth_uas"] < 0.25)
        & (out_sh["delta_breadth_blk"] < 0.25)
        & (out_sh["delta_breadth_shuf"] < 0.25)
        & (out_sh["delta_breadth_ga_minus_max_ctrl"] >= 0.60)
        & (out_sh["dual_delta_h3_mean_uas"] < 0.30)
        & (out_sh["dual_delta_h3_mean_blk"] < 0.30)
        & (out_sh["dual_delta_h3_mean_shuf"] < 0.30)
        & (out_sh["dual_net_delta_h3"] >= 0.40)
    )
    out_sh["pass_honest_wt_dual"] = m_honest
    out_sh["pass_dual_activation"] = m_dual_act
    out_sh["pass_dual_control_spec"] = m_spec
    out_sh["pass_dual_delta"] = m_honest & m_dual_act & m_spec

    log("Annotating nearest TSS & context-matched promoter openness...")
    out_sh = annotate_promoters(out_sh, v2_dir / "closed/promoter_openness.tsv.gz", q50, q25)
    out_sh["matched_tss_dual_ctx"] = [
        bool(r._asdict().get(f"tss_open_{r.best_dual_ctx}", False))
        for r in out_sh.itertuples()
    ]
    out_sh = out_sh.sort_values(
        ["pass_dual_delta", "dual_score"], ascending=[False, False]
    ).reset_index(drop=True)
    out_sh.to_csv(out_dir / "dual_shortlist.tsv.gz", sep="\t", index=False)

    passing = out_sh[out_sh["pass_dual_delta"]].copy().reset_index(drop=True)
    log(
        f"Pass 2 cascade on top {len(out_sh)} merged loci: "
        f"honest_wt={int(m_honest.sum())}, +dual_act={int((m_honest & m_dual_act).sum())}, "
        f"+control_spec={len(passing)}"
    )

    mod_summary = json.loads((v2_dir / "moderate/summary.json").read_text())
    if len(passing):
        log(f"Running 4-species ortholog annotation on {len(passing)} dual loci vs {len(ctrl_100)} non-responder controls...")
        passing, sp_summary = annotate_orthologs(
            passing, ctrl_100, root / "comparative", root / "motifs/JASPAR2024_CORE_insects.meme", mod_summary
        )
    else:
        sp_summary = {}

    passing.to_csv(out_dir / "dual_proto_enhancers.tsv.gz", sep="\t", index=False)
    passing[["chrom", "start", "end", "id", "centre"]].sort_values(["chrom", "start"]).to_csv(
        out_dir / "dual_proto_enhancers.bed", sep="\t", index=False, header=False
    )

    # Check overlap with initial ATAC-ranked delta_proto_enhancers
    prev_ids = set(pd.read_csv(out_dir / "delta_proto_enhancers.tsv.gz", sep="\t")["id"].tolist())
    overlap_prev = int(passing["id"].isin(prev_ids).sum()) if len(passing) else 0

    summary = {
        "pass1_counts": {
            "pool_honest_closed": int(len(p1)),
            "dual_responders_windows": int(len(cand_win)),
            "merged_loci": int(len(merged)),
            "shortlist_evaluated": int(len(out_sh)),
        },
        "pass2_cascade": {
            "shortlist": int(len(out_sh)),
            "honest_wt_dual": int(m_honest.sum()),
            "dual_atac_h3_activation": int((m_honest & m_dual_act).sum()),
            "strict_dual_passing": int(len(passing)),
            "overlap_with_initial_85": overlap_prev,
        },
        "passing_breakdown": {
            "n_passing": int(len(passing)),
            "matched_tss_ge1": int((passing["matched_tss_contexts_ga"] >= 1).sum()) if len(passing) else 0,
            "matched_tss_dual_ctx": int(passing["matched_tss_dual_ctx"].sum()) if len(passing) else 0,
            "tss_in_05_5kb": int(passing["tss_in_05_5kb"].sum()) if len(passing) else 0,
            "tss_in_05_10kb": int(passing["tss_in_05_10kb"].sum()) if len(passing) else 0,
            "tss_in_05_10kb_matched_tss": int(
                (passing["tss_in_05_10kb"] & (passing["matched_tss_contexts_ga"] >= 1)).sum()
            ) if len(passing) else 0,
            "median_wt_breadth": float(passing["wt_breadth"].median()) if len(passing) else None,
            "median_ga_breadth": float(passing["ga_breadth"].median()) if len(passing) else None,
            "median_uas_breadth": float(passing["uas_breadth"].median()) if len(passing) else None,
            "median_dual_delta_atac_ga": float(passing["dual_delta_atac_ga"].median()) if len(passing) else None,
            "median_dual_delta_h3_mean_ga": float(passing["dual_delta_h3_mean_ga"].median()) if len(passing) else None,
            "median_dual_delta_h3_peak_ga": float(passing["dual_delta_h3_peak_ga"].median()) if len(passing) else None,
            "median_dual_delta_h3_mean_uas": float(passing["dual_delta_h3_mean_uas"].median()) if len(passing) else None,
            "best_dual_ctx_counts": passing["best_dual_ctx"].value_counts().to_dict() if len(passing) else {},
        },
        "ortholog_summary": sp_summary,
    }
    write_json(out_dir / "dual_summary.json", summary)
    log(
        f"Done. Wrote {len(passing)} strict dual ATAC+H3K27ac proto-enhancers -> "
        f"{out_dir / 'dual_proto_enhancers.tsv.gz'}"
    )


if __name__ == "__main__":
    main()
