"""In-silico pioneer-motif insertion mutagenesis (central panel + positional scan)
on Model v2 Moderate-Prediction Closed-Tier proto-enhancers and matched nulls.

Strictly evaluates every locus with its own held-out 4-fold `conditioned_cnn` regressor
and `joint_cross_ctx_sat` calibrator, plus a distilled student cross-check on strict_2kb
candidates and matched nulls.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from memelite import fimo
from memelite.io import read_meme
import numpy as np
import pandas as pd
import pyBigWig
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
import torch

from enhancer_pleiotropy_model.attribution import dinucleotide_shuffle, seed_for
from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, read_fasta, read_json, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import apply_calibrator, predict_regressor_codes

MOTIFS = {
    "GA8_5": "GAGAGAGAGAGAGAGAG",       # 17 bp, canonical (GA)8.5
    "Trl_9bp": "AAGAGAGAG",               #  9 bp, JASPAR MA0205.3 consensus
    "Clamp": "GAGCGAGCGAGAGA",            # 14 bp, JASPAR MA1700.1 consensus
    "grh": "AAACCAGTTT",                  # 10 bp, JASPAR MA1457.2 consensus
    "Zelda": "CAGGTAG",                   #  7 bp, JASPAR MA1462.2 consensus
    "UAS": "CGGAGTACTGTCCTCCG",           # 17 bp, GAL4 UAS negative control
    "GA_blocked": "GGGGGGGGGAAAAAAAA",    # 17 bp, composition-matched non-periodic control
}
PIONEER_MOTIFS = ("GA8_5", "Trl_9bp", "Clamp", "grh", "Zelda")
CONTROLS = ("UAS", "GA_blocked", "shuffled")
ALL_VARIANTS = PIONEER_MOTIFS + CONTROLS
OFFSETS = list(range(-500, 501, 100))

GA_RUN_BOTH = re.compile(r"(?:GA){3,}G?|(?:AG){3,}A?|(?:TC){3,}T?|(?:CT){3,}C?", re.IGNORECASE)
GAGAG_RE = re.compile(r"GAGAG|CTCTC", re.IGNORECASE)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def encode(seq: str) -> np.ndarray:
    arr = LOOKUP[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    return np.where(arr > 3, 0, arr).astype(np.uint8)


def rc_codes(codes: np.ndarray) -> np.ndarray:
    return (3 - codes[::-1]).astype(np.uint8)


def place_replace(wild: np.ndarray, motif: np.ndarray, offset: int = 0) -> np.ndarray:
    centre = INPUT_BP // 2 + offset
    begin = centre - len(motif) // 2
    if begin < 0 or begin + len(motif) > INPUT_BP:
        raise ValueError(f"Offset {offset} puts motif out of bounds")
    out = wild.copy()
    out[begin:begin + len(motif)] = motif
    return out


def ga_longest(seq: str) -> int:
    runs = [m.end() - m.start() for m in GA_RUN_BOTH.finditer(seq)]
    return max(runs, default=0)


def sample_matched_null_2kb(
    dm6: dict[str, str],
    scan_dir: Path,
    atlas: Path,
    meme_path: Path,
    q25: np.ndarray,
    atac_ceiling: float,
    h3_ceiling: float,
    chrom_to_fold: dict[str, str],
    n_target: int = 44,
    seed: int = 20260916,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dhs_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed").items()}
    bl_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(atlas / "reference/dm6.blacklist.bed").items()}
    all_motifs = read_meme(str(meme_path))
    wanted4 = {k: v for k, v in all_motifs.items() if k.split()[-1] in ("Trl", "grh", "Clamp", "vfl")}
    labels = [k.split()[-1] for k in wanted4]

    pool = []
    for npz in sorted(scan_dir.glob("*.npz")):
        chrom = npz.stem
        with np.load(npz, allow_pickle=False) as d:
            centres = d["centre"]
            p = d["p"].astype(np.float32)
        low_idx = np.flatnonzero((p < q25).all(axis=1))
        if not len(low_idx):
            continue
        pick = rng.choice(low_idx, size=min(8000, len(low_idx)), replace=False)
        cd, cb = dhs_idx.get(chrom), bl_idx.get(chrom)
        cseq = dm6.get(chrom, "")
        for idx in pick:
            cpos = int(centres[idx])
            if cpos - 1024 < 0 or cpos + 1024 > len(cseq):
                continue
            if (cb and cb.overlaps(cpos - 500, cpos + 500)) or (cd and cd.overlaps(cpos - 500, cpos + 500)):
                continue
            s2048 = cseq[cpos - 1024:cpos + 1024].upper()
            if len(s2048) != 2048 or set(s2048) - {"A", "C", "G", "T"}:
                continue
            if ga_longest(s2048) >= 8 or GAGAG_RE.search(s2048):
                continue
            pool.append({
                "id": f"null_{chrom}:{cpos}",
                "chrom": chrom,
                "start": cpos - 500,
                "end": cpos + 500,
                "centre": cpos,
                "fold": chrom_to_fold[chrom],
                "seq_2kb": s2048,
            })

    rng.shuffle(pool)
    pool = pool[:min(len(pool), n_target * 20)]
    cand_df = pd.DataFrame(pool)

    # FIMO over 2,048 bp
    codes = np.stack([encode(s) for s in cand_df["seq_2kb"]])
    oh = torch.nn.functional.one_hot(torch.as_tensor(codes.astype(np.int64)), 4).permute(0, 2, 1).float()
    hits = fimo(wanted4, oh, threshold=1e-4, dim=0)
    keep = np.ones(len(cand_df), dtype=bool)
    for lbl, hdf in zip(labels, hits):
        if len(hdf):
            bad = np.unique(hdf["sequence_name"].to_numpy().astype(int))
            keep[bad] = False
    cand_df = cand_df[keep].reset_index(drop=True)
    cand_df = cand_df.head(n_target * 4).reset_index(drop=True)

    # BigWig ATAC & H3K27ac check across all 8 contexts (central 500 bp)
    bw_dir = atlas / "regulatory/normalized_mean_bigwig"
    pass_sig = np.ones(len(cand_df), dtype=bool)
    max_a = np.zeros(len(cand_df), dtype=np.float32)
    max_h = np.zeros(len(cand_df), dtype=np.float32)
    for assay, ceil, arr in (("atac", atac_ceiling, max_a), ("h3k27ac", h3_ceiling, max_h)):
        for c in CONTEXTS:
            h = pyBigWig.open(str(bw_dir / f"{c}.{assay}.mean.background_tmm.bw"))
            csizes = h.chroms()
            for i, (chrom, ctr) in enumerate(zip(cand_df["chrom"], cand_df["centre"])):
                if not pass_sig[i]:
                    continue
                clen = csizes.get(chrom)
                if clen is None:
                    pass_sig[i] = False
                    continue
                v = h.stats(chrom, max(0, int(ctr) - 500 // 2), min(clen, int(ctr) + 500 // 2), type="max")[0]
                fv = 0.0 if v is None else float(v)
                if fv > arr[i]:
                    arr[i] = fv
                if fv >= ceil:
                    pass_sig[i] = False
            h.close()

    cand_df["atac_max_any"] = max_a
    cand_df["h3k27ac_max_any"] = max_h
    cand_df = cand_df[pass_sig].head(n_target).reset_index(drop=True)
    if len(cand_df) < n_target:
        raise RuntimeError(f"Only found {len(cand_df)} matched_null_2kb regions (needed {n_target})")
    return cand_df.drop(columns=["seq_2kb"])


def build_central_variants(ids: list[str], wild_codes: np.ndarray, seed: int = 20260916) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n = len(ids)
    out = {}
    for mname, mseq in MOTIFS.items():
        mc_p = encode(mseq)
        mc_m = rc_codes(mc_p)
        arr_p = np.stack([place_replace(wild_codes[i], mc_p, 0) for i in range(n)])
        arr_m = np.stack([place_replace(wild_codes[i], mc_m, 0) for i in range(n)])
        out[mname] = (arr_p, arr_m)

    shuf_p, shuf_m = [], []
    for i, cid in enumerate(ids):
        win = wild_codes[i][INPUT_BP // 2 - 50:INPUT_BP // 2 + 50]
        sc = dinucleotide_shuffle(win, seed_for(seed, cid, 0))[:17]
        shuf_p.append(place_replace(wild_codes[i], sc, 0))
        shuf_m.append(place_replace(wild_codes[i], rc_codes(sc), 0))
    out["shuffled"] = (np.stack(shuf_p), np.stack(shuf_m))
    return out


def eval_oof_tracks(
    codes: np.ndarray,
    folds: list[str],
    models: dict,
    cals: dict,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate codes strictly with each row's OOF fold model & calibrator."""
    n = len(codes)
    pa = np.empty((n, 32, len(CONTEXTS)), dtype=np.float32)
    ph = np.empty((n, 24, len(CONTEXTS)), dtype=np.float32)
    probs = np.empty((n, len(CONTEXTS)), dtype=np.float32)
    folds_arr = np.asarray(folds)
    for fold in sorted(set(folds)):
        idx = np.flatnonzero(folds_arr == fold)
        a_f, h_f = predict_regressor_codes(models[fold], codes[idx], device, batch_size=batch_size)
        p_f = apply_calibrator(a_f, h_f, cals[fold]).astype(np.float32)
        pa[idx] = a_f
        ph[idx] = h_f
        probs[idx] = p_f
    return probs, pa, ph


def summarize_metrics(
    meta: pd.DataFrame,
    probs: np.ndarray,
    pa: np.ndarray,
    ph: np.ndarray,
    variant: str,
    q50: np.ndarray,
    wt_ref: pd.DataFrame | None = None,
    offset: int | None = None,
) -> pd.DataFrame:
    atac_mean = pa.mean(axis=1)               # [N, 8]
    atac_center = pa[:, 12:20, :].mean(axis=1) # [N, 8]
    h3_mean = ph.mean(axis=1)                 # [N, 8]
    breadth = probs.sum(axis=1)
    n_ge_q50 = (probs >= q50[None, :]).sum(axis=1)

    rows = []
    for i, r in enumerate(meta.itertuples()):
        row = {
            "id": r.id,
            "cohort": r.cohort,
            "is_strict_2kb": bool(r.is_strict_2kb),
            "fold": r.fold,
            "nearest_gene_name": getattr(r, "nearest_gene_name", ""),
            "tss_distance_bp": getattr(r, "tss_distance_bp", np.nan),
            "matched_tss_contexts": getattr(r, "matched_tss_contexts", np.nan),
            "variant": variant,
            "predicted_breadth": float(breadth[i]),
            "n_ctx_ge_q50": int(n_ge_q50[i]),
            "converted_ge1_q50": bool(n_ge_q50[i] >= 1),
            "converted_ge3_q50": bool(n_ge_q50[i] >= 3),
            "atac_mean_all": float(atac_mean[i].mean()),
            "atac_center_all": float(atac_center[i].mean()),
            "h3_mean_all": float(h3_mean[i].mean()),
        }
        if offset is not None:
            row["offset"] = int(offset)
        for j, c in enumerate(CONTEXTS):
            row[f"p_{c}"] = float(probs[i, j])
            row[f"atac_mean_{c}"] = float(atac_mean[i, j])
            row[f"atac_center_{c}"] = float(atac_center[i, j])
            row[f"h3_mean_{c}"] = float(h3_mean[i, j])
        rows.append(row)
    df = pd.DataFrame(rows)
    if wt_ref is not None:
        df["delta_breadth"] = df["predicted_breadth"] - wt_ref["predicted_breadth"].to_numpy()
        df["delta_atac_mean"] = df["atac_mean_all"] - wt_ref["atac_mean_all"].to_numpy()
        df["delta_atac_center"] = df["atac_center_all"] - wt_ref["atac_center_all"].to_numpy()
        df["delta_h3_mean"] = df["h3_mean_all"] - wt_ref["h3_mean_all"].to_numpy()
        for c in CONTEXTS:
            df[f"delta_p_{c}"] = df[f"p_{c}"] - wt_ref[f"p_{c}"].to_numpy()
            df[f"delta_atac_center_{c}"] = df[f"atac_center_{c}"] - wt_ref[f"atac_center_{c}"].to_numpy()
    else:
        df["delta_breadth"] = 0.0
        df["delta_atac_mean"] = 0.0
        df["delta_atac_center"] = 0.0
        df["delta_h3_mean"] = 0.0
        for c in CONTEXTS:
            df[f"delta_p_{c}"] = 0.0
            df[f"delta_atac_center_{c}"] = 0.0
    return df


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = diff[diff != 0.0]
    if len(nz) < 1:
        return {"n": int(len(diff)), "median_diff": float(np.median(diff)), "stat": None, "p_value": 1.0}
    stat, pval = wilcoxon(diff, alternative="two-sided")
    return {"n": int(len(diff)), "median_diff": float(np.median(diff)), "mean_diff": float(np.mean(diff)), "stat": float(stat), "p_value": float(pval)}


def safe_mwu(a: np.ndarray, b: np.ndarray) -> dict:
    stat, pval = mannwhitneyu(a, b, alternative="two-sided")
    return {"n_a": int(len(a)), "n_b": int(len(b)), "med_a": float(np.median(a)), "med_b": float(np.median(b)), "stat": float(stat), "p_value": float(pval)}


def main() -> None:
    root = Path("/Users/i_laiker/Downloads/model_pleiotropy")
    repo = root / "repo"
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    mod_dir = repo / "analysis/proto_enhancers_v2/moderate"
    scan_dir = repo / "analysis/proto_enhancers_v2/genome"
    device = torch.device("cpu")

    th = json.loads((mod_dir / "thresholds_moderate_v2.json").read_text())["contexts"]
    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    q50 = np.array([th[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)
    cas = json.loads((repo / "analysis/proto_enhancers_v2/closed/cascade.json").read_text())
    atac_ceil = float(cas["ceilings"]["atac"])
    h3_ceil = float(cas["ceilings"]["h3k27ac"])
    chrom_to_fold = json.loads((scan_dir / "scan.json").read_text())["chrom_to_fold"]

    log("Loading 44 moderate_1kb regions (including 11 strict_2kb) & dm6 genome...")
    strict_df = pd.read_csv(mod_dir / "proto_enhancers_annotated.tsv.gz", sep="\t")
    strict_ids = set(strict_df["id"].tolist())
    all_df = pd.read_csv(mod_dir / "moderate_non_dhs_all.tsv.gz", sep="\t")
    m_1kb = (
        all_df["valid_dm6_seq_1kb"]
        & all_df["pass_atac"]
        & all_df["pass_h3k27ac"]
        & (~all_df["mel_1kb_has_Trl"])
        & (~all_df["mel_1kb_has_ga_run"])
        & (~all_df["mel_1kb_has_grh"])
        & (~all_df["mel_1kb_has_Clamp"])
        & (~all_df["mel_1kb_has_vfl"])
        & (~all_df["mel_1kb_has_gagag"])
    )
    mod44 = all_df[m_1kb].copy().reset_index(drop=True)
    mod44["is_strict_2kb"] = mod44["id"].isin(strict_ids)
    mod44["cohort"] = np.where(mod44["is_strict_2kb"], "strict_2kb", "moderate_1kb_only")
    assert len(mod44) == 44 and int(mod44["is_strict_2kb"].sum()) == 11

    dm6, _ = read_fasta(atlas / "reference/dm6.fa")

    log("Sampling 44 matched_null_2kb regions (closed, low-score, 2048 bp pioneer-free)...")
    null44 = sample_matched_null_2kb(dm6, scan_dir, atlas, root / "motifs/JASPAR2024_CORE_insects.meme",
                                     q25, atac_ceil, h3_ceil, chrom_to_fold, n_target=44, seed=20260916)
    null44["is_strict_2kb"] = False
    null44["cohort"] = "matched_null_2kb"

    meta = pd.concat([
        mod44[["id", "chrom", "start", "end", "centre", "fold", "cohort", "is_strict_2kb", "nearest_gene_name", "tss_distance_bp", "matched_tss_contexts"]],
        null44[["id", "chrom", "start", "end", "centre", "fold", "cohort", "is_strict_2kb"]],
    ], ignore_index=True)

    wild_codes = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024:int(r.centre) + 1024]) for r in meta.itertuples()])
    folds_list = meta["fold"].tolist()
    ids_list = meta["id"].tolist()

    log("Loading 4 held-out v2 fold models & joint_cross_ctx_sat calibrators...")
    models, cals = {}, {}
    for fold in sorted(set(folds_list)):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.to(device).eval()
        cals[fold] = read_json(ckpt.parent / "regressor_calibration.json")["enhancers_plus_background_1to1"]

    # ---- Part A: Central Motif Replacement (offset = 0, strand-averaged) ----
    log("Part A: Evaluating WT + 8 central variants (strand-averaged) on 88 regions...")
    wt_p, wt_a, wt_h = eval_oof_tracks(wild_codes, folds_list, models, cals, device)
    wt_df = summarize_metrics(meta, wt_p, wt_a, wt_h, "WT", q50, wt_ref=None)

    variants = build_central_variants(ids_list, wild_codes, seed=20260916)
    all_central = [wt_df]
    for vname in ALL_VARIANTS:
        log(f"  Evaluating central {vname}...")
        cp, cm = variants[vname]
        pp, ap, hp = eval_oof_tracks(cp, folds_list, models, cals, device)
        pm, am, hm = eval_oof_tracks(cm, folds_list, models, cals, device)
        all_central.append(summarize_metrics(meta, 0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm), vname, q50, wt_ref=wt_df))

    central_df = pd.concat(all_central, ignore_index=True)
    central_df.to_csv(mod_dir / "mutagenesis_central_v2.tsv.gz", sep="\t", index=False)

    # ---- Distilled student cross-check on 11 strict_2kb + 11 matched_null_2kb ----
    log("Running distilled student cross-check on 11 strict_2kb + 11 matched_null_2kb...")
    student_ckpt = repo / "runs_v2/all_genome/student/conditioned_cnn/best_model.pt"
    student_model, _ = load_regressor(student_ckpt)
    set_unpadded(student_model)
    student_model = student_model.to(device).eval()

    sub_idx = np.concatenate([
        np.flatnonzero(meta["cohort"].to_numpy() == "strict_2kb"),
        np.flatnonzero(meta["cohort"].to_numpy() == "matched_null_2kb")[:11],
    ])
    st_wt_a, st_wt_h = predict_regressor_codes(student_model, wild_codes[sub_idx], device, batch_size=32)
    st_wt_ac = st_wt_a[:, 12:20, :].mean(axis=(1, 2))
    st_wt_hm = st_wt_h.mean(axis=(1, 2))

    student_crosscheck = {}
    for vname in ("GA8_5", "grh", "Zelda", "UAS"):
        cp, cm = variants[vname]
        ap, hp = predict_regressor_codes(student_model, cp[sub_idx], device, batch_size=32)
        am, hm = predict_regressor_codes(student_model, cm[sub_idx], device, batch_size=32)
        dac_st = (0.5 * (ap + am))[:, 12:20, :].mean(axis=(1, 2)) - st_wt_ac
        dhm_st = (0.5 * (hp + hm)).mean(axis=(1, 2)) - st_wt_hm

        oof_sub = central_df[(central_df["variant"] == vname)].iloc[sub_idx]
        dac_oof = oof_sub["delta_atac_center"].to_numpy()
        dhm_oof = oof_sub["delta_h3_mean"].to_numpy()

        student_crosscheck[vname] = {
            "n": int(len(sub_idx)),
            "delta_atac_center_spearman_r": float(spearmanr(dac_oof, dac_st).statistic),
            "delta_atac_center_spearman_p": float(spearmanr(dac_oof, dac_st).pvalue),
            "delta_atac_center_pearson_r": float(pearsonr(dac_oof, dac_st).statistic),
            "delta_h3_mean_spearman_r": float(spearmanr(dhm_oof, dhm_st).statistic),
            "delta_h3_mean_pearson_r": float(pearsonr(dhm_oof, dhm_st).statistic),
            "oof_median_delta_atac_center_strict11": float(np.median(dac_oof[:11])),
            "student_median_delta_atac_center_strict11": float(np.median(dac_st[:11])),
            "oof_median_delta_atac_center_null11": float(np.median(dac_oof[11:])),
            "student_median_delta_atac_center_null11": float(np.median(dac_st[11:])),
        }

    # ---- Part B: Positional Insertion Scan (-500..+500 step 100 bp) ----
    log("Part B: Positional insertion scan (-500..+500 bp, step 100 bp) on 11 strict_2kb + 22 matched_null_2kb...")
    pos_idx = np.concatenate([
        np.flatnonzero(meta["cohort"].to_numpy() == "strict_2kb"),
        np.flatnonzero(meta["cohort"].to_numpy() == "matched_null_2kb")[:22],
    ])
    pos_meta = meta.iloc[pos_idx].reset_index(drop=True)
    pos_wt_ref = wt_df.iloc[pos_idx].reset_index(drop=True)
    pos_folds = pos_meta["fold"].tolist()
    pos_wild = wild_codes[pos_idx]

    pos_rows = []
    for mname in ("GA8_5", "UAS"):
        mc_p = encode(MOTIFS[mname])
        mc_m = rc_codes(mc_p)
        log(f"  Positional scan motif {mname} across {len(OFFSETS)} offsets...")
        for off in OFFSETS:
            cp = np.stack([place_replace(pos_wild[i], mc_p, off) for i in range(len(pos_wild))])
            cm = np.stack([place_replace(pos_wild[i], mc_m, off) for i in range(len(pos_wild))])
            pp, ap, hp = eval_oof_tracks(cp, pos_folds, models, cals, device)
            pm, am, hm = eval_oof_tracks(cm, pos_folds, models, cals, device)
            pos_rows.append(summarize_metrics(pos_meta, 0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm), mname, q50, wt_ref=pos_wt_ref, offset=off))

    pos_df = pd.concat(pos_rows, ignore_index=True)
    pos_df.to_csv(mod_dir / "mutagenesis_positional_v2.tsv.gz", sep="\t", index=False)

    # ---- Compute Summary Statistics & Hypothesis Tests ----
    log("Computing summary statistics and Wilcoxon / Mann-Whitney tests...")
    cohort_masks = {
        "strict_2kb": central_df["is_strict_2kb"],
        "moderate_1kb": central_df["cohort"].isin(["strict_2kb", "moderate_1kb_only"]),
        "matched_null_2kb": central_df["cohort"] == "matched_null_2kb",
    }

    central_summary = {}
    for cname, cmask in cohort_masks.items():
        by_var = {}
        sub_c = central_df[cmask]
        for vname in ("WT",) + ALL_VARIANTS:
            sv = sub_c[sub_c["variant"] == vname]
            by_var[vname] = {
                "n": int(len(sv)),
                "median_breadth": float(sv["predicted_breadth"].median()),
                "median_delta_breadth": float(sv["delta_breadth"].median()),
                "mean_delta_breadth": float(sv["delta_breadth"].mean()),
                "median_delta_atac_center": float(sv["delta_atac_center"].median()),
                "mean_delta_atac_center": float(sv["delta_atac_center"].mean()),
                "median_delta_h3_mean": float(sv["delta_h3_mean"].median()),
                "mean_delta_h3_mean": float(sv["delta_h3_mean"].mean()),
                "converted_ge1_q50": int(sv["converted_ge1_q50"].sum()),
                "pct_converted_ge1_q50": round(100.0 * float(sv["converted_ge1_q50"].mean()), 1),
                "converted_ge3_q50": int(sv["converted_ge3_q50"].sum()),
                "pct_converted_ge3_q50": round(100.0 * float(sv["converted_ge3_q50"].mean()), 1),
            }
        central_summary[cname] = by_var

    wilcoxon_tests = {}
    for cname in ("strict_2kb", "moderate_1kb"):
        sub_c = central_df[cohort_masks[cname]]
        wt_order = sub_c[sub_c["variant"] == "WT"]["id"].tolist()
        tests_c = {}
        for mname in PIONEER_MOTIFS:
            am = sub_c[sub_c["variant"] == mname].set_index("id").loc[wt_order]
            tests_c[mname] = {}
            for ctrl in CONTROLS:
                ac = sub_c[sub_c["variant"] == ctrl].set_index("id").loc[wt_order]
                tests_c[mname][f"vs_{ctrl}"] = {
                    "delta_breadth": safe_wilcoxon(am["delta_breadth"].to_numpy(), ac["delta_breadth"].to_numpy()),
                    "delta_atac_center": safe_wilcoxon(am["delta_atac_center"].to_numpy(), ac["delta_atac_center"].to_numpy()),
                    "delta_h3_mean": safe_wilcoxon(am["delta_h3_mean"].to_numpy(), ac["delta_h3_mean"].to_numpy()),
                }
        wilcoxon_tests[cname] = tests_c

    mwu_tests = {}
    for cname in ("strict_2kb", "moderate_1kb"):
        sub_c = central_df[cohort_masks[cname]]
        sub_n = central_df[cohort_masks["matched_null_2kb"]]
        tests_m = {}
        for mname in ALL_VARIANTS:
            sc = sub_c[sub_c["variant"] == mname]
            sn = sub_n[sub_n["variant"] == mname]
            tests_m[mname] = {
                "delta_breadth": safe_mwu(sc["delta_breadth"].to_numpy(), sn["delta_breadth"].to_numpy()),
                "delta_atac_center": safe_mwu(sc["delta_atac_center"].to_numpy(), sn["delta_atac_center"].to_numpy()),
                "delta_h3_mean": safe_mwu(sc["delta_h3_mean"].to_numpy(), sn["delta_h3_mean"].to_numpy()),
            }
        mwu_tests[f"{cname}_vs_matched_null_2kb"] = tests_m

    ctx_matrices = {}
    for cname in ("strict_2kb", "moderate_1kb"):
        sub_c = central_df[cohort_masks[cname]]
        dp_mat, da_mat = {}, {}
        for mname in ALL_VARIANTS:
            sm = sub_c[sub_c["variant"] == mname]
            dp_mat[mname] = {c: round(float(sm[f"delta_p_{c}"].mean()), 4) for c in CONTEXTS}
            da_mat[mname] = {c: round(float(sm[f"delta_atac_center_{c}"].mean()), 4) for c in CONTEXTS}
        ctx_matrices[cname] = {"mean_delta_p": dp_mat, "mean_delta_atac_center": da_mat}

    pos_summary = {}
    for cname, mask in (("strict_2kb", pos_df["is_strict_2kb"]), ("matched_null_2kb", pos_df["cohort"] == "matched_null_2kb")):
        sub_p = pos_df[mask]
        by_m = {}
        for mname in ("GA8_5", "UAS"):
            sm = sub_p[sub_p["variant"] == mname]
            by_off = {}
            for off in OFFSETS:
                so = sm[sm["offset"] == off]
                by_off[str(off)] = {
                    "median_delta_breadth": float(so["delta_breadth"].median()),
                    "median_delta_atac_center": float(so["delta_atac_center"].median()),
                    "median_delta_h3_mean": float(so["delta_h3_mean"].median()),
                    "pct_converted_ge1_q50": round(100.0 * float(so["converted_ge1_q50"].mean()), 1),
                    "pct_converted_ge3_q50": round(100.0 * float(so["converted_ge3_q50"].mean()), 1),
                }
            # Per-region peak over offsets
            peak_rows = []
            for cid, grp in sm.groupby("id"):
                best = grp.loc[grp["delta_breadth"].idxmax()]
                peak_rows.append({"id": cid, "best_offset": int(best["offset"]), "peak_delta_breadth": float(best["delta_breadth"]), "peak_converted_ge3_q50": bool(best["converted_ge3_q50"])})
            by_m[mname] = {
                "by_offset": by_off,
                "median_peak_delta_breadth": float(np.median([x["peak_delta_breadth"] for x in peak_rows])),
                "pct_any_offset_converted_ge3_q50": round(100.0 * float(np.mean([x["peak_converted_ge3_q50"] for x in peak_rows])), 1),
                "per_region_peak": peak_rows,
            }
        pos_summary[cname] = by_m

    write_json(mod_dir / "mutagenesis_summary_v2.json", {
        "cohorts": {"strict_2kb": 11, "moderate_1kb": 44, "matched_null_2kb": 44},
        "motifs": MOTIFS,
        "central_summary": central_summary,
        "wilcoxon_tests": wilcoxon_tests,
        "mwu_tests": mwu_tests,
        "context_specificity": ctx_matrices,
        "student_crosscheck": student_crosscheck,
        "positional_summary": pos_summary,
    })
    log("Done. Saved central TSV, positional TSV, and mutagenesis_summary_v2.json.")


if __name__ == "__main__":
    main()
