"""Model v2 Counterfactual (GA)8.5 vs UAS Delta-Screen (run locally on MPS).

Evaluates strictly out-of-fold 4-fold `conditioned_cnn` regressors and
`joint_cross_ctx_sat` calibrators on the honest WT-closed, 2,048 bp pioneer-free
genome pool (`pool_honest_closed.tsv.gz`):
  - Pass 1: Central single-copy +(GA)8.5 vs +UAS across all honest closed windows.
  - Merge responders within 1 kb -> top 250 non-overlapping loci.
  - Pass 2: Strand-averaged WT, +(GA)8.5, +UAS, +GA_blocked, +shuffled verification,
    strict specificity filtering, nearest-TSS & 4-species ortholog annotation.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import time

from memelite import fimo
from memelite.io import read_meme
import numpy as np
import pandas as pd
import pyBigWig
from pyliftover import LiftOver
from scipy.stats import fisher_exact
import torch

from enhancer_pleiotropy_model.attribution import dinucleotide_shuffle, seed_for
from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import read_fasta, read_json, write_json
from enhancer_pleiotropy_model.models import load_regressor, set_unpadded
from enhancer_pleiotropy_model.regressor_calibration import apply_calibrator, predict_regressor_codes

MOTIFS = {
    "GA8_5": "GAGAGAGAGAGAGAGAG",
    "UAS": "CGGAGTACTGTCCTCCG",
    "GA_blocked": "GGGGGGGGGAAAAAAAA",
}
GA_RUN_BOTH = re.compile(r"(?:GA){3,}G?|(?:AG){3,}A?|(?:TC){3,}T?|(?:CT){3,}C?", re.IGNORECASE)
GAGAG_RE = re.compile(r"GAGAG|CTCTC", re.IGNORECASE)

ORTHOLOG_SPECIES = {
    "simulans": {
        "short": "sim",
        "genome": "droSim1.fa.gz",
        "chain": "dm6ToDroSim1.over.chain.gz",
        "bigwigs": ["dsim_rep1.bw"],
        "track_name": lambda c: c[3:] if c.startswith("chr") else c,
        "my": 5,
    },
    "persimilis": {
        "short": "per",
        "genome": "droPer1.fa.gz",
        "chain": "dm6ToDroPer1.over.chain.gz",
        "bigwigs": ["dper_rep1.bw"],
        "track_name": lambda c: c.replace("super_", "scaffold_"),
        "my": 25,
    },
    "virilis": {
        "short": "vir",
        "genome": "droVir3.fa.gz",
        "chain": "dm6ToDroVir3.over.chain.gz",
        "bigwigs": ["dvir_atac_rep1.bw", "dvir_rep2.bw"],
        "track_name": lambda c: c,
        "my": 45,
    },
    "pseudoobscura": {
        "short": "pse",
        "genome": "dp3.fa.gz",
        "chain": "dm6ToDp3.over.chain.gz",
        "bigwigs": [],
        "track_name": lambda c: c,
        "my": 25,
    },
}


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
    out = wild.copy()
    out[begin:begin + len(motif)] = motif
    return out


def eval_oof(
    codes: np.ndarray,
    folds: list[str] | np.ndarray,
    models: dict,
    cals: dict,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(codes)
    pa = np.empty((n, 32, len(CONTEXTS)), dtype=np.float32)
    ph = np.empty((n, 24, len(CONTEXTS)), dtype=np.float32)
    probs = np.empty((n, len(CONTEXTS)), dtype=np.float32)
    folds_arr = np.asarray(folds)
    for fold in sorted(set(folds_arr.tolist())):
        idx = np.flatnonzero(folds_arr == fold)
        a_f, h_f = predict_regressor_codes(models[fold], codes[idx], device, batch_size=batch_size)
        p_f = apply_calibrator(a_f, h_f, cals[fold]).astype(np.float32)
        pa[idx] = a_f
        ph[idx] = h_f
        probs[idx] = p_f
    return probs, pa, ph


def mps_unit_check(models: dict, cals: dict, device: torch.device) -> None:
    fold = "fold_chr3R"
    rng = np.random.default_rng(42)
    codes = rng.integers(0, 4, size=(8, INPUT_BP), dtype=np.uint8)
    pa_cpu, ph_cpu = predict_regressor_codes(models[fold], codes, torch.device("cpu"), batch_size=8)
    p_cpu = apply_calibrator(pa_cpu, ph_cpu, cals[fold])
    pa_dev, ph_dev = predict_regressor_codes(models[fold], codes, device, batch_size=8)
    p_dev = apply_calibrator(pa_dev, ph_dev, cals[fold])
    # Move model back cleanly after check
    da = float(np.max(np.abs(pa_cpu - pa_dev)))
    dh = float(np.max(np.abs(ph_cpu - ph_dev)))
    dp = float(np.max(np.abs(p_cpu - p_dev)))
    log(f"Unit check {device} vs CPU: max|Δatac|={da:.6f}, max|Δh3|={dh:.6f}, max|Δp|={dp:.6f}")
    assert da < 1e-3 and dh < 1e-3 and dp < 1e-4, f"MPS/CPU precision check failed: da={da}, dh={dh}, dp={dp}"


def merge_windows(df: pd.DataFrame, score_col: str, merge_bp: int = 1000) -> pd.DataFrame:
    kept = []
    for chrom, sub in df.groupby("chrom", sort=True):
        sub = sub.sort_values("centre").reset_index(drop=True)
        centres = sub["centre"].to_numpy()
        scores = sub[score_col].to_numpy()
        breaks = np.flatnonzero(np.diff(centres) > merge_bp)
        for grp in np.split(np.arange(len(sub)), breaks + 1):
            best = grp[int(np.argmax(scores[grp]))]
            row = sub.iloc[best].to_dict()
            row["n_windows_in_cluster"] = int(len(grp))
            row["cluster_start"] = int(centres[grp[0]] - 500)
            row["cluster_end"] = int(centres[grp[-1]] + 500)
            kept.append(row)
    return pd.DataFrame(kept).sort_values(score_col, ascending=False).reset_index(drop=True)


def annotate_promoters(df: pd.DataFrame, promoters_path: Path, q50: np.ndarray, q25: np.ndarray) -> pd.DataFrame:
    promoters = pd.read_csv(promoters_path, sep="\t")
    by_chrom = {c: p.sort_values("tss").reset_index(drop=True) for c, p in promoters.groupby("chrom")}
    rows = []
    for r in df.itertuples():
        part = by_chrom.get(r.chrom)
        if part is None or len(part) == 0:
            d = {"nearest_promoter_id": np.nan, "nearest_gene_name": np.nan, "nearest_tss": np.nan,
                 "nearest_strand": np.nan, "tss_distance_bp": np.nan, "tss_open_contexts": 0}
            for c in CONTEXTS:
                d[f"tss_open_{c}"] = False
            rows.append(d)
            continue
        sites = part["tss"].to_numpy()
        pos = int(np.searchsorted(sites, int(r.centre)))
        choices = [i for i in (pos - 1, pos) if 0 <= i < len(sites)]
        best = min(choices, key=lambda i: abs(int(sites[i]) - int(r.centre)))
        rec = part.loc[best]
        d = {
            "nearest_promoter_id": rec["promoter_id"],
            "nearest_gene_name": rec["gene_name"],
            "nearest_tss": int(rec["tss"]),
            "nearest_strand": rec["strand"],
            "tss_distance_bp": abs(int(rec["tss"]) - int(r.centre)),
            "tss_open_contexts": int(rec["tss_open_contexts"]),
        }
        for c in CONTEXTS:
            d[f"tss_open_{c}"] = bool(rec[f"tss_open_{c}"])
        rows.append(d)
    prom_df = pd.DataFrame(rows, index=df.index)
    out = pd.concat([df, prom_df], axis=1)

    mq50 = np.zeros(len(out), dtype=np.int32)
    mq25 = np.zeros(len(out), dtype=np.int32)
    for j, c in enumerate(CONTEXTS):
        tss_o = out[f"tss_open_{c}"].to_numpy(dtype=bool)
        p_ga = out[f"ga_p_{c}"].to_numpy(dtype=np.float32)
        mq50 += ((p_ga >= q50[j]) & tss_o).astype(np.int32)
        mq25 += ((p_ga >= q25[j]) & tss_o).astype(np.int32)
    out["matched_tss_contexts_ga"] = mq50
    out["matched_tss_q25_ga"] = mq25
    out["tss_open_any"] = out["tss_open_contexts"] >= 1
    out["tss_in_05_5kb"] = out["tss_distance_bp"].between(500, 5000)
    out["tss_in_05_10kb"] = out["tss_distance_bp"].between(500, 10000)
    out["tss_in_1_2kb"] = out["tss_distance_bp"].between(1000, 2000)
    return out


def read_fasta_gz(path: Path) -> dict[str, str]:
    seqs, name, parts = {}, None, []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(parts)
                name = line[1:].split()[0]
                parts = []
            else:
                parts.append(line.strip())
    if name is not None:
        seqs[name] = "".join(parts)
    return seqs


def lift_window(lift: LiftOver, chrom: str, centre: int, half: int = 500):
    left = lift.convert_coordinate(chrom, centre - half)
    right = lift.convert_coordinate(chrom, centre + half)
    if not left or not right:
        return None
    (c1, p1, s1, _), (c2, p2, s2, _) = left[0], right[0]
    span = abs(p2 - p1)
    if c1 != c2 or s1 != s2 or not (200 <= span <= 5000):
        return None
    mid = (p1 + p2) // 2
    return c1, mid - half, mid + half, s1, span


def annotate_orthologs(
    cands: pd.DataFrame,
    ctrls: pd.DataFrame,
    comparative: Path,
    meme_path: Path,
    mod_summary: dict,
) -> tuple[pd.DataFrame, dict]:
    all_motifs = read_meme(str(meme_path))
    wanted2 = {k: v for k, v in all_motifs.items() if k.split()[-1] in ("Trl", "grh")}

    cand_items = [{"id": r.id, "chrom": r.chrom, "centre": int(r.centre)} for r in cands.itertuples()]
    ctrl_items = [{"id": r.id, "chrom": r.chrom, "centre": int(r.centre)} for r in ctrls.itertuples()]

    long_rows = []
    species_summary = {}

    for sp_name, spec in ORTHOLOG_SPECIES.items():
        chain_path = comparative / spec["chain"]
        genome_path = comparative / spec["genome"]
        if not chain_path.is_file() or not genome_path.is_file():
            continue
        log(f"  Ortholog scan: {sp_name}...")
        lift = LiftOver(str(chain_path))
        genome = read_fasta_gz(genome_path)
        handles = [pyBigWig.open(str(comparative / bw)) for bw in spec["bigwigs"]]

        sp_ref = mod_summary["species"][sp_name]
        thr95 = sp_ref.get("atac_p95_threshold")
        thr90 = sp_ref.get("atac_p90_threshold")

        def run_grp(items: list[dict], kind: str) -> list[dict]:
            out = []
            for item in items:
                lifted = lift_window(lift, item["chrom"], item["centre"], half=500)
                if lifted is None:
                    out.append({"id": item["id"], "species": sp_name, "kind": kind, "status": "unaligned"})
                    continue
                contig, start, end, strand, span = lifted
                seq = genome.get(contig, "")[max(0, start):end].upper()
                if len(seq) != 1000:
                    out.append({"id": item["id"], "species": sp_name, "kind": kind, "status": "edge_of_contig"})
                    continue
                runs = [m.end() - m.start() for m in GA_RUN_BOTH.finditer(seq)]
                longest = max(runs, default=0)
                gagag5 = len(GAGAG_RE.findall(seq))
                atac_vals = []
                for h in handles:
                    tname = spec["track_name"](contig)
                    csizes = h.chroms()
                    if tname in csizes:
                        v = h.stats(tname, max(0, start), min(csizes[tname], end), type="max")[0]
                        atac_vals.append(np.nan if v is None else float(v))
                atac_mean = float(np.nanmean(atac_vals)) if (atac_vals and not all(np.isnan(atac_vals))) else np.nan
                out.append({
                    "id": item["id"], "species": sp_name, "kind": kind, "status": "ok",
                    "ortholog": f"{contig}:{start}-{end}", "ortholog_strand": strand, "span_bp": int(span),
                    "sequence": seq, "ga_longest_bp": int(longest), "has_ga_run": bool(longest >= 8),
                    "has_gagag_5bp": bool(gagag5 > 0), "atac_signal": atac_mean,
                })
            usable = [r for r in out if r["status"] == "ok"]
            if usable:
                codes = np.stack([encode(r["sequence"]) for r in usable])
                oh = torch.nn.functional.one_hot(torch.as_tensor(codes.astype(np.int64)), 4).permute(0, 2, 1).float()
                hits = fimo(wanted2, oh, threshold=1e-4, dim=0)
                counts = {k.split()[-1]: np.zeros(len(usable), dtype=int) for k in wanted2}
                for lbl, hdf in zip([k.split()[-1] for k in wanted2], hits):
                    if len(hdf):
                        idx, cnt = np.unique(hdf["sequence_name"].to_numpy().astype(int), return_counts=True)
                        counts[lbl][idx] = cnt
                for i, r in enumerate(usable):
                    r["has_Trl"] = bool(counts["Trl"][i] > 0)
                    r["has_grh"] = bool(counts["grh"][i] > 0)
                    r["has_gaga"] = bool(r["has_Trl"] or r["has_ga_run"])
                    r.pop("sequence", None)
                    if thr95 is not None and not np.isnan(r["atac_signal"]):
                        r["is_open_p95"] = bool(r["atac_signal"] >= thr95)
                        r["is_open_p90"] = bool(r["atac_signal"] >= thr90)
                        r["gaga_and_open_p95"] = bool(r["has_gaga"] and r["is_open_p95"])
                    else:
                        r["is_open_p95"] = pd.NA
                        r["is_open_p90"] = pd.NA
                        r["gaga_and_open_p95"] = pd.NA
            return out

        grp_cand = run_grp(cand_items, "candidate")
        grp_ctrl = run_grp(ctrl_items, "non_responder_ctrl")
        for h in handles:
            h.close()
        long_rows.extend(grp_cand)

        def summ(grp):
            ok = [r for r in grp if r["status"] == "ok"]
            n_ok = len(ok)
            n_gaga = sum(1 for r in ok if r["has_gaga"])
            n_g5 = sum(1 for r in ok if r["has_gagag_5bp"])
            d = {"total": len(grp), "aligned": n_ok, "gaga_any": n_gaga, "gagag_5bp": n_g5,
                 "pct_gaga": round(100.0 * n_gaga / n_ok, 2) if n_ok else 0.0,
                 "pct_gagag5": round(100.0 * n_g5 / n_ok, 2) if n_ok else 0.0}
            if thr95 is not None:
                oa = [r for r in ok if pd.notna(r["is_open_p95"])]
                na = len(oa)
                o95 = sum(1 for r in oa if r["is_open_p95"])
                o90 = sum(1 for r in oa if r["is_open_p90"])
                go95 = sum(1 for r in oa if r["gaga_and_open_p95"])
                d.update({"aligned_atac": na, "open_p95": o95, "open_p90": o90, "gaga_and_open_p95": go95,
                          "pct_open_p95": round(100.0 * o95 / na, 2) if na else 0.0})
            return d

        sc, sn = summ(grp_cand), summ(grp_ctrl)
        tests = {}
        if sc["aligned"] > 0 and sn["aligned"] > 0:
            or_g, p_g = fisher_exact([[sc["gaga_any"], sc["aligned"] - sc["gaga_any"]],
                                      [sn["gaga_any"], sn["aligned"] - sn["gaga_any"]]])
            tests["gaga_vs_ctrl"] = {"odds_ratio": round(float(or_g), 3) if np.isfinite(or_g) else "inf", "p_value": float(p_g)}
            or_g5, p_g5 = fisher_exact([[sc["gagag_5bp"], sc["aligned"] - sc["gagag_5bp"]],
                                        [sn["gagag_5bp"], sn["aligned"] - sn["gagag_5bp"]]])
            tests["gagag5_vs_ctrl"] = {"odds_ratio": round(float(or_g5), 3) if np.isfinite(or_g5) else "inf", "p_value": float(p_g5)}
            if thr95 is not None and sc["aligned_atac"] > 0 and sn["aligned_atac"] > 0:
                or_o, p_o = fisher_exact([[sc["open_p95"], sc["aligned_atac"] - sc["open_p95"]],
                                          [sn["open_p95"], sn["aligned_atac"] - sn["open_p95"]]])
                tests["open_p95_vs_ctrl"] = {"odds_ratio": round(float(or_o), 3) if np.isfinite(or_o) else "inf", "p_value": float(p_o)}
        species_summary[sp_name] = {"candidate": sc, "non_responder_ctrl": sn, "fisher_tests": tests}

    wide = cands.copy()
    long_df = pd.DataFrame(long_rows)
    if len(long_df):
        for sp_name, spec in ORTHOLOG_SPECIES.items():
            sh = spec["short"]
            sub = long_df[long_df["species"] == sp_name].set_index("id")
            if sub.empty:
                continue
            cmap = {"status": f"{sh}_status", "has_gaga": f"{sh}_has_gaga", "has_gagag_5bp": f"{sh}_has_gagag_5bp"}
            if spec["bigwigs"]:
                cmap.update({"is_open_p95": f"{sh}_open_p95", "is_open_p90": f"{sh}_open_p90", "atac_signal": f"{sh}_atac"})
            avail = [k for k in cmap if k in sub.columns]
            wide = wide.merge(sub[avail].rename(columns={k: cmap[k] for k in avail}), left_on="id", right_index=True, how="left")

        all_sp = [sp for sp in ORTHOLOG_SPECIES if f"{ORTHOLOG_SPECIES[sp]['short']}_status" in wide.columns]
        atac_sp = [sp for sp in all_sp if ORTHOLOG_SPECIES[sp]["bigwigs"]]
        def jsp(row, suf, sps):
            return ",".join(sp for sp in sps if pd.notna(row.get(f"{ORTHOLOG_SPECIES[sp]['short']}_{suf}")) and bool(row[f"{ORTHOLOG_SPECIES[sp]['short']}_{suf}"]))
        wide["orthologs_with_gaga"] = wide.apply(lambda r: jsp(r, "has_gaga", all_sp), axis=1)
        wide["orthologs_with_gagag_5bp"] = wide.apply(lambda r: jsp(r, "has_gagag_5bp", all_sp), axis=1)
        wide["orthologs_open_p95"] = wide.apply(lambda r: jsp(r, "open_p95", atac_sp), axis=1)
        wide["any_ortholog_has_gaga"] = wide["orthologs_with_gaga"] != ""
        wide["any_ortholog_has_gagag_5bp"] = wide["orthologs_with_gagag_5bp"] != ""
        wide["any_ortholog_open_p95"] = wide["orthologs_open_p95"] != ""
    return wide, species_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shortlist", type=int, default=250)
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

    pool = pd.read_csv(out_dir / "pool_honest_closed.tsv.gz", sep="\t")
    log(f"Loaded honest WT-closed pool: {len(pool):,} windows.")

    log("Loading dm6.fa & 4 held-out fold conditioned_cnn regressors + calibrators...")
    dm6, _ = read_fasta(atlas / "reference/dm6.fa")
    models, cals = {}, {}
    for fold in sorted(pool["fold"].unique()):
        ckpt = repo / f"runs_v2/{fold}/regressors/conditioned_cnn/best_model.pt"
        m, _ = load_regressor(ckpt)
        set_unpadded(m)
        models[fold] = m.eval()
        cals[fold] = read_json(ckpt.parent / "regressor_calibration.json")["enhancers_plus_background_1to1"]

    mps_unit_check(models, cals, device)

    # ---- Pass 1: Score +(GA)8.5 vs +UAS across ALL pool windows ----
    log(f"Pass 1: Scoring +(GA)8.5 and +UAS on all {len(pool):,} windows on {device}...")
    t0 = time.perf_counter()
    wt_codes = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024:int(r.centre) + 1024]) for r in pool.itertuples()])
    ga_motif = encode(MOTIFS["GA8_5"])
    uas_motif = encode(MOTIFS["UAS"])
    ga_codes = np.stack([place_replace(wt_codes[i], ga_motif, 0) for i in range(len(wt_codes))])
    uas_codes = np.stack([place_replace(wt_codes[i], uas_motif, 0) for i in range(len(wt_codes))])

    folds_list = pool["fold"].tolist()
    ga_p, ga_a, ga_h = eval_oof(ga_codes, folds_list, models, cals, device, args.batch_size)
    uas_p, uas_a, uas_h = eval_oof(uas_codes, folds_list, models, cals, device, args.batch_size)
    log(f"Pass 1 finished in {time.perf_counter() - t0:.1f}s.")

    p1 = pool.copy()
    p1["ga_breadth"] = ga_p.sum(axis=1)
    p1["uas_breadth"] = uas_p.sum(axis=1)
    p1["delta_breadth_ga"] = p1["ga_breadth"] - p1["wt_breadth"]
    p1["delta_breadth_uas"] = p1["uas_breadth"] - p1["wt_breadth"]
    p1["net_delta_breadth"] = p1["delta_breadth_ga"] - p1["delta_breadth_uas"]
    p1["ga_atac_center_max"] = ga_a[:, 12:20, :].mean(axis=1).max(axis=1)
    p1["uas_atac_center_max"] = uas_a[:, 12:20, :].mean(axis=1).max(axis=1)
    p1["ga_h3_mean_max"] = ga_h.mean(axis=1).max(axis=1)
    p1["ga_n_ctx_ge_q50"] = (ga_p >= q50[None, :]).sum(axis=1)
    p1["uas_n_ctx_ge_q50"] = (uas_p >= q50[None, :]).sum(axis=1)
    for j, c in enumerate(CONTEXTS):
        p1[f"ga_p_{c}"] = ga_p[:, j]
    p1.to_csv(out_dir / "pass1_all_windows.tsv.gz", sep="\t", index=False)

    # Merge windows with net_delta_breadth >= 0.3 within 1 kb -> top 250
    resp_win = p1[p1["net_delta_breadth"] >= 0.30].copy()
    merged = merge_windows(resp_win, "net_delta_breadth", merge_bp=1000) if len(resp_win) else pd.DataFrame()
    log(f"Pass 1 responders (net_delta_breadth >= 0.30): {len(resp_win):,} windows -> {len(merged):,} merged loci.")
    short = merged.head(args.shortlist).copy().reset_index(drop=True)

    # 100 random non-responder closed controls
    rng = np.random.default_rng(20260916)
    non_resp = p1[p1["delta_breadth_ga"].abs() < 0.05].copy()
    non_resp_merged = merge_windows(non_resp, "wt_breadth", merge_bp=1000)
    ctrl_100 = non_resp_merged.iloc[rng.choice(len(non_resp_merged), size=min(100, len(non_resp_merged)), replace=False)].copy().reset_index(drop=True)

    # ---- Pass 2: Strand-averaged verification & full negative controls on top 250 ----
    log(f"Pass 2: Strand-averaged WT, +(GA)8.5, +UAS, +GA_blocked, +shuffled on top {len(short)} merged loci...")
    sh_wt = np.stack([encode(dm6[r.chrom][int(r.centre) - 1024:int(r.centre) + 1024]) for r in short.itertuples()])
    sh_folds = short["fold"].tolist()
    sh_ids = short["id"].tolist()

    wt_p2, wt_a2, wt_h2 = eval_oof(sh_wt, sh_folds, models, cals, device, args.batch_size)
    wt_ac2 = wt_a2[:, 12:20, :].mean(axis=1)
    wt_hm2 = wt_h2.mean(axis=1)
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
        win = sh_wt[i][INPUT_BP // 2 - 50:INPUT_BP // 2 + 50]
        sc = dinucleotide_shuffle(win, seed_for(20260916, cid, 0))[:17]
        shuf_p.append(place_replace(sh_wt[i], sc, 0))
        shuf_m.append(place_replace(sh_wt[i], rc_codes(sc), 0))
    pp, ap, hp = eval_oof(np.stack(shuf_p), sh_folds, models, cals, device, args.batch_size)
    pm, am, hm = eval_oof(np.stack(shuf_m), sh_folds, models, cals, device, args.batch_size)
    res2["shuffled"] = (0.5 * (pp + pm), 0.5 * (ap + am), 0.5 * (hp + hm))

    # Build verified columns cleanly
    out_sh = short[["id", "chrom", "centre", "start", "end", "fold", "repeat_frac_1kb", "repeat_frac_2kb",
                    "obs_atac_max_any", "obs_h3_max_any", "n_windows_in_cluster", "cluster_start", "cluster_end"]].copy()
    out_sh["wt_breadth"] = wt_b2
    out_sh["wt_atac_center_max"] = wt_ac2.max(axis=1)
    out_sh["wt_h3_mean_max"] = wt_hm2.max(axis=1)
    out_sh["wt_n_ctx_ge_q25"] = (wt_p2 >= q25[None, :]).sum(axis=1)
    out_sh["wt_n_ctx_ge_q50"] = (wt_p2 >= q50[None, :]).sum(axis=1)
    for j, c in enumerate(CONTEXTS):
        out_sh[f"wt_p_{c}"] = wt_p2[:, j]
        out_sh[f"wt_atac_center_{c}"] = wt_ac2[:, j]

    for vkey, prefix in (("GA8_5", "ga"), ("UAS", "uas"), ("GA_blocked", "blk"), ("shuffled", "shuf")):
        vp, va, vh = res2[vkey]
        vac = va[:, 12:20, :].mean(axis=1)
        vhm = vh.mean(axis=1)
        vb = vp.sum(axis=1)
        out_sh[f"{prefix}_breadth"] = vb
        out_sh[f"delta_breadth_{prefix}"] = vb - wt_b2
        out_sh[f"{prefix}_atac_center_max"] = vac.max(axis=1)
        out_sh[f"delta_atac_center_max_{prefix}"] = (vac - wt_ac2).max(axis=1)
        out_sh[f"{prefix}_h3_mean_max"] = vhm.max(axis=1)
        out_sh[f"delta_h3_mean_max_{prefix}"] = (vhm - wt_hm2).max(axis=1)
        out_sh[f"{prefix}_n_ctx_ge_q50"] = (vp >= q50[None, :]).sum(axis=1)
        for j, c in enumerate(CONTEXTS):
            out_sh[f"{prefix}_p_{c}"] = vp[:, j]
            out_sh[f"{prefix}_atac_center_{c}"] = vac[:, j]

    out_sh["net_delta_breadth"] = out_sh["delta_breadth_ga"] - out_sh["delta_breadth_uas"]
    max_ctrl_db = np.maximum.reduce([
        out_sh["delta_breadth_uas"].to_numpy(),
        out_sh["delta_breadth_blk"].to_numpy(),
        out_sh["delta_breadth_shuf"].to_numpy(),
    ])
    out_sh["delta_breadth_ga_minus_max_ctrl"] = out_sh["delta_breadth_ga"] - max_ctrl_db

    # Strict Counterfactual (GA)8.5 Proto-Enhancer criteria
    m_honest = (out_sh["wt_atac_center_max"] < 2.0) & (out_sh["wt_n_ctx_ge_q25"] == 0)
    m_act = (out_sh["ga_n_ctx_ge_q50"] >= 1) & (out_sh["delta_breadth_ga"] >= 0.75) & (out_sh["delta_atac_center_max_ga"] >= 1.5)
    m_spec = (
        (out_sh["delta_breadth_uas"] < 0.25)
        & (out_sh["delta_breadth_blk"] < 0.25)
        & (out_sh["delta_breadth_shuf"] < 0.25)
        & (out_sh["delta_breadth_ga_minus_max_ctrl"] >= 0.75)
    )
    out_sh["pass_honest_wt_core"] = m_honest
    out_sh["pass_ga_activation"] = m_act
    out_sh["pass_control_spec"] = m_spec
    out_sh["pass_strict_delta"] = m_honest & m_act & m_spec

    # Nearest TSS annotations
    log("Annotating nearest TSS & context-matched promoter openness...")
    out_sh = annotate_promoters(out_sh, v2_dir / "closed/promoter_openness.tsv.gz", q50, q25)
    out_sh = out_sh.sort_values(["pass_strict_delta", "net_delta_breadth"], ascending=[False, False]).reset_index(drop=True)
    out_sh.to_csv(out_dir / "delta_shortlist_250.tsv.gz", sep="\t", index=False)

    passing = out_sh[out_sh["pass_strict_delta"]].copy().reset_index(drop=True)
    log(f"Pass 2 cascade on top {len(out_sh)} merged loci: honest_wt={int(m_honest.sum())}, +ga_act={int((m_honest & m_act).sum())}, +control_spec={len(passing)}")

    # Ortholog annotation on passing loci vs 100 non-responders
    mod_summary = json.loads((v2_dir / "moderate/summary.json").read_text())
    if len(passing):
        log(f"Running 4-species ortholog annotation on {len(passing)} passing loci vs {len(ctrl_100)} non-responder controls...")
        passing, sp_summary = annotate_orthologs(passing, ctrl_100, root / "comparative", root / "motifs/JASPAR2024_CORE_insects.meme", mod_summary)
    else:
        sp_summary = {}

    passing.to_csv(out_dir / "delta_proto_enhancers.tsv.gz", sep="\t", index=False)
    passing[["chrom", "start", "end", "id", "centre"]].sort_values(["chrom", "start"]).to_csv(
        out_dir / "delta_proto_enhancers.bed", sep="\t", index=False, header=False
    )

    summary = {
        "pass1_counts": {
            "pool_honest_closed": int(len(pool)),
            "responders_net_delta_breadth_ge_030": int(len(resp_win)),
            "merged_loci": int(len(merged)),
            "shortlist_evaluated": int(len(out_sh)),
        },
        "pass2_cascade": {
            "shortlist": int(len(out_sh)),
            "honest_wt_core": int(m_honest.sum()),
            "strong_ga_activation": int((m_honest & m_act).sum()),
            "strict_delta_passing": int(len(passing)),
        },
        "passing_breakdown": {
            "n_passing": int(len(passing)),
            "matched_tss_ge1": int((passing["matched_tss_contexts_ga"] >= 1).sum()) if len(passing) else 0,
            "tss_in_05_5kb": int(passing["tss_in_05_5kb"].sum()) if len(passing) else 0,
            "tss_in_05_10kb": int(passing["tss_in_05_10kb"].sum()) if len(passing) else 0,
            "tss_in_05_10kb_matched_tss": int((passing["tss_in_05_10kb"] & (passing["matched_tss_contexts_ga"] >= 1)).sum()) if len(passing) else 0,
            "median_wt_breadth": float(passing["wt_breadth"].median()) if len(passing) else None,
            "median_ga_breadth": float(passing["ga_breadth"].median()) if len(passing) else None,
            "median_uas_breadth": float(passing["uas_breadth"].median()) if len(passing) else None,
            "median_delta_atac_center_ga": float(passing["delta_atac_center_max_ga"].median()) if len(passing) else None,
        },
        "ortholog_summary": sp_summary,
    }
    write_json(out_dir / "delta_summary.json", summary)
    log(f"Done. Wrote {len(passing)} strict counterfactual proto-enhancers -> {out_dir / 'delta_proto_enhancers.tsv.gz'}")


if __name__ == "__main__":
    main()
