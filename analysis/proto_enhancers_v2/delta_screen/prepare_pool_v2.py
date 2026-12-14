"""Build the honest WT-closed, 2,048 bp pioneer-free genome pool for the
Model v2 counterfactual (GA)8.5 vs UAS delta-screen.

Filters all 1,302,279 dm6 100-bp windows from `genome/*.npz` in order:
  1. Model agrees WT is closed: p_WT[c] < q25[c] all 8 ctx; atac_mean < 1.5; h3_mean < 2.0.
  2. Outside dm6 blacklist and every master DHS (1 kb window).
  3. Valid 2,048 bp sequence (no N), repeat_frac_1kb < 20%, 0 GAGAG/CTCTC, (GA)n < 8 bp.
  4. 0 FIMO hits (p < 1e-4) for Trl, grh, Clamp, vfl across full 2,048 bp.
  5. Measured in-vivo silence (central 500 bp): obs ATAC max < 2.1554 & H3K27ac < 2.6640.
"""
from __future__ import annotations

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
import torch

from enhancer_pleiotropy_model.constants import CONTEXTS, INPUT_BP
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, write_json

GA_RUN_BOTH = re.compile(r"(?:GA){3,}G?|(?:AG){3,}A?|(?:TC){3,}T?|(?:CT){3,}C?", re.IGNORECASE)
GAGAG_RE = re.compile(r"GAGAG|CTCTC", re.IGNORECASE)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_fasta_preserve_case(path: Path) -> dict[str, str]:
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


def ga_longest(seq: str) -> int:
    runs = [m.end() - m.start() for m in GA_RUN_BOTH.finditer(seq)]
    return max(runs, default=0)


def main() -> None:
    root = Path("/Users/i_laiker/Downloads/model_pleiotropy")
    repo = root / "repo"
    atlas = root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    v2_dir = repo / "analysis/proto_enhancers_v2"
    scan_dir = v2_dir / "genome"
    out_dir = v2_dir / "delta_screen"
    out_dir.mkdir(parents=True, exist_ok=True)

    th = json.loads((v2_dir / "moderate/thresholds_moderate_v2.json").read_text())["contexts"]
    q25 = np.array([th[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    cas = json.loads((v2_dir / "closed/cascade.json").read_text())
    atac_ceil = float(cas["ceilings"]["atac"])
    h3_ceil = float(cas["ceilings"]["h3k27ac"])
    chrom_to_fold = json.loads((scan_dir / "scan.json").read_text())["chrom_to_fold"]

    dhs_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed").items()}
    bl_idx = {c: IntervalIndex(v) for c, v in read_bed_intervals(atlas / "reference/dm6.blacklist.bed").items()}

    log("Loading dm6.fa preserving repeat softmasking...")
    dm6_raw = read_fasta_preserve_case(atlas / "reference/dm6.fa")

    counts = {
        "total_scanned": 0,
        "wt_p_lt_q25_all8": 0,
        "wt_atac_lt15_h3_lt20": 0,
        "not_blacklisted": 0,
        "outside_master_dhs": 0,
        "valid_2kb_seq": 0,
        "repeat_1kb_lt_20pct": 0,
        "no_gagag_or_ga_run_2kb": 0,
    }

    rows = []
    seqs_2kb = []
    log("Scanning genome/*.npz for honest WT-closed, non-DHS, GAGAG-free windows...")
    for npz_path in sorted(scan_dir.glob("*.npz")):
        chrom = npz_path.stem
        with np.load(npz_path, allow_pickle=False) as d:
            centres = d["centre"]
            p = d["p"].astype(np.float32)
            am = d["atac_mean"].astype(np.float32)
            hm = d["h3_mean"].astype(np.float32)

        counts["total_scanned"] += len(centres)
        m_p = (p < q25[None, :]).all(axis=1)
        counts["wt_p_lt_q25_all8"] += int(m_p.sum())

        m_wt = m_p & (am.max(axis=1) < 1.5) & (hm.max(axis=1) < 2.0)
        counts["wt_atac_lt15_h3_lt20"] += int(m_wt.sum())

        idx = np.flatnonzero(m_wt)
        cb, cd = bl_idx.get(chrom), dhs_idx.get(chrom)
        cseq = dm6_raw[chrom]
        clen = len(cseq)
        fold = chrom_to_fold[chrom]

        for i in idx:
            cpos = int(centres[i])
            if cb is not None and cb.overlaps(cpos - 500, cpos + 500):
                continue
            counts["not_blacklisted"] += 1
            if cd is not None and cd.overlaps(cpos - 500, cpos + 500):
                continue
            counts["outside_master_dhs"] += 1

            if cpos - 1024 < 0 or cpos + 1024 > clen:
                continue
            s2_raw = cseq[cpos - 1024:cpos + 1024]
            s2_up = s2_raw.upper()
            if len(s2_up) != INPUT_BP or set(s2_up) - {"A", "C", "G", "T"}:
                continue
            counts["valid_2kb_seq"] += 1

            rep_1kb = sum(ch.islower() for ch in s2_raw[524:1524]) / 1000.0
            if rep_1kb >= 0.20:
                continue
            counts["repeat_1kb_lt_20pct"] += 1

            if GAGAG_RE.search(s2_up) or ga_longest(s2_up) >= 8:
                continue
            counts["no_gagag_or_ga_run_2kb"] += 1
            rep_2kb = sum(ch.islower() for ch in s2_raw) / float(INPUT_BP)

            rec = {
                "id": f"{chrom}:{cpos}",
                "chrom": chrom,
                "centre": cpos,
                "start": cpos - 500,
                "end": cpos + 500,
                "fold": fold,
                "repeat_frac_1kb": round(rep_1kb, 4),
                "repeat_frac_2kb": round(rep_2kb, 4),
                "wt_breadth": float(p[i].sum()),
                "wt_atac_mean_max": float(am[i].max()),
                "wt_h3_mean_max": float(hm[i].max()),
            }
            for j, c in enumerate(CONTEXTS):
                rec[f"wt_p_{c}"] = float(p[i, j])
            rows.append(rec)
            seqs_2kb.append(s2_up)

    df = pd.DataFrame(rows)
    log(f"Pre-FIMO candidates: {len(df):,}. Running 2,048 bp FIMO for Trl, grh, Clamp, vfl...")
    all_motifs = read_meme(str(root / "motifs/JASPAR2024_CORE_insects.meme"))
    wanted4 = {k: v for k, v in all_motifs.items() if k.split()[-1] in ("Trl", "grh", "Clamp", "vfl")}
    keep_fimo = np.ones(len(df), dtype=bool)
    for start in range(0, len(df), 2000):
        sub = seqs_2kb[start:start + 2000]
        codes = np.stack([LOOKUP[np.frombuffer(s.encode("ascii"), dtype=np.uint8)] for s in sub])
        oh = torch.nn.functional.one_hot(torch.as_tensor(codes.astype(np.int64)), 4).permute(0, 2, 1).float()
        for hdf in fimo(wanted4, oh, threshold=1e-4, dim=0):
            if len(hdf):
                bad = np.unique(hdf["sequence_name"].to_numpy().astype(int))
                keep_fimo[start + bad] = False

    df = df[keep_fimo].reset_index(drop=True)
    counts["no_fimo_trl_grh_clamp_vfl_2kb"] = int(len(df))
    log(f"Post-FIMO pioneer-free windows: {len(df):,}. Measuring in-vivo ATAC & H3K27ac silence...")

    bw_dir = atlas / "regulatory/normalized_mean_bigwig"
    obs_a_max = np.zeros(len(df), dtype=np.float32)
    obs_h_max = np.zeros(len(df), dtype=np.float32)
    by_chrom = {c: np.flatnonzero(df["chrom"].to_numpy() == c) for c in df["chrom"].unique()}

    for assay, arr_max in (("atac", obs_a_max), ("h3k27ac", obs_h_max)):
        for ctx in CONTEXTS:
            bw = pyBigWig.open(str(bw_dir / f"{ctx}.{assay}.mean.background_tmm.bw"))
            csizes = bw.chroms()
            for chrom, idxs in by_chrom.items():
                clen = csizes[chrom]
                vals = np.nan_to_num(np.asarray(bw.values(chrom, 0, clen, numpy=True), dtype=np.float32), nan=0.0)
                centres_c = df.loc[idxs, "centre"].to_numpy()
                for row_i, ctr in zip(idxs, centres_c):
                    v = float(vals[max(0, int(ctr) - 250):min(clen, int(ctr) + 250)].max())
                    if v > arr_max[row_i]:
                        arr_max[row_i] = v
            bw.close()

    df["obs_atac_max_any"] = obs_a_max
    df["obs_h3_max_any"] = obs_h_max

    m_obs_a = df["obs_atac_max_any"] < atac_ceil
    counts["obs_atac_lt_ceiling"] = int(m_obs_a.sum())
    df = df[m_obs_a & (df["obs_h3_max_any"] < h3_ceil)].reset_index(drop=True)
    counts["obs_h3_lt_ceiling_final_pool"] = int(len(df))

    cols = [
        "id", "chrom", "centre", "start", "end", "fold",
        "repeat_frac_1kb", "repeat_frac_2kb",
        "obs_atac_max_any", "obs_h3_max_any",
        "wt_breadth", "wt_atac_mean_max", "wt_h3_mean_max",
    ] + [f"wt_p_{c}" for c in CONTEXTS]
    df = df[cols]
    df.to_csv(out_dir / "pool_honest_closed.tsv.gz", sep="\t", index=False)

    write_json(out_dir / "pool_summary.json", {
        "ceilings": {"atac": atac_ceil, "h3k27ac": h3_ceil, "wt_atac_mean_max": 1.5, "wt_h3_mean_max": 2.0},
        "q25_cutoffs": {c: float(th[c]["q25_active"]) for c in CONTEXTS},
        "counts": counts,
        "by_chrom": {c: int(n) for c, n in df["chrom"].value_counts().items()},
    })
    log(f"Pool ready: {len(df):,} honest WT-closed 2kb pioneer-free windows -> {out_dir / 'pool_honest_closed.tsv.gz'}")
    for k, v in counts.items():
        log(f"  {k:34s}: {v:10,d}")


if __name__ == "__main__":
    main()
