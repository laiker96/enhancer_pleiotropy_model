"""Model v2 Moderate-prediction proto-enhancer screen with 2,048 bp pioneer filtering and 4-species orthologous annotation.

Part 1 (Plausible proto-enhancers — filtered):
  1. Moderate model prediction from the 4-fold out-of-fold background-calibrated genome scan:
     - p_c < q50_test[c] (median of active enhancers) in ALL 8 contexts
     - p_c >= q25_test[c] (25th percentile of active enhancers) in >= 3 contexts
  2. Closed in vivo in D. melanogaster:
     - Outside ENCODE blacklist and outside every master DHS (1 kb window)
     - Quantitative ATAC max < trained-negative 95th pct (~2.16) in all 8 contexts (central 500 bp)
     - Quantitative H3K27ac max < trained-negative 95th pct (~2.66) in all 8 contexts (central 500 bp)
  3. Pioneer-free in D. melanogaster (full 2,048 bp model input window, BOTH strands):
     - No Trl (GAF) FIMO motif hit (p < 1e-4)
     - No (GA)n / (TC)n dinucleotide run >= 8 bp
     - No Grh FIMO motif hit (p < 1e-4)
     - No Clamp FIMO motif hit (p < 1e-4)
     - No Zelda (vfl) FIMO motif hit (p < 1e-4)
     - No 5-bp GAGAG/CTCTC core motif
  (Nearest TSS openness, matched TSS contexts, repeat fraction, and TSS distance windows are annotated only, not filtered.)

Part 2 (Orthologous species annotation — ANNOTATE ONLY, DO NOT FILTER):
  Lift the 1 kb window to D. simulans, D. persimilis, D. virilis, and D. pseudoobscura,
  measuring GAGA / GAGAG motifs, Grh motifs, and GSE102439 EAD ATAC openness alongside
  random background, matched closed pioneer-free low-score null, and ead-active enhancers.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyBigWig
from pyliftover import LiftOver
from scipy.stats import fisher_exact
import torch
from memelite import fimo
from memelite.io import read_meme

from enhancer_pleiotropy_model.constants import CONTEXTS
from enhancer_pleiotropy_model.data.enhancers import LOOKUP
from enhancer_pleiotropy_model.io import IntervalIndex, read_bed_intervals, write_json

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


def indexes(intervals: dict[str, list[tuple[int, int]]]) -> dict[str, IntervalIndex]:
    return {chrom: IntervalIndex(values) for chrom, values in intervals.items()}


def overlaps(index: dict[str, IntervalIndex], chroms, starts, ends) -> np.ndarray:
    return np.fromiter(
        (chrom in index and index[chrom].overlaps(int(s), int(e))
         for chrom, s, e in zip(chroms, starts, ends)),
        dtype=bool,
        count=len(chroms),
    )


def ga_stats_both_strands(seq: str, threshold_bp: int = 8) -> tuple[int, int]:
    """Return (longest_run_bp, count_ge_threshold) scanning both GA/AG and TC/CT runs."""
    runs = [m.end() - m.start() for m in GA_RUN_BOTH.finditer(seq)]
    longest = max(runs, default=0)
    ge_thresh = sum(1 for r in runs if r >= threshold_bp)
    return longest, ge_thresh


def read_fasta_preserve_case(path: Path) -> dict[str, str]:
    """Read FASTA or .fa.gz preserving softmasked lowercase characters."""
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


def load_v2_thresholds(thresholds_path: Path) -> dict:
    raw = json.loads(thresholds_path.read_text())
    out = {}
    for c in CONTEXTS:
        entry = raw["contexts"][c]
        out[c] = {
            "q25_active": float(entry["q25_p_active"]),
            "q50_active": float(entry["median_p_active_enhancers"]),
            "q75_active": float(entry["q75_p_active"]),
            "prevalence": float(entry["prevalence"]),
            "positives": int(entry["positives"]),
        }
    return out


def bigwig_maxima(
    table: pd.DataFrame,
    directory: Path,
    width: int,
) -> pd.DataFrame:
    half = width // 2
    out = {}
    for assay in ("atac", "h3k27ac"):
        for context in CONTEXTS:
            bw_path = directory / f"{context}.{assay}.mean.background_tmm.bw"
            handle = pyBigWig.open(str(bw_path))
            sizes = handle.chroms()
            vals = np.full(len(table), np.nan, dtype=np.float32)
            for i, (chrom, centre) in enumerate(zip(table["chrom"], table["centre"])):
                clen = sizes.get(chrom)
                if clen is None:
                    continue
                left = max(0, int(centre) - half)
                right = min(clen, int(centre) + half)
                if right <= left:
                    continue
                stat = handle.stats(chrom, left, right, type="max")[0]
                if stat is not None:
                    vals[i] = float(stat)
            handle.close()
            out[f"{assay}_max_{context}"] = vals
    return pd.DataFrame(out, index=table.index)


def run_fimo_motifs(
    sequences: list[str],
    wanted_motifs: dict,
    threshold: float = 1e-4,
) -> dict[str, np.ndarray]:
    labels = [k.split()[-1] for k in wanted_motifs]
    if not sequences:
        return {lbl: np.zeros(0, dtype=np.int32) for lbl in labels}

    counts_all = {lbl: np.zeros(len(sequences), dtype=np.int32) for lbl in labels}
    chunk_size = 2000
    for start in range(0, len(sequences), chunk_size):
        sub = sequences[start:start + chunk_size]
        codes = np.stack([LOOKUP[np.frombuffer(s.upper().encode("ascii"), dtype=np.uint8)] for s in sub])
        codes = np.where(codes > 3, 0, codes)
        oh = torch.nn.functional.one_hot(torch.as_tensor(codes.astype(np.int64)), 4).permute(0, 2, 1).float()
        hits = fimo(wanted_motifs, oh, threshold=threshold, dim=0)
        for lbl, df in zip(labels, hits):
            if len(df):
                idx, cnt = np.unique(df["sequence_name"].to_numpy().astype(int), return_counts=True)
                counts_all[lbl][start + idx] = cnt
    return counts_all


def nearest_promoter(table: pd.DataFrame, promoters: pd.DataFrame) -> pd.DataFrame:
    tss_open_cols = [f"tss_open_{c}" for c in CONTEXTS]
    by_chrom = {
        chrom: part.sort_values("tss").reset_index(drop=True)
        for chrom, part in promoters.groupby("chrom")
    }
    rows = []
    for chrom, centre in zip(table["chrom"], table["centre"]):
        part = by_chrom.get(chrom)
        if part is None or len(part) == 0:
            rec_dict = {
                "nearest_promoter_id": np.nan,
                "nearest_gene_name": np.nan,
                "nearest_tss": np.nan,
                "nearest_strand": np.nan,
                "tss_distance_bp": np.nan,
                "tss_open_contexts": np.nan,
            }
            for col in tss_open_cols:
                rec_dict[col] = False
            rows.append(rec_dict)
            continue
        sites = part["tss"].to_numpy()
        pos = int(np.searchsorted(sites, centre))
        choices = [i for i in (pos - 1, pos) if 0 <= i < len(sites)]
        best = min(choices, key=lambda i: abs(int(sites[i]) - int(centre)))
        rec = part.loc[best]
        rec_dict = {
            "nearest_promoter_id": rec["promoter_id"],
            "nearest_gene_name": rec["gene_name"],
            "nearest_tss": int(rec["tss"]),
            "nearest_strand": rec["strand"],
            "tss_distance_bp": abs(int(rec["tss"]) - int(centre)),
            "tss_open_contexts": int(rec["tss_open_contexts"]),
        }
        for col in tss_open_cols:
            rec_dict[col] = bool(rec[col])
        rows.append(rec_dict)
    df = pd.DataFrame(rows, index=table.index)
    df["tss_open_any"] = df["tss_open_contexts"] >= 1
    df["tss_in_05_5kb"] = df["tss_distance_bp"].between(500, 5000)
    df["tss_in_05_10kb"] = df["tss_distance_bp"].between(500, 10000)
    df["tss_in_1_2kb"] = df["tss_distance_bp"].between(1000, 2000)
    return df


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


def main() -> None:
    repo_default = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo")
    v2_default = repo_default / "analysis/proto_enhancers_v2"

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("/Users/i_laiker/Downloads/model_pleiotropy"))
    parser.add_argument("--scan-dir", type=Path, default=v2_default / "genome")
    parser.add_argument("--thresholds", type=Path, default=v2_default / "thresholds_v2_background.json")
    parser.add_argument("--ceilings-from", type=Path, default=v2_default / "closed/cascade.json")
    parser.add_argument("--promoters", type=Path, default=v2_default / "closed/promoter_openness.tsv.gz")
    parser.add_argument("--output", type=Path, default=v2_default / "moderate")
    parser.add_argument("--motif-window", type=int, default=2048)
    parser.add_argument("--min-moderate-contexts", type=int, default=3)
    parser.add_argument("--merge", type=int, default=1000)
    parser.add_argument("--signal-width", type=int, default=500)
    parser.add_argument("--ga-threshold", type=int, default=8)
    parser.add_argument("--fimo-threshold", type=float, default=1e-4)
    parser.add_argument("--background-n", type=int, default=2000)
    parser.add_argument("--matched-null-n", type=int, default=1000)
    parser.add_argument("--positives-n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260916)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    repo = args.root / "repo"
    atlas = args.root / "atlas/drosophila_ccre_regulatory_analysis_bundle_v4"
    comparative = args.root / "comparative"
    meme_path = args.root / "motifs/JASPAR2024_CORE_insects.meme"

    # ---- Step 0: Thresholds, folds & ceilings ----
    log("Loading Model v2 out-of-fold background-calibrated thresholds & fold mapping...")
    qinfo = load_v2_thresholds(args.thresholds)
    q25 = np.array([qinfo[c]["q25_active"] for c in CONTEXTS], dtype=np.float32)
    q50 = np.array([qinfo[c]["q50_active"] for c in CONTEXTS], dtype=np.float32)
    write_json(args.output / "thresholds_moderate_v2.json", {
        "source_thresholds": str(args.thresholds),
        "population": "enhancers_plus_background_1to1",
        "min_moderate_contexts": args.min_moderate_contexts,
        "motif_window_bp": args.motif_window,
        "contexts": qinfo,
    })
    log("  q25_active: " + str(dict(zip(CONTEXTS, np.round(q25, 4).tolist()))))
    log("  q50_active: " + str(dict(zip(CONTEXTS, np.round(q50, 4).tolist()))))

    scan_meta_path = args.scan_dir / "scan.json"
    if scan_meta_path.is_file():
        chrom_to_fold = json.loads(scan_meta_path.read_text())["chrom_to_fold"]
    else:
        chrom_to_fold = {
            "chr2L": "fold_chr2L_chr4",
            "chr4": "fold_chr2L_chr4",
            "chr2R": "fold_chr2R_chr3L",
            "chr3L": "fold_chr2R_chr3L",
            "chr3R": "fold_chr3R",
            "chrX": "fold_chrX",
        }

    prior_cascade = json.loads(args.ceilings_from.read_text())
    atac_ceiling = float(prior_cascade["ceilings"]["atac"])
    h3k27ac_ceiling = float(prior_cascade["ceilings"]["h3k27ac"])
    log(f"Using trained-negative 95th pct ceilings: ATAC < {atac_ceiling:.3f}, H3K27ac < {h3k27ac_ceiling:.3f}")

    # ---- Step 1: Call moderate-prediction non-DHS windows & merge ----
    log("Scanning Model v2 genome track for moderate-prediction windows outside master DHSs & blacklist...")
    dhs_idx = indexes(read_bed_intervals(atlas / "regulatory/master_dhs/master_dhs.bed"))
    bl_idx = indexes(read_bed_intervals(atlas / "reference/dm6.blacklist.bed"))

    total_windows = 0
    mod_windows_all = 0
    mod_windows_not_bl = 0
    mod_windows_non_dhs = 0
    merged_rows = []
    low_non_dhs_pool = []

    for npz in sorted(args.scan_dir.glob("*.npz")):
        chrom = npz.stem
        with np.load(npz, allow_pickle=False) as data:
            centres = data["centre"]
            p = data["p"].astype(np.float32)
        total_windows += len(centres)

        below_q50_all = (p < q50).all(axis=1)
        n_mod = (p >= q25).sum(axis=1)
        is_mod = below_q50_all & (n_mod >= args.min_moderate_contexts)
        mod_idx = np.flatnonzero(is_mod)
        mod_windows_all += len(mod_idx)

        c_dhs = dhs_idx.get(chrom)
        c_bl = bl_idx.get(chrom)

        # Sample up to 12,000 low-score non-DHS windows per chrom for the strict 2,048 bp null
        low_idx = np.flatnonzero(below_q50_all & (n_mod == 0))
        if len(low_idx):
            pick_n = min(len(low_idx), 12000)
            chosen = rng.choice(low_idx, size=pick_n, replace=False)
            for idx in chosen:
                cpos = int(centres[idx])
                if c_bl is not None and c_bl.overlaps(cpos - 500, cpos + 500):
                    continue
                if c_dhs is not None and c_dhs.overlaps(cpos - 500, cpos + 500):
                    continue
                low_non_dhs_pool.append((chrom, cpos, float(p[idx].sum())))

        if not len(mod_idx):
            continue

        not_bl = []
        clean = []
        for idx in mod_idx:
            cpos = int(centres[idx])
            if c_bl is not None and c_bl.overlaps(cpos - 500, cpos + 500):
                continue
            not_bl.append(idx)
            if c_dhs is not None and c_dhs.overlaps(cpos - 500, cpos + 500):
                continue
            clean.append(idx)
        mod_windows_not_bl += len(not_bl)
        mod_windows_non_dhs += len(clean)
        if not clean:
            continue

        clean = np.asarray(clean, dtype=np.int64)
        breaks = np.flatnonzero(np.diff(centres[clean]) > args.merge)
        groups = np.split(clean, breaks + 1)
        breadth = p.sum(axis=1)
        for grp in groups:
            best = grp[int(np.argmax(breadth[grp]))]
            cpos = int(centres[best])
            row = {
                "id": f"{chrom}:{cpos}",
                "chrom": chrom,
                "start": cpos - 500,
                "end": cpos + 500,
                "centre": cpos,
                "region_start": int(centres[grp[0]]),
                "region_end": int(centres[grp[-1]]),
                "n_windows": int(len(grp)),
                "contexts_moderate": int(n_mod[best]),
                "max_contexts_moderate_in_region": int(n_mod[grp].max()),
                "predicted_breadth": float(breadth[best]),
                "max_p": float(p[best].max()),
                "fold": chrom_to_fold.get(chrom, "unknown"),
            }
            for i, c in enumerate(CONTEXTS):
                row[f"p_{c}"] = float(p[best, i])
            merged_rows.append(row)

    table = pd.DataFrame(merged_rows).sort_values("predicted_breadth", ascending=False).reset_index(drop=True)
    log(f"Windows scanned: {total_windows:,} -> moderate: {mod_windows_all:,} -> not blacklisted: {mod_windows_not_bl:,} -> outside DHS: {mod_windows_non_dhs:,} -> merged regions: {len(table):,}")

    # ---- Step 2: Quantitative ATAC & H3K27ac in all 8 melanogaster contexts ----
    log("Measuring melanogaster ATAC and H3K27ac across all 8 contexts (central 500 bp)...")
    bw_dir = atlas / "regulatory/normalized_mean_bigwig"
    sig = bigwig_maxima(table, bw_dir, args.signal_width)
    table = pd.concat([table, sig], axis=1)
    table["atac_max_any"] = table[[f"atac_max_{c}" for c in CONTEXTS]].max(axis=1)
    table["h3k27ac_max_any"] = table[[f"h3k27ac_max_{c}" for c in CONTEXTS]].max(axis=1)
    table["pass_atac"] = table["atac_max_any"] < atac_ceiling
    table["pass_h3k27ac"] = table["h3k27ac_max_any"] < h3k27ac_ceiling

    # Independent GSE102439 mel EAD ATAC sanity check
    dmel_bw = pyBigWig.open(str(comparative / "dmel_rep1.bw"))
    dmel_sizes = dmel_bw.chroms()
    mel_ead_vals = np.full(len(table), np.nan, dtype=np.float32)
    for i, (chrom, centre) in enumerate(zip(table["chrom"], table["centre"])):
        tname = chrom[3:] if chrom.startswith("chr") else chrom
        clen = dmel_sizes.get(tname)
        if clen is not None:
            v = dmel_bw.stats(tname, max(0, int(centre) - 500), min(clen, int(centre) + 500), type="max")[0]
            if v is not None:
                mel_ead_vals[i] = float(v)
    dmel_bw.close()
    table["mel_gse102439_ead_atac"] = mel_ead_vals

    # Trained-negative overlap annotation
    bg_pieces = []
    for split in ("train", "validation", "test"):
        with np.load(repo / f"data/classification/background/{split}.npz", allow_pickle=False) as d:
            bg_pieces.append(pd.DataFrame({"chrom": d["chrom"], "start": d["start"], "end": d["end"]}))
    bg_df = pd.concat(bg_pieces, ignore_index=True)
    bg_idx = indexes({c: list(zip(p.start, p.end)) for c, p in bg_df.groupby("chrom")})
    table["trained_negative"] = overlaps(bg_idx, table["chrom"], table["start"], table["end"])

    # ---- Step 3: Motif & (GA)n / GAGAG scan in dm6 (both 2,048 bp primary and 1,000 bp comparison) ----
    half_motif = args.motif_window // 2
    motif_len = 2 * half_motif
    log(f"Scanning dm6 {motif_len} bp input window (plus 1,000 bp comparison) on BOTH strands for Trl, grh, Clamp, vfl, (GA)n, and GAGAG/CTCTC...")

    dm6_raw = read_fasta_preserve_case(atlas / "reference/dm6.fa")
    all_motifs = read_meme(str(meme_path))
    wanted4 = {k: v for k, v in all_motifs.items() if k.split()[-1] in ("Trl", "grh", "Clamp", "vfl")}
    wanted2 = {k: v for k, v in all_motifs.items() if k.split()[-1] in ("Trl", "grh")}

    seqs_2kb, seqs_1kb = [], []
    valid_2kb = np.zeros(len(table), dtype=bool)
    valid_1kb = np.zeros(len(table), dtype=bool)
    rep_1kb = np.full(len(table), np.nan, dtype=np.float32)
    rep_2kb = np.full(len(table), np.nan, dtype=np.float32)

    ga_longest_2kb = np.zeros(len(table), dtype=np.int32)
    ga_runs_ge8_2kb = np.zeros(len(table), dtype=np.int32)
    gagag_2kb = np.zeros(len(table), dtype=np.int32)

    ga_longest_1kb = np.zeros(len(table), dtype=np.int32)
    ga_runs_ge8_1kb = np.zeros(len(table), dtype=np.int32)
    gagag_1kb = np.zeros(len(table), dtype=np.int32)

    for i, row in enumerate(table.itertuples()):
        cseq = dm6_raw.get(row.chrom, "")
        ctr = int(row.centre)
        s1_raw = cseq[max(0, ctr - 500):ctr + 500]
        s2_raw = cseq[max(0, ctr - half_motif):ctr + half_motif]

        if len(s1_raw) == 1000:
            rep_1kb[i] = float(sum(ch.islower() for ch in s1_raw) / 1000.0)
        if len(s2_raw) == motif_len:
            rep_2kb[i] = float(sum(ch.islower() for ch in s2_raw) / motif_len)

        s1 = s1_raw.upper()
        s2 = s2_raw.upper()

        if len(s1) == 1000 and set(s1) <= {"A", "C", "G", "T"}:
            valid_1kb[i] = True
            seqs_1kb.append(s1)
            l1, c1 = ga_stats_both_strands(s1, args.ga_threshold)
            ga_longest_1kb[i] = l1
            ga_runs_ge8_1kb[i] = c1
            gagag_1kb[i] = len(GAGAG_RE.findall(s1))
        else:
            seqs_1kb.append("A" * 1000)

        if len(s2) == motif_len and set(s2) <= {"A", "C", "G", "T"} and ctr - half_motif >= 0:
            valid_2kb[i] = True
            seqs_2kb.append(s2)
            l2, c2 = ga_stats_both_strands(s2, args.ga_threshold)
            ga_longest_2kb[i] = l2
            ga_runs_ge8_2kb[i] = c2
            gagag_2kb[i] = len(GAGAG_RE.findall(s2))
        else:
            seqs_2kb.append("A" * motif_len)

    motif_counts_2kb = run_fimo_motifs(seqs_2kb, wanted4, threshold=args.fimo_threshold)
    motif_counts_1kb = run_fimo_motifs(seqs_1kb, wanted4, threshold=args.fimo_threshold)

    table["valid_dm6_seq_2kb"] = valid_2kb
    table["valid_dm6_seq_1kb"] = valid_1kb
    table["repeat_frac_1kb"] = rep_1kb
    table["repeat_frac_2kb"] = rep_2kb

    for lbl in ("Trl", "grh", "Clamp", "vfl"):
        c2 = motif_counts_2kb[lbl].copy()
        c2[~valid_2kb] = -1
        table[f"mel_hits_{lbl}"] = c2
        table[f"mel_has_{lbl}"] = (c2 > 0) & valid_2kb

        c1 = motif_counts_1kb[lbl].copy()
        c1[~valid_1kb] = -1
        table[f"mel_1kb_hits_{lbl}"] = c1
        table[f"mel_1kb_has_{lbl}"] = (c1 > 0) & valid_1kb

    table["mel_ga_longest_bp"] = ga_longest_2kb
    table["mel_ga_runs_ge8"] = ga_runs_ge8_2kb
    table["mel_has_ga_run"] = ga_longest_2kb >= args.ga_threshold
    table["mel_gagag_count"] = gagag_2kb
    table["mel_has_gagag"] = (gagag_2kb > 0) & valid_2kb

    table["mel_1kb_ga_longest_bp"] = ga_longest_1kb
    table["mel_1kb_ga_runs_ge8"] = ga_runs_ge8_1kb
    table["mel_1kb_has_ga_run"] = ga_longest_1kb >= args.ga_threshold
    table["mel_1kb_gagag_count"] = gagag_1kb
    table["mel_1kb_has_gagag"] = (gagag_1kb > 0) & valid_1kb

    # Nearest promoter & matched-TSS context annotation (ANNOTATE ONLY, not filtered!)
    log("Annotating nearest TSS, promoter openness & context-matched TSS counts (annotation only, not filtered)...")
    promoters = pd.read_csv(args.promoters, sep="\t")
    prom_df = nearest_promoter(table, promoters)
    table = pd.concat([table, prom_df], axis=1)

    matched_counts = np.zeros(len(table), dtype=np.int32)
    for i, c in enumerate(CONTEXTS):
        matched_counts += ((table[f"p_{c}"].to_numpy() >= q25[i]) & table[f"tss_open_{c}"].to_numpy()).astype(np.int32)
    table["matched_tss_contexts"] = matched_counts

    # Save full non-DHS moderate table before signal/motif filters
    table.to_csv(args.output / "moderate_non_dhs_all.tsv.gz", sep="\t", index=False)

    # ---- Apply Part 1 filter cascade (primary 2,048 bp + 1,000 bp comparison) ----
    cascade_steps = [
        ("windows scanned (dm6)", total_windows, "windows"),
        ("moderate prediction (p < q50 all, >= q25 in >= 3 ctx)", mod_windows_all, "windows"),
        ("not blacklisted", mod_windows_not_bl, "windows"),
        ("outside every master DHS (2a)", mod_windows_non_dhs, "windows"),
        ("merged within 1 kb (non-DHS moderate regions)", len(table), "regions"),
    ]

    def run_cascade(region_filters: list[tuple[str, np.ndarray]], label: str) -> tuple[np.ndarray, list[dict]]:
        mask = np.ones(len(table), dtype=bool)
        cjson = [{"step": s, "remaining": int(n), "unit": u} for s, n, u in cascade_steps]
        log(f"\nPart 1 Filter Cascade ({label}):")
        for s, n, u in cascade_steps:
            log(f"  {s:62s} {n:>9,} ({u})")
        for name, cond in region_filters:
            before = int(mask.sum())
            mask &= cond
            after = int(mask.sum())
            cjson.append({"step": name, "remaining": after, "removed": before - after, "unit": "regions"})
            log(f"  {name:62s} {after:>9,} (removed {before - after:,})")
        return mask, cjson

    mask_2kb, cascade_json = run_cascade([
        (f"valid {motif_len} bp dm6 sequence (no N)", table["valid_dm6_seq_2kb"].to_numpy()),
        (f"ATAC max < {atac_ceiling:.2f} in all 8 contexts (2b)", table["pass_atac"].to_numpy()),
        (f"H3K27ac max < {h3k27ac_ceiling:.2f} in all 8 contexts (2c)", table["pass_h3k27ac"].to_numpy()),
        (f"no Trl (GAF) FIMO motif in {motif_len} bp (p < 1e-4)", ~table["mel_has_Trl"].to_numpy()),
        (f"no (GA)n / (TC)n run >= {args.ga_threshold} bp in {motif_len} bp", ~table["mel_has_ga_run"].to_numpy()),
        (f"no Grh FIMO motif in {motif_len} bp (p < 1e-4)", ~table["mel_has_grh"].to_numpy()),
        (f"no Clamp FIMO motif in {motif_len} bp (p < 1e-4)", ~table["mel_has_Clamp"].to_numpy()),
        (f"no Zelda (vfl) FIMO motif in {motif_len} bp (p < 1e-4)", ~table["mel_has_vfl"].to_numpy()),
        (f"no 5-bp GAGAG/CTCTC in {motif_len} bp (both strands)", ~table["mel_has_gagag"].to_numpy()),
    ], f"{motif_len} bp primary")

    _, cascade_1kb_json = run_cascade([
        ("valid 1000 bp dm6 sequence (no N)", table["valid_dm6_seq_1kb"].to_numpy()),
        (f"ATAC max < {atac_ceiling:.2f} in all 8 contexts (2b)", table["pass_atac"].to_numpy()),
        (f"H3K27ac max < {h3k27ac_ceiling:.2f} in all 8 contexts (2c)", table["pass_h3k27ac"].to_numpy()),
        ("no Trl (GAF) FIMO motif in 1000 bp (p < 1e-4)", ~table["mel_1kb_has_Trl"].to_numpy()),
        (f"no (GA)n / (TC)n run >= {args.ga_threshold} bp in 1000 bp", ~table["mel_1kb_has_ga_run"].to_numpy()),
        ("no Grh FIMO motif in 1000 bp (p < 1e-4)", ~table["mel_1kb_has_grh"].to_numpy()),
        ("no Clamp FIMO motif in 1000 bp (p < 1e-4)", ~table["mel_1kb_has_Clamp"].to_numpy()),
        ("no Zelda (vfl) FIMO motif in 1000 bp (p < 1e-4)", ~table["mel_1kb_has_vfl"].to_numpy()),
        ("no 5-bp GAGAG/CTCTC in 1000 bp (both strands)", ~table["mel_1kb_has_gagag"].to_numpy()),
    ], "1000 bp comparison")

    candidates = table[mask_2kb].copy().reset_index(drop=True)
    log(f"Part 1 complete: {len(candidates):,} plausible v2 Moderate proto-enhancers ({motif_len} bp pioneer-free).")
    log(
        f"  (Annotation breakdown — NOT filtered: open nearest TSS = {int(candidates['tss_open_any'].sum()):,}, "
        f"matched_tss >= 1 = {int((candidates['matched_tss_contexts'] >= 1).sum()):,}, "
        f"0.5-5 kb = {int(candidates['tss_in_05_5kb'].sum()):,}, "
        f"0.5-10 kb = {int(candidates['tss_in_05_10kb'].sum()):,}, "
        f"1-2 kb = {int(candidates['tss_in_1_2kb'].sum()):,}, "
        f"repeat_1kb < 20% = {int((candidates['repeat_frac_1kb'] < 0.20).sum()):,})"
    )

    # Write Part 1 BED
    candidates[["chrom", "start", "end", "id", "centre"]].sort_values(["chrom", "start"]).to_csv(
        args.output / "proto_enhancers.bed", sep="\t", index=False, header=False
    )

    # ---- Build control sets ----
    log("Building control sets for comparative calibration (random background, matched 2,048 bp closed pioneer-free null, ead enhancers)...")
    chrom_sizes = {}
    with open(atlas / "reference/dm6.chrom.sizes") as handle:
        for line in handle:
            cname, clen = line.split()[:2]
            if cname in ("chr2L", "chr2R", "chr3L", "chr3R", "chrX"):
                chrom_sizes[cname] = int(clen)
    cnames = list(chrom_sizes)
    weights = np.array([chrom_sizes[c] for c in cnames], dtype=np.float64)
    weights /= weights.sum()
    bg_chroms = rng.choice(cnames, size=args.background_n, p=weights)
    bg_items = [
        {"id": f"bg_{i}", "chrom": c, "centre": int(rng.integers(2000, chrom_sizes[c] - 2000))}
        for i, c in enumerate(bg_chroms)
    ]

    # Matched closed pioneer-free low-score null (strictly matched to 2,048 bp filter)
    rng.shuffle(low_non_dhs_pool)
    null_df = pd.DataFrame(low_non_dhs_pool, columns=["chrom", "centre", "breadth"])
    null_valid, null_ga, null_gagag, null_seqs = [], [], [], []
    for row in null_df.itertuples():
        ctr = int(row.centre)
        left = ctr - half_motif
        right = ctr + half_motif
        s = dm6_raw.get(row.chrom, "")[max(0, left):right].upper()
        ok = (left >= 0 and len(s) == motif_len and set(s) <= {"A", "C", "G", "T"})
        if not ok:
            null_valid.append(False)
            null_ga.append(999)
            null_gagag.append(999)
            null_seqs.append("")
            continue
        longest_n = ga_stats_both_strands(s, args.ga_threshold)[0]
        gagag_n = len(GAGAG_RE.findall(s))
        keep_pre = (longest_n < args.ga_threshold) and (gagag_n == 0)
        null_valid.append(keep_pre)
        null_ga.append(longest_n)
        null_gagag.append(gagag_n)
        null_seqs.append(s if keep_pre else "")
    null_df["pre_ok"] = null_valid
    null_df["seq_2kb"] = null_seqs
    null_df = null_df[null_df["pre_ok"]].reset_index(drop=True)
    log(f"  Null pool after valid {motif_len} bp + GA<8 + GAGAG==0 pre-filter: {len(null_df):,}")

    # Cap FIMO batch size to ~3.5x matched_null_n to account for FIMO + BigWig signal attrition
    cap_fimo = min(len(null_df), int(args.matched_null_n * 3.5))
    null_df = null_df.iloc[:cap_fimo].reset_index(drop=True)
    null_motifs = run_fimo_motifs(null_df["seq_2kb"].tolist(), wanted4, threshold=args.fimo_threshold)
    null_df = null_df[
        (null_motifs["Trl"] == 0)
        & (null_motifs["grh"] == 0)
        & (null_motifs["Clamp"] == 0)
        & (null_motifs["vfl"] == 0)
    ].reset_index(drop=True)
    log(f"  Null pool after 2,048 bp FIMO (Trl/grh/Clamp/vfl == 0): {len(null_df):,}")

    null_df = null_df.head(int(args.matched_null_n * 2.5)).reset_index(drop=True)
    if len(null_df) > 0:
        null_sig = bigwig_maxima(null_df, bw_dir, args.signal_width)
        null_atac_max = null_sig[[f"atac_max_{c}" for c in CONTEXTS]].max(axis=1)
        null_h3_max = null_sig[[f"h3k27ac_max_{c}" for c in CONTEXTS]].max(axis=1)
        null_df = null_df[(null_atac_max < atac_ceiling) & (null_h3_max < h3k27ac_ceiling)].head(args.matched_null_n).reset_index(drop=True)
    null_items = [
        {"id": f"null_{i}", "chrom": r.chrom, "centre": int(r.centre)}
        for i, r in enumerate(null_df.itertuples())
    ]
    log(f"  Matched closed {motif_len} bp pioneer-free low-score null: {len(null_items):,} regions")

    # Positive controls: ead-active melanogaster enhancers
    enh_cat = pd.read_csv(repo / "data/classification/enhancers.tsv.gz", sep="\t")
    enh_cat = enh_cat[(enh_cat["exclusion_reason"].isna() | (enh_cat["exclusion_reason"] == "")) & (enh_cat["ead__active"] == 1)]
    pick_pos = enh_cat.iloc[rng.choice(len(enh_cat), size=min(args.positives_n, len(enh_cat)), replace=False)]
    pos_items = [
        {"id": r.master_dhs_id, "chrom": r.chrom, "centre": int(r.summit)}
        for r in pick_pos.itertuples()
    ]
    cand_items = [
        {"id": r.id, "chrom": r.chrom, "centre": int(r.centre)}
        for r in candidates.itertuples()
    ]

    # ---- Step 4: Part 2 — Orthologous species annotation (ANNOTATE ONLY, NO FILTERING) ----
    log("Annotating orthologs across simulans, persimilis, virilis, pseudoobscura...")
    cand_long_rows = []
    ctrl_long_rows = []
    species_summary = {}

    for sp_name, spec in ORTHOLOG_SPECIES.items():
        chain_path = comparative / spec["chain"]
        genome_path = comparative / spec["genome"]
        if not chain_path.is_file() or not genome_path.is_file():
            log(f"  {sp_name}: missing files, skipping")
            continue

        log(f"  Processing {sp_name} ({spec['genome']}, {len(spec['bigwigs'])} ATAC track(s))...")
        lift = LiftOver(str(chain_path))
        genome = read_fasta_preserve_case(genome_path)
        handles = [pyBigWig.open(str(comparative / bw)) for bw in spec["bigwigs"]]

        def measure_group(items: list[dict], kind: str) -> list[dict]:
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
                has_n = bool(set(seq) - {"A", "C", "G", "T"})
                longest, ge8 = ga_stats_both_strands(seq, args.ga_threshold)
                gagag_n = len(GAGAG_RE.findall(seq))
                atac_vals = []
                for h in handles:
                    tname = spec["track_name"](contig)
                    csizes = h.chroms()
                    if tname in csizes:
                        v = h.stats(tname, max(0, start), min(csizes[tname], end), type="max")[0]
                        atac_vals.append(np.nan if v is None else float(v))
                atac_mean = float(np.nanmean(atac_vals)) if (atac_vals and not all(np.isnan(atac_vals))) else np.nan
                out.append({
                    "id": item["id"],
                    "species": sp_name,
                    "kind": kind,
                    "status": "ok",
                    "ortholog": f"{contig}:{start}-{end}",
                    "ortholog_strand": strand,
                    "span_bp": int(span),
                    "has_N": has_n,
                    "sequence": seq,
                    "ga_longest_bp": int(longest),
                    "ga_runs_ge8": int(ge8),
                    "has_ga_run": bool(longest >= args.ga_threshold),
                    "gagag_5bp_count": int(gagag_n),
                    "has_gagag_5bp": bool(gagag_n > 0),
                    "atac_signal": atac_mean,
                })
            return out

        groups = {
            "background": measure_group(bg_items, "background"),
            "matched_null": measure_group(null_items, "matched_null"),
            "positive": measure_group(pos_items, "positive"),
            "candidate": measure_group(cand_items, "candidate"),
        }

        for kind, grp in groups.items():
            usable = [r for r in grp if r["status"] == "ok"]
            if usable:
                mcounts = run_fimo_motifs([r["sequence"] for r in usable], wanted2, threshold=args.fimo_threshold)
                for i, r in enumerate(usable):
                    r["hits_Trl"] = int(mcounts["Trl"][i])
                    r["has_Trl"] = bool(mcounts["Trl"][i] > 0)
                    r["hits_grh"] = int(mcounts["grh"][i])
                    r["has_grh"] = bool(mcounts["grh"][i] > 0)
                    r["has_gaga"] = bool(r["has_Trl"] or r["has_ga_run"])

        for h in handles:
            h.close()

        has_atac = len(spec["bigwigs"]) > 0
        if has_atac:
            bg_atac = np.asarray([
                r["atac_signal"] for r in groups["background"]
                if r["status"] == "ok" and not np.isnan(r["atac_signal"])
            ], dtype=np.float64)
            thr95 = float(np.percentile(bg_atac, 95.0)) if len(bg_atac) else np.nan
            thr90 = float(np.percentile(bg_atac, 90.0)) if len(bg_atac) else np.nan
        else:
            bg_atac = np.array([], dtype=np.float64)
            thr95 = np.nan
            thr90 = np.nan

        for kind, grp in groups.items():
            for r in grp:
                r.pop("sequence", None)
                if r["status"] == "ok" and has_atac and not np.isnan(r["atac_signal"]):
                    r["atac_percentile"] = round(float((bg_atac < r["atac_signal"]).mean() * 100.0), 2)
                    r["is_open_p95"] = bool(r["atac_signal"] >= thr95)
                    r["is_open_p90"] = bool(r["atac_signal"] >= thr90)
                    r["gaga_and_open_p95"] = bool(r["has_gaga"] and r["is_open_p95"])
                    r["gagag_5bp_and_open_p95"] = bool(r["has_gagag_5bp"] and r["is_open_p95"])
                    r["ga_run_and_open_p95"] = bool(r["has_ga_run"] and r["is_open_p95"])
                    r["trl_and_open_p95"] = bool(r["has_Trl"] and r["is_open_p95"])
                    r["gaga_and_open_p90"] = bool(r["has_gaga"] and r["is_open_p90"])
                else:
                    r["atac_percentile"] = np.nan
                    r["is_open_p95"] = pd.NA
                    r["is_open_p90"] = pd.NA
                    r["gaga_and_open_p95"] = pd.NA
                    r["gagag_5bp_and_open_p95"] = pd.NA
                    r["ga_run_and_open_p95"] = pd.NA
                    r["trl_and_open_p95"] = pd.NA
                    r["gaga_and_open_p90"] = pd.NA

                if kind == "candidate":
                    cand_long_rows.append(r)
                else:
                    ctrl_long_rows.append(r)

        def summarize_group(grp: list[dict]) -> dict:
            ok = [r for r in grp if r["status"] == "ok"]
            n_ok = len(ok)
            n_ga_run = sum(1 for r in ok if r["has_ga_run"])
            n_trl = sum(1 for r in ok if r["has_Trl"])
            n_gaga = sum(1 for r in ok if r["has_gaga"])
            n_gagag5 = sum(1 for r in ok if r["has_gagag_5bp"])
            n_grh = sum(1 for r in ok if r["has_grh"])
            d = {
                "total": len(grp),
                "aligned": n_ok,
                "ga_run_ge8": n_ga_run,
                "trl_motif": n_trl,
                "gaga_any": n_gaga,
                "gagag_5bp": n_gagag5,
                "grh_motif": n_grh,
                "pct_gaga_of_aligned": round(100.0 * n_gaga / n_ok, 2) if n_ok else 0.0,
                "pct_gagag_5bp_of_aligned": round(100.0 * n_gagag5 / n_ok, 2) if n_ok else 0.0,
            }
            if has_atac:
                ok_a = [r for r in ok if pd.notna(r["is_open_p95"])]
                na = len(ok_a)
                o95 = sum(1 for r in ok_a if r["is_open_p95"])
                o90 = sum(1 for r in ok_a if r["is_open_p90"])
                go95 = sum(1 for r in ok_a if r["gaga_and_open_p95"])
                g5o95 = sum(1 for r in ok_a if r["gagag_5bp_and_open_p95"])
                gro95 = sum(1 for r in ok_a if r["ga_run_and_open_p95"])
                to95 = sum(1 for r in ok_a if r["trl_and_open_p95"])
                go90 = sum(1 for r in ok_a if r["gaga_and_open_p90"])
                d.update({
                    "aligned_with_atac": na,
                    "open_p95": o95,
                    "open_p90": o90,
                    "pct_open_p95_of_aligned": round(100.0 * o95 / na, 2) if na else 0.0,
                    "gaga_and_open_p95": go95,
                    "gagag_5bp_and_open_p95": g5o95,
                    "ga_run_and_open_p95": gro95,
                    "trl_and_open_p95": to95,
                    "gaga_and_open_p90": go90,
                    "pct_open_p95_given_gaga": round(100.0 * go95 / n_gaga, 2) if n_gaga else 0.0,
                })
            return d

        s_cand = summarize_group(groups["candidate"])
        s_null = summarize_group(groups["matched_null"])
        s_bg = summarize_group(groups["background"])
        s_pos = summarize_group(groups["positive"])

        tests = {}
        if s_cand["aligned"] > 0 and s_null["aligned"] > 0:
            or_g, p_g = fisher_exact([
                [s_cand["gaga_any"], s_cand["aligned"] - s_cand["gaga_any"]],
                [s_null["gaga_any"], s_null["aligned"] - s_null["gaga_any"]],
            ])
            tests["gaga_vs_matched_null"] = {"odds_ratio": round(float(or_g), 3) if np.isfinite(or_g) else "inf", "p_value": float(p_g)}
            or_g5, p_g5 = fisher_exact([
                [s_cand["gagag_5bp"], s_cand["aligned"] - s_cand["gagag_5bp"]],
                [s_null["gagag_5bp"], s_null["aligned"] - s_null["gagag_5bp"]],
            ])
            tests["gagag_5bp_vs_matched_null"] = {"odds_ratio": round(float(or_g5), 3) if np.isfinite(or_g5) else "inf", "p_value": float(p_g5)}
            if has_atac and s_cand["aligned_with_atac"] > 0 and s_null["aligned_with_atac"] > 0:
                or_o, p_o = fisher_exact([
                    [s_cand["open_p95"], s_cand["aligned_with_atac"] - s_cand["open_p95"]],
                    [s_null["open_p95"], s_null["aligned_with_atac"] - s_null["open_p95"]],
                ])
                tests["open_p95_vs_matched_null"] = {"odds_ratio": round(float(or_o), 3) if np.isfinite(or_o) else "inf", "p_value": float(p_o)}
                or_go, p_go = fisher_exact([
                    [s_cand["gaga_and_open_p95"], s_cand["aligned_with_atac"] - s_cand["gaga_and_open_p95"]],
                    [s_null["gaga_and_open_p95"], s_null["aligned_with_atac"] - s_null["gaga_and_open_p95"]],
                ])
                tests["gaga_and_open_p95_vs_matched_null"] = {"odds_ratio": round(float(or_go), 3) if np.isfinite(or_go) else "inf", "p_value": float(p_go)}

                c_ok = [r for r in groups["candidate"] if r["status"] == "ok" and pd.notna(r["is_open_p95"])]
                if c_ok:
                    a = sum(1 for r in c_ok if r["has_gaga"] and r["is_open_p95"])
                    b = sum(1 for r in c_ok if r["has_gaga"] and not r["is_open_p95"])
                    c_ = sum(1 for r in c_ok if not r["has_gaga"] and r["is_open_p95"])
                    d_ = sum(1 for r in c_ok if not r["has_gaga"] and not r["is_open_p95"])
                    or_w, p_w = fisher_exact([[a, b], [c_, d_]])
                    tests["within_candidates_open_given_gaga"] = {
                        "table": [[a, b], [c_, d_]],
                        "odds_ratio": round(float(or_w), 3) if np.isfinite(or_w) else "inf",
                        "p_value": float(p_w),
                    }

        species_summary[sp_name] = {
            "divergence_my": spec["my"],
            "has_atac": has_atac,
            "replicates": len(spec["bigwigs"]),
            "atac_p95_threshold": None if np.isnan(thr95) else round(thr95, 3),
            "atac_p90_threshold": None if np.isnan(thr90) else round(thr90, 3),
            "candidate": s_cand,
            "matched_null": s_null,
            "background": s_bg,
            "positive_ead_enhancers": s_pos,
            "fisher_tests": tests,
        }

    # ---- Step 5: Pivot ortholog annotations onto candidate table (NO FILTERING) ----
    long_df = pd.DataFrame(cand_long_rows)
    ctrl_df = pd.DataFrame(ctrl_long_rows)
    long_df.to_csv(args.output / "orthologs_long.tsv.gz", sep="\t", index=False)
    ctrl_df.to_csv(args.output / "orthologs_controls.tsv.gz", sep="\t", index=False)

    wide = candidates.copy()
    if len(wide) > 0 and len(long_df) > 0:
        for sp_name, spec in ORTHOLOG_SPECIES.items():
            short = spec["short"]
            sub = long_df[long_df["species"] == sp_name].set_index("id")
            if sub.empty:
                continue
            cols_map = {
                "status": f"{short}_status",
                "ortholog": f"{short}_ortholog",
                "ga_longest_bp": f"{short}_ga_longest_bp",
                "has_ga_run": f"{short}_has_ga_run",
                "has_Trl": f"{short}_has_Trl",
                "has_gaga": f"{short}_has_gaga",
                "gagag_5bp_count": f"{short}_gagag_5bp_count",
                "has_gagag_5bp": f"{short}_has_gagag_5bp",
                "has_grh": f"{short}_has_grh",
            }
            if spec["bigwigs"]:
                cols_map.update({
                    "atac_signal": f"{short}_atac",
                    "atac_percentile": f"{short}_atac_pct",
                    "is_open_p95": f"{short}_open_p95",
                    "is_open_p90": f"{short}_open_p90",
                    "gaga_and_open_p95": f"{short}_gaga_open_p95",
                })
            avail = [k for k in cols_map if k in sub.columns]
            sub_ren = sub[avail].rename(columns={k: cols_map[k] for k in avail})
            wide = wide.merge(sub_ren, left_on="id", right_index=True, how="left")

        all_sp = [sp for sp in ORTHOLOG_SPECIES if f"{ORTHOLOG_SPECIES[sp]['short']}_status" in wide.columns]
        atac_sp = [sp for sp in all_sp if ORTHOLOG_SPECIES[sp]["bigwigs"]]

        def join_species(row, col_suffix: str, sp_list: list[str]) -> str:
            hits = []
            for sp in sp_list:
                sh = ORTHOLOG_SPECIES[sp]["short"]
                val = row.get(f"{sh}_{col_suffix}")
                if pd.notna(val) and bool(val):
                    hits.append(sp)
            return ",".join(hits)

        wide["n_orthologs_aligned_all4"] = sum(
            (wide[f"{ORTHOLOG_SPECIES[sp]['short']}_status"] == "ok").astype(int) for sp in all_sp
        ) if all_sp else 0
        wide["n_orthologs_aligned_atac3"] = sum(
            (wide[f"{ORTHOLOG_SPECIES[sp]['short']}_status"] == "ok").astype(int) for sp in atac_sp
        ) if atac_sp else 0
        wide["orthologs_with_gaga"] = wide.apply(lambda r: join_species(r, "has_gaga", all_sp), axis=1)
        wide["orthologs_with_gagag_5bp"] = wide.apply(lambda r: join_species(r, "has_gagag_5bp", all_sp), axis=1)
        wide["orthologs_with_ga_run"] = wide.apply(lambda r: join_species(r, "has_ga_run", all_sp), axis=1)
        wide["orthologs_with_Trl"] = wide.apply(lambda r: join_species(r, "has_Trl", all_sp), axis=1)
        wide["orthologs_open_p95"] = wide.apply(lambda r: join_species(r, "open_p95", atac_sp), axis=1)
        wide["orthologs_open_p90"] = wide.apply(lambda r: join_species(r, "open_p90", atac_sp), axis=1)
        wide["orthologs_gaga_and_open_p95"] = wide.apply(lambda r: join_species(r, "gaga_open_p95", atac_sp), axis=1)

        wide["any_ortholog_has_gaga"] = wide["orthologs_with_gaga"] != ""
        wide["any_ortholog_has_gagag_5bp"] = wide["orthologs_with_gagag_5bp"] != ""
        wide["any_ortholog_has_ga_run"] = wide["orthologs_with_ga_run"] != ""
        wide["any_ortholog_has_Trl"] = wide["orthologs_with_Trl"] != ""
        wide["any_ortholog_open_p95"] = wide["orthologs_open_p95"] != ""
        wide["any_ortholog_open_p90"] = wide["orthologs_open_p90"] != ""
        wide["any_ortholog_gaga_and_open_p95"] = wide["orthologs_gaga_and_open_p95"] != ""
    else:
        for col in (
            "n_orthologs_aligned_all4", "n_orthologs_aligned_atac3",
        ):
            wide[col] = 0
        for col in (
            "orthologs_with_gaga", "orthologs_with_gagag_5bp", "orthologs_with_ga_run",
            "orthologs_with_Trl", "orthologs_open_p95", "orthologs_open_p90",
            "orthologs_gaga_and_open_p95",
        ):
            wide[col] = ""
        for col in (
            "any_ortholog_has_gaga", "any_ortholog_has_gagag_5bp", "any_ortholog_has_ga_run",
            "any_ortholog_has_Trl", "any_ortholog_open_p95", "any_ortholog_open_p90",
            "any_ortholog_gaga_and_open_p95",
        ):
            wide[col] = False

    wide.to_csv(args.output / "proto_enhancers_annotated.tsv.gz", sep="\t", index=False)

    cross_summary = {
        "n_candidates": int(len(wide)),
        "aligned_in_any_of_4": int((wide["n_orthologs_aligned_all4"] > 0).sum()),
        "aligned_in_any_of_3_atac": int((wide["n_orthologs_aligned_atac3"] > 0).sum()),
        "any_ortholog_has_gaga_all4": int(wide["any_ortholog_has_gaga"].sum()),
        "any_ortholog_has_gagag_5bp_all4": int(wide["any_ortholog_has_gagag_5bp"].sum()),
        "any_ortholog_has_ga_run_all4": int(wide["any_ortholog_has_ga_run"].sum()),
        "any_ortholog_has_Trl_all4": int(wide["any_ortholog_has_Trl"].sum()),
        "any_ortholog_open_p95_atac3": int(wide["any_ortholog_open_p95"].sum()),
        "any_ortholog_open_p90_atac3": int(wide["any_ortholog_open_p90"].sum()),
        "any_ortholog_gaga_and_open_p95_atac3": int(wide["any_ortholog_gaga_and_open_p95"].sum()),
        "dm6_annotations_unfiltered": {
            "nearest_tss_open_any": int(wide["tss_open_any"].sum()) if len(wide) else 0,
            "matched_tss_ge1": int((wide["matched_tss_contexts"] >= 1).sum()) if len(wide) else 0,
            "tss_in_05_5kb": int(wide["tss_in_05_5kb"].sum()) if len(wide) else 0,
            "tss_in_05_10kb": int(wide["tss_in_05_10kb"].sum()) if len(wide) else 0,
            "tss_in_1_2kb": int(wide["tss_in_1_2kb"].sum()) if len(wide) else 0,
            "repeat_frac_1kb_lt_020": int((wide["repeat_frac_1kb"] < 0.20).sum()) if len(wide) else 0,
            "trained_negative_overlap": int(wide["trained_negative"].sum()) if len(wide) else 0,
            "has_Clamp_motif": int(wide["mel_has_Clamp"].sum()) if len(wide) else 0,
            "has_vfl_motif": int(wide["mel_has_vfl"].sum()) if len(wide) else 0,
            "has_gagag_5bp": int(wide["mel_has_gagag"].sum()) if len(wide) else 0,
        },
    }

    summary = {
        "parameters": {
            "model": "v2_oof_4fold_joint_cross_ctx_sat",
            "min_moderate_contexts": args.min_moderate_contexts,
            "motif_window_bp": motif_len,
            "merge_bp": args.merge,
            "signal_width_bp": args.signal_width,
            "atac_ceiling": atac_ceiling,
            "h3k27ac_ceiling": h3k27ac_ceiling,
            "ga_threshold_bp": args.ga_threshold,
            "fimo_threshold": args.fimo_threshold,
            "both_strands_ga_scan": True,
            "matched_null_n": len(null_items),
            "background_n": len(bg_items),
            "positives_n": len(pos_items),
        },
        "cascade": cascade_json,
        "cascade_1kb_comparison": cascade_1kb_json,
        "cross_species_summary": cross_summary,
        "species": species_summary,
    }
    write_json(args.output / "summary.json", summary)

    log("\n=== Cross-species summary (annotated only, NO filtering) ===")
    log(json.dumps(cross_summary, indent=2))
    log("\n=== Per-species summary ===")
    for sp, s in species_summary.items():
        c = s["candidate"]
        n = s["matched_null"]
        p = s["positive_ead_enhancers"]
        if s["has_atac"]:
            log(
                f"  {sp:14s} | aligned={c['aligned']:4d} | GAGA={c['gaga_any']:3d} ({c['pct_gaga_of_aligned']:5.1f}% vs null {n['pct_gaga_of_aligned']:5.1f}%) "
                f"| GAGAG5={c['gagag_5bp']:3d} ({c['pct_gagag_5bp_of_aligned']:5.1f}% vs null {n['pct_gagag_5bp_of_aligned']:5.1f}%) "
                f"| open95={c['open_p95']:3d} ({c['pct_open_p95_of_aligned']:5.1f}% vs null {n['pct_open_p95_of_aligned']:5.1f}%, ead_enh {p['pct_open_p95_of_aligned']:5.1f}%) "
                f"| GAGA+open95={c['gaga_and_open_p95']:2d} (null {n['gaga_and_open_p95']:2d})"
            )
        else:
            log(
                f"  {sp:14s} | aligned={c['aligned']:4d} | GAGA={c['gaga_any']:3d} ({c['pct_gaga_of_aligned']:5.1f}% vs null {n['pct_gaga_of_aligned']:5.1f}%) "
                f"| GAGAG5={c['gagag_5bp']:3d} ({c['pct_gagag_5bp_of_aligned']:5.1f}% vs null {n['pct_gagag_5bp_of_aligned']:5.1f}%) | ATAC=NA"
            )
    log(f"\nWrote {args.output / 'proto_enhancers_annotated.tsv.gz'}")


if __name__ == "__main__":
    main()
