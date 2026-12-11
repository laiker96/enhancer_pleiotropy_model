"""Phase 1: Construct and integrity-verify variant benchmarks in dm6 coordinates."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np
from pyliftover import LiftOver

BASE_DIR = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/variant_validation")
DATA_DIR = BASE_DIR / "data"
PROC_DIR = BASE_DIR / "processed"
DM6_FA = Path("/Users/i_laiker/Downloads/model_pleiotropy/reference/dm6.fa.gz")
CHAIN_FILE = Path("/Users/i_laiker/Downloads/model_pleiotropy/reference/dm3ToDm6.over.chain.gz")

INPUT_BP = 2048
HALF_BP = INPUT_BP // 2
ATAC_START = HALF_BP - 256  # 768
ATAC_END = HALF_BP + 256    # 1280

FOLD_MAP = {
    "chr2L": "fold_chr2L_chr4",
    "chr4": "fold_chr2L_chr4",
    "chr2R": "fold_chr2R_chr3L",
    "chr3L": "fold_chr2R_chr3L",
    "chr3R": "fold_chr3R",
    "chrX": "fold_chrX",
}

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
LOOKUP = np.full(256, 4, dtype=np.uint8)
for ch, code in ((b"A", 0), (b"C", 1), (b"G", 2), (b"T", 3), (b"a", 0), (b"c", 1), (b"g", 2), (b"t", 3)):
    LOOKUP[ch[0]] = code


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def encode_dna(seq: str) -> np.ndarray:
    arr = LOOKUP[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]
    if len(arr) != INPUT_BP:
        raise ValueError(f"Expected {INPUT_BP} bp, got {len(arr)}")
    return arr


def norm_chrom(c: str) -> str:
    c = str(c).strip()
    return c if c.startswith("chr") else f"chr{c}"


def load_dm6() -> dict[str, str]:
    print("Loading dm6.fa.gz...", flush=True)
    seqs: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    with gzip.open(DM6_FA, "rt") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if name is not None and name in FOLD_MAP:
                    seqs[name] = "".join(chunks).upper()
                name = s[1:].split()[0]
                chunks = []
            elif name in FOLD_MAP:
                chunks.append(s)
        if name is not None and name in FOLD_MAP:
            seqs[name] = "".join(chunks).upper()
    print(f"Loaded main chroms: {sorted((k, len(v)) for k, v in seqs.items())}", flush=True)
    return seqs


def min_dist_sorted(sorted_arr: list[int], val: int) -> int:
    if not sorted_arr:
        return 10**9
    idx = bisect_left(sorted_arr, val)
    best = 10**9
    if idx < len(sorted_arr):
        best = min(best, abs(sorted_arr[idx] - val))
    if idx > 0:
        best = min(best, abs(sorted_arr[idx - 1] - val))
    return best


class SeqDeduplicator:
    def __init__(self):
        self.key_to_idx: dict[tuple[str, bytes], int] = {}
        self.codes_list: list[np.ndarray] = []
        self.folds_list: list[str] = []

    def add(self, fold: str, seq: str) -> int:
        codes = encode_dna(seq)
        key = (fold, codes.tobytes())
        if key in self.key_to_idx:
            return self.key_to_idx[key]
        idx = len(self.codes_list)
        self.key_to_idx[key] = idx
        self.codes_list.append(codes)
        self.folds_list.append(fold)
        return idx

    def save(self, out_path: Path) -> tuple[int, dict[str, int]]:
        codes_arr = np.stack(self.codes_list, axis=0).astype(np.uint8)
        folds_arr = np.asarray(self.folds_list)
        np.savez_compressed(out_path, codes=codes_arr, folds=folds_arr)
        return len(codes_arr), dict(Counter(self.folds_list))


def build_huynh_supp2(dm6: dict[str, str]) -> dict:
    print("Building Benchmark 3: Huynh et al. (2023) supp2 + 2:1 controls...", flush=True)
    rng = np.random.default_rng(20260411)
    supp2_path = DATA_DIR / "3_huynh2023/gh/supplementary_data_2.txt"
    supp1_path = DATA_DIR / "3_huynh2023/gh/supplementary_data_1.txt"
    sv_cov_path = DATA_DIR / "3_huynh2023/gh/SV_corrected_coverage_result.txt"

    causal_rows = []
    qtl_positions: dict[str, list[int]] = defaultdict(list)

    with open(supp2_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            chrom = norm_chrom(row["chr"])
            peak_pos = int(row["peak_pos"])
            marker_pos = int(row["marker_pos"])
            qtl_positions[chrom].append(peak_pos)
            qtl_positions[chrom].append(marker_pos)
            alt_raw = row["marker_alt_base"].strip().upper()
            alt_base = alt_raw.split(",")[0]
            assert len(alt_base) == 1 and alt_base in "ACGT" and alt_base != row["marker_ref_base"].strip().upper()
            causal_rows.append({
                "chrom": chrom,
                "fold": FOLD_MAP[chrom],
                "peak_pos": peak_pos,
                "marker_pos": marker_pos,
                "significant_category": row["significant_category"].strip(),
                "pve": float(row["percent_variance_explained"]),
                "ref_base": row["marker_ref_base"].strip().upper(),
                "alt_base": alt_base,
                "is_multiallelic": "," in alt_raw,
                "annotation": row["marker_annotation"].strip(),
                "impact": row["marker_impact"].strip(),
                "gene": row["gene"].strip(),
            })

    with open(supp1_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            chrom = norm_chrom(row["chr"])
            if chrom in FOLD_MAP:
                qtl_positions[chrom].append(int(row["peak_pos"]))
                qtl_positions[chrom].append(int(row["marker_pos"]))

    for chrom in qtl_positions:
        qtl_positions[chrom].sort()

    # Eligible non-QTL peaks per chromosome
    ctrl_pool: dict[str, list[int]] = defaultdict(list)
    with open(sv_cov_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            chrom = norm_chrom(row["Chr"])
            if chrom not in FOLD_MAP:
                continue
            p_geno = float(row["-log10(FDR-adjusted-pvalue)_Coverage_Genotype"])
            p_inter = float(row["-log10(FDR-adjusted-pvalue)_Coverage_Interaction"])
            if p_geno >= 0.5 or p_inter >= 0.5:
                continue
            ppos = int(row["Peak_pos"])
            left = ppos - 1 - HALF_BP
            if left < 1 or left + INPUT_BP + 1 > len(dm6[chrom]):
                continue
            if min_dist_sorted(qtl_positions[chrom], ppos) < 2000:
                continue
            ctrl_pool[chrom].append(ppos)

    for chrom in ctrl_pool:
        arr = np.array(sorted(set(ctrl_pool[chrom])), dtype=np.int64)
        rng.shuffle(arr)
        ctrl_pool[chrom] = arr.tolist()

    dedup = SeqDeduplicator()
    meta_rows = []
    n_ref_exact = 0
    n_in_atac = 0
    n_hamming_causal = 0
    n_hamming_ctrl = 0
    ctrl_dist_diffs = []
    ctrl_fallback_30 = 0
    used_ctrl_sites: set[tuple[str, int, int]] = set()
    ctrl_cursor: dict[str, int] = defaultdict(int)

    for idx, r in enumerate(causal_rows):
        chrom = r["chrom"]
        seq_chr = dm6[chrom]
        left = r["peak_pos"] - 1 - HALF_BP
        assert 0 <= left and left + INPUT_BP <= len(seq_chr), f"Out of bounds: {r}"
        m_idx0 = r["marker_pos"] - 1
        m_rel = m_idx0 - left
        assert 0 <= m_rel < INPUT_BP, f"Marker outside 2048 bp: {r}"
        if ATAC_START <= m_rel < ATAC_END:
            n_in_atac += 1

        observed_ref = seq_chr[m_idx0]
        assert observed_ref == r["ref_base"], f"REF mismatch at {chrom}:{r['marker_pos']}: dm6={observed_ref}, file={r['ref_base']}"
        n_ref_exact += 1

        ref_seq = seq_chr[left : left + INPUT_BP]
        alt_seq = ref_seq[:m_rel] + r["alt_base"] + ref_seq[m_rel + 1 :]
        ham = sum(a != b for a, b in zip(ref_seq, alt_seq))
        assert ham == 1
        n_hamming_causal += 1

        trinuc = seq_chr[m_idx0 - 1 : m_idx0 + 2]
        signed_dist = r["marker_pos"] - r["peak_pos"]
        target_rel = HALF_BP + signed_dist
        mg_id = f"h_{idx:03d}"

        ref_idx = dedup.add(r["fold"], ref_seq)
        alt_idx = dedup.add(r["fold"], alt_seq)
        meta_rows.append({
            "id": f"{mg_id}_causal",
            "is_causal": 1,
            "match_group": mg_id,
            "chrom": chrom,
            "fold": r["fold"],
            "peak_pos": r["peak_pos"],
            "marker_pos": r["marker_pos"],
            "signed_dist": signed_dist,
            "ref_base": r["ref_base"],
            "alt_base": r["alt_base"],
            "trinuc": trinuc,
            "significant_category": r["significant_category"],
            "percent_variance_explained": r["pve"],
            "gene": r["gene"],
            "ref_seq_idx": ref_idx,
            "alt_seq_idx": alt_idx,
        })

        # Sample 2 matched negative controls on the exact same chromosome
        pool = ctrl_pool[chrom]
        found_ctrls = []
        for radius in (15, 30, 60):
            if len(found_ctrls) == 2:
                break
            attempts = 0
            while len(found_ctrls) < 2 and attempts < len(pool):
                p_idx = ctrl_cursor[chrom] % len(pool)
                ctrl_cursor[chrom] += 1
                attempts += 1
                c_ppos = pool[p_idx]
                c_left = c_ppos - 1 - HALF_BP
                c_ref_seq = seq_chr[c_left : c_left + INPUT_BP]
                if "N" in c_ref_seq[ATAC_START:ATAC_END]:
                    continue
                # Try offsets ordered by closeness to target_rel
                cand_offs = sorted(
                    range(max(ATAC_START + 1, target_rel - radius), min(ATAC_END - 1, target_rel + radius + 1)),
                    key=lambda o: abs(o - target_rel),
                )
                matched_off = None
                for off in cand_offs:
                    if c_ref_seq[off - 1 : off + 2] == trinuc and (chrom, c_ppos, off) not in used_ctrl_sites:
                        matched_off = off
                        break
                if matched_off is not None:
                    used_ctrl_sites.add((chrom, c_ppos, matched_off))
                    c_mpos = c_left + matched_off + 1
                    c_signed = c_mpos - c_ppos
                    c_alt_seq = c_ref_seq[:matched_off] + r["alt_base"] + c_ref_seq[matched_off + 1 :]
                    assert sum(a != b for a, b in zip(c_ref_seq, c_alt_seq)) == 1
                    n_hamming_ctrl += 1
                    ctrl_dist_diffs.append(abs(c_signed - signed_dist))
                    if radius > 15:
                        ctrl_fallback_30 += 1
                    found_ctrls.append((c_ppos, c_mpos, c_signed, c_ref_seq, c_alt_seq))

        assert len(found_ctrls) == 2, f"Failed to find 2 matched controls for {mg_id} on {chrom}"
        for c_i, (c_ppos, c_mpos, c_signed, c_ref_seq, c_alt_seq) in enumerate(found_ctrls):
            c_ref_idx = dedup.add(r["fold"], c_ref_seq)
            c_alt_idx = dedup.add(r["fold"], c_alt_seq)
            meta_rows.append({
                "id": f"{mg_id}_ctrl{c_i + 1}",
                "is_causal": 0,
                "match_group": mg_id,
                "chrom": chrom,
                "fold": r["fold"],
                "peak_pos": c_ppos,
                "marker_pos": c_mpos,
                "signed_dist": c_signed,
                "ref_base": r["ref_base"],
                "alt_base": r["alt_base"],
                "trinuc": trinuc,
                "significant_category": r["significant_category"],
                "percent_variance_explained": 0.0,
                "gene": "control",
                "ref_seq_idx": c_ref_idx,
                "alt_seq_idx": c_alt_idx,
            })

    meta_path = PROC_DIR / "huynh2023_supp2_meta.tsv"
    fieldnames = list(meta_rows[0].keys())
    with open(meta_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(meta_rows)

    n_unique, unique_folds = dedup.save(PROC_DIR / "huynh2023_supp2_seqs.npz")
    return {
        "n_causal": len(causal_rows),
        "n_multiallelic_first_alt_used": sum(1 for r in causal_rows if r["is_multiallelic"]),
        "n_controls": len(meta_rows) - len(causal_rows),
        "n_total_pairs": len(meta_rows),
        "n_ref_exact_dm6": n_ref_exact,
        "n_in_central_512bp_atac": n_in_atac,
        "n_hamming_1_causal": n_hamming_causal,
        "n_hamming_1_ctrl": n_hamming_ctrl,
        "ctrl_eligible_pool_by_chrom": {k: len(v) for k, v in ctrl_pool.items()},
        "ctrl_abs_dist_diff_median": float(np.median(ctrl_dist_diffs)),
        "ctrl_abs_dist_diff_max": int(np.max(ctrl_dist_diffs)),
        "ctrl_fallback_gt15bp": ctrl_fallback_30,
        "unique_sequences": n_unique,
        "unique_sequences_by_fold": unique_folds,
        "causal_by_fold": dict(Counter(r["fold"] for r in causal_rows)),
    }


def parse_opt_float(val: str) -> float:
    s = str(val).strip()
    if not s or s.upper() == "NA":
        return float("nan")
    return float(s)


def locate_wt_oligo_in_dm6(seq_id: str, strand: str, wt_oligo: str, dm6: dict[str, str], lo: LiftOver) -> tuple[str, int, int, bool, str] | None:
    """Locate WT oligo on dm6, trying direct dm6 coordinates first then dm3->dm6 liftover.
    Returns (dm6_chrom, start0, end0, needs_rc_for_dm6, coord_mode).
    """
    m = re.match(r"^(chr[^_]+)_(\d+)_(\d+)$", seq_id)
    if not m:
        return None
    chrom, st, en = m.group(1), int(m.group(2)), int(m.group(3))
    if chrom not in dm6:
        return None
    base_rc = strand == "-"
    genomic_target = wt_oligo.upper() if not base_rc else revcomp(wt_oligo.upper())
    chr_seq = dm6[chrom]
    w_start = max(0, st - 10)
    w_end = min(len(chr_seq), en + 10)
    idx = chr_seq[w_start:w_end].find(genomic_target)
    if idx != -1:
        g_start = w_start + idx
        return chrom, g_start, g_start + len(genomic_target), base_rc, "direct_dm6"

    lifted = lo.convert_coordinate(chrom, st)
    if not lifted:
        return None
    lch, lpos, _, _ = lifted[0]
    if lch not in dm6:
        return None
    lpos = int(lpos)
    sub_start = max(0, lpos - 300)
    sub_end = min(len(dm6[lch]), lpos + 350)
    sub = dm6[lch][sub_start:sub_end]
    for flip in (False, True):
        cand = revcomp(genomic_target) if flip else genomic_target
        pos = sub.find(cand)
        if pos != -1:
            g_start = sub_start + pos
            needs_rc = base_rc ^ flip
            return lch, g_start, g_start + len(cand), needs_rc, "dm3_liftover"
    return None


def build_deepstarr(dm6: dict[str, str], lo: LiftOver) -> dict:
    print("Building Benchmark 4: DeepSTARR motif mutagenesis...", flush=True)
    twist_path = DATA_DIR / "4_deepstarr2022/starklab/Twist_mutagenesis_Drosophila_final_table.txt"
    mut_all_path = DATA_DIR / "4_deepstarr2022/starklab/Drosophila_mutation_all_instances_results.txt"

    wt_lookup: dict[tuple[str, str], dict] = {}
    indiv_rows = []
    with open(twist_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            exp = row["Experiment"]
            if exp == "wt":
                wt_lookup[(row["Sequence_ID"], row["Strand"])] = row
            elif exp == "Mutate_enhancers_individual_instances":
                indiv_rows.append(row)

    dedup = SeqDeduplicator()
    wt_cache: dict[tuple[str, str], tuple[str, str, int, int, int, bool, str, str, int]] = {}
    coord_modes = Counter()

    def resolve_wt_2048(seq_id: str, strand: str):
        key = (seq_id, strand)
        if key in wt_cache:
            return wt_cache[key]
        wt_row = wt_lookup.get(key)
        if wt_row is None:
            return None
        wt_oligo = wt_row["Sequence"].upper()
        loc = locate_wt_oligo_in_dm6(seq_id, strand, wt_oligo, dm6, lo)
        if loc is None:
            return None
        lch, g_start, g_end, needs_rc, mode = loc
        if lch not in FOLD_MAP:
            return None
        fold = FOLD_MAP[lch]
        mid = (g_start + g_end) // 2
        left = mid - HALF_BP
        if left < 0 or left + INPUT_BP > len(dm6[lch]):
            return None
        wt_2048 = dm6[lch][left : left + INPUT_BP]
        oligo_offset = g_start - left
        genomic_wt = revcomp(wt_oligo) if needs_rc else wt_oligo
        assert wt_2048[oligo_offset : oligo_offset + len(genomic_wt)] == genomic_wt
        wt_idx = dedup.add(fold, wt_2048)
        coord_modes[mode] += 1
        val = (lch, fold, g_start, g_end, oligo_offset, needs_rc, wt_2048, wt_idx)
        wt_cache[key] = val
        return val

    # 1. Process all_instances
    all_meta = []
    all_stats = Counter()
    all_bp_muts = []
    with open(mut_all_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sid = row["Sequence_ID"]
            strand = row["Strand"]
            chrom_raw = sid.split("_")[0]
            if chrom_raw not in FOLD_MAP:
                all_stats["excluded_non_main_chrom"] += 1
                continue
            resolved = resolve_wt_2048(sid, strand)
            if resolved is None:
                all_stats["excluded_no_dm6_wt_match"] += 1
                continue
            chrom, fold, g_start, g_end, off, needs_rc, wt_2048, wt_idx = resolved
            mut_oligo = row["Sequence"].upper()
            genomic_mut = revcomp(mut_oligo) if needs_rc else mut_oligo
            if len(genomic_mut) != g_end - g_start:
                all_stats["excluded_len_mismatch"] += 1
                continue
            mut_2048 = wt_2048[:off] + genomic_mut + wt_2048[off + len(genomic_mut) :]
            assert mut_2048[:off] == wt_2048[:off] and mut_2048[off + len(genomic_mut) :] == wt_2048[off + len(genomic_mut) :]
            n_mut = sum(a != b for a, b in zip(wt_2048[off : off + len(genomic_mut)], genomic_mut))
            if n_mut == 0:
                all_stats["excluded_zero_bp_mut"] += 1
                continue
            dev_wt = parse_opt_float(row["dev_wt"])
            dev_mut = parse_opt_float(row["dev_mut"])
            dev_fc = parse_opt_float(row["dev_log2FC_wt_mut"])
            hk_wt = parse_opt_float(row["hk_wt"])
            hk_mut = parse_opt_float(row["hk_mut"])
            hk_fc = parse_opt_float(row["hk_log2FC_wt_mut"])
            if np.isnan(dev_fc):
                all_stats["dev_na"] += 1
            else:
                assert abs((dev_mut - dev_wt) - dev_fc) < 1e-6
            if np.isnan(hk_fc):
                all_stats["hk_na"] += 1
            else:
                assert abs((hk_mut - hk_wt) - hk_fc) < 1e-6
            if np.isnan(dev_fc) and np.isnan(hk_fc):
                all_stats["excluded_both_na"] += 1
                continue

            mut_idx = dedup.add(fold, mut_2048)
            all_bp_muts.append(n_mut)
            all_stats["retained"] += 1
            all_meta.append({
                "oligo_id": row["Oligo_ID"],
                "sequence_id": sid,
                "strand": strand,
                "chrom": chrom,
                "fold": fold,
                "enhancer_group": row["enhancer_group"],
                "motif_mutated": row["Motif_mutated"],
                "mutant_version": row["Mutant_version"],
                "n_bp_mutated": n_mut,
                "oligo_offset": off,
                "dev_wt": dev_wt,
                "dev_mut": dev_mut,
                "obs_dev_delta": dev_fc,
                "hk_wt": hk_wt,
                "hk_mut": hk_mut,
                "obs_hk_delta": hk_fc,
                "wt_seq_idx": wt_idx,
                "mut_seq_idx": mut_idx,
            })

    with open(PROC_DIR / "deepstarr_all_meta.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_meta[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(all_meta)

    # 2. Process individual_instances from Twist table
    indiv_meta = []
    indiv_stats = Counter()
    indiv_bp_muts = []
    for row in indiv_rows:
        sid = row["Sequence_ID"]
        strand = row["Strand"]
        chrom = sid.split("_")[0]
        if chrom not in FOLD_MAP:
            indiv_stats["excluded_non_main_chrom"] += 1
            continue
        fold = FOLD_MAP[chrom]
        wt_row = wt_lookup.get((sid, strand))
        if wt_row is None:
            indiv_stats["excluded_missing_wt_row"] += 1
            continue
        dev_wt = parse_opt_float(wt_row["dev_log2FoldChange"])
        dev_mut = parse_opt_float(row["dev_log2FoldChange"])
        hk_wt = parse_opt_float(wt_row["hk_log2FoldChange"])
        hk_mut = parse_opt_float(row["hk_log2FoldChange"])
        dev_fc = dev_mut - dev_wt
        hk_fc = hk_mut - hk_wt
        if np.isnan(dev_fc):
            indiv_stats["dev_na"] += 1
        if np.isnan(hk_fc):
            indiv_stats["hk_na"] += 1
        if np.isnan(dev_fc) and np.isnan(hk_fc):
            indiv_stats["excluded_both_na"] += 1
            continue
        resolved = resolve_wt_2048(sid, strand)
        if resolved is None:
            indiv_stats["excluded_no_dm6_wt_match"] += 1
            continue
        chrom, fold, g_start, g_end, off, needs_rc, wt_2048, wt_idx = resolved
        mut_oligo = row["Sequence"].upper()
        genomic_mut = revcomp(mut_oligo) if needs_rc else mut_oligo
        if len(genomic_mut) != g_end - g_start:
            indiv_stats["excluded_len_mismatch"] += 1
            continue
        mut_2048 = wt_2048[:off] + genomic_mut + wt_2048[off + len(genomic_mut) :]
        assert mut_2048[:off] == wt_2048[:off] and mut_2048[off + len(genomic_mut) :] == wt_2048[off + len(genomic_mut) :]
        n_mut = sum(a != b for a, b in zip(wt_2048[off : off + len(genomic_mut)], genomic_mut))
        if n_mut == 0:
            indiv_stats["excluded_zero_bp_mut"] += 1
            continue
        mut_idx = dedup.add(fold, mut_2048)
        indiv_bp_muts.append(n_mut)
        indiv_stats["retained"] += 1
        indiv_meta.append({
            "oligo_id": row["Oligo_ID"],
            "sequence_id": sid,
            "strand": strand,
            "chrom": chrom,
            "fold": fold,
            "enhancer_group": row["Enhancer_type"],
            "motif_mutated": row["Motif_mutated"],
            "mutant_version": row["Mutant_version"],
            "n_bp_mutated": n_mut,
            "oligo_offset": off,
            "dev_wt": dev_wt,
            "dev_mut": dev_mut,
            "obs_dev_delta": dev_mut - dev_wt,
            "hk_wt": hk_wt,
            "hk_mut": hk_mut,
            "obs_hk_delta": hk_mut - hk_wt,
            "wt_seq_idx": wt_idx,
            "mut_seq_idx": mut_idx,
        })

    with open(PROC_DIR / "deepstarr_indiv_meta.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(indiv_meta[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(indiv_meta)

    n_unique, unique_folds = dedup.save(PROC_DIR / "deepstarr_unique_seqs.npz")
    return {
        "all_instances": {
            "counts": dict(all_stats),
            "by_fold": dict(Counter(r["fold"] for r in all_meta)),
            "n_bp_mutated_min_med_max": [int(min(all_bp_muts)), float(np.median(all_bp_muts)), int(max(all_bp_muts))],
            "sign_verified": True,
        },
        "individual_instances": {
            "counts": dict(indiv_stats),
            "by_fold": dict(Counter(r["fold"] for r in indiv_meta)),
            "n_bp_mutated_min_med_max": [int(min(indiv_bp_muts)), float(np.median(indiv_bp_muts)), int(max(indiv_bp_muts))],
        },
        "wt_coord_modes": dict(coord_modes),
        "unique_sequences": n_unique,
        "unique_sequences_by_fold": unique_folds,
    }


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    dm6 = load_dm6()
    lo = LiftOver(str(CHAIN_FILE))
    integrity = {
        "huynh2023_supp2": build_huynh_supp2(dm6),
        "deepstarr2022": build_deepstarr(dm6, lo),
    }
    out = PROC_DIR / "phase1_integrity.json"
    out.write_text(json.dumps(integrity, indent=2))
    print(json.dumps(integrity, indent=2), flush=True)


if __name__ == "__main__":
    main()
