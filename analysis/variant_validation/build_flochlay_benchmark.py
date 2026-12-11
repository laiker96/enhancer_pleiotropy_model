"""Phase 1 (Benchmark 1): Build Floc'hlay et al. (2021) F1 parental haplotype benchmarks."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from pyliftover import LiftOver

BASE_DIR = Path("/Users/i_laiker/Downloads/model_pleiotropy/repo/analysis/variant_validation")
DATA_DIR = BASE_DIR / "data/1_flochlay2021"
PROC_DIR = BASE_DIR / "processed"
DM6_FA = Path("/Users/i_laiker/Downloads/model_pleiotropy/reference/dm6.fa.gz")
CHAIN_FILE = Path("/Users/i_laiker/Downloads/model_pleiotropy/reference/dm3ToDm6.over.chain.gz")

INPUT_BP = 2048
HALF_BP = INPUT_BP // 2
BUF_HALF = 1536  # Extra padding around center_dm6 for indels before slicing 2048 bp

FOLD_MAP = {
    "chr2L": "fold_chr2L_chr4",
    "chr4": "fold_chr2L_chr4",
    "chr2R": "fold_chr2R_chr3L",
    "chr3L": "fold_chr2R_chr3L",
    "chr3R": "fold_chr3R",
    "chrX": "fold_chrX",
}

LINE_TO_DGRP = {
    "vgn028": "DGRP-028",
    "vgn057": "DGRP-057",
    "vgn307": "DGRP-307",
    "vgn399": "DGRP-399",
    "vgn639": "DGRP-639",
    "vgn712": "DGRP-712",
    "vgn714": "DGRP-714",
    "vgn852": "DGRP-852",
}

LOOKUP = np.full(256, 4, dtype=np.uint8)
for ch, code in ((b"A", 0), (b"C", 1), (b"G", 2), (b"T", 3), (b"a", 0), (b"c", 1), (b"g", 2), (b"t", 3)):
    LOOKUP[ch[0]] = code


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
    print(f"Loaded dm6 chroms: {sorted((k, len(v)) for k, v in seqs.items())}", flush=True)
    return seqs


def load_s2_peaks(lo: LiftOver, dm6: dict[str, str]) -> tuple[dict[tuple[str, str], dict], dict]:
    """Parse Supplemental_Table_S2.xlsx (strict OOXML namespace) and liftover dm3 -> dm6."""
    xlsx = DATA_DIR / "Supplemental_Table_S2.xlsx"
    ns = "http://purl.oclc.org/ooxml/spreadsheetml/main"
    peaks: dict[tuple[str, str], dict] = {}
    stats = Counter()

    with zipfile.ZipFile(xlsx) as z:
        sst = [
            "".join(t.text or "" for t in si.iter(f"{{{ns}}}t"))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{ns}}}si")
        ]
        root = ET.fromstring(z.read("xl/worksheets/sheet2.xml"))
        rows = root.findall(f".//{{{ns}}}row")
        for r in rows[1:]:
            vals = []
            for c in r.findall(f"{{{ns}}}c"):
                v = c.find(f"{{{ns}}}v")
                if v is not None and v.text is not None:
                    vals.append(sst[int(v.text)] if c.attrib.get("t") == "s" else v.text)
                else:
                    vals.append("")
            chrom_dm3, st, en, fname, ftype, floc = vals[0], int(vals[1]), int(vals[2]), vals[3], vals[4], vals[5]
            if ftype not in ("ATAC", "H3K27ac"):
                continue
            stats[f"{ftype}_total"] += 1
            width = en - st
            max_w = 1536 if ftype == "ATAC" else 2048
            if width > max_w:
                stats[f"{ftype}_excluded_width>{max_w}"] += 1
                continue
            mid_dm3 = (st + en) // 2
            lifted = lo.convert_coordinate(chrom_dm3, mid_dm3)
            if not lifted:
                stats[f"{ftype}_liftover_failed"] += 1
                continue
            lch, lpos, lstr, _ = lifted[0]
            lch = norm_chrom(lch)
            center_dm6 = int(lpos)
            if lch not in FOLD_MAP:
                stats[f"{ftype}_excluded_non_main_chrom"] += 1
                continue
            if center_dm6 < 2000 or center_dm6 + 2000 > len(dm6[lch]):
                stats[f"{ftype}_excluded_chrom_edge"] += 1
                continue
            if lstr == "-":
                stats[f"{ftype}_liftover_minus_strand"] += 1
            stats[f"{ftype}_kept"] += 1
            peaks[(ftype, fname)] = {
                "feature": fname,
                "feature_type": ftype,
                "feature_loc": floc,
                "chrom_dm3": chrom_dm3,
                "start_dm3": st,
                "end_dm3": en,
                "mid_dm3": mid_dm3,
                "width": width,
                "chrom": lch,
                "fold": FOLD_MAP[lch],
                "center_dm6": center_dm6,
                "dm3_to_dm6_rc": lstr == "-",
            }
    return peaks, dict(stats)


def load_s8_cistrans() -> dict[str, tuple[str, float]]:
    """Parse Supplemental_Table_S8.txt (vgn399 cis vs trans BIC assignments)."""
    path = DATA_DIR / "Supplemental_Table_S8.txt"
    out: dict[str, tuple[str, float]] = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            hdr = line.rstrip("\n").split("\t")
            break
        col = {name: idx for idx, name in enumerate(hdr)}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= len(hdr):
                # first column has peak ID without header name -> parts is 1 longer or matches hdr offset
                pass
            feat = parts[0]
            # Find indices relative to end because R write.table dropped row.name header
            offset = len(parts) - len(hdr)
            dtype = parts[col["data_type"] + offset]
            if dtype not in ("ATAC", "K27ac"):
                continue
            key_type = "ATAC" if dtype == "ATAC" else "H3K27ac"
            cat = parts[col["cat"] + offset]
            diff = float(parts[col["diff"] + offset])
            out[f"{key_type}:{feat}"] = (cat, diff)
    return out


def parse_ai_and_select(
    ai_path: Path,
    ftype: str,
    peaks: dict[tuple[str, str], dict],
    s8: dict[str, tuple[str, float]],
    n_imb_target: int,
    n_bal_target: int,
    rng: np.random.Generator,
) -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], list[dict]], dict]:
    """Load allelic imbalance table, compute chrX empirical null offsets, and sample stratified pairs."""
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    chrx_props: dict[str, list[float]] = defaultdict(list)
    chrx_log2s: dict[str, list[float]] = defaultdict(list)

    with open(ai_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            feat = row["feature"]
            if (ftype, feat) not in peaks:
                continue
            line = row["line"]
            if line not in LINE_TO_DGRP:
                continue
            t = row["time"]
            n1, n2 = int(row["n_1"]), int(row["n_2"])
            m1, m2 = int(row["mum_1"]), int(row["mum_2"])
            d1, d2 = int(row["dad_1"]), int(row["dad_2"])
            tot = n1 + n2
            mp = float(row["meanprop"])
            padj = float(row["padj"])
            raw_log2 = float(np.log2((d1 + d2 + 1.0) / (m1 + m2 + 1.0)))
            if peaks[(ftype, feat)]["chrom"] == "chrX" and tot >= 20:
                chrx_props[t].append(mp)
                chrx_log2s[t].append(raw_log2)
            by_pair[(feat, line)].append({
                "time": t,
                "tot_reads": tot,
                "mum_reads": m1 + m2,
                "dad_reads": d1 + d2,
                "meanprop": mp,
                "padj": padj,
                "raw_log2_dad_mum": raw_log2,
            })

    chrx_null_prop = {t: float(np.median(v)) for t, v in chrx_props.items()}
    chrx_null_log2 = {t: float(np.median(v)) for t, v in chrx_log2s.items()}

    imb_cands = []
    bal_cands = []
    s8_cands = []
    for (feat, line), obs_list in by_pair.items():
        pk = peaks[(ftype, feat)]
        is_x = pk["chrom"] == "chrX"
        has_imb = False
        all_bal = True
        max_reads = 0
        for ob in obs_list:
            t = ob["time"]
            null_p = chrx_null_prop[t] if is_x else 0.5
            x_off = chrx_null_log2[t] if is_x else 0.0
            ob["obs_abs_dev"] = abs(ob["meanprop"] - null_p)
            ob["obs_log2fc"] = ob["raw_log2_dad_mum"] - x_off
            max_reads = max(max_reads, ob["tot_reads"])
            if ob["padj"] <= 0.05 and ob["obs_abs_dev"] >= 0.10 and ob["tot_reads"] >= 40:
                has_imb = True
            if not (ob["padj"] >= 0.50 and ob["obs_abs_dev"] <= 0.05):
                all_bal = False
        if max_reads < 40:
            continue
        if has_imb:
            imb_cands.append((feat, line))
        elif all_bal and max_reads >= 60:
            bal_cands.append((feat, line))
        if line == "vgn399":
            s8_info = s8.get(f"{ftype}:{feat}")
            if s8_info and s8_info[1] >= 2.0 and s8_info[0] in ("cis", "trans", "cons"):
                s8_cands.append((feat, line))

    # Oversample by 1.35x before requiring >=1 genetic diff inside target window
    def sample_list(cands: list[tuple[str, str]], k: int) -> list[tuple[str, str]]:
        idx = rng.permutation(len(cands))[: min(len(cands), k)]
        return [cands[i] for i in idx]

    selected_meta: dict[tuple[str, str], str] = {}
    for pair in sample_list(imb_cands, int(n_imb_target * 1.4)):
        selected_meta[pair] = "primary_imbalanced"
    for pair in sample_list(bal_cands, int(n_bal_target * 1.4)):
        selected_meta.setdefault(pair, "primary_balanced")

    n_s8_in_prim = sum(1 for pair in selected_meta if pair in set(s8_cands))
    if n_s8_in_prim < 250:
        for pair in sample_list(s8_cands, 220):
            selected_meta.setdefault(pair, "s8_cistrans")

    pair_info = {}
    for pair, label in selected_meta.items():
        feat, line = pair
        pair_info[pair] = {
            **peaks[(ftype, feat)],
            "line": line,
            "dgrp": LINE_TO_DGRP[line],
            "selection_group": label,
            "s8_cat": s8.get(f"{ftype}:{feat}", ("NA", 0.0))[0] if line == "vgn399" else "NA",
            "s8_diff": s8.get(f"{ftype}:{feat}", ("NA", 0.0))[1] if line == "vgn399" else 0.0,
        }

    stats = {
        "n_pairs_total": len(by_pair),
        "n_imb_pool": len(imb_cands),
        "n_bal_pool": len(bal_cands),
        "n_s8_pool_vgn399": len(s8_cands),
        "n_oversampled_selected": len(pair_info),
        "chrx_null_prop": chrx_null_prop,
        "chrx_null_log2": chrx_null_log2,
    }
    return pair_info, by_pair, stats


def collect_variants_near_peaks(
    cand_peaks_dm3: dict[str, list[int]],
    lo: LiftOver,
    dm6: dict[str, str],
) -> tuple[dict[str, dict[str, list]], dict]:
    """Stream virginizer + usedLines VCFs once, keeping homozygous calls within +-1500 bp of candidates."""
    for ch in cand_peaks_dm3:
        cand_peaks_dm3[ch] = sorted(set(cand_peaks_dm3[ch]))

    # Track per-chrom_dm6 list of (pos0, ref, alt_str_per_sample_or_dict)
    # Specifically: vgn_vars[chrom_dm6][pos0] = (ref, alt), dgrp_vars[chrom_dm6][(pos0, sample)] = (ref, alt)
    # Better: store per sample lists of (pos0, ref, alt) sorted by pos0
    sample_vars: dict[str, dict[str, list[tuple[int, str, str]]]] = defaultdict(lambda: defaultdict(list))
    stats = Counter()
    lifted_cache: dict[tuple[str, int, str], tuple[str, int, bool] | None] = {}

    def lift_var(ch_dm3: str, pos1: int, ref: str):
        key = (ch_dm3, pos1, ref)
        if key in lifted_cache:
            return lifted_cache[key]
        res = lo.convert_coordinate(ch_dm3, pos1 - 1)
        if not res:
            lifted_cache[key] = None
            return None
        lch, lpos, lstr, _ = res[0]
        lch = norm_chrom(lch)
        lpos0 = int(lpos)
        if lch not in dm6 or lstr != "-":
            pass
        if lch in dm6 and lstr == "+" and 0 <= lpos0 and lpos0 + len(ref) <= len(dm6[lch]):
            if dm6[lch][lpos0 : lpos0 + len(ref)] == ref:
                stats["ref_exact_dm6"] += 1
                lifted_cache[key] = (lch, lpos0, False)
                return lifted_cache[key]
        stats["ref_mismatch_or_minus"] += 1
        lifted_cache[key] = None
        return None

    def near_any_peak(ch: str, pos1: int) -> bool:
        arr = cand_peaks_dm3.get(ch)
        if not arr:
            return False
        i = bisect_left(arr, pos1)
        if i < len(arr) and abs(arr[i] - pos1) <= 1600:
            return True
        if i > 0 and abs(arr[i - 1] - pos1) <= 1600:
            return True
        return False

    # 1. virginizer.no_MNP.vcf.gz
    vgn_path = DATA_DIR / "upload/VCF/virginizer.no_MNP.vcf.gz"
    with gzip.open(vgn_path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            ch = norm_chrom(parts[0])
            pos1 = int(parts[1])
            if not near_any_peak(ch, pos1):
                continue
            ref = parts[3].upper()
            alts = parts[4].upper().split(",")
            gt = parts[9].split(":")[0].replace("|", "/")
            a_b = gt.split("/")
            if len(a_b) != 2 or a_b[0] != a_b[1] or a_b[0] == ".":
                stats["vgn_het_or_missing"] += 1
                continue
            code = int(a_b[0])
            if code == 0:
                continue
            alt = alts[code - 1]
            if not all(x in "ACGT" for x in ref) or not all(x in "ACGT" for x in alt):
                continue
            lifted = lift_var(ch, pos1, ref)
            if lifted is None:
                continue
            lch, lpos0, _ = lifted
            sample_vars["virginizer"][lch].append((lpos0, ref, alt))

    # 2. usedLines.recode.vcf.gz
    dgrp_path = DATA_DIR / "upload/VCF/usedLines.recode.vcf.gz"
    target_dgrps = set(LINE_TO_DGRP.values())
    with gzip.open(dgrp_path, "rt") as f:
        dgrp_cols: list[tuple[int, str]] = []
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                hdr = line.rstrip("\n").split("\t")
                for ci in range(9, len(hdr)):
                    if hdr[ci] in target_dgrps:
                        dgrp_cols.append((ci, hdr[ci]))
                continue
            parts = line.rstrip("\n").split("\t")
            ch = norm_chrom(parts[0])
            pos1 = int(parts[1])
            if not near_any_peak(ch, pos1):
                continue
            ref = parts[3].upper()
            alts = parts[4].upper().split(",")
            if not all(x in "ACGT" for x in ref):
                continue
            # Check if any target sample carries non-ref homozygous GT before lifting
            hom_hits = []
            for ci, sname in dgrp_cols:
                gt = parts[ci].split(":")[0].replace("|", "/")
                a_b = gt.split("/")
                if len(a_b) != 2 or a_b[0] != a_b[1] or a_b[0] == ".":
                    stats["dgrp_het_or_missing"] += 1
                    continue
                code = int(a_b[0])
                if code == 0:
                    continue
                alt = alts[code - 1]
                if all(x in "ACGT" for x in alt):
                    hom_hits.append((sname, alt))
            if not hom_hits:
                continue
            lifted = lift_var(ch, pos1, ref)
            if lifted is None:
                continue
            lch, lpos0, _ = lifted
            for sname, alt in hom_hits:
                sample_vars[sname][lch].append((lpos0, ref, alt))

    # Sort variant lists and index positions
    indexed: dict[str, dict[str, tuple[list[int], list[tuple[int, str, str]]]]] = {}
    for sname, by_ch in sample_vars.items():
        indexed[sname] = {}
        for lch, vlist in by_ch.items():
            vlist.sort(key=lambda x: x[0])
            indexed[sname][lch] = ([x[0] for x in vlist], vlist)

    ref_tot = stats["ref_exact_dm6"] + stats["ref_mismatch_or_minus"]
    stats["ref_exact_rate"] = round(stats["ref_exact_dm6"] / max(ref_tot, 1), 5)
    return indexed, dict(stats)


def build_parent_seq(
    chrom: str,
    center_dm6: int,
    dm6_chr: str,
    sample_idx: dict[str, tuple[list[int], list[tuple[int, str, str]]]],
) -> tuple[str, list[tuple[int, str, str]]]:
    """Splice homozygous variants into dm6 buffer centered at center_dm6 and return exact 2048-bp seq."""
    buf_start = center_dm6 - BUF_HALF
    buf_end = center_dm6 + BUF_HALF
    pos_list, vlist = sample_idx.get(chrom, ([], []))
    lo_i = bisect_left(pos_list, buf_start)
    hi_i = bisect_right(pos_list, buf_end - 1)

    chunks = []
    cur = buf_start
    applied = []
    center_shift = 0
    for idx in range(lo_i, hi_i):
        p0, ref, alt = vlist[idx]
        if p0 < cur or p0 + len(ref) > buf_end:
            continue
        assert dm6_chr[p0 : p0 + len(ref)] == ref
        chunks.append(dm6_chr[cur:p0])
        chunks.append(alt)
        applied.append((p0, ref, alt))
        if p0 + len(ref) <= center_dm6:
            center_shift += len(alt) - len(ref)
        cur = p0 + len(ref)
    chunks.append(dm6_chr[cur:buf_end])
    mut_buf = "".join(chunks)

    rel_center = (center_dm6 - buf_start) + center_shift
    left = rel_center - HALF_BP
    assert 0 <= left and left + INPUT_BP <= len(mut_buf), f"Buffer overflow: left={left}, len={len(mut_buf)}"
    return mut_buf[left : left + INPUT_BP], applied


def assemble_assay(
    ftype: str,
    target_half: int,
    n_imb_target: int,
    n_bal_target: int,
    pair_info: dict[tuple[str, str], dict],
    by_pair: dict[tuple[str, str], list[dict]],
    dm6: dict[str, str],
    var_index: dict[str, dict[str, tuple]],
    rng: np.random.Generator,
) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    """Build sequences, verify differences, balance to exact target sizes, and deduplicate."""
    mum_cache: dict[tuple[str, int], tuple[str, list]] = {}
    built_pairs = []
    skip_counts = Counter()

    for (feat, line), pinfo in pair_info.items():
        ch = pinfo["chrom"]
        c_dm6 = pinfo["center_dm6"]
        dm6_chr = dm6[ch]

        if (ch, c_dm6) not in mum_cache:
            mum_cache[(ch, c_dm6)] = build_parent_seq(ch, c_dm6, dm6_chr, var_index["virginizer"])
        mum_seq, mum_vars = mum_cache[(ch, c_dm6)]
        dad_seq, dad_vars = build_parent_seq(ch, c_dm6, dm6_chr, var_index[pinfo["dgrp"]])

        if mum_seq == dad_seq:
            skip_counts["identical_mum_dad_2048"] += 1
            continue

        # Count genetic diffs between mum_vars and dad_vars inside central target window and full 2048
        t_lo = c_dm6 - target_half
        t_hi = c_dm6 + target_half
        w_lo = c_dm6 - HALF_BP
        w_hi = c_dm6 + HALF_BP

        m_set = set(mum_vars)
        d_set = set(dad_vars)
        sym_diff = m_set ^ d_set
        n_snv_center = 0
        n_indel_center = 0
        n_diff_2048 = 0
        for p0, ref, alt in sym_diff:
            if w_lo <= p0 < w_hi:
                n_diff_2048 += 1
            if t_lo <= p0 < t_hi:
                if len(ref) == 1 and len(alt) == 1:
                    n_snv_center += 1
                else:
                    n_indel_center += 1

        if n_snv_center + n_indel_center == 0:
            skip_counts["zero_diff_in_target_window"] += 1
            continue

        built_pairs.append({
            **pinfo,
            "n_diff_snv_center": n_snv_center,
            "n_diff_indel_center": n_indel_center,
            "n_diff_total_2048": n_diff_2048,
            "mum_seq": mum_seq,
            "dad_seq": dad_seq,
        })

    # Trim primary_imbalanced and primary_balanced cleanly to exact targets
    imb_rows = [r for r in built_pairs if r["selection_group"] == "primary_imbalanced"]
    bal_rows = [r for r in built_pairs if r["selection_group"] == "primary_balanced"]
    s8_rows = [r for r in built_pairs if r["selection_group"] == "s8_cistrans"]

    if len(imb_rows) > n_imb_target:
        idx = rng.permutation(len(imb_rows))[:n_imb_target]
        imb_rows = [imb_rows[i] for i in idx]
    if len(bal_rows) > n_bal_target:
        idx = rng.permutation(len(bal_rows))[:n_bal_target]
        bal_rows = [bal_rows[i] for i in idx]

    final_pairs = imb_rows + bal_rows + s8_rows

    # Deduplicate sequences across all retained pairs
    key_to_idx: dict[tuple[str, bytes], int] = {}
    codes_list: list[np.ndarray] = []
    folds_list: list[str] = []

    def add_seq(fold: str, seq: str) -> int:
        codes = encode_dna(seq)
        k = (fold, codes.tobytes())
        if k in key_to_idx:
            return key_to_idx[k]
        idx = len(codes_list)
        key_to_idx[k] = idx
        codes_list.append(codes)
        folds_list.append(fold)
        return idx

    meta_rows = []
    for p in final_pairs:
        m_idx = add_seq(p["fold"], p["mum_seq"])
        d_idx = add_seq(p["fold"], p["dad_seq"])
        for ob in by_pair[(p["feature"], p["line"])]:
            meta_rows.append({
                "feature": p["feature"],
                "line": p["line"],
                "dgrp": p["dgrp"],
                "time": ob["time"],
                "chrom": p["chrom"],
                "fold": p["fold"],
                "center_dm6": p["center_dm6"],
                "width": p["width"],
                "feature_loc": p["feature_loc"],
                "selection_group": p["selection_group"],
                "s8_cat": p["s8_cat"],
                "s8_diff": p["s8_diff"],
                "n_diff_snv_center": p["n_diff_snv_center"],
                "n_diff_indel_center": p["n_diff_indel_center"],
                "n_diff_total_2048": p["n_diff_total_2048"],
                "tot_reads": ob["tot_reads"],
                "mum_reads": ob["mum_reads"],
                "dad_reads": ob["dad_reads"],
                "meanprop": ob["meanprop"],
                "padj": ob["padj"],
                "obs_abs_dev": ob["obs_abs_dev"],
                "obs_log2fc": ob["obs_log2fc"],
                "mum_seq_idx": m_idx,
                "dad_seq_idx": d_idx,
            })

    stats = {
        "n_pairs_built": len(built_pairs),
        "n_pairs_final": len(final_pairs),
        "final_groups": dict(Counter(p["selection_group"] for p in final_pairs)),
        "final_folds": dict(Counter(p["fold"] for p in final_pairs)),
        "final_indel_containing": sum(1 for p in final_pairs if p["n_diff_indel_center"] > 0),
        "final_single_snv": sum(1 for p in final_pairs if p["n_diff_snv_center"] == 1 and p["n_diff_indel_center"] == 0),
        "n_obs_rows": len(meta_rows),
        "unique_sequences": len(codes_list),
        "skipped": dict(skip_counts),
    }
    return meta_rows, np.stack(codes_list, axis=0).astype(np.uint8), np.asarray(folds_list), stats


def main():
    rng = np.random.default_rng(20260411)
    dm6 = load_dm6()
    lo = LiftOver(str(CHAIN_FILE))

    peaks, s2_stats = load_s2_peaks(lo, dm6)
    s8 = load_s8_cistrans()
    print(f"Loaded S2 peaks: {len(peaks)}, S8 cis/trans entries: {len(s8)}", flush=True)

    atac_cands, atac_by_pair, atac_sel_stats = parse_ai_and_select(
        DATA_DIR / "upload/allelic_imbalance/ATAC_all_peaks_atac_X.txt",
        "ATAC", peaks, s8, n_imb_target=2000, n_bal_target=1000, rng=rng,
    )
    k27_cands, k27_by_pair, k27_sel_stats = parse_ai_and_select(
        DATA_DIR / "upload/allelic_imbalance/K27_all_peaks_k27_X.txt",
        "H3K27ac", peaks, s8, n_imb_target=1300, n_bal_target=700, rng=rng,
    )

    cand_peaks_dm3: dict[str, list[int]] = defaultdict(list)
    for info in list(atac_cands.values()) + list(k27_cands.values()):
        cand_peaks_dm3[info["chrom_dm3"]].append(info["mid_dm3"])

    print("Streaming parental VCFs near candidate peaks...", flush=True)
    var_index, vcf_stats = collect_variants_near_peaks(cand_peaks_dm3, lo, dm6)
    print(f"VCF stats: {vcf_stats}", flush=True)
    assert vcf_stats["ref_exact_rate"] >= 0.99, f"Low dm3->dm6 REF match rate: {vcf_stats}"

    atac_meta, atac_codes, atac_folds, atac_build_stats = assemble_assay(
        "ATAC", 256, 2000, 1000, atac_cands, atac_by_pair, dm6, var_index, rng,
    )
    k27_meta, k27_codes, k27_folds, k27_build_stats = assemble_assay(
        "H3K27ac", 768, 1300, 700, k27_cands, k27_by_pair, dm6, var_index, rng,
    )

    for fname, rows in (("flochlay_atac_meta.tsv", atac_meta), ("flochlay_h3k27ac_meta.tsv", k27_meta)):
        with open(PROC_DIR / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    np.savez_compressed(PROC_DIR / "flochlay_atac_seqs.npz", codes=atac_codes, folds=atac_folds)
    np.savez_compressed(PROC_DIR / "flochlay_h3k27ac_seqs.npz", codes=k27_codes, folds=k27_folds)

    integrity = {
        "s2_liftover_stats": s2_stats,
        "vcf_stats": vcf_stats,
        "flochlay_atac": {"selection": atac_sel_stats, "build": atac_build_stats},
        "flochlay_h3k27ac": {"selection": k27_sel_stats, "build": k27_build_stats},
        "total_unique_sequences": int(len(atac_codes) + len(k27_codes)),
    }
    (PROC_DIR / "flochlay_integrity.json").write_text(json.dumps(integrity, indent=2))
    print(json.dumps(integrity, indent=2), flush=True)


if __name__ == "__main__":
    main()
