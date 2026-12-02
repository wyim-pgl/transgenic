"""Step 1 (Stage 3): Frozen v2s refinement, phase recompute, gffcompare, Python metrics, and 2,000x bootstrap on STEP1_COHORT_180."""
import collections
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/step1_bench_20261201")
FROZEN_V2 = Path("/home/pgl/scratch1/wyim/wp5_decode/a2/boundary_refine_20261107/frozen_v2")
GFFCOMPARE_BIN = "/home/pgl/scratch1/jlomas/miniforge3/bin/gffcompare"

PHASE_INV = {0: "A", 1: "B", 2: "C"}
PHASE_TO_GFF3 = {"A": "0", "B": "1", "C": "2", ".": "."}

PRIMARY_ARMS = ("b6_denovo", "b6_denovo_v2s", "b6_evidence", "b6_evidence_v2s", "helixer")
DEDUP_ARMS = ("b6_denovo_dedup", "b6_denovo_dedup_v2s", "b6_evidence_dedup", "b6_evidence_dedup_v2s")
ALL_ARMS = PRIMARY_ARMS + DEDUP_ARMS


def verify_frozen_v2(frozen_dir: Path):
    sums_path = frozen_dir / "SHA256SUMS_v2"
    if not sums_path.exists():
        raise FileNotFoundError(f"Missing {sums_path}")
    verified = {}
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sha, fname = line.split(None, 1)
        fpath = frozen_dir / fname.strip()
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen_v2 file: {fpath}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}")
        verified[fname.strip()] = actual_sha
    return verified


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def recompute_cds_phases(gsf: str, rb, v2):
    """Deterministically recompute CDS phases in 5'->3' order on first listing plan; assert _phase_mismatch == 0."""
    if not gsf or gsf == rb.EMPTY:
        return gsf, 0, 0
    out_genes = []
    before_mm = 0
    after_mm = 0
    for gene in gsf.split("<gene>"):
        if not gene or gene == rb.EMPTY:
            out_genes.append(gene)
            continue
        items, feats, plans = rb.parse_gene(gene)
        before_mm += v2._phase_mismatch(items, feats, plans)
        if ">" not in gene or not plans:
            out_genes.append(gene)
            continue
        seen = set()
        cds_phase = {}
        for pl in plans:
            cds = [n for n in pl if n in feats and n.startswith("CDS")]
            if not cds:
                continue
            cum = 0
            for n in sorted(cds, key=lambda n: feats[n][0], reverse=(feats[cds[0]][2] == "-")):
                if n not in seen:
                    seen.add(n)
                    cds_phase[n] = PHASE_INV[(3 - cum % 3) % 3]
                cum += feats[n][1] - feats[n][0]
        new_items = []
        for q in items:
            q2 = list(q)
            if q2[1] in cds_phase and len(q2) > 4:
                q2[4] = cds_phase[q2[1]]
            new_items.append(q2)
        after_mm += v2._phase_mismatch(new_items, feats, plans)
        ftxt = ";".join("|".join(q) for q in new_items)
        ptxt = gene.split(">", 1)[1]
        out_genes.append(f"{ftxt}>{ptxt}")
    return "<gene>".join(out_genes), before_mm, after_mm


def gsf_cds_structures(gsf: str, rb):
    """Extract CDS interval set, coding transcript chains, multi-CDS intron chains, and mono-CDS items from GSF."""
    if not gsf:
        return set(), set(), set(), set()
    cds_set = set()
    tx_chains = set()
    intron_chains = set()
    mono_cds = set()
    for items, feats, plans in rb.parse_gsf(gsf):
        for name, (a, b, st) in feats.items():
            if name.startswith("CDS"):
                cds_set.add((a, b, st))
        for pl in plans:
            cds_names = [n for n in pl if n in feats and n.startswith("CDS")]
            if not cds_names:
                continue
            strands = {feats[n][2] for n in cds_names}
            if len(strands) != 1:
                continue
            st = next(iter(strands))
            coords = tuple(sorted((feats[n][0], feats[n][1]) for n in cds_names))
            tx_chains.add((st, coords))
            if len(coords) >= 2:
                introns = tuple((coords[i][1], coords[i + 1][0]) for i in range(len(coords) - 1))
                intron_chains.add((st, introns))
            else:
                mono_cds.add((st, coords[0]))
    return cds_set, tx_chains, intron_chains, mono_cds


def gsf_to_gff3_lines(gsf: str, seqid: str, source: str, rb, cds_only: bool = False):
    """Convert window-frame GSF to valid 1-based GFF3 lines directly from rb.parse_gsf."""
    if not gsf or gsf == rb.EMPTY:
        return []
    lines = []
    for gi, (items, feats, plans) in enumerate(rb.parse_gsf(gsf), 1):
        phase_map = {q[1]: q[4] for q in items if len(q) > 4}
        gene_id = f"{source}.{seqid}.g{gi}"
        tx_records = []
        for ti, pl in enumerate(plans, 1):
            kept = [n for n in pl if n in feats and (not cds_only or n.startswith("CDS"))]
            if not kept:
                continue
            strands = {feats[n][2] for n in kept}
            if len(strands) != 1:
                continue
            st = next(iter(strands))
            tx_id = f"{gene_id}.t{ti}"
            ivs_1 = []
            feat_rows = []
            for n in kept:
                a0, b0, _ = feats[n]
                if b0 <= a0:
                    continue
                s1, e1 = a0 + 1, b0
                ivs_1.append((s1, e1))
                ftype = re.sub(r"\d+$", "", n)
                ph = PHASE_TO_GFF3.get(phase_map.get(n, "."), ".") if ftype == "CDS" else "."
                feat_rows.append((s1, e1, f"{seqid}\t{source}\t{ftype}\t{s1}\t{e1}\t.\t{st}\t{ph}\tID={tx_id}.{n};Parent={tx_id}"))
            if not ivs_1:
                continue
            ivs_1.sort(key=lambda x: (x[0], x[1]))
            merged_exons = [list(ivs_1[0])]
            for s1, e1 in ivs_1[1:]:
                if s1 <= merged_exons[-1][1] + 1:
                    merged_exons[-1][1] = max(merged_exons[-1][1], e1)
                else:
                    merged_exons.append([s1, e1])
            exon_rows = [
                f"{seqid}\t{source}\texon\t{es}\t{ee}\t.\t{st}\t.\tID={tx_id}.exon{ei};Parent={tx_id}"
                for ei, (es, ee) in enumerate(merged_exons, 1)
            ]
            feat_rows.sort(key=lambda x: (x[0], x[1]))
            tx_min = min(es for es, _ in merged_exons)
            tx_max = max(ee for _, ee in merged_exons)
            tx_records.append((tx_min, tx_max, st, tx_id, exon_rows, [r[2] for r in feat_rows]))
        if not tx_records:
            continue
        g_min = min(x[0] for x in tx_records)
        g_max = max(x[1] for x in tx_records)
        g_st = tx_records[0][2]
        lines.append(f"{seqid}\t{source}\tgene\t{g_min}\t{g_max}\t.\t{g_st}\t.\tID={gene_id}")
        for tx_min, tx_max, st, tx_id, exon_rows, feat_lines in tx_records:
            lines.append(f"{seqid}\t{source}\tmRNA\t{tx_min}\t{tx_max}\t.\t{st}\t.\tID={tx_id};Parent={gene_id}")
            lines.extend(exon_rows)
            lines.extend(feat_lines)
    return lines


def parse_helixer_gff3(path: Path):
    """Parse Helixer GFF3 per locus_id into raw lines, CDS sets, transcript structures, and CDS-only GFF3 lines."""
    raw_by_locus = collections.defaultdict(list)
    cds_by_locus = collections.defaultdict(set)
    tx_meta = {}  # tx_id -> (locus, strand, gene_parent)
    tx_cds = collections.defaultdict(list)  # tx_id -> [(a0, b0, ph)]
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 9:
            continue
        locus_id, _, ftype, s_str, e_str, _, strand, phase, attrs_str = cols
        raw_by_locus[locus_id].append(line)
        attrs = {}
        for part in attrs_str.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                attrs[k] = v
        if ftype in ("mRNA", "transcript") and "ID" in attrs:
            tx_meta[attrs["ID"]] = (locus_id, strand, attrs.get("Parent", f"{locus_id}.g"))
        elif ftype == "CDS":
            a0 = int(s_str) - 1
            b0 = int(e_str)
            cds_by_locus[locus_id].add((a0, b0, strand))
            for pid in attrs.get("Parent", "").split(","):
                if pid:
                    tx_cds[pid].append((a0, b0, strand, phase))

    structs = {}
    cds_only_lines_by_locus = collections.defaultdict(list)
    gene_groups = collections.defaultdict(list)  # (locus_id, gene_id) -> [(tx_id, strand, sorted_cds)]
    for tx_id, clist in tx_cds.items():
        if tx_id in tx_meta:
            locus_id, strand, gene_id = tx_meta[tx_id]
        else:
            continue
        clist_sorted = sorted(clist, key=lambda x: (x[0], x[1]))
        gene_groups[(locus_id, gene_id)].append((tx_id, strand, clist_sorted))

    all_loci = set(raw_by_locus.keys()) | set(cds_by_locus.keys())
    for lid in all_loci:
        structs[lid] = {"cds": cds_by_locus[lid], "tx": set(), "intron": set(), "mono": set()}

    for (locus_id, gene_id), txs in gene_groups.items():
        valid_txs = []
        for tx_id, strand, clist in txs:
            coords = tuple((a0, b0) for a0, b0, _, _ in clist)
            structs[locus_id]["tx"].add((strand, coords))
            if len(coords) >= 2:
                introns = tuple((coords[i][1], coords[i + 1][0]) for i in range(len(coords) - 1))
                structs[locus_id]["intron"].add((strand, introns))
            else:
                structs[locus_id]["mono"].add((strand, coords[0]))
            ivs_1 = [(a0 + 1, b0) for a0, b0, _, _ in clist]
            merged = [list(ivs_1[0])]
            for s1, e1 in ivs_1[1:]:
                if s1 <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], e1)
                else:
                    merged.append([s1, e1])
            valid_txs.append((tx_id, strand, merged, clist))
        if not valid_txs:
            continue
        g_min = min(es for _, _, merged, _ in valid_txs for es, _ in merged)
        g_max = max(ee for _, _, merged, _ in valid_txs for _, ee in merged)
        g_st = valid_txs[0][1]
        gid_clean = f"helixer.{gene_id}"
        cds_only_lines_by_locus[locus_id].append(f"{locus_id}\tHelixer\tgene\t{g_min}\t{g_max}\t.\t{g_st}\t.\tID={gid_clean}")
        for ti, (tx_id, strand, merged, clist) in enumerate(valid_txs, 1):
            tid_clean = f"{gid_clean}.t{ti}"
            t_min = min(es for es, _ in merged)
            t_max = max(ee for _, ee in merged)
            cds_only_lines_by_locus[locus_id].append(f"{locus_id}\tHelixer\tmRNA\t{t_min}\t{t_max}\t.\t{strand}\t.\tID={tid_clean};Parent={gid_clean}")
            for ei, (es, ee) in enumerate(merged, 1):
                cds_only_lines_by_locus[locus_id].append(f"{locus_id}\tHelixer\texon\t{es}\t{ee}\t.\t{strand}\t.\tID={tid_clean}.exon{ei};Parent={tid_clean}")
            for ci, (a0, b0, st, ph) in enumerate(clist, 1):
                cds_only_lines_by_locus[locus_id].append(f"{locus_id}\tHelixer\tCDS\t{a0 + 1}\t{b0}\t.\t{st}\t{ph}\tID={tid_clean}.CDS{ci};Parent={tid_clean}")

    return raw_by_locus, cds_only_lines_by_locus, structs


def f1_from_pr(p, r):
    if p is None or r is None or (p + r) == 0:
        return None
    return 2.0 * p * r / (p + r)


def prf(tp: int, pred: int, ref: int):
    p = (tp / pred) if pred > 0 else None
    r = (tp / ref) if ref > 0 else None
    f1 = (2 * tp / (pred + ref)) if (pred + ref) > 0 else None
    return {"tp": int(tp), "pred": int(pred), "ref": int(ref), "precision": p, "recall": r, "f1": f1}


def score_subset(rows, per_locus_arm_data, er):
    """Compute aggregate eval_refine.metrics + exact transcript/intron-chain/mono-CDS metrics on a subset of rows."""
    pairs = [(d["cds_pred"], d["cds_ref"]) for d in per_locus_arm_data]
    m = er.metrics(pairs)
    m["boundary_f1"] = f1_from_pr(m["boundary_precision"], m["boundary_recall"])
    m["interval_f1"] = f1_from_pr(m["interval_precision"], m["interval_recall"])
    m["cds_bp_f1"] = f1_from_pr(m["cds_bp_precision"], m["cds_bp_recall"])

    sums = {k: [0, 0, 0] for k in ("tx", "intron", "mono")}
    for d in per_locus_arm_data:
        for k in ("tx", "intron", "mono"):
            sums[k][0] += d[f"{k}_tp"]
            sums[k][1] += d[f"{k}_pred"]
            sums[k][2] += d[f"{k}_ref"]
    m["cds_tx_exact"] = prf(*sums["tx"])
    m["intron_chain_exact"] = prf(*sums["intron"])
    m["mono_cds_exact"] = prf(*sums["mono"])
    m["n_windows"] = len(rows)
    return m


def compute_f1_vec(counts_arr: np.ndarray, idx: np.ndarray, mode: str) -> np.ndarray:
    """counts_arr shape [N, 3] for (tp, pred, ref) or [N, 3] where col0=tp, col1=pred, col2=ref; idx [B, N]."""
    sub = counts_arr[idx].sum(axis=1)  # [B, 3]
    tp = sub[:, 0].astype(np.float64)
    pred = sub[:, 1].astype(np.float64)
    ref = sub[:, 2].astype(np.float64)
    denom = pred + ref
    out = np.full(len(denom), np.nan, dtype=np.float64)
    mask = denom > 0
    out[mask] = (2.0 * tp[mask]) / denom[mask]
    return out


def bootstrap_ci(arr: np.ndarray):
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return None
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_valid_boot": int(len(valid)),
    }


def run_gffcompare(ref_path: Path, pred_path: Path, out_prefix: Path):
    if not pred_path.exists() or sum(1 for l in open(pred_path) if l.strip() and not l.startswith("#")) == 0:
        return {"status": "empty_prediction"}
    cmd = [GFFCOMPARE_BIN, "-r", str(ref_path), "-o", str(out_prefix), str(pred_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stats_path = Path(f"{out_prefix}.stats")
    if proc.returncode != 0 or not stats_path.exists():
        return {"status": "error", "returncode": proc.returncode, "stderr": proc.stderr[-500:]}
    txt = stats_path.read_text()
    levels = {}
    for lvl in ("Base", "Exon", "Intron", "Intron chain", "Transcript", "Locus"):
        pat = rf"^\s*{re.escape(lvl)} level:\s*([0-9.NAna]+)\s*\|\s*([0-9.NAna]+)\s*\|"
        m = re.search(pat, txt, re.MULTILINE)
        if m:
            sn = None if m.group(1).upper() == "NA" else float(m.group(1))
            sp = None if m.group(2).upper() == "NA" else float(m.group(2))
            f1 = (2.0 * sn * sp / (sn + sp)) if (sn is not None and sp is not None and (sn + sp) > 0) else None
            levels[lvl.lower().replace(" ", "_")] = {"sn": sn, "sp": sp, "f1": f1}
    counts = {}
    for line in txt.splitlines():
        m2 = re.match(r"^\s*(Matching intron chains|Matching transcripts|Matching loci|Missed exons|Novel exons|Missed introns|Novel introns|Missed loci|Novel loci):\s*(.+)$", line)
        if m2:
            counts[m2.group(1).lower().replace(" ", "_")] = m2.group(2).strip()
    return {"status": "ok", "levels": levels, "counts": counts}


def main():
    verified_v2 = verify_frozen_v2(FROZEN_V2)
    print("Verified frozen_v2 SHA256SUMS_v2:", len(verified_v2), "files", flush=True)

    rb = load_module("refine_boundaries", FROZEN_V2 / "refine_boundaries.py")
    er = load_module("eval_refine", FROZEN_V2 / "eval_refine.py")
    v2 = load_module("refine_v2", FROZEN_V2 / "refine_v2.py")
    sp = load_module("splice_pwm", FROZEN_V2 / "splice_pwm.py")

    hooks = sp.load_hooks(FROZEN_V2 / "v2s_rule.json")
    assert hooks and "score" in hooks and "lam" in hooks

    cohort = [json.loads(l) for l in open(BASE / "cohort180.jsonl") if l.strip()]
    assert len(cohort) == 180
    rec_list = [json.loads(l) for l in open(BASE / "decode_180.records.jsonl") if l.strip()]
    recs_by_rn = {r["rn"]: r for r in rec_list}
    assert set(recs_by_rn.keys()) == {r["rn"] for r in cohort}, "Mismatch between cohort180 and decode_180.records"

    helixer_raw_lines, helixer_cds_lines, helixer_structs = parse_helixer_gff3(BASE / "helixer_180.gff3")

    # Per-arm, per-window GSF & diagnostics
    decode_status_counts = collections.defaultdict(lambda: collections.Counter())
    decode_reasons = collections.defaultdict(lambda: collections.Counter())
    v2s_diagnostics = collections.defaultdict(lambda: collections.Counter())
    phase_checks = collections.defaultdict(lambda: {"before_mismatch_genes": 0, "after_mismatch_genes": 0})

    arm_gsfs = {arm: {} for arm in ALL_ARMS if arm != "helixer"}
    per_locus_metrics = {arm: [] for arm in ALL_ARMS}

    for row in cohort:
        rn = row["rn"]
        lid = row["locus_id"]
        seq = row["sequence"]
        rec = recs_by_rn[rn]

        ref_cds, ref_tx, ref_intron, ref_mono = gsf_cds_structures(row["gff"], rb)

        for base_arm in ("b6_denovo", "b6_evidence"):
            ares = rec[base_arm]
            st = ares["status"]
            decode_status_counts[base_arm][st] += 1
            if ares.get("reason"):
                decode_reasons[base_arm][ares["reason"]] += 1

            raw_gsf = ares["gsf_normalized"] if st == "non-empty-valid" else ""
            arm_gsfs[base_arm][rn] = raw_gsf

            # v2s + recompute_cds_phases
            if raw_gsf:
                ri = v2.refine_info_v2(raw_gsf, seq, 50, **hooks)
                for k in ("genes", "orf", "v1_fallback", "unchanged", "mixed_strand_genes", "lock_fail", "utr_ambiguous", "utr_revert", "role_conflicts"):
                    v2s_diagnostics[f"{base_arm}_v2s"][k] += ri[k]
                gsf_ph, bmm, amm = recompute_cds_phases(ri["gsf"], rb, v2)
                phase_checks[f"{base_arm}_v2s"]["before_mismatch_genes"] += bmm
                phase_checks[f"{base_arm}_v2s"]["after_mismatch_genes"] += amm
                assert amm == 0, f"phase_mismatch_after_recompute != 0 at {lid}"
                arm_gsfs[f"{base_arm}_v2s"][rn] = gsf_ph
            else:
                arm_gsfs[f"{base_arm}_v2s"][rn] = ""

            # dedup_tx sensitivity
            dd = ares.get("dedup_tx") or {}
            decode_status_counts[f"{base_arm}_dedup"]["rescued" if dd.get("rescued") else st] += 1
            dd_gsf = dd["gsf_normalized"] if dd.get("rescued") else raw_gsf
            arm_gsfs[f"{base_arm}_dedup"][rn] = dd_gsf or ""
            if dd_gsf:
                ri_d = v2.refine_info_v2(dd_gsf, seq, 50, **hooks)
                gsf_d_ph, bmm_d, amm_d = recompute_cds_phases(ri_d["gsf"], rb, v2)
                phase_checks[f"{base_arm}_dedup_v2s"]["before_mismatch_genes"] += bmm_d
                phase_checks[f"{base_arm}_dedup_v2s"]["after_mismatch_genes"] += amm_d
                assert amm_d == 0
                arm_gsfs[f"{base_arm}_dedup_v2s"][rn] = gsf_d_ph
            else:
                arm_gsfs[f"{base_arm}_dedup_v2s"][rn] = ""

        # Compute per-locus count vectors for every arm
        for arm in ALL_ARMS:
            if arm == "helixer":
                hs = helixer_structs.get(lid, {"cds": set(), "tx": set(), "intron": set(), "mono": set()})
                p_cds, p_tx, p_intron, p_mono = hs["cds"], hs["tx"], hs["intron"], hs["mono"]
            else:
                p_cds, p_tx, p_intron, p_mono = gsf_cds_structures(arm_gsfs[arm][rn], rb)

            pb = {("a", a, s) for a, b, s in p_cds} | {("b", b, s) for a, b, s in p_cds}
            rbd = {("a", a, s) for a, b, s in ref_cds} | {("b", b, s) for a, b, s in ref_cds}
            P_bp = {s: set() for s in "+-"}
            R_bp = {s: set() for s in "+-"}
            for a, b, s in p_cds:
                P_bp[s].update(range(a, b))
            for a, b, s in ref_cds:
                R_bp[s].update(range(a, b))
            tp_bp = sum(len(P_bp[s] & R_bp[s]) for s in "+-")
            pred_bp = sum(len(P_bp[s]) for s in "+-")
            ref_bp = sum(len(R_bp[s]) for s in "+-")

            per_locus_metrics[arm].append({
                "rn": rn,
                "locus_id": lid,
                "species": row["species"],
                "exact_fasta": bool(row["exact_fasta"]),
                "stratum": "with_chains" if row["n_chains"] > 0 else ("tracks_only" if row["tracks_nonzero_bp"] > 0 else "no_evidence"),
                "cds_pred": p_cds,
                "cds_ref": ref_cds,
                "b_tp": len(pb & rbd), "b_pred": len(pb), "b_ref": len(rbd),
                "iv_tp": len(p_cds & ref_cds), "iv_pred": len(p_cds), "iv_ref": len(ref_cds),
                "bp_tp": tp_bp, "bp_pred": pred_bp, "bp_ref": ref_bp,
                "tx_tp": len(p_tx & ref_tx), "tx_pred": len(p_tx), "tx_ref": len(ref_tx),
                "intron_tp": len(p_intron & ref_intron), "intron_pred": len(p_intron), "intron_ref": len(ref_intron),
                "mono_tp": len(p_mono & ref_mono), "mono_pred": len(p_mono), "mono_ref": len(ref_mono),
            })

    # Assert zero phase mismatch everywhere
    assert all(v["after_mismatch_genes"] == 0 for v in phase_checks.values())

    # Subsets to score
    idx_all = list(range(len(cohort)))
    idx_ef = [i for i, r in enumerate(cohort) if r["exact_fasta"]]
    idx_t2 = [i for i, r in enumerate(cohort) if not r["exact_fasta"]]
    strata_names = ("with_chains", "tracks_only", "no_evidence")
    species_names = sorted({r["species"] for r in cohort})

    subsets = {
        "all_180": idx_all,
        "exact_fasta_92": idx_ef,
        "tier2_masked_88": idx_t2,
    }
    for st in strata_names:
        subsets[f"all_{st}"] = [i for i in idx_all if per_locus_metrics["b6_evidence"][i]["stratum"] == st]
        subsets[f"ef_{st}"] = [i for i in idx_ef if per_locus_metrics["b6_evidence"][i]["stratum"] == st]
    for sp_name in species_names:
        subsets[f"sp_{sp_name}"] = [i for i in idx_all if cohort[i]["species"] == sp_name]
        subsets[f"ef_sp_{sp_name}"] = [i for i in idx_ef if cohort[i]["species"] == sp_name]

    scores = {}
    for sname, idxs in subsets.items():
        if not idxs:
            continue
        srows = [cohort[i] for i in idxs]
        scores[sname] = {}
        for arm in ALL_ARMS:
            sub_data = [per_locus_metrics[arm][i] for i in idxs]
            scores[sname][arm] = score_subset(srows, sub_data, er)

    # 2,000x paired locus bootstrap (seed=20261201)
    rng = np.random.default_rng(20261201)
    boot_subsets = ("all_180", "exact_fasta_92", "all_with_chains", "all_tracks_only", "all_no_evidence")
    delta_pairs = [
        ("b6_evidence_v2s", "b6_denovo_v2s"),
        ("b6_evidence", "b6_denovo"),
        ("b6_evidence_v2s", "helixer"),
        ("b6_denovo_v2s", "helixer"),
        ("b6_evidence_v2s", "b6_evidence"),
        ("b6_denovo_v2s", "b6_denovo"),
    ]
    metric_keys = {
        "cds_bp_f1": ("bp_tp", "bp_pred", "bp_ref"),
        "boundary_f1": ("b_tp", "b_pred", "b_ref"),
        "interval_f1": ("iv_tp", "iv_pred", "iv_ref"),
        "cds_tx_exact_f1": ("tx_tp", "tx_pred", "tx_ref"),
        "intron_chain_exact_f1": ("intron_tp", "intron_pred", "intron_ref"),
    }

    bootstrap = {}
    boot_arms = PRIMARY_ARMS + ("b6_evidence_dedup_v2s", "b6_denovo_dedup_v2s")
    for sname in boot_subsets:
        idxs = subsets[sname]
        m_len = len(idxs)
        b_idx = rng.integers(0, m_len, size=(2000, m_len))
        arm_vecs = {}
        for arm in boot_arms:
            arm_vecs[arm] = {}
            for mname, (c0, c1, c2) in metric_keys.items():
                arr = np.array([[per_locus_metrics[arm][i][c0], per_locus_metrics[arm][i][c1], per_locus_metrics[arm][i][c2]] for i in idxs], dtype=np.int64)
                arm_vecs[arm][mname] = compute_f1_vec(arr, b_idx, mname)

        bootstrap[sname] = {
            "n_windows": m_len,
            "arms": {arm: {mname: bootstrap_ci(arm_vecs[arm][mname]) for mname in metric_keys} for arm in boot_arms},
            "paired_deltas": {
                f"{a}_minus_{b}": {
                    mname: bootstrap_ci(arm_vecs[a][mname] - arm_vecs[b][mname])
                    for mname in metric_keys
                }
                for a, b in delta_pairs
            },
        }

    # gffcompare v0.12.6 on all_180 & exact_fasta_92 in both cds_only and full_gff3 modes
    gc_dir = BASE / "gffcompare_runs"
    gc_dir.mkdir(exist_ok=True)
    gffcompare_results = {}
    gc_arms = PRIMARY_ARMS + ("b6_denovo_dedup_v2s", "b6_evidence_dedup_v2s")

    for cohort_tag, idxs in (("all_180", idx_all), ("exact_fasta_92", idx_ef)):
        sub_rows = [cohort[i] for i in idxs]
        gffcompare_results[cohort_tag] = {}
        for mode_tag, cds_only in (("cds_only", True), ("full_gff3", False)):
            wdir = gc_dir / f"{cohort_tag}_{mode_tag}"
            wdir.mkdir(parents=True, exist_ok=True)
            ref_path = wdir / "ref.gff3"
            with open(ref_path, "w") as rf:
                rf.write("##gff-version 3\n")
                for row in sub_rows:
                    for line in gsf_to_gff3_lines(row["gff"], row["locus_id"], "ref", rb, cds_only=cds_only):
                        rf.write(line + "\n")

            gffcompare_results[cohort_tag][mode_tag] = {}
            for arm in gc_arms:
                pred_path = wdir / f"{arm}.gff3"
                with open(pred_path, "w") as pf:
                    pf.write("##gff-version 3\n")
                    for row in sub_rows:
                        lid = row["locus_id"]
                        rn = row["rn"]
                        if arm == "helixer":
                            lines = helixer_cds_lines[lid] if cds_only else helixer_raw_lines[lid]
                        else:
                            lines = gsf_to_gff3_lines(arm_gsfs[arm][rn], lid, arm, rb, cds_only=cds_only)
                        for line in lines:
                            pf.write(line + "\n")
                out_prefix = wdir / f"cmp_{arm}"
                gffcompare_results[cohort_tag][mode_tag][arm] = run_gffcompare(ref_path, pred_path, out_prefix)

    summary = {
        "schema": "step1_score_180_v1",
        "n_windows": len(cohort),
        "n_exact_fasta": len(idx_ef),
        "n_tier2_masked": len(idx_t2),
        "frozen_v2_verified_files": verified_v2,
        "v2s_hooks_lam": hooks["lam"],
        "decode_status_counts": {k: dict(v) for k, v in decode_status_counts.items()},
        "decode_invalid_reasons": {k: dict(v) for k, v in decode_reasons.items()},
        "v2s_diagnostics": {k: dict(v) for k, v in v2s_diagnostics.items()},
        "phase_checks": dict(phase_checks),
        "scores": scores,
        "gffcompare": gffcompare_results,
        "bootstrap_2000_seed20261201": bootstrap,
    }
    out_path = BASE / "score_180_summary.json"
    out_path.write_text(json.dumps(summary, indent=1) + "\n")
    print("DONE_SCORE_180", json.dumps({
        "all_180_cds_bp_f1": {a: round(scores["all_180"][a]["cds_bp_f1"], 4) for a in PRIMARY_ARMS},
        "ef92_cds_bp_f1": {a: round(scores["exact_fasta_92"][a]["cds_bp_f1"], 4) for a in PRIMARY_ARMS},
    }), flush=True)


if __name__ == "__main__":
    main()
