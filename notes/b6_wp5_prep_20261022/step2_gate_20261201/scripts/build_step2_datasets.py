"""Extract T1-clean Step 2 datasets on pronghorn (0 GPU-h):
- dev_valid_48.jsonl (48 unseen valid coding windows, 0 overlap with STEP1_COHORT_180 & COHORT_E12)
- train_gate2a_72.jsonl (64 coding + 8 empty across 9 species)
- train_gate2b_2400.jsonl (2,160 coding + 240 empty across 9 species, superset starting with train_gate2a_72)
"""
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

PREP = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925"
OUT_DIR = Path("/data/gpfs/home/wyim/scratch/step2_gate_20261201/data")
STEP1_COHORT = Path("/data/gpfs/home/wyim/scratch/step1_bench_20261201/cohort180.jsonl")
GENOME_DIR = Path("/data/gpfs/assoc/pgl/data/Transgenic/training_input/genomes")

FASTAS = {
    "Athaliana": GENOME_DIR / "Athaliana_167_TAIR10.fa",
    "Bdistachyon": GENOME_DIR / "Bdistachyon_314_v3.0.fa",
    "Gmax": GENOME_DIR / "Gmax_880_v6.0.fa",
    "Osativa": GENOME_DIR / "Osativa_323_v7.0.fa",
    "Ppatens": GENOME_DIR / "Ppatens_318_v3.fa",
    "Ptrichocarpa": GENOME_DIR / "Ptrichocarpa_533_v4.0.fa",
    "Sbicolor": GENOME_DIR / "Sbicolor_730_v5.0.fa",
    "Sitalica": GENOME_DIR / "Sitalica_312_v2.fa",
    "Vvinifera": GENOME_DIR / "Vvinifera_T2T_ref.fa",
}

COHORT_E12_RNS = [
    173, 286, 422, 742, 842, 1086, 1157, 1224, 3335, 3650, 4742, 4887,
    4905, 5087, 5142, 5145, 5331, 6632, 6663, 6939, 7106, 8304, 8683, 8964,
    12584, 17269, 19073, 23323, 27702, 35583, 40937, 46973, 68798, 70610, 77601, 78264,
    87259, 95926, 103884, 122885, 132152, 176151, 189308, 192108, 195388, 196058, 250506, 271870,
]

COHORT_E12_PILOTS = [
    ("Athaliana", "Chr1", 22585542, 22616262, "Ath005239"),
    ("Athaliana", "Chr1", 20433728, 20464448, "Ath004743"),
    ("Athaliana", "Chr3", 6726614, 6757334, "Ath013549"),
    ("Athaliana", "Chr3", 21753966, 21784686, "Ath016477"),
    ("Athaliana", "Chr5", 8740390, 8771110, "Ath023515"),
    ("Athaliana", "Chr2", 5728946, 5759666, "Ath007971"),
    ("Athaliana", "Chr3", 20971855, 21002575, "Ath016250"),
    ("Athaliana", "Chr2", 8794073, 8824793, "Ath008569"),
    ("Athaliana", "Chr2", 16161832, 16192552, "Ath010524"),
    ("Athaliana", "Chr4", 8054157, 8084877, "Ath018209"),
    ("Athaliana", "Chr2", 9516370, 9547090, "Ath008793"),
    ("Athaliana", "Chr4", 10738385, 10769105, "Ath018898"),
]

sys.path.insert(0, f"{PREP}/duckdb_runtime")
import duckdb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rank_hash(salt: str, rn: int) -> str:
    return hashlib.sha256(f"{salt}:{rn}".encode()).hexdigest()


def valid_gsf_quick(gff: str, seq_len: int = 30720) -> bool:
    if not gff:
        return False
    if gff == "<empty>":
        return True
    try:
        for gene in gff.split("<gene>"):
            if not gene or gene == "<empty>":
                continue
            if ">" not in gene:
                return False
            ftxt, ptxt = gene.split(">", 1)
            feats = {}
            for item in ftxt.split(";"):
                q = item.split("|")
                if len(q) < 4:
                    return False
                a, name, b, st = int(q[0]), q[1], int(q[2]), q[3]
                if st not in ("+", "-") or not (0 <= a < b <= seq_len):
                    return False
                feats[name] = True
            has_cds = False
            for pl in ptxt.split(";"):
                for n in pl.split("|"):
                    if n in feats and n.startswith("CDS"):
                        has_cds = True
            if not has_cds:
                return False
        return True
    except Exception:
        return False


def load_fai_lengths(species_list):
    lens = {}
    for sp in species_list:
        fai = Path(str(FASTAS[sp]) + ".fai")
        if fai.is_file():
            d = {}
            for line in fai.read_text().splitlines():
                if line.strip():
                    p = line.split("\t")
                    d[p[0]] = int(p[1])
            lens[sp] = d
        else:
            lens[sp] = None
    return lens


def overlaps_any(sp, ch, ws, we, excl_map):
    for ws2, we2 in excl_map.get((sp, ch), ()):
        if ws < we2 and ws2 < we:
            return True
    return False


def stratified_pick(by_sp, species_list, target_n, rng_rr_start=0):
    """Balanced round-robin selection per species after deterministic per-species hash sorting."""
    selected = []
    used_rns = set()
    ptrs = {sp: 0 for sp in species_list}
    sp_cycle = species_list[rng_rr_start:] + species_list[:rng_rr_start]
    made_progress = True
    while len(selected) < target_n and made_progress:
        made_progress = False
        for sp in sp_cycle:
            if len(selected) >= target_n:
                break
            lst = by_sp[sp]
            while ptrs[sp] < len(lst) and lst[ptrs[sp]][1][0] in used_rns:
                ptrs[sp] += 1
            if ptrs[sp] < len(lst):
                _, item = lst[ptrs[sp]]
                ptrs[sp] += 1
                used_rns.add(item[0])
                selected.append(item)
                made_progress = True
    return selected


def to_record(item, locus_prefix: str):
    rn, sp, gid, ch, ws, we, seq, gff = item
    return {
        "rn": int(rn),
        "locus_id": f"{locus_prefix}_rn{int(rn)}",
        "species": sp,
        "chromosome": ch,
        "start": int(ws),
        "fin": int(we),
        "sequence": seq.upper(),
        "gff": gff,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    species_list = sorted(FASTAS.keys())
    fai_lens = load_fai_lengths(species_list)

    con = duckdb.connect(f"{PREP}/corpus/b5_full_b6_v1.db", read_only=True)

    # 1. Load all excluded intervals: COHORT_E12 + STEP1_COHORT_180
    excl_eval = collections.defaultdict(list)
    rn_cands = sorted({int(r) for r in COHORT_E12_RNS} | {int(r) + 1 for r in COHORT_E12_RNS})
    ph = ",".join(str(r) for r in rn_cands)
    for rn, sp, ch, ws, we in con.execute(
        f"SELECT rn, species_id, chromosome, start, fin FROM geneList WHERE rn IN ({ph})"
    ).fetchall():
        excl_eval[(sp, ch)].append((int(ws), int(we)))
    for sp, ch, ws, we, _ in COHORT_E12_PILOTS:
        excl_eval[(sp, ch)].append((int(ws), int(we)))

    step1_rows = [json.loads(l) for l in open(STEP1_COHORT) if l.strip()]
    assert len(step1_rows) == 180
    step1_rns = set()
    for r in step1_rows:
        step1_rns.add(int(r["rn"]))
        excl_eval[(r["species"], r["chromosome"])].append((int(r["start"]), int(r["fin"])))
    print(f"Loaded exclusions: STEP1={len(step1_rows)} + E12={len(COHORT_E12_PILOTS)} pilots + {len(rn_cands)} rn candidates")

    # 2. Extract unseen T1-clean valid coding windows -> dev_valid_48
    g_valid = con.execute("""
        WITH t1a AS (
            SELECT g.rn
            FROM geneList g
            WHERE g.split = 'valid' AND g.is_rc = FALSE AND (g.fin - g.start) = 30720
              AND length(g.sequence) = 30720
              AND g.gff IS NOT NULL AND g.gff != '' AND g.gff != '<empty>'
              AND NOT EXISTS (
                  SELECT 1 FROM geneList tr
                  WHERE tr.split = 'train' AND tr.species_id = g.species_id
                    AND tr.chromosome = g.chromosome AND g.start < tr.fin AND tr.start < g.fin
              )
        ),
        t1b AS (
            SELECT g.rn
            FROM geneList g
            JOIN tile_blocks tb ON g.species_id = tb.species_id AND g.chromosome = tb.chromosome
              AND g.start < tb.end0 AND tb.start0 < g.fin
            WHERE g.rn IN (SELECT rn FROM t1a)
            GROUP BY g.rn
            HAVING count(*) >= 1 AND count(*) FILTER (WHERE tb.split IS DISTINCT FROM 'valid') = 0
        ),
        t1c AS (
            SELECT g.rn
            FROM geneList g
            JOIN window_genes wg ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
            LEFT JOIN gene_split gs ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
            WHERE g.rn IN (SELECT rn FROM t1b)
            GROUP BY g.rn
            HAVING count(*) >= 1 AND count(*) FILTER (WHERE gs.split IS DISTINCT FROM 'valid') = 0
        )
        SELECT g.rn, g.species_id, g.gene_id, g.chromosome, g.start, g.fin, g.sequence, g.gff
        FROM geneList g
        WHERE g.rn IN (SELECT rn FROM t1c)
    """).fetchall()

    dev_pool_by_sp = collections.defaultdict(list)
    for item in g_valid:
        rn, sp, gid, ch, ws, we, seq, gff = item
        ws, we = int(ws), int(we)
        if int(rn) in step1_rns:
            continue
        if overlaps_any(sp, ch, ws, we, excl_eval):
            continue
        if fai_lens.get(sp) is not None and (ch not in fai_lens[sp] or ws < 0 or we > fai_lens[sp][ch]):
            continue
        if seq.upper().count("N") / 30720.0 > 0.05 or not valid_gsf_quick(gff):
            continue
        dev_pool_by_sp[sp].append((rank_hash("step2_dev_valid_20261201", rn), item))
    for sp in dev_pool_by_sp:
        dev_pool_by_sp[sp].sort(key=lambda x: x[0])

    print("Dev valid pool per species:", {sp: len(dev_pool_by_sp[sp]) for sp in species_list})
    dev_valid_48 = stratified_pick(dev_pool_by_sp, species_list, 48)
    assert len(dev_valid_48) == 48, len(dev_valid_48)

    # Add dev_valid_48 intervals to exclusion map before selecting train sets
    excl_all = collections.defaultdict(list, {k: list(v) for k, v in excl_eval.items()})
    for item in dev_valid_48:
        excl_all[(item[1], item[3])].append((int(item[4]), int(item[5])))

    # 3. Extract T1-clean split='train' 30,720-bp forward windows (coding + empty)
    # Candidate fetch: keep up to e.g. 600 deterministic candidates per species to keep memory small
    train_rows = con.execute("""
        SELECT rn, species_id, gene_id, chromosome, start, fin, sequence, gff
        FROM geneList
        WHERE split = 'train' AND is_rc = FALSE AND (fin - start) = 30720
          AND length(sequence) = 30720
          AND gff IS NOT NULL AND gff != ''
    """).fetchall()
    con.close()
    print(f"Total train 30,720-bp fw non-empty-str rows scanned: {len(train_rows)}")

    train_coding_by_sp = collections.defaultdict(list)
    train_empty_by_sp = collections.defaultdict(list)
    skipped_overlap = 0
    for item in train_rows:
        rn, sp, gid, ch, ws, we, seq, gff = item
        if sp not in FASTAS:
            continue
        ws, we = int(ws), int(we)
        if overlaps_any(sp, ch, ws, we, excl_all):
            skipped_overlap += 1
            continue
        if seq.upper().count("N") / 30720.0 > 0.05:
            continue
        if gff == "<empty>":
            train_empty_by_sp[sp].append((rank_hash("step2_train_20261201", rn), item))
        elif valid_gsf_quick(gff):
            train_coding_by_sp[sp].append((rank_hash("step2_train_20261201", rn), item))

    for sp in species_list:
        train_coding_by_sp[sp].sort(key=lambda x: x[0])
        train_empty_by_sp[sp].sort(key=lambda x: x[0])

    print(f"Train skipped due to eval overlap: {skipped_overlap}")
    print("Available train coding:", {sp: len(train_coding_by_sp[sp]) for sp in species_list})
    print("Available train empty:", {sp: len(train_empty_by_sp[sp]) for sp in species_list})

    # Gate 2A: 64 coding + 8 empty = 72
    g2a_coding = stratified_pick(train_coding_by_sp, species_list, 64)
    g2a_empty = stratified_pick(train_empty_by_sp, species_list, 8, rng_rr_start=1)
    assert len(g2a_coding) == 64 and len(g2a_empty) == 8
    g2a_all = list(g2a_coding) + list(g2a_empty)
    random.Random(20261201).shuffle(g2a_all)
    g2a_rns = {item[0] for item in g2a_all}

    # Gate 2B: top up to 2,160 coding + 240 empty = 2,400 (disjoint supplement appended after deterministic shuffle)
    rem_coding_by_sp = {sp: [x for x in train_coding_by_sp[sp] if x[1][0] not in g2a_rns] for sp in species_list}
    rem_empty_by_sp = {sp: [x for x in train_empty_by_sp[sp] if x[1][0] not in g2a_rns] for sp in species_list}
    g2b_extra_coding = stratified_pick(rem_coding_by_sp, species_list, 2160 - 64)
    g2b_extra_empty = stratified_pick(rem_empty_by_sp, species_list, 240 - 8, rng_rr_start=2)
    assert len(g2b_extra_coding) == 2096 and len(g2b_extra_empty) == 232
    g2b_extra = list(g2b_extra_coding) + list(g2b_extra_empty)
    random.Random(20261202).shuffle(g2b_extra)
    g2b_all = list(g2a_all) + g2b_extra
    assert len(g2b_all) == 2400 and len({x[0] for x in g2b_all}) == 2400

    # Zero-overlap verification
    for tag, items in (("dev_valid_48", dev_valid_48), ("train_gate2a_72", g2a_all), ("train_gate2b_2400", g2b_all)):
        for it in items:
            rn, sp, _, ch, ws, we, _, _ = it
            assert not overlaps_any(sp, ch, int(ws), int(we), excl_eval), f"Eval overlap in {tag}: {rn}"
            if tag != "dev_valid_48":
                assert not overlaps_any(sp, ch, int(ws), int(we), excl_all), f"Dev/Eval overlap in {tag}: {rn}"

    files_written = {}
    for fname, items, prefix in (
        ("dev_valid_48.jsonl", dev_valid_48, "s2dev"),
        ("train_gate2a_72.jsonl", g2a_all, "s2tr"),
        ("train_gate2b_2400.jsonl", g2b_all, "s2tr"),
    ):
        p = OUT_DIR / fname
        with open(p, "w") as fh:
            for it in items:
                fh.write(json.dumps(to_record(it, prefix)) + "\n")
        files_written[fname] = {"bytes": p.stat().st_size, "sha256": sha256_file(p), "n": len(items)}

    def sp_counts(items):
        c = collections.Counter(x[1] for x in items)
        e = collections.Counter(x[1] for x in items if x[7] == "<empty>")
        return {sp: {"total": c[sp], "coding": c[sp] - e[sp], "empty": e[sp]} for sp in species_list}

    manifest = {
        "schema": "step2_datasets_v1",
        "dev_valid_48": {"n": len(dev_valid_48), "per_species": sp_counts(dev_valid_48)},
        "train_gate2a_72": {"n": len(g2a_all), "coding": 64, "empty": 8, "per_species": sp_counts(g2a_all)},
        "train_gate2b_2400": {"n": len(g2b_all), "coding": 2160, "empty": 240, "per_species": sp_counts(g2b_all)},
        "files": files_written,
    }
    mpath = OUT_DIR / "step2_data_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    sums = [f"{sha256_file(OUT_DIR / fn)}  {fn}" for fn in list(files_written.keys()) + ["step2_data_manifest.json"]]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("DONE_BUILD_STEP2_DATASETS", json.dumps({k: v["n"] for k, v in files_written.items()}), flush=True)


if __name__ == "__main__":
    main()
