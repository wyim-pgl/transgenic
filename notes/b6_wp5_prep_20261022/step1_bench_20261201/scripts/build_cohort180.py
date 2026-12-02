import collections
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
import numpy as np

PREP = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925"
OUT_DIR = Path("/data/gpfs/home/wyim/scratch/step1_bench_20261201")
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
sys.path.insert(0, f"{PREP}/source_v21/src")

_b6ds_spec = importlib.util.spec_from_file_location(
    "b6_dataset", f"{PREP}/source_v21/src/transgenic/datasets/b6_dataset.py"
)
b6_dataset = importlib.util.module_from_spec(_b6ds_spec)
_b6ds_spec.loader.exec_module(b6_dataset)
from transgenic.evidence import b6_context, b6_obs_cache


class LightFasta:
    """Lightweight byte-offset FASTA reader without full-file SHA-256 hashing."""

    def __init__(self, path):
        self.path = Path(path)
        self.index = {}
        fai = Path(str(self.path) + ".fai")
        if fai.is_file():
            for line in fai.read_text().splitlines():
                if not line.strip():
                    continue
                f = line.split("\t")
                self.index[f[0]] = (int(f[1]), int(f[2]), int(f[3]), int(f[4]))
        else:
            with open(self.path, "rb") as fh:
                name, seq_off, lb, lbytes, length = None, 0, 0, 0, 0
                pos = 0
                for line in fh:
                    if line.startswith(b">"):
                        if name is not None:
                            self.index[name] = (length, seq_off, lb, lbytes)
                        name = line[1:].split()[0].decode()
                        seq_off, lb, lbytes, length = pos + len(line), 0, 0, 0
                    else:
                        n = len(line.rstrip(b"\r\n"))
                        if lb == 0:
                            lb, lbytes = n, len(line)
                        length += n
                    pos += len(line)
                if name is not None:
                    self.index[name] = (length, seq_off, lb, lbytes)
        self._fh = open(self.path, "rb")

    def fetch(self, chrom, start0, end0):
        length, off, lb, lbytes = self.index[chrom]
        assert 0 <= start0 <= end0 <= length, f"{chrom}:{start0}-{end0} outside [0, {length}]"
        if start0 == end0:
            return ""
        a = off + (start0 // lb) * lbytes + start0 % lb
        b = off + ((end0 - 1) // lb) * lbytes + (end0 - 1) % lb + 1
        self._fh.seek(a)
        raw = self._fh.read(b - a).replace(b"\n", b"").replace(b"\r", b"")
        assert len(raw) == end0 - start0, f"{self.path}: length {len(raw)} != {end0 - start0} at {chrom}:{start0}-{end0}"
        return raw.decode("ascii")

    def close(self):
        self._fh.close()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rank_hash(rn):
    return hashlib.sha256(f"step1_bench_20261201:{rn}".encode()).hexdigest()


def main():
    assert os.environ.get("B6_OBS_CACHE_REQUIRE_PREBUILT") == "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = b6_obs_cache.ObsCache(f"{PREP}/obs_cache/train_v1", require_prebuilt=True)
    assert cache.require_prebuilt is True
    corpus = b6_context.B6Corpus(f"{PREP}/corpus/b5_full_b6_v1.db", cache, expected_sha256=None)
    con = corpus.con()

    # Account for rn = DB rn - 1 convention in cohort_windows/diag_rows: exclude BOTH r and r+1
    rn_candidates = sorted({int(r) for r in COHORT_E12_RNS} | {int(r) + 1 for r in COHORT_E12_RNS})
    placeholders = ",".join(str(r) for r in rn_candidates)
    e12_rows = con.execute(
        f"SELECT rn, species_id, chromosome, start, fin, gene_id FROM geneList WHERE rn IN ({placeholders})"
    ).fetchall()
    e12_by_sp_ch = collections.defaultdict(list)
    for rn, sp, ch, ws, we, gid in e12_rows:
        e12_by_sp_ch[(sp, ch)].append((int(ws), int(we), f"rn{rn}"))
    for sp, ch, ws, we, gid in COHORT_E12_PILOTS:
        e12_by_sp_ch[(sp, ch)].append((int(ws), int(we), gid))
    print(f"Excluded E12 intervals loaded: {len(e12_rows)} DB rows + {len(COHORT_E12_PILOTS)} pilots")

    species_list = sorted(FASTAS.keys())
    funnel = {
        "gate1_valid_30720_fw_nonempty": {sp: 0 for sp in species_list},
        "gate2_t1a_zero_train_overlap": {sp: 0 for sp in species_list},
        "gate3_t1b_only_valid_tile_blocks": {sp: 0 for sp in species_list},
        "gate4_t1c_only_valid_window_genes": {sp: 0 for sp in species_list},
        "gate5a_unseen_not_e12": {sp: 0 for sp in species_list},
        "gate5b_unmasked_xint": {sp: 0 for sp in species_list},
        "gate5c_fasta_exact_match": {sp: 0 for sp in species_list},
    }

    g1_rows = con.execute("""
        SELECT rn, species_id, gene_id, chromosome, start, fin, sequence, gff
        FROM geneList
        WHERE split = 'valid' AND is_rc = FALSE AND (fin - start) = 30720
          AND gff IS NOT NULL AND gff != '' AND gff != '<empty>'
    """).fetchall()

    g2_set = {r[0] for r in con.execute("""
        SELECT g.rn
        FROM geneList g
        WHERE g.split = 'valid' AND g.is_rc = FALSE AND (g.fin - g.start) = 30720
          AND g.gff IS NOT NULL AND g.gff != '' AND g.gff != '<empty>'
          AND NOT EXISTS (
              SELECT 1 FROM geneList tr
              WHERE tr.split = 'train'
                AND tr.species_id = g.species_id
                AND tr.chromosome = g.chromosome
                AND g.start < tr.fin AND tr.start < g.fin
          )
    """).fetchall()}

    g3_set = {r[0] for r in con.execute("""
        SELECT g.rn
        FROM geneList g
        JOIN tile_blocks tb
          ON g.species_id = tb.species_id AND g.chromosome = tb.chromosome
         AND g.start < tb.end0 AND tb.start0 < g.fin
        WHERE g.split = 'valid' AND g.is_rc = FALSE AND (g.fin - g.start) = 30720
          AND g.gff IS NOT NULL AND g.gff != '' AND g.gff != '<empty>'
        GROUP BY g.rn
        HAVING count(*) >= 1 AND count(*) FILTER (WHERE tb.split IS DISTINCT FROM 'valid') = 0
    """).fetchall()}

    g4_set = {r[0] for r in con.execute("""
        SELECT g.rn
        FROM geneList g
        JOIN window_genes wg
          ON wg.species_id = g.species_id AND wg.window_id = g.gene_id AND wg.is_rc = FALSE
        LEFT JOIN gene_split gs
          ON gs.species_id = wg.species_id AND gs.gene_id = wg.gene_id
        WHERE g.split = 'valid' AND g.is_rc = FALSE AND (g.fin - g.start) = 30720
          AND g.gff IS NOT NULL AND g.gff != '' AND g.gff != '<empty>'
        GROUP BY g.rn
        HAVING count(*) >= 1 AND count(*) FILTER (WHERE gs.split IS DISTINCT FROM 'valid') = 0
    """).fetchall()}

    g5a_by_sp = collections.defaultdict(list)
    for rn, sp, wid, ch, ws, we, seq, gff in g1_rows:
        ws, we = int(ws), int(we)
        funnel["gate1_valid_30720_fw_nonempty"][sp] += 1
        if rn not in g2_set:
            continue
        funnel["gate2_t1a_zero_train_overlap"][sp] += 1
        if rn not in g3_set:
            continue
        funnel["gate3_t1b_only_valid_tile_blocks"][sp] += 1
        if rn not in g4_set:
            continue
        funnel["gate4_t1c_only_valid_window_genes"][sp] += 1

        if any(ws < we2 and ws2 < we for ws2, we2, _ in e12_by_sp_ch.get((sp, ch), ())):
            continue
        funnel["gate5a_unseen_not_e12"][sp] += 1
        g5a_by_sp[sp].append((rank_hash(rn), (sp, rn, wid, ch, ws, we, seq, gff)))

    for sp in g5a_by_sp:
        g5a_by_sp[sp].sort(key=lambda x: x[0])

    tier1_by_sp = collections.defaultdict(list)
    tier2_by_sp = collections.defaultdict(list)
    fasta_mismatches = collections.Counter()
    short_contig_skips = collections.Counter()
    for sp in species_list:
        if not g5a_by_sp[sp]:
            continue
        fa = LightFasta(FASTAS[sp])
        try:
            for hkey, item in g5a_by_sp[sp]:
                _, rn, wid, ch, ws, we, seq, gff = item
                if ch not in fa.index or ws < 0 or we > fa.index[ch][0]:
                    short_contig_skips[sp] += 1
                    continue
                xints = cache.excluded_intervals(sp, ch)
                x_hit = any(s0 < we and ws < e0 for s0, e0, cause, scope, tile_rn in xints if scope != "train_tiles")
                if not x_hit:
                    funnel["gate5b_unmasked_xint"][sp] += 1
                ref_slice = fa.fetch(ch, ws, we)
                seq_eq = seq.upper() == ref_slice.upper()
                if not x_hit and seq_eq:
                    funnel["gate5c_fasta_exact_match"][sp] += 1
                    tier1_by_sp[sp].append((hkey, item, True, False, True))
                else:
                    if not x_hit and not seq_eq:
                        fasta_mismatches[sp] += 1
                    tier2_by_sp[sp].append((hkey, item, False, bool(x_hit), bool(seq_eq)))
        finally:
            fa.close()

    n_tier1 = sum(len(v) for v in tier1_by_sp.values())
    n_tier2 = sum(len(v) for v in tier2_by_sp.values())
    print("Funnel totals:")
    for k, d in funnel.items():
        print(f"  {k}: total={sum(d.values())} per_species={d}")
    print("Short-contig skips among Gate 5a:", dict(short_contig_skips))
    print("FASTA mismatches among Gate 5b survivors:", dict(fasta_mismatches))
    print(f"Two-tier pool: tier1(exact_fasta)={n_tier1}, tier2={n_tier2}, total={n_tier1 + n_tier2}")
    if n_tier1 < 90 or (n_tier1 + n_tier2) < 180:
        raise RuntimeError(f"ABORT: tier1={n_tier1} (<90) or total={n_tier1 + n_tier2} (<180)")

    selected = []
    leftover = []
    for sp in species_list:
        t1 = tier1_by_sp[sp]
        selected.extend(t1)
        need_sp = max(0, 20 - len(t1))
        t2 = tier2_by_sp[sp]
        selected.extend(t2[:need_sp])
        leftover.extend(t2[need_sp:])

    if len(selected) < 180:
        need = 180 - len(selected)
        leftover.sort(key=lambda x: x[0])
        if len(leftover) < need:
            raise RuntimeError(f"Only {len(selected) + len(leftover)} valid Gate 5a windows total (< 180)")
        selected.extend(leftover[:need])

    assert len(selected) == 180
    selected.sort(key=lambda x: (x[1][0], x[0]))

    eval_ds = b6_dataset.B6Dataset(
        corpus,
        cache,
        mode="valid_track",
        arm="B6",
        aug_seed=20261037,
        encode_dna=(lambda seq: (np.zeros(len(seq), np.int64), 0)),
        training=False,
    )

    jsonl_path = OUT_DIR / "cohort180.jsonl"
    npz_path = OUT_DIR / "evidence180.npz"
    manifest_path = OUT_DIR / "manifest.json"

    npz_arrays = {}
    n_with_chains = 0
    n_tracks_only = 0
    n_no_evidence = 0
    sp_stats = {sp: {"n": 0, "n_exact_fasta": 0, "tracks_nonzero_bp": [], "n_chains": [], "tracks_active_channels": []} for sp in species_list}

    with open(jsonl_path, "w") as jf:
        for hkey, (sp, rn, wid, ch, ws, we, seq, gff), exact_fasta, xint_overlap, fasta_seq_match in selected:
            s = eval_ds[(int(rn), 0)]
            tr = s["evidence_tracks"]
            cpos = s["chain_pos"]
            cfeat = s["chain_feat"]
            cmask = s["chain_mask"]
            assert tr.shape == (30720, 31) and tr.dtype == np.float16, (rn, tr.shape, tr.dtype)
            assert not bool(cmask[0]), f"rn {rn} chain_mask[0] must be False"

            nz_bp = int((np.abs(tr) > 0).any(axis=1).sum())
            act_ch = int((np.abs(tr) > 0).any(axis=0).sum())
            n_ch = int(np.asarray(cmask, dtype=bool).sum())

            if n_ch > 0:
                n_with_chains += 1
            elif nz_bp > 0:
                n_tracks_only += 1
            else:
                n_no_evidence += 1

            sp_stats[sp]["n"] += 1
            sp_stats[sp]["n_exact_fasta"] += int(exact_fasta)
            sp_stats[sp]["tracks_nonzero_bp"].append(nz_bp)
            sp_stats[sp]["n_chains"].append(n_ch)
            sp_stats[sp]["tracks_active_channels"].append(act_ch)

            rec = {
                "rn": int(rn),
                "locus_id": f"step1_rn{rn}",
                "species": sp,
                "chromosome": ch,
                "start": int(ws),
                "fin": int(we),
                "exact_fasta": bool(exact_fasta),
                "xint_overlap": bool(xint_overlap),
                "fasta_seq_match": bool(fasta_seq_match),
                "sequence": seq,
                "gff": gff,
                "tracks_nonzero_bp": nz_bp,
                "tracks_active_channels": act_ch,
                "n_chains": n_ch,
                "meta": s["meta"],
            }
            jf.write(json.dumps(rec) + "\n")

            npz_arrays[f"{rn}_tracks"] = tr
            npz_arrays[f"{rn}_chain_pos"] = cpos
            npz_arrays[f"{rn}_chain_feat"] = cfeat
            npz_arrays[f"{rn}_chain_mask"] = cmask

    np.savez_compressed(npz_path, **npz_arrays)

    per_sp_coverage = {}
    for sp in species_list:
        st = sp_stats[sp]
        n = st["n"]
        per_sp_coverage[sp] = {
            "n_selected": n,
            "n_exact_fasta": st["n_exact_fasta"],
            "mean_tracks_nonzero_bp": float(np.mean(st["tracks_nonzero_bp"])) if n else 0.0,
            "mean_n_chains": float(np.mean(st["n_chains"])) if n else 0.0,
            "mean_tracks_active_channels": float(np.mean(st["tracks_active_channels"])) if n else 0.0,
            "n_with_chains": sum(1 for x in st["n_chains"] if x > 0),
            "n_tracks_only": sum(1 for c, b in zip(st["n_chains"], st["tracks_nonzero_bp"]) if c == 0 and b > 0),
            "n_no_evidence": sum(1 for c, b in zip(st["n_chains"], st["tracks_nonzero_bp"]) if c == 0 and b == 0),
        }

    manifest = {
        "schema": "step1_bench_cohort180_v1",
        "aug_seed": 20261037,
        "mode": "valid_track",
        "arm": "B6",
        "epoch": 0,
        "n_selected": len(selected),
        "n_exact_fasta": sum(sp_stats[sp]["n_exact_fasta"] for sp in species_list),
        "per_species_tier1_exact_fasta": {sp: sp_stats[sp]["n_exact_fasta"] for sp in species_list},
        "e12_excluded_db_rows": len(e12_rows),
        "e12_excluded_pilots": len(COHORT_E12_PILOTS),
        "funnel_totals": {k: sum(d.values()) for k, d in funnel.items()},
        "funnel_per_species": funnel,
        "short_contig_skips_among_g5a": dict(short_contig_skips),
        "fasta_mismatches_among_g5b": dict(fasta_mismatches),
        "evidence_strata_counts": {
            "with_chains": n_with_chains,
            "tracks_only": n_tracks_only,
            "no_evidence": n_no_evidence,
        },
        "per_species_coverage": per_sp_coverage,
        "files": {
            "cohort180.jsonl": {"bytes": jsonl_path.stat().st_size, "sha256": sha256_file(jsonl_path)},
            "evidence180.npz": {"bytes": npz_path.stat().st_size, "sha256": sha256_file(npz_path)},
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    sums = [
        f"{sha256_file(jsonl_path)}  cohort180.jsonl",
        f"{sha256_file(npz_path)}  evidence180.npz",
        f"{sha256_file(manifest_path)}  manifest.json",
    ]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("DONE_BUILD_COHORT180", json.dumps(manifest["evidence_strata_counts"]), flush=True)


if __name__ == "__main__":
    main()
