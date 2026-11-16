"""v2s training material: splice junctions from the corpus train split (design DESIGN_BOUNDARY_REFINE_V2_20261116.md,
"v2s rule / Training material"). Read-only on the corpus DB. Exploratory, NON-SCORING.

Rows: split = 'train' only (valid/test rows never read); every train row whose (species_id, chromosome, [start, fin))
overlaps one of the 60 cohort windows (cohort_windows.json; 0-based half-open genomic coordinates) is excluded.
Sampling (deterministic): tiles with substr(md5(geneModel without a trailing '-rc'), 1, 2) < SAMPLE_PREFIX, so a
forward tile and its reverse-complement row are kept or dropped together.

Junction = gap g0 < g1 between consecutive features (sorted by start) of one transcript plan whose features share one
strand. Role convention as v1 (refine_boundaries.py MOTIF): + strand donor at x = g0, acceptor at x = g1; - strand (row
frame) donor at x = g1, acceptor at x = g0. Context in transcript orientation:
  donor    9 bases = 3 exonic + 6 intronic   (+: seq[x-3:x+6];  -: revcomp(seq[x-6:x+3]))
  acceptor 23 bases = 20 intronic + 3 exonic (+: seq[x-20:x+3]; -: revcomp(seq[x-3:x+20]))
Positions outside the window are '-'; non-ACGT bases stay as stored (both are "missing" for the PWM).
Genomic key: forward row gpos = start + x, strand as stored; rc row (sequence = revcomp of the tile, verified)
gpos = start + (L - x), strand flipped. Dedup key (species, chromosome, gpos, gstrand, type); the stored context is the
one from the smallest rn; copies with a different context are counted. cds_flanked = 1 if the junction is flanked by
CDS on both sides in at least one transcript.
"""
import collections, hashlib, json, sys, time
import duckdb

DB = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/corpus/b5_full_b6_v1.db"
SAMPLE_PREFIX = "10"          # 16/256 of tiles
QUERY_COORDS = "select rn, geneModel, species_id, chromosome, start, fin, is_rc, split from geneList where split = 'train' order by rn"
QUERY_ROWS = ("select rn, geneModel, species_id, chromosome, start, fin, is_rc, sequence, gff from geneList "
              "where split = 'train' and substr(md5(regexp_replace(geneModel, '-rc$', '')), 1, 2) < '{p}' order by rn")
COMP = str.maketrans("ACGTacgtNn-", "TGCAtgcaNn-")
EMPTY = "<empty>"


def revcomp(s):
    return s.translate(COMP)[::-1]


def window(seq, lo, hi):
    """seq[lo:hi] with '-' for positions outside [0, len(seq))."""
    L = len(seq)
    return "-" * max(0, -lo) + seq[max(0, lo):min(L, hi)] + "-" * max(0, hi - max(L, lo))


def context(seq, x, strand, typ):
    if typ == "donor":
        return window(seq, x - 3, x + 6) if strand == "+" else revcomp(window(seq, x - 6, x + 3))
    return window(seq, x - 20, x + 3) if strand == "+" else revcomp(window(seq, x - 3, x + 20))


def parse_gene(gene):
    ftxt, _, ptxt = gene.partition(">")
    feats = {}
    for f in (ftxt.split(";") if ftxt else []):
        q = f.split("|")
        if len(q) < 4 or q[3] not in ("+", "-") or q[1] in feats or not (q[0].isdigit() and q[2].isdigit()):
            raise ValueError(f"malformed feature {f[:60]!r}")
        feats[q[1]] = (int(q[0]), int(q[2]), q[3])
    plans = [pl.split("|") for pl in ptxt.split(";")] if ">" in gene else []
    return feats, plans


def junctions(gff, stats):
    """-> [(x, strand, type, cds_flanked)] in the row frame (one entry per transcript occurrence)."""
    out = []
    for gene in (gff or "").split("<gene>"):
        if not gene or gene == EMPTY:
            continue
        try:
            feats, plans = parse_gene(gene)
        except ValueError:
            stats["malformed_genes"] += 1
            continue
        stats["genes"] += 1
        for pl in plans:
            fs = [(feats[n][0], feats[n][1], feats[n][2], n) for n in pl if n in feats]
            stats["plan_missing_names"] += sum(n not in feats for n in pl)
            if not fs:
                continue
            if len({f[2] for f in fs}) > 1:
                stats["mixed_strand_plans"] += 1
                continue
            stats["plans"] += 1
            fs.sort()
            s = fs[0][2]
            for (a1, b1, _, n1), (a2, b2, _, n2) in zip(fs, fs[1:]):
                if a2 < b1:
                    stats["overlapping_feature_pairs"] += 1
                    continue
                if a2 == b1:
                    continue
                cf = int(n1.startswith("CDS") and n2.startswith("CDS"))
                g0, g1 = b1, a2
                out.append((g0 if s == "+" else g1, s, "donor", cf))
                out.append((g1 if s == "+" else g0, s, "acceptor", cf))
    return out


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    t0 = time.time()
    con = duckdb.connect(DB, read_only=True, config={"memory_limit": "6GB", "threads": 2})
    coh = json.load(open("cohort_windows.json"))
    assert len(coh) == 60
    excluded = {}
    for rn, gm, sp, ch, st, fn, rc, split in con.sql(QUERY_COORDS).fetchall():
        hits = sorted({c["set"] for c in coh if c["species"] == sp and c["chromosome"] == ch
                       and st < c["fin"] and c["start"] < fn})
        if hits:
            excluded[rn] = (gm, sp, ch, st, fn, rc, ",".join(hits))
    with open("excluded_rows.tsv", "w") as fh:
        fh.write("rn\tgeneModel\tspecies\tchromosome\tstart\tfin\tis_rc\toverlaps_cohort_sets\n")
        for rn in sorted(excluded):
            fh.write("\t".join(map(str, (rn,) + excluded[rn])) + "\n")

    stats = collections.Counter()
    bg = collections.Counter()
    J = {}            # key -> [context, src_rn, n_copies, cds_any, n_differ]
    retained = []
    cur = con.execute(QUERY_ROWS.format(p=SAMPLE_PREFIX))
    while True:
        chunk = cur.fetchmany(200)
        if not chunk:
            break
        for rn, gm, sp, ch, st, fn, rc, seq, gff in chunk:
            if rn in excluded:
                stats["sampled_but_excluded"] += 1
                continue
            seq = seq.upper()
            L = len(seq)
            assert L == fn - st, (rn, L, fn - st)
            retained.append((rn, gm, sp, ch, st, fn, rc))
            for b in "ACGT":
                bg[b] += seq.count(b)
            bg["other"] += L - sum(seq.count(b) for b in "ACGT")
            for x, s, typ, cf in junctions(gff, stats):
                if rc:
                    gpos, gs = st + (L - x), ("-" if s == "+" else "+")
                else:
                    gpos, gs = st + x, s
                ctx = context(seq, x, s, typ)
                key = (sp, ch, gpos, gs, typ)
                stats["junction_occurrences"] += 1
                e = J.get(key)
                if e is None:
                    J[key] = [ctx, rn, 1, cf, 0]
                else:
                    e[2] += 1
                    e[3] |= cf
                    if ctx != e[0]:
                        e[4] += 1
                        # keep the context from the smallest rn (rows arrive in rn order, so the first one stays)
        print(f"rows {len(retained)} junctions {len(J)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    with open("retained_rows.tsv", "w") as fh:
        fh.write("rn\tgeneModel\tspecies\tchromosome\tstart\tfin\tis_rc\n")
        for r in retained:
            fh.write("\t".join(map(str, r)) + "\n")
    with open("junctions.tsv", "w") as fh:
        fh.write("species\tchromosome\tgpos\tgstrand\ttype\tcds_flanked\tcontext\tn_missing\tsrc_rn\tn_copies\tn_copies_context_differs\n")
        for key in sorted(J):
            ctx, rn, nc, cf, nd = J[key]
            nm = sum(c not in "ACGT" for c in ctx)
            fh.write("\t".join(map(str, key + (cf, ctx, nm, rn, nc, nd))) + "\n")
    tot = sum(bg[b] for b in "ACGT")
    summ = {
        "db": DB, "query_coords": QUERY_COORDS, "query_rows": QUERY_ROWS.format(p=SAMPLE_PREFIX),
        "sample_rule": f"split='train' and substr(md5(geneModel without trailing '-rc'),1,2) < '{SAMPLE_PREFIX}'",
        "cohort_windows_sha256": sha("cohort_windows.json"),
        "n_train_rows_excluded": len(excluded),
        "excluded_by_set": dict(collections.Counter(v[6] for v in excluded.values())),
        "n_retained_rows": len(retained), "n_retained_rc_rows": sum(r[6] for r in retained),
        "stats": dict(stats),
        "junctions": {f"{typ}|cds_flanked={cf}": n for (typ, cf), n in sorted(collections.Counter(
            (k[4], v[3]) for k, v in J.items()).items())},
        "junction_keys_with_differing_copy_context": sum(v[4] > 0 for v in J.values()),
        "background_counts": dict(bg),
        "background_freq": {b: bg[b] / tot for b in "ACGT"},
        "secs": round(time.time() - t0, 1),
    }
    for f in ("excluded_rows.tsv", "retained_rows.tsv", "junctions.tsv"):
        summ[f + "_sha256"] = sha(f)
    json.dump(summ, open("extract_summary.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
