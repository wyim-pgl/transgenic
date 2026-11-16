import duckdb, json, collections, time
P = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/corpus/b5_full_b6_v1.db"
con = duckdb.connect(P, read_only=True, config={"memory_limit": "6GB", "threads": 2})
t = time.time()
rows = con.sql("select rn, geneModel, species_id, chromosome, start, fin, is_rc, split from geneList").fetchall()
print("rows", len(rows), round(time.time() - t, 1))
coh = json.load(open("cohort_windows.json"))
# cohort rn identity check
byco = {(r[2], r[3], r[4], r[5], r[6]): r for r in rows}
for c in coh:
    r = byco.get((c["species"], c["chromosome"], c["start"], c["fin"], False))
    if c["set"] != "pilot":
        print("cohort", c["set"], c["locus"], "db_row" if r else "NO_DB_ROW", r[0] if r else None, r[7] if r else None, "rn_equal", r is not None and "rn%d" % r[0] == c["locus"])
def ov(r, c): return r[2] == c["species"] and r[3] == c["chromosome"] and r[4] < c["fin"] and c["start"] < r[5]
excl = collections.Counter(); exset = {}
for r in rows:
    if r[7] != "train": continue
    hits = [c["set"] for c in coh if ov(r, c)]
    if hits: exset[r[0]] = sorted(set(hits)); excl[tuple(sorted(set(hits)))] += 1
print("train rows", sum(r[7] == "train" for r in rows), "excluded", len(exset), dict(excl))
# informational: train rows overlapping valid/test rows genomically
vt = collections.defaultdict(list)
for r in rows:
    if r[7] != "train": vt[(r[2], r[3])].append((r[4], r[5]))
n = 0
for r in rows:
    if r[7] == "train" and any(a < r[5] and r[4] < b for a, b in vt[(r[2], r[3])]): n += 1
print("train rows overlapping some valid/test row (informational, not excluded by design)", n)
t = time.time()
print(con.sql("""select count(*), sum(is_rc::int) from geneList where split='train' and substr(md5(regexp_replace(geneModel, '-rc$', '')), 1, 2) < '20'""").fetchall(), round(time.time() - t, 1))
