"""Genomic coordinates of the 60 cohort windows (36 gene tiles + 12 empty controls + 12 registered pilot windows)."""
import json, sys, hashlib
from pathlib import Path
SRC = Path.home() / "wp5/src_40c96b8"
sys.path.insert(0, str(SRC / "src")); sys.path.insert(0, str(SRC / "revision/scripts/b6"))
import a2_probe_tile_decode as P
COH = "/home/pgl/scratch1/wyim/wp5_decode/a2/run_e12_20261107/audit/COHORT_E12.json"
coh = json.load(open(COH))
out = []
for f in ("diag_rows.jsonl", "diag_empty_rows.jsonl"):
    for l in open(Path.home() / "wp5/diag_20261024" / f):
        d = json.loads(l)
        out.append({"src": f, "locus": 'rn' + str(d['rn']), "set": d["split"] if f == "diag_rows.jsonl" else "empty",
                    "species": d["species"], "chromosome": d["chrom"], "start": d["start"], "fin": d["fin"],
                    "is_rc": d["is_rc"], "gene_id": d.get("gene_id")})
pil = P.load_pilot_windows(coh["inputs"]["b6_panels_v1.tsv"]["path"], coh["inputs"]["Athaliana_167_TAIR10.fa"]["path"])
reg = {w["locus_id"] for w in coh["windows"] if w["set"] == "pilot"}
for lid, m in pil["meta"].items():
    if m["set"] == "pilot":
        out.append({"src": "load_pilot_windows", "locus": lid, "set": "pilot", "species": m["species"],
                    "chromosome": m["chrom"], "start": m["start"], "fin": m["fin"], "is_rc": False, "gene_id": lid})
got = {o["locus"] for o in out if o["set"] == "pilot"}
assert got == reg, (sorted(got ^ reg))
assert len(out) == 60, len(out)
json.dump(out, open("cohort_windows.json", "w"), indent=1)
print(hashlib.sha256(open("cohort_windows.json", "rb").read()).hexdigest())
import collections; print(collections.Counter(o["set"] for o in out)); print(collections.Counter(o["is_rc"] for o in out))
for o in out: print(o["set"], o["locus"], o["species"], o["chromosome"], o["start"], o["fin"], o["fin"]-o["start"], o["is_rc"])
