#!/usr/bin/env python3
"""Compare fresh pronghorn sha256 (job 6270424) of b6_prepare items with DeltaAI copies (2026-11-18).

Read-only. Inputs (in job_outputs/):
  b6prep_sha256.txt                      fresh pronghorn sha256 (absolute paths)
  pronghorn_sizes.tsv                    size<TAB>abs path for the same files (stat on pronghorn)
  dtai_b6prep_filelist.tsv               tier<TAB>size<TAB>relpath on DeltaAI nvme/hdd (find -printf)
  deltaai_obs_cache_train_v1.dtai.sha256 sha list written on DeltaAI 2026-10-03
Recorded hashes: merged DB 22af410f... (DeltaAI verify_inputs 3345916, 2026-10-09 PASS),
PRESTAGE_SHA256.txt (corpus db + freeze).
"""
import sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "job_outputs")
P = "/data/gpfs/assoc/pgl/data/Transgenic/evidence/b6_prepare_20260925/"

fresh = {}
for line in (D / "b6prep_sha256.txt").read_text().splitlines():
    h, p = line.split(None, 1)
    fresh[p.strip().replace(P, "")] = h
size_p = {}
for line in (D / "pronghorn_sizes.tsv").read_text().splitlines():
    s, p = line.split("\t", 1)
    size_p[p.replace(P, "")] = int(s)
dtai = {"nvme": {}, "hdd": {}}
for line in (D / "dtai_b6prep_filelist.tsv").read_text().splitlines():
    t, s, p = line.split("\t", 2)
    dtai[t][p] = int(s)
dsha = {}
for line in (D / "deltaai_obs_cache_train_v1.dtai.sha256").read_text().splitlines():
    h, p = line.split(None, 1)
    dsha[p.strip()] = h

recorded = {
    "merged/b6_v1/evidence_c0.db": "22af410fb061c0323f0f6fac34fcd5442a7adfad897cf030586bd4330e01f98e",
    "corpus/b5_full_b6_v1.db": "6583b1b202c4c5b93b88f893e6c15f267a5ec54f0c2db675b29466071f15111c",
    "corpus/freeze.json": "302f6bbb53c39e937056a58d805688a6e000141b4d786af151f2da3502227801",
}


def group(rel):
    parts = rel.split("/")
    if parts[0] == "obs_cache":
        return "/".join(parts[:2])
    if parts[0] in ("c0", "hsp_v3"):
        return parts[0] + " sidecars"
    return parts[0]


out = Counter()
mismatch = []
for rel, h in sorted(fresh.items()):
    g = group(rel)
    out[(g, "files")] += 1
    if rel in recorded:
        k = "recorded_sha_match" if recorded[rel] == h else "recorded_sha_MISMATCH"
        out[(g, k)] += 1
        if k.endswith("MISMATCH"):
            mismatch.append((rel, "recorded"))
    if rel in dsha:
        k = "dtai_sha_match" if dsha[rel] == h else "dtai_sha_MISMATCH"
        out[(g, k)] += 1
        if k.endswith("MISMATCH"):
            mismatch.append((rel, "dtai sha"))
    for tier in ("nvme", "hdd"):
        if rel in dtai[tier]:
            ok = dtai[tier][rel] == size_p.get(rel)
            out[(g, f"{tier}_size_{'match' if ok else 'MISMATCH'}")] += 1
            if not ok:
                mismatch.append((rel, f"{tier} size"))
        else:
            out[(g, f"{tier}_absent")] += 1

groups = sorted({g for g, _ in out})
cols = ["files", "recorded_sha_match", "dtai_sha_match", "nvme_size_match", "nvme_absent",
        "hdd_size_match", "hdd_absent", "recorded_sha_MISMATCH", "dtai_sha_MISMATCH",
        "nvme_size_MISMATCH", "hdd_size_MISMATCH"]
print("group\t" + "\t".join(cols))
for g in groups:
    print(g + "\t" + "\t".join(str(out[(g, c)]) for c in cols))
print(f"\nmismatches: {len(mismatch)}")
for m in mismatch[:30]:
    print("\t".join(m))
