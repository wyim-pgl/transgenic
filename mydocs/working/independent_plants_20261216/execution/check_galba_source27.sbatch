#!/bin/bash
set -euo pipefail
umask 077
cd "${J:?}/galba/Vpi_6343444"
test -s galba/protein_alignment_miniprot.aln
grep -q 'Alignments from file /job/input.faa created.' galba/GALBA.log
tail -n 3 galba/errors/miniprot.stderr
grep -q 'Real time:.*Peak RSS:' galba/errors/miniprot.stderr
awk '/mapped [0-9]+ sequences/{n+=$(NF-1)}END{print "queries",n;exit n!=12024281}' galba/errors/miniprot.stderr
echo 'c0a5a139e21a28ad03c328ceb3d41b0d1394ba567657e67ba08b08556850ad46  genome.fa'|sha256sum -c -
date -Is
singularity exec -B /data/gpfs "$HOME/scratch/singularity/micromamba.sif" "$HOME/micromamba/bin/python" -u - <<'PY'
from pathlib import Path
import hashlib,sys,os,re
from collections import Counter

def verify(proteins, aln, chroms, expected):
    ids = Counter()
    seq_hash = hashlib.sha256()
    for line in proteins:
        seq_hash.update(line)
        if line.startswith(b">"):
            ids[line[1:].split(None, 1)[0]] += 1
    if len(ids) != expected or sum(ids.values()) != expected:
        raise ValueError("Protein ID count")
    total = hit = 0
    digest = hashlib.sha256()
    for line in aln:
        digest.update(line)
        f = line.split(b"\t", 12)
        if not line.endswith(b"\n") or len(f)<12 or ids.pop(f[0],0)!=1:
            raise ValueError(("Unexpected or repeated PAF query",total))
        total+=1
        if f[4]==b"*" and f[5]==b"*":
            continue
        if f[4] not in (b"+",b"-") or f[5] not in chroms or not 0<=int(f[7])<int(f[8])<=int(f[6]):
            raise ValueError(("bad target", total))
        hit+=1
        for prefix in (b"##ATN",b"##ATA",b"##AAS",b"##AQA"):
            part = next(aln,b"")
            if not part.startswith(prefix+b"\t") or not part.endswith(b"\n"):
                raise ValueError(("Truncated or invalid alignment",prefix,total))
            digest.update(part)
    if total!=expected or ids or hit==0:
        raise ValueError("Incomplete protein IDs")
    return total,hit,seq_hash.hexdigest(),digest.hexdigest()
from io import BytesIO
s=b">q1\nMAG\n>q2\nAWA\n"
p=b"q1\t3\t0\t3\t+\tc\t10\t0\t9\t9\t9\t60\n##ATN\tXXX\n##ATA\tYYY\n##AAS\tZZZ\n##AQA\tAAA\nq2\t3\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0\n"
assert verify(BytesIO(s),BytesIO(p),{b"c"},2)==(2,1,hashlib.sha256(s).hexdigest(),hashlib.sha256(p).hexdigest())
for data in (p[:-1],p.replace(b"q2",b"q1"),p.replace(b"##ATA",b"##AQQ"),p[:37],p+p,p.replace(b"\tc\t",b"\tx\t")):
    try:verify(BytesIO(s),BytesIO(data),{b"c"},2)
    except ValueError:pass
    else:raise AssertionError("invalid stream accepted")
print("ALIGNMENT_PREREQUISITES_OK")
aln=Path("galba/protein_alignment_miniprot.aln")
p=Path("input.faa")
assert aln.stat().st_size==106948174037
stamp=lambda a: (a.stat().st_ino,a.stat().st_size,a.stat().st_mtime_ns)
first=stamp(aln),stamp(p)
with Path("genome.fa").open("rb") as f:
 chroms={l[1:].split()[0] for l in f if l.startswith(b">")}
assert len(chroms)==19
with p.open("rb") as f, aln.open("rb") as g:
 total,hits,psha,asha=verify(f,g,chroms,12024281)
assert psha=="f545362a70a09e01a67ccbab9e44fa8d3892ea16152c276073af3926ae7b7a27"
assert (stamp(aln),stamp(p))==first
print("GALBA_VPI_ALN_CHECK",total,hits,total-hits,psha,asha,first[0][1])
PY
date -Is;echo GALBA_VPI_ALN_CHECKED
