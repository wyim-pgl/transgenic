#!/bin/bash
# Run after the frozen panel, using a new verification_zjp directory under W.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
: "${W:?}" "${B:?}" "${P:?}"
mkdir "$W/repeat/verification_zjp";cd "$W/repeat/verification_zjp"
base=https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database
for part in pep cds;do
 f="ZJN_r1.1.$part.gz"
 curl --fail --silent --show-error --location --retry 2 --connect-timeout 14 --max-time 200 --proto '=https' --proto-redir '=https' "$base/$f" -o "$f.new"
 gzip -t "$f.new";mv "$f.new" "$f";chmod 400 "$f"
 sha256sum "$f";gzip -dc "$f"|awk '/^>/{n++}END{print "FASTA",n;exit (n==0)}'
done
echo "e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03  $W/runtime/runs_final18.tsv"|sha256sum -c -
sha256sum "$B/raw"/ZJN_r1.1{.genes.gff.gz,_pseudomol.gff3.gz,.pseudomol.gz} "$B/ref/Zjp.nuclear.gff3" "$B/prepped/Zjp/nuclear.fa"
echo REFERENCE_ASSETS_READY
gffread -E -O -g "$B/prepped/Zjp/nuclear.fa" -x gffread.cds -y gffread.pep \
  -o gffread.gff3 "$B/ref/Zjp.nuclear.gff3" >gffread.log 2>&1
test "$(grep -c '^>' gffread.cds)" -eq 49103
test "$(grep -c '^>' gffread.pep)" -eq 49103
export PYTHONPATH="$W/src/f3bb8daf552a7a1244f995b9f914b546c4682762:${PYTHONPATH:-}"
"$P" "$here/reference_check.py" "$B" "$W" "$PWD"
cd "$W/repeat/verification_zjp"
image="$B/models/Sylvan_20260930_helixer.sif"
lineage=/home/pgl/scratch1/wyim/bin/Sylvan/busco_downloads/lineages/embryophyta_odb10
echo "be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $image"|sha256sum -c -
echo "a7d2ffcea91fedfe083993360178c1ec77eeedd522c0dc696940ee5df54b37f8  $W/protein_tools/embryophyta_odb10.sha256"|sha256sum -c -
(cd "$lineage";sha256sum --quiet -c "$W/protein_tools/embryophyta_odb10.sha256")
echo "6a77a4587feb03c5591dc20efc8f31bbaf4fb8f858262c6505e1a540032a72ad  release.pep"|sha256sum -c -
echo "a207600e8b0db3112c1e58ed23f8a025944a0fc1bef306de31e3baa7f0237b59  placed.pep"|sha256sum -c -
echo "dc69fb6848dac60fa4080f7952fa1c352f0187b3c2bf64bac6d09050327965dc  $W/panel/Zjp/reference.pep"|sha256sum -c -
test "$(grep -c '^>' release.pep)" = 59271
test "$(grep -c '^>' placed.pep)" = 49103
test "$(grep -c '^>' "$W/panel/Zjp/reference.pep")" = 49103
for arm in frozen placed release; do
 f="$PWD/$arm.pep"
 if [ "$arm" = frozen ];then f="$W/panel/Zjp/reference.pep";fi
 out="$PWD/check_$arm"
 mkdir "$out"
 echo "START $arm";date -Is
 singularity exec --cleanenv -B "$out:/out" -B "$lineage:/embryophyta_odb10:ro" -B "$f:/query.pep:ro" "$image" bash -s <<'RUN'
set -euo pipefail
cd /out
export HOME=/out/home TMPDIR=/out/tmp OPENBLAS_NUM_THREADS=1
mkdir "$HOME" "$TMPDIR"
export PATH=/opt/envs/filter/bin:$PATH
busco --version
busco -i /query.pep -m proteins --offline --opt-out-run-stats -l /embryophyta_odb10 --out_path /out -o result -c 6 >busco.stdout 2>busco.stderr
grep -q 'BUSCO analysis done' busco.stdout
test -s result/run_embryophyta_odb10/full_table.tsv
grep 'n:1614' result/run_embryophyta_odb10/short_summary.txt
sha256sum result/run_embryophyta_odb10/{short_summary.txt,full_table.tsv}
RUN
 echo "ZJP_BUSCO_DONE $arm";date -Is
done
echo ZJP_THREE_CHECKS_DONE
"$P" - <<'PY'
from pathlib import Path
from collections import Counter
import csv, re, hashlib
def busco_table(full, summary):
    groups = {}
    with full.open() as stream:
        for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not row or row[0].startswith("#"):
                continue
            gene, status = row[:2]
            assert groups.setdefault(gene, status) == status
    counts = Counter(groups.values())
    assert len(groups) == sum(counts.values()) == 1614
    assert set(counts) <= {"Complete", "Duplicated", "Fragmented", "Missing"}
    n = [counts[k] for k in ("Complete", "Duplicated", "Fragmented", "Missing")]
    raw = summary.read_text()
    for label, count in zip(("S", "D", "F", "M"), n):
        rows = re.findall(r"^\s*(\d+)\s+[^\n]+?\("+label+r"\)\s*$", raw, re.M)
        assert rows == [str(count)], (label, rows, count)
    return n



def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
records=[]
details=[]
for a,n in (("frozen",49103),("placed",49103),("release",59271)):
 d=Path('check_'+a)/'result/run_embryophyta_odb10'
 full=d/"full_table.tsv"; summary=d/"short_summary.txt"
 result=busco_table(full,summary)
 assert sum(result)==1614
 groups={}
 for row in csv.reader(full.open(),delimiter='\t',quoting=csv.QUOTE_NONE):
  if row and not row[0].startswith('#'):groups[row[0]]=row[1]
 assert len(groups)==1614
 details.append(groups)
 c=result[0]+result[1]
 records.append([a,n,1614,c,*result,c/1614,digest(full),digest(summary)])
assert records[0][3:8]==[574,508,66,385,655]
assert all(t.keys()==details[0].keys() for t in details[1:])
for t in details[1:]:
 print("GROUP_CHANGES",Counter((details[0][k],v) for k,v in t.items() if v!=details[0][k]))
with open('busco_check.tsv','x') as f:
 w=csv.writer(f,delimiter="\t",lineterminator="\n")
 w.writerow("condition proteins buscos complete single duplicated fragmented missing fraction full_sha256 summary_sha256".split())
 w.writerows(records)
print("CONTROL_TABLE_PASS")
PY
