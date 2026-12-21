#!/bin/bash
# Report file-level metadata only. PU does not identify individual wells.
set -euo pipefail
export PATH="$HOME/micromamba/envs/tg_archive/bin:$PATH"
root=${B:?}/review_20261221
out=$root/provenance
test -d "$out"
here=$(cd "$(dirname "$0")" && pwd)
cd "$out"
echo '60534dea1c145a4824b439f65f4864fcc4a3b9eaa15b4b7f20630babf89e7063  verified_sra.tsv' |sha256sum -c -
printf 'accession\ttables\tread_type\tread_group\tmovie\tprograms\theader_sha256\n' > bam_headers.tsv
for f in "$B"/rna/*/lr_{holdout,duplicate_check}/*/*.sra;do
    test -f "$f" || continue
    run=$(basename "$f" .sra)
    expected=$(awk -F '\t' -v r="$run" '$1==r && $5=="PASS" {print $4}' verified_sra.tsv)
    echo "$expected  $f" |sha256sum -c -
    kdbmeta "$f" BAM_HEADER > "$run.header"
    tables=$(vdb-dump "$f" --table_enum |awk '$1=="tbl"{print $3}'|paste -sd, -)
    test "$tables" = "SEQUENCE"
    python3 - "$run" "$tables" <<'PY' >> bam_headers.tsv
from pathlib import Path
import re,hashlib,sys
run,table=sys.argv[1:]
b=Path(run+'.header').read_bytes()
lines=b.decode().splitlines()
def tags(t):
    return [dict(col.split(':',1) for col in s.strip().split('\t')[1:]) for s in lines if s.strip().startswith('@'+t+'\t')]
group,=tags('RG')
assert group['PL']=='PACBIO'
programs=','.join(r['ID']+'-'+r['VN'].split(' ')[0] for r in tags('PG'))
readtype=re.search(r'(?:^|;)READTYPE=([^;]+)',group['DS'])[1]
assert readtype in ('CCS','SUBREAD')
print(run,table,readtype,group['ID'],group['PU'],programs,hashlib.sha256(b).hexdigest(),sep='\t')
PY
done
python3 "$here/verify_headers.py" bam_headers.tsv
sha256sum bam_headers.tsv
echo HEADER_AUDIT_COMPLETE
