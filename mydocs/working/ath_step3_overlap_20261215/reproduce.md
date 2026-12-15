# Reproducing the training-exposure comparison

The scoring unit is one distinct strand-specific CDS chain per chromosome. These internal diagnostics use the December 15 experiment checkout and the frozen Step 3 epoch 4 weights. All references are the normalized CDS GFF3s already used in the chromosome evaluation. [Input digests](input_hashes.tsv) bind each file to this analysis.

## Training membership

Run this read-only query with the B6 corpus and the recorded Step 3 training manifest on DeltaAI. The JSON stream contains coordinates and IDs, with reconstruction hashes in place of genomic sequences. The original read-only database is `b6_prep_20260925/corpus/b5_full_b6_v1.db` and the manifest is `ops/step3_biptr_v2_20261202/step3_t1_clean_indices.json`. The paths in the example are their container mounts. Save stdout as `membership.json` in a fresh evaluation directory. DuckDB runs with one thread and a 768 MB limit.

```bash
python3 - /corpus/b5_full_b6_v1.db /splits/step3_t1_clean_indices.json <<'PY' > membership.json
import duckdb, json, hashlib, sys, re
from pathlib import Path
from collections import Counter

db, manifest = map(Path,sys.argv[1:])
idx = hashlib.sha256(manifest.read_bytes()).hexdigest()
assert idx == "3403df301351439cc921dc7b0599f6e528d9853e59eadaf5dfc6336871be53f1"
d = json.loads(manifest.read_text())
con = duckdb.connect(str(db), read_only=True, config={"threads":"1", "memory_limit":"768MB"})
tr=set(d['train_rns'])
assert len(tr)==d["n_train"]==190808
q=con.execute("SELECT rn,chromosome,start,fin,is_rc,split,gene_id FROM geneList WHERE species_id='Athaliana' order by rn").fetchall()
windows=[(i,ch,a,b,rc) for i,ch,a,b,rc,s,g in q if i in tr]
assert all(s=='train' for i,ch,a,b,rc,s,g in q if i in tr)
assert len(windows)==d['train_by_species']['Athaliana']==7124
tb=con.execute("SELECT chromosome,start0,end0,split FROM tile_blocks WHERE species_id='Athaliana' ORDER BY chromosome,start0").fetchall()
genes=con.execute("SELECT gene_id, split FROM gene_split WHERE species_id='Athaliana'").fetchall()
wg=con.execute("SELECT g.rn,w.gene_id FROM geneList g JOIN window_genes w ON w.species_id=g.species_id AND g.gene_id=w.window_id AND g.is_rc=w.is_rc WHERE g.species_id='Athaliana'").fetchall()
labelled=sorted({g for i,g in wg if i in tr})
all_label=set(g for i,g in wg)
qsum=Counter(s for g,s in genes)
ssum=Counter(s for g,s in genes if g in all_label)
payload = dict(train=windows, blocks=tb, n_assigned=qsum, n_labeled=ssum,
               step3_labeled_ids=labelled, step3_indices_sha256=idx, step3_n=len(tr))
gene_map=con.execute("select k.gene_id,k.gene_id_original,k.chromosome,k.start0,k.end0,s.split from gene_key_map k join gene_split s using(species_id,gene_id) where k.species_id='Athaliana' and k.chromosome in ('Chr4','Chr5') order by k.gene_id").fetchall()
rr=con.execute("SELECT rn,chromosome,start,fin,is_rc,split,train_weight FROM geneList WHERE species_id='Athaliana' and chromosome in ('Chr4','Chr5') and split='train' order by rn").fetchall()
selected=set(d['train_rns'])
rc=str.maketrans("ACGT","TGCA")
result={}
for ch,n in [('Chr4',18585056),('Chr5',26975502)]:
    masked={k:bytearray(b'N')*n for k in ['b6','step3']}
    seen={k:0 for k in masked}
    total=0
    cur=con.execute("SELECT rn,start,fin,is_rc,sequence,source_fasta_sha256 FROM geneList WHERE species_id='Athaliana' and chromosome=? and split='train' ORDER BY rn",[ch])
    while True:
        rows=cur.fetchmany(24)
        if not rows:break
        for i,a,b,is_rc,seq,sha in rows:
            assert sha=='63d56962ccbbdcc974950e5ccdc3e1d3d37a665f7161f658edcd3d19e9c63973'
            seq=seq.upper()
            assert 0<=a<b<=n and len(seq)==b-a
            if is_rc:seq=seq.translate(rc)[::-1]
            total+=1
            for k,buf in masked.items():
                if k=='step3' and i not in selected:continue
                seen[k]+=1
                for m in re.finditer('[ACGT]+',seq):
                    buf[a+m.start():a+m.end()]=m.group().encode()
    result[ch]={}
    for k,buf in masked.items():
        runs=[m.span()for m in re.finditer(b'[ACGT]+',buf)]
        result[ch][k]=dict(n_rows=seen[k],runs=runs,sha256=hashlib.sha256(buf).hexdigest(),bp=n-buf.count(b'N'))
assert len(gene_map) == 10446 and len(labelled) == 8870
print(json.dumps(dict(ath=payload, key=gene_map, train_assigned=rr, visible=result)))
PY
```

After transferring the JSON to the evaluation host, set `S` to the directory containing it and `A` to the root of the previous evaluation assets. Use the original TAIR10 reference FASTA as `FA`. The code below checks the orientation and coordinates against the source FASTA. For each stage and chromosome, a position is retained if any training input contains a canonical base there. All other positions are set to N for the hash check.

```bash
python3 - "$S" "$FA" <<'PY'
import sys, json, hashlib
from pathlib import Path
root=Path(sys.argv[1])
data=json.loads((root / 'membership.json').read_text())
assert set(data)=={'ath','train_assigned','visible','key'}
fa=Path(sys.argv[2]).read_bytes()
assert hashlib.sha256(fa).hexdigest()=='63d56962ccbbdcc974950e5ccdc3e1d3d37a665f7161f658edcd3d19e9c63973'
seqs={p.splitlines()[0].split()[0].decode():b''.join(p.splitlines()[1:]).upper()
      for p in fa.split(b'>') if p}
for chrom,groups in data['visible'].items():
    seq=seqs[chrom]
    for stage,info in groups.items():
        reconstructed=bytearray(b'N')*len(seq)
        for lo,hi in info['runs']:
            reconstructed[lo:hi]=seq[lo:hi]
        assert hashlib.sha256(reconstructed).hexdigest()==info['sha256']
for key,value in data.items():
    with (root/(key+'.json')).open('x') as out:
        json.dump(value,out)
PY
```

## Frozen calls

Use `CODE` for the checkout and `P` for the existing evaluation interpreter. The code uses the earlier Ep4 checkpoint, no evidence, 61,440 bp tiles and 30,720 bp stride. A new output directory is required. The K=5 export for Chr4 must reproduce the December 14 GFF3 SHA-256. The baseline tile strings must match all 604 and 878 archived Ep4 outputs.

```bash
set -euo pipefail
export S4_DIR="$A/step4_unified_20261202"
export V2S_DIR="$A/boundary_refine_20261107/frozen_v2"
export TRANSGENIC_REPO_DIR="$A/src_head"
export HF_HOME=/home/wyim/lsativa_rerun/HFmodels
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$CODE/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205"
D="$A/dev_rc_seggate_20261205"
O="$D/out/ep4_3727029_20261209"
T4="$O/chr4_oof_rc"
T5="$O/chr5_oof_rc"
PREV="$A/ep4_kbest_20261214"
"$P" cache_ep4_chrom.py --a2 "$A" --fasta "$FA" --out "$S/tiles"
for chrom in Chr4 Chr5; do
    CUDA_VISIBLE_DEVICES="" "$P" replay_ep4_k5.py --cache "$S/tiles" --fasta "$FA" \
        --base "$O" --repo "$A/src_head" --frozen "$PREV/pilot/winner.json" \
        --chrom "$chrom" --out "$S/replay/$chrom"
done
"$P" score_ath_exposure.py --inputs "$S" --out "$S/scores" \
    --gff Chr4 reference "$T4/ref.cds_only.gff3" --gff Chr4 Ep4 "$T4/dag_de_novo/pred.cds_only.gff3" \
    --gff Chr4 Ep4_EV "$T4/dag_evidence_on/pred.cds_only.gff3" \
    --gff Chr4 Helixer "$A/step4_step3_v2_20261204/whole_genome/helixer_subset.cds_only.gff3" \
    --gff Chr5 reference "$T5/ref.cds_only.gff3" --gff Chr5 Ep4 "$T5/dag_de_novo/pred.cds_only.gff3" \
    --gff Chr5 Helixer "$D/out/chr5_unseen_20261208/helixer_chr5.gff3" \
    --gff Chr4 K5 "$S/replay/Chr4/dag_de_novo/pred.cds_only.gff3" \
    --gff Chr5 K5 "$S/replay/Chr5/dag_de_novo/pred.cds_only.gff3"
```

## Interpretation and independent checks

- For each exposure group sum the match, prediction and reference counts, then calculate `2 * matches / (predictions + references)`. Pool by summing counts on both chromosomes. A predicted chain has its own exposure class even if no reference annotation overlaps it.
- Window analyses require the full span of a chain, from its leftmost CDS start to its rightmost CDS end, to fit inside one union interval. The overlap of individual bases uses clipped coordinates. Intron chains omit transcripts with a single CDS. `gene_hits` includes any same-strand coding overlap, including a partial overlap with a boundary-crossing prediction.
- The visible-base analysis examines only CDS positions. An intron can contain Ns within a fully visible transcript. A gene with isoforms assigned to different visibility groups goes into the partial class. The column `visible_bp` repeats a whole-stage total in each group. Count that total only once.
- [Cross-tabulation](cds_grid.tsv) independently parses Ep4 predictions and references. Assign each chain to inside, outside or crossing the training span, then classify by its number of CDS bases covered by stored A/C/G/T. Intersect distinct chains within each combination. All three visibility groups reproduce the primary scoring script.
- `step3` uses only the 190,808 selected IDs across species. `b6` includes every positive-weight train window in the earlier B6 corpus. Step 2.5 does not add Ath windows outside Step 3. The comparison does not establish which sequences were used for upstream language model pretraining.
