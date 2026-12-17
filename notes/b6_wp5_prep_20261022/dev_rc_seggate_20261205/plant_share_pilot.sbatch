#!/bin/bash
set -euo pipefail
umask 077
date -Is
export R=/work/nvme/bilv/wcyim/transgenic
export DD="$R/independent_plants_20261216"
cd "$DD"
export SIF="$R/../containers/transgenic-ngc-26.08.sif"
test -z "$(find "$DD/a2" -type l -print -quit)"
cd "$DD/manifest"
echo '2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256'|sha256sum -c -
sha256sum -c locked.sha256
cd "$DD/a2"
sed -E '/test_step0_modes_and_refinement.py/d;s,  /home/pgl/scratch1/wyim/wp5_decode/a2/,  ,' ../manifest/tg_code.sha256 |sha256sum -c -
cd "$DD"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
test -n "${SOURCE_COMMIT:?}"
cd "$DD"
echo "9ffa55ad458dae2b19e4f70c2af9ceb7f89e12cd08fdc753d96eca1708e9426c  pilot/preflight_evidence.npz"|sha256sum -c -
echo "43afacbec2bbd43adef688a0ac34a6308afe6a6e9ba0acb8f977ec10898bb629  a2/independent_20261216/pilot/ath1.fa"|sha256sum -c -
echo "2d5d1093b5e1f9b40efd06755259bdfda3540b227a3fdf8b53f6446fde2465af  src/$SOURCE_COMMIT/plant_share.py"|sha256sum -c -
apptainer exec --nv --cleanenv --bind "$DD:/bench" --bind "$R/repo_b6_a2_a4b37ca/HFmodels:/hf:ro" "$SIF" bash -s -- "$SOURCE_COMMIT" <<'IN19'
set -euo pipefail
cd /bench
export A2=/bench/a2
export D="$A2/dev_rc_seggate_20261205" S4_DIR="$A2/step4_unified_20261202" STEP2_DAG_DIR="$A2/dev_rc_seggate_20261205" V2S_DIR="$A2/boundary_refine_20261107/frozen_v2" TRANSGENIC_REPO_DIR="$A2/src_head" STEP25_DIR="$A2/step25_gate_20261202/scripts"
export Z="$A2/step0_modes_refinement_20261216"
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
export PYTHONPATH="$D:$Z/src:$A2/ep4_long_20261216/src_c336a1d29dbb4522a4542609614dc671162ac7f8:$A2/src_head/src:$S4_DIR:$STEP25_DIR:$V2S_DIR"
export HF_HOME=/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_MODULES_CACHE=/tmp/hfc_$$
export TOKENIZERS_PARALLELISM=false

cd "/bench/src/$1"
python -u - <<'PY'
import time, json, resource, hashlib, os
from pathlib import Path
import numpy as np, torch
import plant_ep4_dna as dna
import plant_channels as c
import plant_share as pair
from plant_refine import filtered
c.checked_modules()
a2=Path(os.environ["A2"])
seq=dna.S4.read_fasta(a2/"independent_20261216/pilot/ath1.fa")["Chr4"]
with np.load("/bench/pilot/preflight_evidence.npz",allow_pickle=False) as f:
    protein,rna=f["protein"],f["assembly_proxy"]
assert len(seq)==len(protein)==len(rna)==1032192
torch.set_float32_matmul_precision("highest")
m,ctx=dna.cache.load_ep4(a2)
m.eval().requires_grad_(False)
spec=dna.cache.oof.RE.load_b6_track_spec(str(a2/"src_head"))
tiles=dna.S4.plan_tiles({"Chr4":len(seq)},61440,30720)
times=[0.,0.]
differences=0
with torch.inference_mode():
    for i,t in enumerate(tiles):
        a,b=t["start0"],t["end0"]
        x=seq[a:b]
        items={"TG_PROT":c.Lookup(i,dict(protein=protein[a:b])),
               "TG_EV":c.Lookup(i,dict(assembly_proxy=rna[a:b],protein=protein[a:b]))}
        results={}
        for strategy in ((0,1) if i%2==0 else (1,0)):
            t0=time.monotonic()
            if strategy==0:
                r={k:dna.cache.oof.RE.encode_fwd_rc_logits(m,ctx,x,i,lk,spec,is_denovo=False,
                        model_len=len(x),w_rc=.25,max_bnd_boost=.15) for k,lk in items.items()}
            else:
                r=pair.paired_logits(dna,m,ctx,spec,x,i,items,verify=(i==0))
            results[strategy]={}
            for k,logits in r.items():
                gsf=filtered(x,logits,None,"evidence_on" if k=="TG_EV" else "de_novo")
                results[strategy][k]=[hashlib.sha256(u.tobytes()).hexdigest() for u in logits]+[gsf]
            if i:
                times[strategy]+=time.monotonic()-t0
        assert results[0]==results[1]
        differences+=int(results[0]["TG_PROT"]!=results[0]["TG_EV"])
        print("PAIR_PARITY",i+1,round(times[0],3),round(times[1],3))
    assert len(tiles)==33 and differences>0
    print("PARITY_OK",len(tiles),differences,times,torch.cuda.max_memory_allocated(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
PY
IN19
date -Is
