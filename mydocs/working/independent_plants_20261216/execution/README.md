# 실행 명령과 환경 확인

이 기록은 2026-12-16에 실행한 명령이다. 경로와 해시는 당시 서버에 대응한다. 이미 결과가 있는 폴더에서는 재실행하지 않는다.

[입력과 97개 조건](../PROTOCOL.md) · [pgl-gpu 패키지](gpu_runtime.tsv) · [GB10 패키지](gb_runtime.tsv)

- pgl-gpu는 micromamba 2.8.1, GB10은 2.9.0이다. `source`가 `micromamba`인 행은 환경 관리자 기록이며 `python`은 Python에서 조회한 버전이다. ANNEVO 환경의 setuptools는 각각 84.0.0과 80.9.0이다. torchmetrics 0.8.2가 사용하는 pkg_resources 때문에 실행 시 80.9.0으로 고정했다. 최초 매니페스트의 버전 표는 보존했다. GB10의 기존 os-bio-python은 이번 분석에 쓰이는 도구만 발췌했다.
- [정렬 준비](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/prepare_plant_pairs.sh)와 [HISAT2 및 StringTie](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/align_plant_pairs.sh)의 입력은 short_input뿐이다. 검증용 RNA는 분리한다.
- Pronghorn에서 [miniprot](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_miniprot.sbatch), [GALBA](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_galba.sbatch), [BRAKER3](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_braker.sbatch)를 실행한다. [DeltaAI 배열](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_ep4_dna.sbatch)은 36개 작업에서 47,334개 창의 원시 출력을 저장한다.
- pgl-gpu에서는 아래 환경 변수로 각 작업을 별도 셸에서 실행했다. 표준 출력과 오류를 `$W/logs/<작업명>.log`에, 종료 코드를 같은 이름의 `.exit` 파일에 저장했다. 개별 작업의 종료 확인과 예측별 최종 검증은 구분한다.

```bash
set -euo pipefail
export PATH="/home/wyim/bin:$PATH"
export MM=/home/wyim/bin/micromamba MAMBA_ROOT_PREFIX=/home/wyim/micromamba
export B=/data/sda1/wyim/transgenic_benchmark_20261216 W=/home/pgl/scratch1/wyim/wp5_decode/a2/independent_20261216
export A2=/home/pgl/scratch1/wyim/wp5_decode/a2
export D="$A2/dev_rc_seggate_20261205" S4_DIR="$A2/step4_unified_20261202" STEP2_DAG_DIR="$A2/dev_rc_seggate_20261205" V2S_DIR="$A2/boundary_refine_20261107/frozen_v2" TRANSGENIC_REPO_DIR="$A2/src_head" STEP25_DIR="$A2/step25_gate_20261202/scripts"
export Z="$A2/step0_modes_refinement_20261216" P=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
cd "$W"
```

## Helixer

```bash
cd "$W/manifest"
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256"|sha256sum -c -
sha256sum --quiet -c locked.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c comparator_models.sha256
sha256sum --quiet -c tg_code.sha256
cd "$W"
for sp in Pse Vpi Cro Zjp; do
  fa="$B/prepped/$sp/nuclear.fa"
  out="$B/results/$sp/HEL"
  echo "START HEL $sp $(date -Is)"
  (
export SINGULARITYENV_TF_XLA_FLAGS="--tf_xla_auto_jit=0"
export SINGULARITYENV_XLA_FLAGS="--xla_gpu_cuda_data_dir=/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc"
export SINGULARITYENV_OMP_NUM_THREADS=4
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH=true
export SINGULARITYENV_PREPEND_PATH=/home/wyim/.local/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin
mkdir -p "$out";test ! -f "$out/pred.gff3"
singularity exec --nv --cleanenv --bind "$fa:/genome.fa:ro" --bind "$out:/out" --bind /home/wyim/.local:/home/wyim/.local:ro "$B/models/Sylvan_20260930_helixer.sif" /opt/envs/helixer/bin/Helixer.py --fasta-path /genome.fa --model-filepath /usr/local/src/Helixer/models/land_plant.h5 --subsequence-length 64152 --overlap-offset 32076 --overlap-core-length 48114 --batch-size 8 --no-multiprocess --temporary-dir /out --gff-output-path /out/pred.gff3
test -s "$out/pred.gff3";sha256sum "$out/pred.gff3"; awk -F'\t' '$1!~/^#/ && $3=="gene"{n++} END{print "GENES",n;exit n==0}' "$out/pred.gff3";echo HELIXER_COMPLETE
  )
  echo "CLOSED HEL $sp $(date -Is)"
done
echo BATCH_DONE

```

## ANNEVO

```bash
cd "$W/manifest"
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256"|sha256sum -c -
sha256sum --quiet -c locked.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c comparator_models.sha256
sha256sum --quiet -c tg_code.sha256
cd "$W"
for sp in Zjp Cro Pse Vpi; do
  fa="$B/prepped/$sp/nuclear.fa"
  out="$B/results/$sp/ANN"
  echo "START ANN $sp $(date -Is)"
  (
export PATH="$HOME/micromamba/envs/tg_ann233/bin:$PATH"
cd "$W/src/ANNEVO"
mkdir -p "$out"; test ! -e "$out/pred.gff3";test ! -e "$out/work"
mkdir -p "$out/work"
python annotation.py -g "$fa" -m "$W/src/ANNEVO/saved_model/ANNEVO_Magnoliopsida.pt" -l Magnoliopsida -o "$out/pred.gff3" --batch_size 32 -t 4 --num_workers 2 --tmp_path "$out/work" --comp
test -s "$out/pred.gff3";sha256sum "$out/pred.gff3";awk -F'\t' '$1!~/^#/ && $3=="gene"{n++} END{print "GENES",n;exit n==0}' "$out/pred.gff3";echo ANNEVO_COMPLETE
  )
  echo "CLOSED ANN $sp $(date -Is)"
done
echo BATCH_DONE

```

## Tiberius

```bash
cd "$W/manifest"
echo "2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89  locked.sha256"|sha256sum -c -
sha256sum --quiet -c locked.sha256
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c comparator_models.sha256
sha256sum --quiet -c tg_code.sha256
cd "$W"
for sp in Zjp Cro Vpi Pse; do
  fa="$B/prepped/$sp/nuclear.fa"
  out="$B/results/$sp/TIB"
  echo "START TIB $sp $(date -Is)"
  (
export PATH="$HOME/micromamba/envs/tg_tib210/bin:$PATH"
cd "$W/src/Tiberius";mkdir -p "$out"
test ! -f "$out/pred.gff3"
export TF_FORCE_GPU_ALLOW_GROWTH=true TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=2
python tiberius.py --genome "$fa" --model_cfg angiosperms --seq_len 200070 --batch_size 1 --group_size_limit 60000000 --no_softmasking --out "$out/pred.gff3"
test -s "$out/pred.gff3";sha256sum "$out/pred.gff3";awk -F'\t' '$1!~/^#/ && $3=="gene"{n++}END{print "GFF_GENES",n;exit n==0}' "$out/pred.gff3";echo TIBERIUS_COMPLETE
  )
  echo "CLOSED TIB $sp $(date -Is)"
done
echo BATCH_DONE

```

## HISAT2 인덱스

```bash
export PATH="$HOME/micromamba/envs/tg_rna/bin:$PATH";cd "$B"
sha256sum -c "$W/manifest/inputs.sha256"
for sp in Vpi Pse Zjp Cro;do
 path="$B/prepped/$sp"
 mkdir -p "$path/index"
 hisat2-build -p 5 "$path/nuclear.fa" "$path/index/genome" > "$path/index/build.log" 2>&1 || { tail -n 15 "$path/index/build.log";exit 1; }
 ls -lh "$path/index"/genome*.ht2 |wc -l
 test "$(find "$path/index" -name 'genome.*.ht2' -size +0c|wc -l)" = 8
 hisat2-inspect -s "$path/index/genome" > "$path/index/summary"
 grep -c '^Sequence-' "$path/index/summary";sha256sum "$path/index"/*.ht2 > "$path/index/index.sha256"
 echo "INDEX_VERIFIED $sp";date -Is
done;echo HISAT2_INDEX_DONE
```

## OrthoDB 단백질

```bash
mkdir -p "$B/protein"
source=/home/pgl/scratch1/wyim/transgenic_data/orthodb_filtered_stage2/odb12_Viridiplantae.filtered.fa.gz
cd "$B/protein"
echo "fa0795b60ea8460f0f8956ca91ec64914d96e6689dd8441d0be98ce448e1c25f  $source"|sha256sum -c -
echo "b95a2ef35b71b0bd595c185ea7843a1c3c5ed3b4712cc17f62aa43aa0de3de77  $W/manifest/odb12_exclude.tsv"|sha256sum -c -
for grp in all minus_vitis;do
 f=odb12_$grp.faa
 test ! -e "$f"; test ! -e "$f.part"
 if [ "$grp" = all ]; then
  pigz -p 2 -dc "$source" |LC_ALL=C awk '/^>/{sub(/[ \t].*$/,"");if($0!~/^>[0-9]+_[0-9]+:[[:alnum:]]+$/)exit 2;n++}{print}END{if(n!=12115085)exit 3}' >"$f.part"
 else
  LC_ALL=C awk '/^>/{keep=($0!~/^>(29760|96939|103349)_/);n+=keep} keep{print}END{if(n!=12024281)exit 3}' odb12_all.faa >"$f.part"
 fi
 mv "$f.part" "$f";sha256sum "$f"|tee "$f.sha256"; echo COMPLETE "$f" ;date -Is
done
echo PROTEIN_DB_READY
```

## RNA 수집

장독은 `kind=long`, short RNA는 `kind=short_input`이다. 아래는 장독 명령이다.

```bash
export PATH="$HOME/micromamba/envs/tg_archive/bin:$PATH"
cd "$B/rna"
echo "939b9f3d2541ff82e3d17de653272fb62953ef305cf9382fe76b758e9dbe14e0  $W/manifest/rna_roles.tsv"|sha256sum -c -
awk -F'\t' -v kind=long 'NR>1 && ($2==kind || (kind=="long" && $2!="short_input")) {print $1,$2,$5,$NF}' "$W/manifest/rna_roles.tsv" |
while read -r sp role run url;do
 mkdir -p "$sp/$role/$run"
 f="$sp/$role/$run/$run.sra"
 if [ -s "$f" ] && [ -s "$f.sha256" ]; then sha256sum --quiet -c "$f.sha256"; continue;fi
 echo "BEGIN $run $url $(date -Is)"
 curl -fLsS --max-time 90 --connect-timeout 20 --retry 3 -I "$url" -o "$f.headers"
 expected=$(tr -d '\r' <"$f.headers"|awk 'tolower($1)=="content-length:" {n=$2} END{print n}')
 test "$expected" -gt 0
 curl -fLsS --connect-timeout 20 --retry 6 --retry-delay 10 --retry-all-errors --max-time 6000 --speed-limit 128 --speed-time 180 -C - "$url" -o "$f.part"
 test "$(stat -c %s "$f.part")" = "$expected"
 mv "$f.part" "$f"
 vdb-validate "$f" > "$f.validation.log" 2>&1 || { tail -n 9 "$f.validation.log";exit 11; }
 sha256sum "$f" |tee "$f.sha256"
 echo "VALIDATED $run $expected $(date -Is)"
done
echo SRA_BATCH_COMPLETE
```

## 장독 중복 확인

```bash
export PATH="$HOME/micromamba/envs/tg_archive/bin:$PATH"
cd "$B/rna"
mkdir "$B/rna/lr_audit"
for r in SRR16979014 SRR16991519; do
 if [ "$r" = SRR16979014 ];then kind=lr_holdout;else kind=lr_duplicate_check;fi
 f="Zjp/$kind/$r/$r.sra"
 sha256sum -c "$f.sha256"
 vdb-dump "$f" -T SEQUENCE -C READ -f tab | LC_ALL=C awk '{s+=length($0)}{print}END{print NR,s>"/dev/stderr"; if (NR!=8187356 || s!=17782907938) exit 1}' |sha256sum |tee "lr_audit/$r.read.sha256"
 echo "CHECKED $r $(date -Is)"
done
if cmp -s lr_audit/SRR16979014.read.sha256 lr_audit/SRR16991519.read.sha256;then echo IDENTICAL_SEQUENCE_STREAMS;else echo DIFFERENT_SEQUENCE_STREAMS;fi
```
