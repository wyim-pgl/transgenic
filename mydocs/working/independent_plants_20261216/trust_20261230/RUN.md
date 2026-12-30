# Patch_HEL 실행과 검산

[검증한 코드](https://github.com/wyim-pgl/transgenic/commit/22783e82ccfbdb8080fdce31ac239f723a283f79) · [정량 결과](README.md) · [기존 실험 기록](../execution/README.md)

## 주석 한 세트 보정

저장소 최상위에서 실행한다. 같은 조립본의 압축하지 않은 FASTA와 기존 Helixer, TransGenic 네 조건의 GFF3가 필요하다. 각 GFF3에서 CDS의 첫 phase(번역 시작 위치)가 지정돼 있어야 한다. Helixer는 유전자마다 고유한 단일 전사체가 있어야 한다. 아래 예시는 기존 4종 중 Vpi다. 다른 자료에는 해당 파일을 순서대로 지정한다.

```bash
set -euo pipefail
D=notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205
B=mydocs/working/independent_plants_20261216
R=/data/sda1/wyim/transgenic_benchmark_20261216
P=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
sp=Vpi
T="$R/results/$sp"
"$P" "$D/patch_helixer.py" "$R/prepped/$sp/nuclear.fa" "$T/HEL/pred.gff3" "$T/ep4/ANN/TG_DN/pred.gff3" "$T/ep4/HEL/A1_HEL/pred.gff3" "$T/ep4/HEL/B_lr_ont_HEL/pred.gff3" "$T/ep4/HEL/Hybrid_HEL/pred.gff3" "$sp.patch.gff3"
sha256sum "$sp.patch.gff3"
```

TG_DN은 ANN을 실행한 작업에 함께 저장된 무조건부 DNA 출력이다. 보정에는 참조 주석과 장독을 쓰지 않는다. 도구는 서로 다른 입력 파일 5개를 요구하며, 같은 voter(후보를 제시하는 모델) 안에서 반복된 동일 CDS 구조는 한 번만 센다. 이름이 이미 있는 출력 파일은 덮어쓰지 않는다. 임시 파일과 출력은 hard link(같은 파일을 가리키는 별도 이름)를 지원하는 같은 파일 시스템에 둔다.

**출력 범위**는 비교에 사용하는 CDS 구조다. 새 gene, mRNA, exon, CDS ID를 부여하고 CDS 좌표에서 exon과 후속 phase를 계산한다. 원래의 UTR(비번역 구간), 속성, ID가 필요한 주석 배포에는 원본을 따로 보존한다. [frozen.tsv](frozen.tsv)의 Patch_HEL 행과 해시를 비교할 수 있다.

## 원자료 없이 F1 차이 재계산

Python과 NumPy를 사용할 수 있는 저장소 최상위에서 실행한다. 블록 합계를 대조한 뒤 새 작업 폴더에만 결과를 쓴다. 원래 비교는 Python 3.12.15와 NumPy 2.5.4를 사용했다.

```bash
set -euo pipefail
D=notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205
B=mydocs/working/independent_plants_20261216
O="$B/trust_20261230"
(cd "$O" && sha256sum -c SHA256SUMS)
W=$(mktemp -d "$O/recheck.XXXXXXXX")
cp "$O"/{scores,blocks,pairs,frozen}.tsv "$W/"
PYTHONPATH="$D" python3 -c 'from pathlib import Path; from plant_trust_eval import summarize; import sys; summarize(*map(Path,sys.argv[1:]))' "$B" "$W"
cmp "$O/summary.tsv" "$W/summary.tsv"
cmp "$O/contrasts.tsv" "$W/contrasts.tsv"
```

## 연구실에서 전체 예측과 검증 재실행

pgl-gpu의 기존 transgenic_wp5 환경(Python 3.12.15, NumPy 2.1.0)에서 실행했다. 첫 절의 D, B, R, P를 설정한 뒤 아래 명령을 사용한다. 아래 작업은 이미 생성한 예측, 창별 호출, 참조 주석, 정렬 구간과 이전 분석의 read 채점기가 필요하다. 기존 파일을 공개 저장소에 복사하지 않았다.

```bash
I=/home/pgl/scratch1/wyim/wp5_decode/a2/independent_20261216/incoming
L=/data/sda1/wyim/transgenic_followup_free_20261229
W=$(mktemp -d /data/sda1/wyim/transgenic_trust_replay.XXXXXXXX)
mkdir "$W/eval"
for sp in Vpi Pse Zjp Cro; do
"$P" "$D/plant_trust.py" "$R" "$B" "$I" "$sp" "$W/pred/$sp"
done
awk 'NR==1 || FNR>1' "$W"/pred/*/frozen.tsv > "$W/frozen.tsv"
cmp "$W/frozen.tsv" "$B/trust_20261230/frozen.tsv"
for sp in Vpi Pse Zjp Cro; do
"$P" "$D/plant_trust_eval.py" "$R" "$B" "$W/pred" "$sp" "$W/eval"
done
for sp in Vpi Pse Zjp; do
"$P" "$D/plant_trust_eval.py" "$R" "$B" "$W/pred" "$sp" "$W/eval" --reads "$L"
done
for unit in scores blocks pairs reads; do
awk 'NR==1 || FNR>1' "$W"/eval/*."$unit".tsv > "$W/$unit.tsv"
cmp "$W/$unit.tsv" "$B/trust_20261230/$unit.tsv"
done
```

- 전장 출력은 pgl-gpu의 `/data/sda1/wyim/transgenic_trust_20261230/follow/pred/<종>/<조건>.gff3`에 있다. 최초 실험과 후속 실험은 별도 디렉터리다.
- 장독 채점은 12월 29일의 `compute_lr_chain_support.py`와 `leaf_reads.py`를 재사용했다. 두 파일의 해시, [정렬과 제외 목록 10개 파일의 해시](reads.sha256), 원래 3종의 분모와 지지 수를 확인한다. 새 해시는 이번 검산 시점의 파일을 고정한다. 원시 데이터를 다시 정렬하지 않았다.
- [채점기](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_trust_eval.py)는 4개 종의 27개 조건, 1,510개 블록의 40,770행, 268개 짝 비교, 3종의 장독 지지율 81행을 산출한다. `contrasts.tsv`에는 종별 비교와 67개 평균 비교를 함께 실었다.

## 회귀 시험과 검토

- pgl-gpu에서 transgenic_wp5, b5tools의 seqkit 2.13.0, 실제 TAIR10 FASTA로 만든 인덱스와 저장소의 standardize_gff.py를 사용했다. CPU에서 `python -m pytest -q -p no:cacheprovider --continue-on-collection-errors`를 실행했다. 원본 1,062개, 최종 1,073개가 통과했다. 양쪽 모두 7개 건너뜀, GPU를 사용하지 않아 pin_memory 경고 4개가 있었다.
- WON의 Python 3.12에서는 기존에 필요한 DuckDB와 외부 비교 도구 경로가 없고 worktree의 .git은 일반 파일이다. 원본과 변경본의 실패 21건, 수집 오류 1건은 같은 목록이었다. plant 관련 시험은 84개 통과, 3개 건너뜀이다.
- 별도 검토에서 기존 주석이 없는 contig(연속 조립 서열), 서로 다른 ID에 반복된 같은 좌표, 압축 출력 확장자, 장독 제외 목록 검증을 점검했다. 수정 후 관련 시험과 4종의 GFF3 해시를 다시 확인했다.
