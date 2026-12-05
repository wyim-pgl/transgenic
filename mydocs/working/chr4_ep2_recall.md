# Arabidopsis Chr4에서 DN 예측으로 EV 누락 456개 회수

2026-12-05. 같은 Step 3 Epoch 2 checkpoint에서 생성한 Chr4 예측을 사용했다. EV(evidence를 사용한 예측)의 3,045개 유전자를 유지하고, 같은 strand(가닥)의 EV 유전자 전체 구간과 한 염기도 겹치지 않는 DN(de novo 예측) 유전자 560개를 원형대로 추가했다. 후보를 선택하는 과정에서는 TAIR10을 읽지 않았다. 이 규칙은 Chr4 결과를 본 뒤 정한 탐색적 비교다.

## 회수와 비용

동일 strand에서 reference gene span(유전자 전체 구간)과 prediction CDS span(첫 CDS부터 마지막 CDS까지의 구간)이 1 bp 이상 겹치면 회수로 집계했다. 기존 EV에서 2,868/4,128개, 추가 후 3,324/4,128개다. 누락 1,260개 중 456개(36.2%)를 회수했고 804개가 남았다. 예측 쪽 적중은 2,814/3,045개에서 3,246/3,605개가 됐다. 더 엄격하게 실제 CDS 염기 간 겹침을 요구해도 reference 회수는 2,861개에서 3,314개로 증가했다. 두 기준 모두 정확한 transcript 구조 복원을 보장하지 않는다.

CDS base sensitivity(염기 재현율)는 72.5%에서 82.8%, precision(염기 정밀도)은 90.0%에서 88.6%로 바뀌었다. 구조 지표 다섯 개는 모두 상승했다. BUSCO complete는 239개에서 270개로 증가했다. 모집단은 eudicots_odb10의 2,326개이고 TAIR10 Chr4 자체의 complete는 386개, missing은 83.1%다. OMArk consistent는 84.53%에서 82.16%, partial은 7.16%에서 7.77%로 변했다. 실제 mRNA 레코드 수는 EV 3,456개이고 좌표 기준으로 중복을 제거한 CDS chain은 3,409개다. [전체 비교표](chr4_ep2_comparison.tsv)

## 타일 및 병합 감사

604개 타일의 valid EV 예측으로 원래의 후보 추출기를 다시 실행했다. 병합 전 4,079개 후보가 reference 유전자 2,871개에 적중했다. 최종 EV가 적중한 2,868개는 모두 그 안에 있었다. 아래 분류에서 prefix는 각 valid 타일 시작부터 마지막 후보의 끝까지로 정의한다. 그 사이의 모든 유전자가 예측됐다는 뜻은 아니다.

- 병합 전후 적중 여부가 바뀐 유전자 3개 중 추가 회수 0개.
- 모든 prefix 밖에 있던 645개 중 추가 회수 334개.
- 한 prefix에 유전자 전체가 들어 있던 518개 중 추가 회수 89개.
- 일부만 겹치거나 여러 prefix에 걸쳐 있던 94개 중 추가 회수 33개.

EV의 valid 타일 575개에서 마지막 예측 좌표의 median은 38,303 bp였다. DN은 566개로 중앙 두 값이 43,010과 43,113 bp다. 통상적인 median은 43,061.5 bp다. 저장된 타일 로그에는 성공한 경우의 종료 토큰이나 stop reason이 없어 EOS, 길이 제한, 실제 gene-free tail의 기여도를 각각 확정할 수 없다. [EV 누락 유전자별 분류와 회수 여부](chr4_ep2_ev_missing.tsv)

## 재현

pgl-gpu의 기존 Stage 4 환경에서 실행한다. 입력은 `/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome`이다. 아래 예시는 저장소 root를 기준으로 한다. WORK는 새 출력 경로가 들어갈 작업 디렉터리다. 두 GFF3의 gene ID와 각 feature 행은 원래 DN/EV 출처를 유지한다.

```bash
WG=/home/pgl/scratch1/wyim/wp5_decode/a2/step4_step3_v2_20261204/whole_genome
WORK=$(mktemp -d)
S4=notes/b6_wp5_prep_20261022/step4_unified_20261202
python "$S4/rescue_chr4_dn.py" "$WG" "$WORK/predictions"
python "$S4/audit_chr4_recall.py" "$WG" "$WORK/predictions" "$WORK/ev_missing.tsv"
gffcompare -r "$WG/ref_subset.cds_only.gff3" -o "$WORK/cmp" "$WORK/predictions/ev_dn_gap.cds_only.gff3"
python "$S4/step4_proteome_eval.py" --tg-gff3 "$WORK/predictions/ev_dn_gap.full.gff3" \
  --fasta "$WG/evaluated_genome.fa" --out-dir "$WORK/proteome" \
  --busco-lineage eudicots_odb10 --omark-db auto --omark-taxid 3702 \
  --proteome-sif /tmp/builddir/Sylvan_20260930_helixer.sif --cpus 4
```

실제 pgl-gpu 결과는 `/home/pgl/scratch1/wyim/wp5_decode/a2/chr4_ep2_dn_rescue_20261205.Njit1M/`에 있다. `predictions/ev_dn_gap.full.gff3`의 SHA-256은 `2fd84955787b91062f9dda0e2e24ed2f3ce3e028305de1429e769c2534d954ee`, CDS-only 출력은 `6ba03ce3b3ce73a3ea2d3093d00317e6a760724a9b03180d91b501fe41c1aa81`이다. 두 환경에서 해시가 일치했고 독립적인 bedtools 교차 검사에서 560개의 donor ID가 모두 일치했다. Full/CDS-only의 3,605개 유전자 모델을 각각 원본 feature 행과 대조했다.

Epoch 3–4 job `3727029`는 확인 시점에 PENDING (Priority)였다. 후속 비교는 새 holdout(분리해 둔 평가 집합)에서 이 규칙을 고정하고 회수율과 정밀도, 단백질 품질을 같이 평가한다.
