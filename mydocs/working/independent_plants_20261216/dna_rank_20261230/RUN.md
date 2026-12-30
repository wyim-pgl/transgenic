# 재현 절차와 입력 확인

[설계](../../../plans/archives/dna_rank_20261230.md) · [결과](README.md) · [기준 데이터](../PROTOCOL.md) · [분석 코드](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_dna_rank.py)

## 데이터 구분

- 9종 학습용 2,304개 창과 2개 평가 세트는 별도 파일이다. 표적 종이나 분석 구간 번호는 후보 특징에 들어가지 않는다. 같은 모델에서 나온 후보끼리 비교한다. 마스크나 근거 자료 채널은 열지 않고 `de_novo` 점수만 읽는다.
- 12월 28일에 점수가 저장된 4종 6개 염색체를 모두 쓴다. [해시와 범위](cache.tsv)의 Ep4와 WG 행은 같은 서열에 대한 두 점수다. 61,440 bp 창, 30,720 bp 간격으로 만든 결과다. 마지막 창은 염색체 끝에 맞췄다. 파일별 SHA-256과 시작·끝 좌표를 확인한다. 12월 16일 104개 염색체의 GH200 예측과 12월 28일 RTX 4090의 예측은 각각 별도 비교군이다.
- [학습 점수](training.sha256)는 2,304개, [별도 창 점수](window_inputs.tsv)는 342개 파일이다. 두 목록은 이번에 만든 고정 기록이다. 기존 epoch 3 가중치와 Ep4 입력 기록을 대조하고 WG 출력 점수에서 당시 방법의 결과를 재현했다. GPU에서 원시 점수를 새로 계산하지 않았다.
- 기존 4종 원자료와 이전 작업의 점수는 연구실 보관본이다. 원래 작업의 파일 형식, 좌표, 비교 대상을 검증하는 기능이 포함되어 있다.

## 실행

pgl-gpu의 저장소 최상위에서 아래 명령을 실행한다. 기존 Python 환경 두 개를 사용했다. 분류기를 학습하고 예측하는 E는 Python 3.12.5, scikit-learn 1.5.2, NumPy 1.26.4다. P는 기존 transgenic_wp5의 Python 3.12.15, NumPy 2.1.0이다. 각 실험이 쓰는 위치를 분리한다. CPU 병렬도는 동시에 실행 중인 다른 작업에 따라 조정할 수 있다.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205
B=mydocs/working/independent_plants_20261216
A=/home/pgl/scratch1/wyim/wp5_decode/a2
E=/home/pgl/scratch1/wyim/bin/miniforge/envs/esm3/bin/python
P=/home/wyim/micromamba/envs/transgenic_wp5/bin/python
R=/data/sda1/wyim/transgenic_benchmark_20261216
C=/data/sda1/wyim/wg_ind_cache_20261228
L=/data/sda1/wyim/transgenic_followup_free_20261229
W=$(mktemp -d /data/sda1/wyim/transgenic_dna_replay.XXXXXXXX)
mkdir "$W/eval"
"$E" "$D/plant_dna_rank.py" "$R" "$B" "$A/ep4_kbest_20261214" "$C" "$W/pred" --workers 7
"$E" "$D/dna_windows.py" "$A" "$W/windows"
cmp "$W/windows/training.tsv" "$W/pred/training.tsv"
"$P" "$D/plant_dna_eval.py" "$R" "$B" "$A" "$W/eval"
"$P" "$D/plant_dna_eval.py" "$R" "$B" "$A" "$W/eval" --predictions "$W/pred"
for sp in Vpi Pse Zjp; do
"$P" "$D/plant_dna_eval.py" "$R" "$B" "$A" "$W/eval" --predictions "$W/pred" --species "$sp" --reads "$L"
done
```

실제 보관 위치는 pgl-gpu의 `/data/sda1/wyim/transgenic_dna_rank_20261230`이다. 6개 염색체의 GFF3는 `pred/`, 대조표와 추가 보정은 `scoring/eval/`, 창별 최종 대조는 `sealed/windows/`에 있다. 원래 파일을 수정하지 않고 재검산한다.

## 결과 파일 읽기

- [6개 염색체](pilot.tsv), [비교 차이](comparison.tsv), [GFF3 해시](predictions.tsv), [추가 비교군](previous.tsv). 종별 F1은 고유 CDS 구조 집합을 기준으로 한다. macro는 4종에 같은 가중치를 주며 정확한 전사체 복구와 손상은 합계다. 95% 구간은 염색체 내 1 Mb 블록을 짝지어 10,000번 뽑았다.
- [창별 점수](window_scores.tsv), [대응 비교](window_paired.tsv), [각 창의 건수](window_counts.tsv), [학습 자료 수](training.tsv). 각 창을 따로 채점해 정확 구조, 예측, 참조 수를 합쳤다. 신뢰구간은 같은 종·염색체에서 겹치는 창을 하나의 구간으로 연결해 종별로 10,000번 재표집했다. 길이별 결과를 따로 표시했다.
- [전체 후보의 상한](ceiling.tsv), [Arabidopsis의 보정 결과](transfer.tsv), [입력 파일 해시](step0_inputs.tsv). 이 두 비교는 새 DNA 모델의 성능과 별도다.
- [읽기 지지](reads.tsv). 같은 염색체와 가닥에서 전체 intron chain(인트론 위치와 순서) 및 양 끝을 연속해서 덮는 read가 2개 이상인 구조를 센다. 각 종의 원래 전체 자료도 다시 계산해 12월 29일의 분모와 지지 수를 확인했다. 6개 염색체 비교에는 해당 범위에 속하는 구조만 남겼다.

## 점수 보관본의 재현성

[학습 점수 2,304개](training.sha256)와 [검증용 점수 342개](window_inputs.tsv)의 해시는 이번 실행에서 고정했다. 이전 검증용 점수는 파일별 원본 해시가 별도로 없었다. 기존 Ep4 입력 기록과 WG epoch 3 가중치의 해시를 확인하고 12월 27일의 원래 채점기로 동일한 점수를 다시 읽었다. 당시의 `wg_only_epoch_3_1.0` 조건에서 두 세트 모두 전체 지표와 장구간 지표가 저장된 보고서와 일치했다. 이 대조는 당시 평가에 쓴 점수와의 일관성을 확인한다. 가중치부터 새로 추론한 결과와의 일치는 확인하지 않았다.

- WG 가중치 SHA-256은 `09229861bab56e079b794ac8d56e4ae0a309bfed3488bafe4f92ecfc9c237332`이다.
- 기존 `eval_wg_pipeline.py`에서 `decode_and_score_bundle`에 de_novo, epoch_3/s100, ig_shift 0.4를 사용했다. 기존 보고서와 재검산에서 holdout F1은 0.422018, valid240은 0.356736이었다. 새로 학습한 후보 채점기에는 이 이동량을 적용하지 않았다.
- 새 채점기를 다시 학습한 후 342개 창의 예측 수와 정답 수, 두 묶음의 길이별 F1을 비교했다. 차이는 0건이었다. [내부 연결과 끝점 진단](misses.tsv) 및 [추가 후보 진단](recovery.tsv)은 기본 결과를 재현한 뒤 진행했다.

## 시험

pgl-gpu의 transgenic_wp5와 b5tools 환경을 사용한 CPU 전체 회귀 시험에서 1,085개가 통과하고 7개를 건너뛰었다. GPU가 없어 pin_memory 경고 4건이 나왔다. WON에서는 기존 외부 자료 경로, DuckDB 및 checkout 구조 때문에 생긴 21개 실패와 수집 오류 1건이 그대로 남았다. 새 실패는 없었다.
