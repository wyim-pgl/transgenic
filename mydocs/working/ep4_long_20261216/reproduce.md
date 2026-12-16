# 위치 필터 결과 재현 순서

코드 버전은 [선별 및 점수 추출](https://github.com/wyim-pgl/transgenic/blob/198cf2ccd2014a5a77e7a963c1738cdbc696cc8c/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/ep4_long_panel.py), [학습과 개발 평가](https://github.com/wyim-pgl/transgenic/blob/eff2c55a8b5cbd91903b1be8d2dab81355f69529/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/ep4_long_filter.py), [holdout](https://github.com/wyim-pgl/transgenic/blob/8615e01543a3a977e4e210e556ceac6d45d0e399/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/eval_ep4_long_holdout.py), [두 염색체](https://github.com/wyim-pgl/transgenic/blob/c336a1d29dbb4522a4542609614dc671162ac7f8/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/eval_ep4_long_chrom.py) 순서다. 후속 버전에서 앞선 스크립트의 바이트가 동일함을 확인했다.

## 입력

- `A2`는 기존 Ep4 실행 자료가 있는 폴더, `BASE`는 그 아래 `dev_rc_seggate_20261205/out/ep4_3727029_20261209`이다. `RUN`, `NEW`, `R`은 각각 `ep4_kbest_20261214`, `ep4_precision_20261215`, `ep4_boundary_20261215`다. `FASTA`는 SHA-256 `63d56962ccbbdcc974950e5ccdc3e1d3d37a665f7161f658edcd3d19e9c63973`인 TAIR10이다. `L`은 재현용 새 출력 폴더다. 기존 산출물은 그대로 둔다.
- Python 3.12.15, PyTorch 2.14.0+cu126, NumPy 2.1.0, SciPy 1.18.0, DuckDB 1.5.5, Transformers 4.57.6과 gffcompare 0.12.6을 사용했다. `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`는 모두 1이었다. [공통 소스와 실행 폴더 지문](runtime.sha256)을 먼저 확인한다.
- `S4_DIR`, `V2S_DIR`, `TRANSGENIC_REPO_DIR`, `STEP25_DIR`을 `A2` 아래 각각 `step4_unified_20261202`, `boundary_refine_20261107/frozen_v2`, `src_head`, `step25_gate_20261202/scripts`로 설정한다. 기존 오프라인 모델 저장소를 사용한다. 아래 명령은 해당 소스 폴더에서 실행한 단계다.

## 실행

1. `ep4_long_panel.py`로 입력과 원래 점수를 추출했다. [입력 목록](train/manifest.json) SHA-256 `b23273850059e135bcbec4069ededa052bae846c82a91772d51b3e46cf0a5382`을 확인하고 CPU에서만 필터를 학습했다.

```bash
set -euo pipefail
python ep4_long_panel.py --a2 "$A2" --boundary "$R" --previous "$RUN" --out "$L/train"
CUDA_VISIBLE_DEVICES="" python ep4_long_filter.py --root "$L/train" --manifest-sha b23273850059e135bcbec4069ededa052bae846c82a91772d51b3e46cf0a5382 --frozen "$RUN/pilot/winner.json" --out "$L/policy.json"
```

2. [개발 중간 점수 목록](dev_logits.json)을 `$L/dev_logits.json`으로 제공했다. [고정한 필터](policy.json) 해시가 동일한 경우만 한 번 평가했다.

```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES="" python eval_ep4_long_filter.py --a2 "$A2" --base "$BASE" --boundary "$R" --frozen "$RUN/pilot/winner.json" --policy "$L/policy.json" --policy-sha 9e8f7cdc7b048d626fc02a848a0ea6179b99f530d371e7cc39ab88540a08c941 --logits "$L/dev_logits.json" --out "$L/dev"
```

3. [개발 판정](dev/report.json)과 [holdout 판정](holdout/report.json)은 뒤 단계에서 각각 파일 해시와 통과 여부를 다시 확인한다. 검증 결과가 다르면 다음 단계에 들어가지 않는다.

```bash
set -euo pipefail
python eval_ep4_long_holdout.py --root "$L" --a2 "$A2" --base "$BASE" --boundary "$R" --frozen "$RUN/pilot/winner.json"
for chrom in Chr4 Chr5
do
  python eval_ep4_long_chrom.py --root "$L" --a2 "$A2" --base "$BASE" --previous "$NEW" --fasta "$FASTA" --frozen "$RUN/pilot/winner.json" --chrom "$chrom"
done
```

## 계산 규칙

- [기존 구간](../ath_step3_overlap_20261215/regions.tsv)의 SHA-256은 `78710e641f38527f7213bd39e77291854a35912d92c628861b90fc2a6025e95e`이다. [기존 채점기](../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/score_ath_exposure.py#L50-L98)의 `chains`로 참조와 예측을 읽고 `scores`에 영역별 좌표를 전달했다. `summarize`로 두 염색체의 수를 합쳤다. 염기 단위 비교는 영역 안쪽만 반영한다. 전사체는 같은 가닥이며 CDS 전체가 하나의 연속 영역 안에 들어갈 때 센다. 기존 Ep4와 Helixer의 GFF3 위치는 [이전 재현 절차](../ath_step3_overlap_20261215/reproduce.md), 파일별 지문은 [이번 입력표](chrom/input_hashes.tsv)에 있다.
- 지정 시험 영역은 Chr4에 하나, Chr5에 네 개의 1,032,192 bp 블록으로 나눴다. Chr5의 붙어 있는 두 블록은 전체 비교에서 하나의 연속 영역이다. 별도 블록별 합계와 경계를 합친 전체의 참조·예측·일치 수는 네 방법 모두 같았다.
- 융합 대조에서는 각 예측을 가닥과 겹친 참조 유전자의 비중복 구간 조합으로 묶었다. 이 조합이 K=5에 없을 때만 새로운 융합으로 셌다. 각 새 구조가 먼저 나온 타일을 `filtered.jsonl`에서 확인하고, 같은 타일의 원본 K=5 `tiles_dag_de_novo.jsonl`과 비교했다. 염색체 좌표로 바꿀 때는 구간 양 끝에 `ws`를 더한다. 같은 가닥에서 겹치는 코딩 염기가 한 개 이상이면 기존 위치로 분류한다. [집계표](chrom/fusion_changes.tsv)의 `filtered_only_sets`는 새로운 참조 조합 수, `exact_structure_not_in_k5`는 참조 조합이 같아도 예측 경계가 다르면 포함한 구조 수다.
