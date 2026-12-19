# 식물 네 종의 전장 구조 평가

2026-12-18 채점, 12월 19일 단백질 검증. [단백질 101건](protein/README.md) · [고정한 예측 97개](../execution/predictions.tsv) · [조건별 점수](overview.tsv) · [종별 원시 지표](structural.tsv) · [입력 조건](../PROTOCOL.md)

**DNA만 사용한 전사체 F1의 네 종 평균은 ANNEVO 0.4010, Tiberius 0.3840, Helixer 0.3059, TransGenic 0.2729였다.** Helixer는 TransGenic보다 정확한 구조를 6,891개 더 찾았고 참조와 일치하지 않는 구조도 15,075개 더 냈다. 두 차이의 합이 원래 예측 수 차이 21,966개다. 참조에 없는 구조에는 다른 경계로 예측한 유전자나 실제 미주석 유전자가 섞일 수 있다.

![도구별 전사체 F1과 외부 예측 보정에 따른 변화](figure/structural_comparison.png)

**A** 빈 원은 종별 전사체 F1, 마름모는 네 종의 산술평균이다. 가로선은 종별 최솟값과 최댓값을 잇는다. **B** 같은 도구의 원본과 비교한 보정 후 평균 F1의 변화다. 원은 경계 점수, 삼각형은 합성 채널, 네모는 두 방법을 결합한 보정이다. 선은 95% 구간이다. [벡터 그림](figure/structural_comparison.svg) · [재생성 코드](figure/structural_comparison.py)

[검산한 Excel 파일](plant_benchmark.xlsx)에는 주요 지표, 종별 비교, 반복서열별 관측, 원본 및 가상 필터와 GPU 시간이 있다. 첫 시트의 Vpi, Pse, Zjp, Cro는 각각 *Vitis piasezkii*, *Periploca sepium*, *Zoysia japonica*, *Cyperus rotundus*다. [입력 코드](../manifest/runs.tsv)의 `TG_DN`, `TG_PROT`, `TG_EV`, `TG_LR`은 TransGenic의 DNA, 단백질, RNA와 단백질, 장독 조건이다. `HEL`, `ANN`, `TIB`, `BR3`, `GAL`, `MP`는 Helixer, ANNEVO, Tiberius, BRAKER3, GALBA, miniprot 순이다. [반복서열 필터별 정답 손익](../repeat/evidence/README.md)은 원래 점수에서 분리했다. 큰 원표인 블록별 집계, 구조별 근거 및 교차 집계는 별도 TSV에 있다.

## 점수를 읽는 방법

전사체 F1은 단백질 코딩 영역인 CDS 전 구간의 일치를 평가한다. 염색체, 가닥 및 모든 구간의 양끝이 같아야 일치다. UTR(비번역 영역)은 포함하지 않는다. 같은 구조를 가진 ID가 여러 개면 한 번만 센다. 네 종의 참조는 코딩 유전자 129,025개, 고유 CDS 구조 145,371개다. 각 종에서 F1을 계산하고 평균을 낼 때 종별 가중치는 같다. 개수는 종별 합이다.

- [구조별 점수](structural.tsv)의 `tx`는 전체 CDS, `ic`는 여러 코딩 구간 사이의 intron chain(인트론의 위치와 순서), `cds_bp`는 코딩 염기 일치다. `single` 및 `multi`는 각각 코딩 구간 하나와 둘 이상을 가리킨다. `longest_tx`는 유전자별로 가장 긴 CDS 하나를 사용한다.
- [유전자별 집계](diagnostics.tsv)에서 `exact_genes`는 참조 유전자의 CDS 구조 중 하나 이상이 정확한 경우를 센다. [종별 비교](paired.tsv)의 `repaired`와 `damaged`는 비교 상대에서 바뀐 **참조 유전자 수**다. 고유 전사체 구조 수와 구분한다.
- [평균 차이와 95% 구간](macro.tsv)은 조건별 F1에서 비교 상대의 F1을 뺀 값이다. 같은 종의 같은 염색체 안에서 [1 Mb 블록](blocks.tsv)을 도구 간 짝지어 10,000회 복원 추출했다. 종별 추출은 독립이며 난수 초기값은 20261216이다. 네 종에서 관측한 차이의 불확실성을 표시한다. 새 종 집단에 대한 신뢰구간으로 해석하지 않는다.

## DNA 단독과 Helixer 보정

- TransGenic의 평균 precision(정밀도)은 0.3345, Helixer는 0.3314다. 평균 recall(재현율)은 각각 0.2353과 0.2912였다. TransGenic에서 Helixer를 뺀 F1 차이는 −3.31%p이고 95% 구간은 −3.56~−3.06%p다. *Zoysia*에서는 두 방법의 차이 −0.03%p에 대한 구간이 0을 포함한다.
- Helixer가 더 찾은 정확 구조 6,891개는 단일 구간 3,452개와 다중 구간 3,439개로 나뉜다. CDS 길이로 구분하면 1 kb 미만 3,618개, 1 kb 이상 3,273개다. 두 분류를 합산하지 않는다.
- Helixer의 경계 점수와 합성 채널을 함께 사용하는 Hybrid는 [탐색용 보정](../PROTOCOL.md)이다. Helixer 대비 전사체 F1이 *Vitis* 0.2993에서 0.3140, *Periploca* 0.3820에서 0.3960, *Zoysia* 0.1318에서 0.1394, *Cyperus* 0.4107에서 0.4259로 올랐다. 평균 F1은 0.3188로 +1.29%p다. 95% 구간은 +1.09~+1.48%p다.
- 같은 보정으로 참조 불일치가 79,786개에서 67,542개로 12,244개 줄었고, 정확한 구조도 37,877개에서 37,569개로 308개 줄었다. 참조 유전자로 보면 새로 정확해진 6,174개와 정확한 구조를 잃은 6,462개가 있었다. 정확한 유전자는 순수하게 288개 줄었다. 원본과 보정본을 모두 보존했다.
- Hybrid의 입력 대비 평균 F1 차이는 GALBA에서 +9.52%p, Tiberius −4.93%p, ANNEVO −6.73%p, BRAKER3 −6.35%p였다. 도구별 원본 대비 비교와 TransGenic DNA 단독 대비 비교는 서로 다른 질문이다.
- [외부 입력 5개와 보정 방식 3개의 짝 비교](refinement.tsv)에서 F1 차이의 95% 구간 하한이 0보다 크고 복원한 유전자가 손상된 유전자보다 많았던 종을 함께 셌다. Helixer Hybrid는 *Vitis*와 *Zoysia* 두 종, GALBA Hybrid는 *Zoysia*와 *Cyperus* 두 종이다. 이 두 조건을 같은 세 종 이상에서 만족한 조합은 없었다. 이는 구조에 관한 조건만 집계한 결과다.

## 실험 근거와 단백질 입력

- 단백질 단독 TransGenic의 4종 평균 F1은 0.3431이었다. DNA 단독 대비 +7.03%p, GALBA 대비 +11.98%p다. miniprot의 10,402,698개 항목은 표적 속을 제외한 단백질 투영이다. 한 위치에서 여러 투영을 허용하므로 일반적인 유전자 목록과 분리해 본다.
- 종별로 [RNA 2천만 쌍의 정렬](../execution/matched_rna.tsv)과 같은 원천 단백질을 사용했다. TransGenic은 RNA 조립 결과와 단백질 투영을 입력받고 BRAKER3는 BAM과 단백질을 직접 받았다. RNA 및 단백질 통합 시 평균 F1은 각각 0.3536과 0.3952였다. 차이는 −4.15%p, 95% 구간은 −4.39~−3.93%p다. TransGenic의 통합 입력은 DNA 단독보다 +8.08%p 높았다.
- 장독 단독은 입력과 검증용 연구를 분리한 *Zoysia* 한 종에서만 실행했다. F1은 0.1315에서 0.1335로 올랐다. [분자 식별 정보](../execution/RNA_QC.md)가 부족해 독립적인 장독 지지율과 공동 판정은 `NA`로 두었다. 이 비교에서 종합 우월성 또는 비열등성을 선언하지 않는다.

[추가 점검](zoysia/README.md)에서 *Zoysia* 염색체 주석 49,103개의 CDS가 공식 서열과 모두 같았다. 같은 ID의 공식 단백질에서도 완전한 BUSCO는 574/1,614개였고, 1,614개 그룹 전체의 판정이 원래 번역과 일치했다. 이 종에서 참조와의 불일치가 실제 유전자의 부재를 의미하지는 않는다.

[Helixer 보정 전후의 단백질 품질](protein/helixer_quality.md)에서 보정 후 네 종 평균 OMArk 일관성 비율은 84.08%에서 89.66%로 높아졌고, BUSCO 완전성은 90.54%에서 87.41%로 낮아졌다.

## 반복서열과 보정 전후의 대조

[반복서열 비율에 따른 비교](../repeat/evidence/protein_support.md)에서 두 방법 중 Helixer에만 완전한 보존 유전자군 640개 중 427개는 모든 검출 CDS에 반복서열이 없었다. TransGenic에서만 완전한 170개 중 같은 기준에 해당한 그룹은 126개였다. [원래 구조와의 중첩](../repeat/evidence/refinement_overlap.md)에서 Hybrid 보정은 Helixer의 참조 일치 구조 37,877개 중 31,126개를 그대로 유지했다. [예측 위치와 판정별 검토용 명세](../repeat/evidence/candidate_registry.tsv)는 네 DNA 도구 중 한 도구에서만 예측되고 반복 비율 50% 이상이며 참조와 두 관측 근거의 범위 밖인 5,095개를 담고 있다.

## 파일 검증과 재현

1. [채점 기록](COMPLETE.json)에 등록 파일과 코드 및 결과 파일의 해시가 있다. [실행 코드](https://github.com/wyim-pgl/transgenic/blob/b20f8c2098d8a4fbf1d4c9318cf36bb34b75346b/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_panel.py)로 고정된 예측 97개를 채점했다. 970개 지표, 36,524개 블록 행, 종별 비교 153개와 네 종 평균 비교 38개를 확인했다. `python3 overview.py`로 요약을 재생성한다.
2. [별도 계산](recount.sh)에서는 제각각의 CDS 구간을 GFF3의 1부터 세는 좌표 그대로 정렬하고 `comm`으로 공통 구조를 셌다. DNA 네 방법, Helixer Hybrid, 단백질 단독 TransGenic, 통합 입력 TransGenic과 BRAKER3 및 *Zoysia* 장독 단독에서 [33개 비교](recount.tsv)의 참조 구조 수, 예측 구조 수와 정확 일치 수가 모두 같았다. 이 검산은 별도 정지 코돈 좌표를 합쳐야 하는 GALBA에는 적용하지 않았다.
3. [Vitis](Vpi/reference.tsv), [Periploca](Pse/reference.tsv), [Zoysia](Zjp/reference.tsv), [Cyperus](Cro/reference.tsv)의 참조 집계를 분리했다. *Zoysia*는 유전자가 CDS의 직접 부모다. *Cyperus*는 전사체 ID 51,482개에서 고유 CDS 구조 38,665개가 남았다. 두 종의 첫 phase(코돈을 읽기 시작할 위치)는 결측이다. 좌표 비교에 모두 포함했고 단백질 번역의 첫 위치에만 0을 적용했다.
4. GALBA에서 *Vitis* 전사체 ID 55,985개 중 고유 구조는 55,984개였다. [도구 자체 단백질](../execution/GALBA_ID_QC.md)에서 말단 정지 기호가 있던 두 구조는 별도 주석된 정지 코돈까지 합치면 정지 코돈이 연속 두 개다. 공통 번역에서는 앞의 기호를 내부 정지 기호로 센다. 두 구조 모두 원래 GFF3에 남아 있다.
5. [단백질 평가 명세](protein/registry.tsv)는 예측 97건과 참조 4건의 단백질 수와 SHA-256을 기록한다. 유전자별로 가장 긴 CDS 한 개에서 번역하고 내부 정지 기호를 X로 표시했다. [실행 순서](../execution/RUNBOOK.md)와 [원래 예측 수](../execution/verified_counts.tsv)는 별도 파일이다.

[Excel 생성 코드](build_workbook.py)는 연구실의 `xlsx_three_line.py --multi`를 사용한다. 수치 열을 숫자 형식으로 지정하고 결과의 모든 셀을 TSV와 대조한다. 12월 19일 [통합표](plant_benchmark.xlsx)에 32개 시트, 179,633개 셀이 있다. 후보 명세의 행 단위 필터를 확인했고 기존 26개 시트의 70,212개 셀은 그대로다. 이 파일에 블록별 대용량 원표와 단백질·게놈 서열은 포함하지 않는다.
