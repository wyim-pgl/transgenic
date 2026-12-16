# 독립 종 benchmark 계획 (Plant Communications 투고용)

작성일: 2026-12-16. 상태: 초안, 저자 결정 대기. 근거 문서: [Helixer training 종과 우리 평가 세트의 겹침](../tech/helixer_training_species_overlap_20261215.md).

## 1. 이 benchmark가 답할 질문

1. evidence(RNA-seq·long read·단백질 정렬 같은 실험 근거)를 쓸 때, 우리 모델이 같은 evidence를 쓰는 BRAKER3보다 유전자 구조를 더 정확히 예측하는가?
2. evidence 없이 서열만 쓸 때(de novo), 우리 모델이 Helixer와 같은 수준인가?
3. 두 결과가 어떤 모델도 학습하지 않은 종에서도 유지되는가?

지금까지의 비교는 세 번째 질문에 답하지 못한다. 우리 corpus(학습·평가용 데이터 모음) 9종은 모두 Helixer의 training 또는 validation 종이고, *A. thaliana* Chr4는 우리 모델도 약 76%를 학습했다.

## 2. 설계 원칙

- **재학습과 튜닝 없음.** Ep4 checkpoint(저장된 모델 가중치)와 Step 2 DAG decoder(FWD+RC, `CandC` 설정)를 고정하고, benchmark 종에서는 어떤 값도 조정하지 않는다.
- **사전 등록 후 1회 실행.** 종, 입력 파일 hash, 도구 버전, 지표, 판정 기준을 실행 전에 문서로 고정한다. 결과를 본 뒤에는 바꾸지 않는다.
- **두 track(비교 묶음)으로 나눈다.** evidence를 쓰는 도구끼리, 쓰지 않는 도구끼리 비교한다.
- **같은 입력.** evidence track의 모든 도구는 같은 RNA-seq·long read·단백질 파일을 받는다.
- **reference annotation(기준 주석)에만 기대지 않는다.** 독립 종의 주석은 그 자체가 pipeline 산물이므로, 주석과 무관한 지표를 함께 쓴다.

## 3. 종 선정

### 선정 기준

| 기준 | 이유 |
|---|---|
| Helixer 77종, 우리 9종, 비교 도구의 training 목록 어디에도 없음 | 모든 도구에 미접촉 |
| 염색체 수준 조립과 공개 주석이 있음 | reference 기반 지표 계산 |
| 공개 short-read RNA-seq와 long read(Iso-Seq 또는 ONT) 전사체가 있음 | evidence 입력과 held-out 검증 |
| genome 크기 약 700 Mb 이하 | pgl-gpu에서 수 시간 안에 추론 |
| 계통 위치가 서로 다름 | 가까운 종과 먼 종에서의 일반화를 따로 확인 |

### 후보 (2 × 2 배치)

| | training 종과 가까운 과(family) | training 종이 없는 먼 계통 |
|---|---|---|
| 쌍자엽 | *Thlaspi arvense* (Brassicaceae) | *Aquilegia coerulea* (Ranunculaceae) |
| 단자엽 | *Eleusine coracana* 또는 *Miscanthus sinensis* (Poaceae) | *Elaeis guineensis* (Arecaceae) |

위 네 칸의 종은 Helixer 77종과 우리 9종에 없다는 것만 확인했다. 주석 품질, evidence 공개 여부, genome 크기, 다른 도구의 training 포함 여부는 4장의 1단계에서 확인한 뒤 확정한다. 조건에 맞지 않는 종은 같은 칸의 다른 종으로 바꾼다.

권장: 4종(칸마다 1종). 최소안은 쌍자엽 1종과 단자엽 1종이다.

### 함께 보고할 기존 결과

*A. thaliana* Chr4 1.03 Mb와 Chr5 4.13 Mb test 블록은 우리 모델에 미접촉이고 주석 품질이 가장 높다. Helixer가 학습한 구간이라는 점을 밝히고 별도 표로 둔다.

## 4. 비교 도구

| track | 도구 | 입력 | 비고 |
|---|---|---|---|
| evidence | 우리 모델 (evidence 사용) | genome + evidence | Ep4, DAG FWD+RC, `CandC` |
| evidence | BRAKER3 v3.0.8 (ETP mode) | genome + 같은 RNA-seq + 같은 단백질 | 랩에 설치됨. 종별 자체 학습이라 training 겹침 없음 |
| de novo | 우리 모델 (evidence 없음) | genome | 같은 checkpoint |
| de novo | Helixer `land_plant` | genome | 랩에 설치됨 |
| de novo | Tiberius, ANNEVO | genome | 식물 모델 유무와 training 종 목록을 먼저 확인. 랩 wiki에 설치 기록 없음 |

Sylvan과 GeMoMa는 랩에 설치되어 있지만 기본 계획에서는 뺀다. 추가 여부는 저자 결정이다.

## 5. 정답 세트와 지표

| 층 | 정답 | 지표 | 용도 |
|---|---|---|---|
| A. reference 기반 | 공개 주석의 CDS | gffcompare `cds_only`의 base·exon·intron·intron chain·transcript·locus Sn/Sp, 유전자 단위 CDS 완전 일치 수 | 기존 결과와 같은 척도 |
| B. 단백질 기반 | 없음 (주석 무관) | BUSCO complete, OMArk consistent·unknown·fragment 비율 | 주석 품질에 좌우되지 않는 완전성 |
| C. held-out long read | evidence에서 뺀 Iso-Seq 또는 ONT 전사체의 intron chain(한 전사체의 intron 전체 배열) | 예측 multi-exon 전사체 중 long read가 완전히 지지하는 비율, 신뢰도 높은 long read chain 중 예측이 회수한 비율 | 주석과 무관한 구조 정확도 |
| D. 오류 유형 | A와 같음 | 완전 누락, 이웃 유전자 융합, 분할, 내부 종결코돈 전사체 수 | 도구별 실패 양상 |

**1차 지표:** evidence track과 de novo track 모두 층 A의 `tx_f1`(transcript 수준 F1)과 층 C의 지지 비율. 나머지는 2차 지표다.

**불확실성:** 1 Mb 블록 단위 paired bootstrap(같은 블록을 다시 뽑아 두 도구의 차이를 추정)으로 차이의 95% 구간을 낸다.

## 6. 누출 방지 규칙

- long read 라이브러리를 evidence용과 정답용으로 실행 전에 나누고, 정답용은 어떤 도구에도 넣지 않는다.
- 단백질 evidence에서 대상 종 자신의 단백질을 뺀다. 같은 속(genus)까지 뺄지는 저자 결정이다.
- 우리 모델, Helixer, Tiberius, ANNEVO의 training 종 목록에 대상 종이 없음을 문서로 남긴다.
- benchmark 종의 결과를 보고 threshold나 decoder 설정을 바꾸지 않는다.

## 7. 사전 등록할 판정 기준 (초안)

| 주장 | 통과 조건 |
|---|---|
| evidence를 쓰면 BRAKER3보다 정확하다 | 1차 지표에서 우리 − BRAKER3의 95% 구간 하한이 0보다 큼. 4종 중 3종 이상 |
| evidence를 쓰면 Helixer보다 정확하다 | 같은 조건을 Helixer에 적용 |
| de novo가 Helixer와 같은 수준이다 | 우리 − Helixer의 95% 구간 하한이 −0.03보다 큼. 4종 중 3종 이상 |

세 번째 조건을 통과하지 못하면 논문의 주장은 evidence 통합으로 한정한다. 수치(−0.03, 4종 중 3종)는 제안값이고 저자가 정한다.

## 8. 단계와 자원

| 단계 | 내용 | 장소 | DeltaAI GPU-h |
|---|---|---|---:|
| 0 | 저자 결정 (9장) | — | 0 |
| 1 | 종 감사: training 목록 대조, 주석 출처, SRA evidence 목록, genome 크기 | 로컬·pronghorn CPU | 0 |
| 2 | pilot: 가장 작은 1종으로 전 과정을 돌려 시간과 메모리를 측정. 결과 수치는 열지 않음 | pronghorn CPU, pgl-gpu | 0 |
| 3 | 사전 등록 문서 고정 (입력 hash, 버전, 기준) | 저장소 | 0 |
| 4 | evidence 정렬과 우리 evidence 입력 생성, BRAKER3 실행 | pronghorn CPU | 0 |
| 5 | 우리 모델 두 모드와 Helixer 등 추론 | pgl-gpu | 0 |
| 6 | 채점, 표와 그림 작성 (랩 figure·table 파일 규칙) | 로컬 | 0 |

재학습이 없으므로 DeltaAI GPU 시간은 쓰지 않는다. 단계 4의 CPU 시간과 단계 5의 종당 추론 시간은 pilot에서 측정한다. 참고로 *A. thaliana* Chr4(18.6 Mb)의 encoder 추론은 pgl-gpu에서 약 5–11분이었다.

Track B 재학습(#73)은 이 benchmark와 독립이다. de novo 조건을 통과하지 못한 경우에만 검토하고, 재학습한 모델은 새 사전 등록으로 다시 평가한다.

## 9. 저자 결정이 필요한 항목

1. 종 수와 후보: 4종(권장) 또는 2종, 칸별 후보의 승인 또는 교체.
2. de novo 비교에 Tiberius와 ANNEVO를 넣을지. 넣으면 설치와 training 목록 확인이 추가된다.
3. Sylvan, GeMoMa를 비교에 넣을지.
4. 단백질 evidence에서 같은 속까지 뺄지.
5. 7장의 판정 수치.
6. 이 결과를 기존 리비전 원고에 넣을지, 새 원고로 낼지.

## 10. 이 계획이 다루지 않는 것

- 식물 외 계통.
- alternative splicing(한 유전자에서 여러 전사체가 나오는 현상) 평가. `revision/`의 기존 분석이 따로 다룬다.
- 실행 시간·메모리의 도구 간 정식 비교. pilot 측정값만 기록한다.
