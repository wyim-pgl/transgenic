# Helixer와 TransGenic의 전사체 예측 수 차이

2026-12-17 08:27 PST · [분석 설계](DESIGN.md) · [예측별 분포](composition.tsv) · [도구별 순차이와 95% 구간](count_gap.tsv) · [독립 집계](bedtools.tsv)

**네 종에서 Helixer가 더 예측한 21,966개 중 5,290개(24.1%)는 CDS의 절반 이상이 Red 반복서열인 범주에서 발생한 순차이다.** 반복서열과 한 염기도 겹치지 않는 범주에서 차이가 11,045개(50.3%)였고, 나머지 5,631개(25.6%)는 0% 초과 50% 미만에 해당했다. 이 세 범주의 순차이를 합하면 전체 차이가 된다. 두 모델의 고유 예측을 짝지어 뺀 값으로, 특정한 21,966개 구조를 오탐으로 판정한 수가 아니다.

![반복 비율과 코딩 길이에 따른 Helixer 및 TransGenic의 예측 수 차이](figure/repeat_gap.png)

**A** 네 종 합산 예측 수 차이를 CDS 길이에 따라 나눴다. **B** 각 도구에서 CDS의 절반 이상이 반복서열인 구조의 비율을 대조했다. *Zoysia*에서 두 기호는 거의 겹친다. [그림 입력](figure/input/composition.tsv) · [재생성 코드](figure/repeat_gap.py) · [벡터 그림](figure/repeat_gap.svg)

**2026-12-18 후속 결과** [97개 조건을 고정한 뒤 참조 및 실험 근거를 대조했다](evidence/README.md). Helixer에서 더 예측한 5,290개의 순차이는 정확한 구조 443개와 불일치 4,847개로 나뉜다.

## 반복 비율과 예측 길이

- CDS(단백질 코딩 영역)의 50% 이상이 반복서열인 비율은 Helixer 20,237/117,663(17.20%), TransGenic 14,947/95,697(15.62%)였다. 같은 기준에서 Tiberius는 17.44%, ANNEVO는 15.52%였다. 80% 이상과 100%로 범위를 좁히면 Helixer와 TransGenic의 순차이는 각각 3,655개와 2,236개였다.
- 순차이는 모집단 크기에도 영향을 받는다. *Zoysia japonica*는 50% 이상 범주에서 1,686개 차이가 났지만, 각 도구의 전체 예측 중 비율은 29.57%와 29.54%로 가까웠다. *Vitis piasezkii*는 18.82%와 16.03%, *Periploca sepium*은 8.14%와 5.75%, *Cyperus rotundus*는 7.86%와 5.60%였다. 순서는 Helixer, TransGenic이다.
- CDS 길이 1 kb 미만에서 순차이는 16,841개(76.7%)였다. 그중 단일 코딩 구간은 6,620개이고 여러 구간은 10,221개다. 반복서열과 전혀 겹치지 않으면서 짧은 범주에서도 8,825개 차이가 났다. 반복 비율과 길이는 서로 겹치는 분류이므로 합산하지 않는다.

## 해석 범위

이 분석은 네 종의 DNA만으로 생성한 출력을 집계했다. Red는 반복서열의 위치를 표시한다. 유전자의 존재 여부, 전이인자 종류 또는 고유한 기능은 이 정보만으로 결정할 수 없다. 명시한 [가상 필터](DESIGN.md)의 효과는 97개 예측을 모두 고정하고 주 채점을 마친 뒤 [확인했다](evidence/README.md). 참조 일치 구조가 얼마나 함께 사라지는지, RNA·단백질 근거가 관측되는지와 짧은 구조에서의 차이를 함께 본다.

## 검증 및 재현

- [등록한 입력](inputs.tsv)에서 네 종의 FASTA 서열이 대소문자를 제외하고 같은지 확인했다. Red BED의 모든 구간을 염색체별로 재구성해 소문자 위치와 대조했다. *Zoysia*의 마스크 96,462,868 bp에는 소문자 n이 3,577 bp 있었다. 반복서열의 정의는 Red가 출력한 BED 구간으로 유지했다.
- [코드](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_repeat.py)에서 원본 ID 수, 고유 CDS 수, 전체 및 반복 CDS 염기 수, 6개 구간의 구조 수를 계산했다. 별도 구현으로 각 CDS의 GFF3 시작 좌표에서 1을 빼고 끝 좌표를 유지해 BED로 변환했다. BEDTools 2.31.1의 `intersect -wao`로 반복 염기 수를 집계했다. 염색체·가닥·부모 ID별 구간을 정렬하고 전체 CDS가 일치하는 구조를 한 번 세었다. 16개 입력 × 10개 지표 총 160개가 모두 일치했다.
- [구성 집계 해시](composition.json) · [실행 코드 버전](https://github.com/wyim-pgl/transgenic/commit/db3d193548acc43932b629f0e6618d5d179d36f0) · [이 분석에 쓴 고정 파일 목록](https://github.com/wyim-pgl/transgenic/blob/9124f31acfdbd73119500f579254c882c32605bc/mydocs/working/independent_plants_20261216/execution/predictions.tsv). `snapshot.tsv`는 링크 시점의 파일이다. 최신 목록은 다른 조건이 추가되면서 해시가 바뀐다.
- [서버 경로와 입력 배치](../execution/RUNBOOK.md)를 설정한 뒤 아래 명령을 사용한다. 출력 폴더는 매번 새 경로여야 한다.

```bash
"$P" -u plant_repeat.py "$B" "$W/manifest" "$W/repeat/inputs.tsv" "$W/repeat/snapshot.tsv" "$W/repeat/compose"
```
