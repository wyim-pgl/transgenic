# Helixer가 더 찾은 구조와 예측 단백질의 품질

2026-12-19. [세 조건의 종별 수](figure/input/helixer.tsv) · [구조 채점](../README.md) · [반복서열 진단](../../repeat/evidence/README.md)

**Helixer에서는 보존 유전자군이 더 많이 검출됐고, TransGenic DNA 단독에서는 예측 단백질 중 계통과 일치하는 비율이 높았다.** 일치한 단백질의 수로는 Helixer가 더 많았다. 두 지표는 서로 다른 질문에 답한다.

![네 종의 보존 유전자군 완전성과 예측 단백질의 계통 일관성](figure/protein_comparison.png)

**A** BUSCO의 완전한 유전자군 수를 1,614개로 나눈 비율이다. 단일 사본과 중복 사본을 합친다. **B** OMArk가 주어진 계통과 일치한다고 분류한 단백질을 실제 판정한 단백질 수로 나눈 비율이다. 세 방법의 12개 집합에서는 전체 입력과 판정 수가 같다. 각 종에서 회색 원은 Helixer, 갈색 삼각형은 TransGenic으로 보정한 Helixer, 파란 사각형은 DNA 단독 TransGenic이다. [벡터 그림](figure/protein_comparison.svg) · [다시 그리는 코드](figure/protein_comparison.py)

- Helixer의 평균 BUSCO 완전성은 90.54%, TransGenic은 83.26%였다. 네 종 모두 Helixer에서 더 높았다. 반대로 OMArk 일관성 비율은 TransGenic 91.22%, Helixer 84.08%로 네 종 모두 TransGenic에서 더 높았다.
- 네 종의 계통 일치 단백질은 Helixer 99,275개, TransGenic 87,687개였다. 각 분모는 117,663개와 95,697개다. 비율은 종별 산술평균이고 이 개수는 종별 합이다. 계통 일치는 전체 CDS(단백질 코딩 영역) 구조나 발현 여부를 확인하는 지표와 구별한다.
- Helixer 예측을 입력으로 쓰는 Hybrid 보정은 평균 전사체 F1을 0.3059에서 0.3188로 높였다. OMArk 일관성 비율은 84.08%에서 89.66%로 높아졌다. 완전한 BUSCO의 평균 비율은 90.54%에서 87.41%로 낮아졌다. 정확한 CDS 구조도 308개 줄어 [복원과 손상](../refinement.tsv)을 함께 표시했다.
- 반복 비율 50% 이상, 참조 코딩 구간의 유전자 범위 밖, RNA와 단백질 근거가 모두 관측되지 않은 구조는 Helixer 2,331개, Hybrid 1,050개, TransGenic DNA 단독 769개였다. 이 수는 원래 구조를 변경하지 않고 평가한 [추가 확인 대상](../../repeat/evidence/repeat_detail.tsv)이다.

대표 단백질은 각 유전자의 가장 긴 CDS에서 하나씩 추출했다. 모든 조건에서 BUSCO 6.1.0의 `embryophyta_odb10`, OMAmer 2.1.2와 OMArk 0.5.0의 고정 데이터베이스를 사용했다. [검색할 수 없는 짧은 단백질 처리](COVERAGE.md)는 다른 방법까지 포함한 기록이다.
