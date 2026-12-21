# *Vitis piasezkii* 잎의 장독으로 반복서열 후보를 다시 확인했다

2026-12-18. [구조별 집계](leaf_counts.tsv) · [가상 필터와 네 도구 비교](../README.md) · [정렬 품질](../../../execution/flcdna/SRR33464596.json)

**기존 참조 코딩 유전자 범위 밖이며 조립된 exon 및 단백질 투영과 겹치지 않은 Helixer 고유 후보 707개 중 25개가 잎의 장독과 겹쳤다.** 22개는 같은 가닥에 관측이 있었고 15개는 같은 가닥에서 장독이 덮은 염기가 전체 CDS의 절반 이상이었다. 다중 코딩 구간을 가진 후보 480개 중 한 구조에서 장독 한 건이 양 끝까지 덮고 내부 인트론이 모두 일치했다. 같은 조건에서 장독 두 건 이상이 일치한 구조는 없었다.

이 집합의 구조 682개에서는 관측한 장독과 겹침이 없었다. 한 조직의 발현을 관측했으므로 미관측을 실제 유전자가 없다는 근거로 쓰지 않는다. 반대로 한 염기의 중첩만으로 전체 구조를 확증할 수 없다.

## 집계 기준

- *Vitis* 잎의 PacBio FL-cDNA(전장 전사체) 자료 [SRR33464596](https://www.ncbi.nlm.nih.gov/sra/SRR33464596)에서 이미 선별한 219,539개 read를 사용했다. 기존 필터 기준은 MAPQ(정렬 신뢰도) 30 이상, 일치율 95% 이상, read 길이의 90% 이상 정렬이다. 각 read의 1차 정렬을 한 번만 셌다. 195,199개가 가닥을 판정한 다중 구간 정렬이었다. 같은 자료에서 서로 다른 intron chain(인트론 경계의 순서) 51,155개, read 두 건 이상에서 관측된 chain 16,189개가 확인됐다.
- `all`은 각 DNA 단독 도구의 모든 고유 CDS 구조다. `outside_unobserved_ge50`은 CDS의 50% 이상이 반복서열이며, 참조 코딩 유전자 범위 밖이고, StringTie로 조립한 exon 및 단백질 투영과 양쪽 가닥 모두에서 겹치지 않은 경우다. `alone_outside_unobserved_ge50`은 그중 다른 세 도구에 같은 구조가 없는 경우다. 세 범주는 서로 포함되므로 합산하지 않는다.
- 네 도구 중 각 도구에만 있는 위 후보를 보면 TransGenic 220개 중 9개, ANNEVO 186개 중 9개, Tiberius 1,066개 중 14개가 장독과 겹쳤다. ANNEVO에서는 다중 구간 후보 140개 중 한 개에서 장독 두 건 이상이 코딩 구간 전체의 연결을 지지했다. TransGenic과 Tiberius는 같은 기준으로 각각 162개와 398개 중 0개였다.
- `any_overlap`은 가닥과 관계없이 CDS와 정렬된 exon이 한 염기 이상 겹친 구조 수다. `same_strand`와 `same_ge50`은 같은 가닥의 정렬이 덮은 염기의 합집합으로 판단한다. `chain_one_or_more`와 `chain_two_or_more`는 가닥과 다중 CDS 구간의 인트론이 모두 일치하고 첫 CDS와 마지막 CDS 끝까지 덮은 read가 각각 한 건 이상, 두 건 이상인 구조 수다. 코딩 구간 밖의 추가 인트론은 허용한다.
- 이 검사는 원래 예측과 필터 평가를 끝낸 뒤 진행했다. 원래의 [RNA·단백질 판정](../support.tsv), 입력 조건이나 주 점수에는 이 자료를 추가하지 않았다. 원래의 분자 ID와 참조 제작 이력이 확인되지 않아 [독립 분자 지지율](../../../execution/RNA_QC.md)은 계속 `NA`다. 다른 종의 subread(같은 분자에서 반복 판독한 기록)는 이 잎 자료와 합산하지 않았다.

## 재현

[분석 코드](leaf_reads.py)와 [합성 경계 시험](check_leaf.py)은 동일한 좌표, 가닥, 코딩 영역 밖의 인트론과 잘린 read를 구별한다. [실행 경로](../../../execution/RUNBOOK.md)를 설정한 뒤 기존 `SRR33464596/audit`의 `intervals.tsv.gz`와 `qc.json`을 `$W/repeat/vpi_leaf/`에 복사한다. 코드는 두 파일과 고정한 예측, 참조, 원본 교차 집계의 해시를 대조한다.

```bash
export PYTHONPATH="$W/src/f3bb8daf552a7a1244f995b9f914b546c4682762:$PYTHONPATH"
"$P" -m unittest check_leaf.py
"$P" leaf_reads.py "$B" "$W" "$W/repeat/vpi_leaf/leaf_counts.tsv"
```
