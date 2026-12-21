# Helixer의 추가 예측과 반복서열의 관계

2026-12-19. [검토 명세](candidate_registry.tsv) · [단백질별 분류 집계](protein_support.tsv) · [BUSCO 그룹별 근거](busco_sources.tsv) · [보정 후 후보 분류](candidate_retention.tsv) · [분석 조건](../DESIGN.md)

**반복서열이 전혀 겹치지 않은 CDS(단백질 코딩 영역)만 비교해도 네 종의 평균 전사체 F1은 Helixer가 TransGenic DNA 단독보다 4.18%p 높았다.** 보존 유전자군의 차이 역시 대부분 반복 비율이 낮은 구조에서 나왔다. 두 도구 중 Helixer만 완전하게 검출한 BUSCO 640개 중 427개는 모든 검출 단백질의 CDS가 반복서열과 한 염기도 겹치지 않았다. 6개만 모든 검출 단백질의 CDS 반복 비율이 50% 이상이었다.

![반복서열 비율과 구조 정확도, 완전한 BUSCO 그룹, OMArk 미분류 및 보정 뒤 중첩](comparison/repeat_evidence.png)

**A** [CDS 반복 비율별 F1 차이](paired_by_repeat.tsv)는 두 방법의 종별 차이를 같은 가중치로 평균했다. 선은 1 Mb 구간을 짝지어 10,000회 복원 추출한 95% 구간이다. **B** 한 방법에서만 완전한 BUSCO를 검출한 종·그룹 수다. 완전한 검출이 여러 개인 경우를 아래에 구분했다. **C** DNA 단독 네 도구 중 Helixer만 예측했고 참조 코딩 유전자 범위 밖이며 조립된 RNA exon과 외부 단백질 투영이 겹치지 않는 구조에서 OMArk가 `Unknown`으로 분류한 비율이다. **D** Helixer 원본 전체, 원본의 참조 일치 구조, C에서 반복 비율 50% 이상인 후보의 보정 후 중첩이다. 다른 중첩에는 가닥이 같은 경우와 반대 가닥에만 겹치는 경우가 모두 들어간다. [그림 코드](comparison/repeat_evidence.py) · [벡터 그림](comparison/repeat_evidence.svg)

## 완전한 BUSCO가 늘어난 위치

- [보존 유전자군의 완전성](../../results/protein/README.md)은 종마다 같은 1,614개 그룹으로 계산했다. 여러 단백질이 중복으로 검출돼도 한 종의 한 그룹을 한 번만 센다. 아래 수치는 네 종의 합이다.
- Helixer 5,845개와 TransGenic 5,375개 중 5,205개가 공통이었다. Helixer에서만 완전한 640개와 TransGenic에서만 완전한 170개를 대조했다. 반복 염기가 전혀 없는 단백질만 검출된 그룹은 각각 427개와 126개, 반복 염기가 하나라도 있으면서 모두 50% 미만인 그룹은 207개와 43개, 모두 50% 이상인 그룹은 6개와 1개였다. 이 비교에서 50%를 경계로 양쪽에 걸친 중복 검출은 없었다. 순차이 470개는 각각 301개, 164개, 5개로 나뉜다.
- Helixer를 Hybrid로 보정했을 때 완전 검출을 잃은 358개 그룹 중 220개와 새로 완전하게 검출한 156개 중 118개에서도 반복서열이 겹치지 않았다. [원래 판정](../../results/protein/proteomes.tsv)을 사용했다. 가상 필터를 적용한 뒤 BUSCO를 재실행한 수치는 아니다.

## Helixer에만 있던 후보

네 도구 중 Helixer만 예측한 전체 구조는 51,253개였다. 이 중 참조 코딩 유전자 범위 밖이고 양쪽 가닥에서 StringTie로 조립한 exon과 miniprot의 단백질 투영이 모두 겹치지 않은 것은 4,205개였다. 반복 비율로 나누면 0%에서 1,623개, 0% 초과 50% 미만에서 645개, 50% 이상에서 1,937개였다. 세 범주의 OMArk 미분류는 각각 1,263개(77.8%), 402개(62.3%), 1,087개(56.1%)였다. 이 부분의 비율은 네 종의 수를 합한 뒤 계산했다.

- CDS가 1 kb 미만인 경우로 좁혀도 같은 순서로 1,246/1,588개, 386/603개, 1,021/1,773개가 미분류였다. 종별로는 차이가 있었다. *Zoysia*의 전체 길이에서 미분류율은 반복 비율 0%에서 75.1%, 50% 이상에서 85.3%였다.
- 반복 비율 50% 이상인 1,937개 후보에서 OMArk의 계통 일치 731개는 `Consistent_Full` 119개, `Consistent_Partial` 255개, `Consistent_Fragment` 357개였다. 계통 불일치가 119개이고 미분류는 1,087개였다. 2개 단백질이 완전한 BUSCO 검출에 참여했지만 이 후보들에만 의존한 그룹은 없었다. *Vitis*의 `p6747`은 한 그룹의 세 검출 중 하나였고 *Periploca*의 `p4857`은 다른 그룹의 두 검출 중 하나였다. Hybrid에서도 두 그룹 모두 완전하게 검출됐다.
- 같은 조건에서 TransGenic의 후보 556개 중 232개(41.7%), ANNEVO의 600개 중 270개(45.0%), Tiberius의 2,002개 중 1,130개(56.4%)가 미분류였다. 이 집계에 쓰인 도구 간 일치는 가닥과 전체 CDS 구간이 정확히 같은 경우다.
- [보정 전후](refinement_overlap.md)를 대조하면 Helixer 후보 1,937개 중 1,240개에서 Hybrid 보정 후 겹치는 CDS가 없었다. 이 1,240개에 해당하는 원래 단백질은 미분류 819개, 계통 불일치 84개, 계통 일치 337개였다. 계통 일치 중 46개는 `Consistent_Full`이었다. 미분류 1,087개 중 819개(75.3%)와 계통 일치 731개 중 337개(46.1%)에 겹침이 없었다.

Helixer의 *Vitis* 후보 중 [잎 장독](leaf/README.md)이 겹친 25개에서 보정 후 같은 가닥에 다른 CDS가 겹친 구조는 17개였다. 나머지 8개에는 어느 가닥에서도 겹치는 CDS가 없었다. 25개 중 한 read에서 코딩 구간의 전체 인트론 연결이 일치한 `p21265`는 같은 가닥의 다른 구조로 분류됐다. 별도 분자 2개에 의한 확인 여부는 계속 미확정이다.

OMArk의 일치는 계통상 예상되는 단백질군과의 관계를 나타낸다. 정확한 유전자 경계, 실제 발현 또는 기능을 입증하지 않는다. 마찬가지로 미분류나 반복서열 중첩만으로 예측 오류를 확정할 수 없다. 이 분석은 [실제 입력과 원래 판정](../../PROTOCOL.md)을 보존한 후속 확인이다.

## 표를 읽는 방법

1. [단백질 집계](protein_support.tsv)의 `pred`는 모든 예측이고 `exact`는 참조와 모든 CDS 구간이 일치하는 예측이다. `zero`와 `positive_lt50`은 반복 비율 0%와 0% 초과 50% 미만을 가리킨다. 나머지는 `exact_ge50`과 `unmatched_ge50`의 합이다. `outside`는 참조 코딩 유전자 범위 밖, `unobserved`는 조립된 exon과 외부 단백질 투영이 모두 겹치지 않는 경우([일차 정렬 별도 확인](../../followup_20261221/evidence/README.md)), `unique_of_four`는 원래 네 DNA 도구 중 한 도구에서만 예측한 구조다. `unique_outside_unobserved_*`는 이 세 조건을 모두 만족한 뒤 반복 비율로 나눈 범주다. 상위 범주와 부분집합을 더하지 않는다. 길이 구분은 `lt1kb`와 `ge1kb`다.
2. [BUSCO 집계](busco_sources.tsv)의 `not_complete_in`이 `NA`이면 해당 도구에서 완전한 전체 그룹, 도구명이면 그 도구에서는 완전하지 않은 그룹만 센다. `all_zero`, `some_repeat_below50`, `mixed_ge50`, `all_ge50`은 서로 겹치지 않는다. `mixed_ge50`은 한 그룹에서 반복 비율 50% 미만과 이상이 함께 검출된 경우다. 마지막 두 열은 `all_ge50` 중 검출 단백질 모두가 더 좁은 조건을 만족한 수다. 단독 예측은 원래 네 도구에서만 정의한다.
3. [보정과의 교차표](candidate_retention.tsv)는 입력 도구의 `unique_outside_unobserved_ge50`만 대상으로 한다. 단백질 분류는 보정 전 단백질의 판정이다. `complete_hit_proteins`는 완전한 BUSCO 그룹 검출에 참여한 서로 다른 단백질 수다. 분모는 단백질이고 BUSCO의 그룹 수와 다르다.
4. [검토 명세](candidate_registry.tsv)에는 네 도구 원본 중 `unique_outside_unobserved_ge50`인 5,095개가 있다. `species`, `arm`, `protein_id` 세 열을 묶어 식별한다. `protein_id`는 각 단백질 FASTA 안에서만 고유하다. `seqid`에서 `start1`과 `end1`은 1부터 세어 양 끝을 포함한 예측 CDS의 전체 범위다. 두 값의 차이에는 intron(인트론)도 들어간다. `cds_bp`와 `repeat_bp`는 CDS에서 겹친 염기를 한 번만 센다. `complete_busco`에는 완전한 검출에 참여한 그룹 ID를 기록했다. 해당 그룹이 없으면 `NA`다.
5. `leaf_overlap`과 `leaf_chain_reads`는 [*Vitis* 잎](leaf/README.md)의 관측 결과다. 가닥과 CDS 겹침 비율, 전체 코딩 intron chain(연속된 인트론 구조)이 같은 read 수를 구분했다. 장독 대조 대상 밖의 종과 intron이 없는 구조의 사슬 수는 `NA`다. 독립된 분자 수는 확인되지 않았다. `A1`, `B_lr_ont`, `Hybrid`는 각각 [해당 보정본과의 중첩](refinement_overlap.md)이다. TransGenic DNA 단독은 외부 입력에 대한 보정이 없으므로 이 세 열이 `NA`다.
6. [Excel 통합표](../../results/plant_benchmark.xlsx)의 `candidate_registry` 시트에서 `arm`을 `HEL`, `Hybrid`를 `no_overlap`, `omark`를 `Consistent_Full`로 선택하면 원래 계통 일치 단백질을 포함하고 보정 후 겹치는 CDS가 없는 46개가 나온다. 46개 중 *Periploca*가 23개, *Vitis*가 16개, *Cyperus*가 5개, *Zoysia*가 2개다. 이 목록은 검토 대상으로만 사용한다.

## 재현과 검산

- [단백질 명세](../../results/protein/verified_jobs.tsv)에서 DNA 단독 4개와 외부 DNA 도구의 보정 9개를 종마다 확인했다. 이 52개 집합의 대표 단백질과 고유 CDS는 일대일로 대응한다. 각 GFF3의 CDS를 전부 다시 번역하고 FASTA의 ID 순서와 서열을 포함한 SHA-256을 원래 판정 입력과 대조했다. 1,322,197개 중 OMArk 분모가 1,322,194개다. 6 aa 미만으로 검색할 수 없는 ANNEVO 3개를 미분류와 분리했다. 전체 101개 집합의 판정 불가 12개 중 나머지 9개는 이 분석에 포함하지 않은 BRAKER3에 있다.
- [계통 분류 파일 및 BUSCO 상세 파일과 검산 표의 해시](protein_inputs.sha256)를 확인했다. [기존 그룹 집계](../../results/protein/coverage.tsv)의 원본 해시 및 그룹별 수, [OMArk 분류별 합](../../results/protein/proteomes.tsv)과 모든 입력의 ID를 대조했다. 단백질의 원래 판정과 예측 좌표를 연결했다. 유전자 구조, 단백질 서열 및 참조는 변경하지 않았다.
- [실행 환경](../../execution/RUNBOOK.md)의 pgl-gpu에서 원본을 읽는다. `$B`는 원자료와 예측, `$W`는 작업 폴더다. `$W/repeat/proof39` 아래에 [명세](protein_inputs.sha256)의 상대 경로를 유지하고 해당 명세를 `logs/proof39.sha256`으로 둔다. `$W/quality32` 아래에는 [검증 기록](../../results/protein/verified_jobs.tsv)을 `qa_proteins32.checked.tsv`로, [분류별 합](../../results/protein/proteomes.tsv)을 `proteomes.tsv`로 둔다. 점수·반복서열·잎 장독 원본도 각각 검증된 경로에 있어야 한다. 아래의 출력 경로에는 아직 존재하지 않는 새 경로를 지정한다.

```bash
export PYTHONPATH="$W/src/f3bb8daf552a7a1244f995b9f914b546c4682762:$PYTHONPATH"
"$P" -B refinement_overlap.py "$B" "$W" "$W/repeat/recheck_overlap.tsv"
"$P" -B protein_support.py "$B" "$W" "$W/repeat/proof39/recheck"
```

[중첩 검사](check_refinement_overlap.py)와 [단백질 검사](check_protein_support.py)는 이 폴더의 점검 대상 표를 [기존 구조별 집계](support.tsv), [개별 도구 교차표](membership.tsv), [잎 장독 집계](leaf/leaf_counts.tsv)와 대조한다. 동일 집계에 대해 단백질 분류의 합과 보정 전후의 수가 모두 일치해야 한다.
