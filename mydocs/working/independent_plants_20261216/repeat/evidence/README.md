# 반복서열에서 Helixer와 TransGenic의 예측 차이

2026-12-18. [사전 집계와 설계](../DESIGN.md) · [고정한 97개 예측](../../execution/predictions.tsv) · [원본 채점](../../results/README.md) · [필터별 요약](filter_means.tsv)

**Helixer와 TransGenic의 예측 수 차이 21,966개 중 5,290개(24.1%)는 CDS의 절반 이상이 반복서열인 범주에서 나왔다.** 그중 참조와 일치하는 구조가 443개, 불일치하는 구조가 4,847개 더 많았다. 반복서열이 없는 범주에서도 Helixer가 11,045개 더 예측했다. 단순히 반복서열을 유전자로 잘못 예측해서 생긴 차이로는 전체 결과를 설명할 수 없다.

## 반복서열이 없는 구조에서도 Helixer가 높은가

**참조와 예측 양쪽에서 CDS가 반복서열과 한 염기도 겹치지 않은 구조만 비교해도 네 종 모두 Helixer의 전사체 F1이 높았다.** 평균은 Helixer 0.3338, TransGenic 0.2920이었다. 평균 차이는 +4.18%p, 95% 구간은 +3.86~+4.49%p다. 이 범주의 참조 구조 77,118개 중 Helixer는 27,442개, TransGenic은 22,168개를 정확히 찾았다. 5,274개의 차이가 전체 정확 일치 순차이 6,891개의 76.5%를 차지한다.

- [반복 비율별 원시 수와 F1](scores_by_repeat.tsv)에서 반복 비율 0%의 평균 recall은 각각 0.3188과 0.2572였다. 0% 초과 50% 미만에서 F1은 0.2400과 0.2174, 50% 이상에서 0.1305와 0.1196이었다. *Zoysia*의 50% 이상 범주에서는 TransGenic 0.2331, Helixer 0.2287이었다.
- 이 [추가 비교](paired_by_repeat.tsv)는 각 구조의 CDS 반복 비율로 **참조와 예측을 모두** 분류한다. 같은 위치에서 경계가 다르면 서로 다른 범주에 들어갈 수 있다. 예측만 걸러내고 참조는 그대로 두는 가상 필터와 구분한다. 원래 DNA로 한 예측을 층별로 집계했으며 반복서열을 제거한 게놈으로 다시 추론하지 않았다.
- [집계 코드](stratified.py)는 세 범주의 수를 합쳤을 때 1 Mb 블록마다 실제 원본 수와 일치하는지 확인한다. 같은 블록을 같은 순서로 10,000회 다시 추출했다. 이 표의 차이는 Helixer에서 TransGenic을 뺀 값이다. [원본 표](../../results/macro.tsv)의 반대 부호와 신뢰구간 양끝도 대조했다. 원래 가설에 대한 보조 분석이며 다중비교 보정은 하지 않았다.

## 이 예측들이 완전한 BUSCO를 늘렸는가

두 방법 중 Helixer만 완전하게 검출한 BUSCO 640개 그룹에서 모든 검출 단백질이 반복 비율 50% 이상인 경우는 6개였다. [단백질과 반복서열 대조](protein_support.md)에서는 반복 비율, 원래 도구 한 개에서만 검출한 구조, 참조 및 관측 범위 밖인 구조를 나눠 비교했다. 보정 후에는 Helixer 고유 검토 후보 1,937개 중 1,240개에 겹치는 CDS가 없었다. 이 중 OMArk 계통 일치는 337개였다. [원래 정답 보존과 변경](refinement_overlap.md) · [개별 검토용 명세](candidate_registry.tsv) · [요약 그림](comparison/repeat_evidence.png)

## 어느 구조를 먼저 확인해야 하나

[후속 확인](../../followup_20261221/evidence/README.md)에서 Helixer 후보 1,937개 중 331개에 원래 RNA 정렬이 겹쳤다. 이 문서의 미관측 기준은 조립한 exon과 단백질 투영에만 적용한다.

가장 구체적인 검토 대상은 네 가지 DNA 단독 도구 중 Helixer만 예측했고, CDS(단백질 코딩 영역)의 절반 이상이 반복서열이고, 참조 코딩 유전자 범위 밖이며, StringTie로 조립한 exon과 miniprot 단백질 투영이 어느 가닥에도 겹치지 않은 구조다. 이 조건을 모두 충족하는 **1,937개 중 1,773개(91.5%)는 CDS가 1 kb 미만**이었다. 같은 방식으로 세면 Tiberius 2,002개, ANNEVO 600개, TransGenic 556개다. [네 도구의 고유 구조와 공통 구조](dna_overlap.tsv)

- 다른 도구의 예측 여부를 묻지 않으면 같은 조건에 Helixer 2,331개, TransGenic 769개가 해당한다. 두 수의 차이 1,562개는 전체 순차이의 7.1%다. 이 중 1 kb 미만의 순차이는 1,459개다. 참조 유전자 범위는 가닥과 관계없이 유전자별 첫 CDS부터 마지막 CDS까지다.
- 두 도구만 대조하면 Helixer에만 있는 구조는 75,292개, TransGenic에만 있는 구조는 53,326개다. 이 중 참조와 일치한 것은 각각 13,150개와 6,259개다. 공통 구조 42,371개 중에는 24,727개가 일치했다. 이 세 집합에서 Helixer의 일치 수 37,877개와 TransGenic의 30,986개를 다시 얻는다.
- 같은 위치에서 경계가 하나만 달라도 두 개의 서로 다른 구조가 된다. 위 수치는 고유 전사체 구조를 센다. 실제 유전자 누락, 다른 조직의 발현, 불완전한 단백질 정렬, 주석 차이도 가능하므로 실제 오탐 수는 별도의 검증이 필요하다.

[후속 장독 대조](leaf/README.md)에서 *Vitis*의 Helixer 고유 후보 707개 중 25개는 잎의 PacBio read와 겹쳤다. 다중 구간인 480개 중 한 구조가 같은 가닥 read 한 건과 코딩 구간 전체의 연결이 일치했다. 이 관측은 원래 필터를 변경하는 데 쓰지 않았다.

## 원본을 그대로 둔 필터 실험

![종별 예측 수 차이와 Helixer 필터의 F1 변화](figure/filter_effect.png)

**A** 각 종에서 CDS의 50% 이상이 반복서열인 구조 수를 Helixer에서 TransGenic 순으로 뺐다. 초록색은 참조 일치, 갈색은 참조 코딩 유전자 범위 밖이며 두 근거가 모두 관측되지 않은 구조다. 회색은 나머지 참조 불일치다. **B** 같은 종 순서로 가상 필터를 적용한 Helixer의 전사체 F1에서 원래 F1을 뺀 값을 %p로 표시했다. 원은 반복 비율만 적용한 경우, 네모는 조립된 RNA와 단백질 투영이 모두 겹치지 않을 때만 제외한 경우다. 선은 1 Mb 구간별 paired bootstrap(같은 구간을 짝지어 복원 추출) 10,000회의 95% 구간이다. [그림 코드](figure/filter_effect.py) · [벡터 그림](figure/filter_effect.svg)

- Helixer에서 반복 비율 50% 기준만으로 제외하면 참조 불일치 16,528개와 정확한 구조 3,709개가 사라진다. 참조 유전자 3,591개는 정확했던 구조를 모두 잃는다. 네 종 평균 전사체 F1은 0.3059에서 0.2992로 낮아진다. *Zoysia*에서만 정확한 구조 2,719개를 잃어 0.1318에서 0.0754로 떨어진다.
- 반복 비율 기준을 만족하고 양쪽 가닥에서 조립된 RNA exon과 투영된 단백질 CDS가 모두 겹치지 않는 구조만 제외하면 불일치는 3,617개, 정확한 구조는 120개가 사라진다. 참조 유전자 114개가 정확한 구조를 모두 잃는다. 평균 F1은 0.3102가 된다. 같은 필터에서 TransGenic DNA 단독은 불일치 1,269개와 정확한 구조 50개를 잃고 평균 F1이 0.2729에서 0.2743이 된다.
- *Periploca*에서는 두 근거를 확인한 필터가 Helixer의 불일치 860개를 제외하면서 정확한 구조는 모두 보존했다. *Vitis*, *Zoysia*, *Cyperus*에서는 정확한 구조를 각각 44개, 23개, 53개 잃었다. [종별 1,067개 시나리오와 구간 추정치](filters.tsv)
- Helixer 단독에 RNA와 단백질로 만든 필터를 적용하면 입력 자료가 달라진다. 원래 DNA 단독 결과와 필터 실험을 분리한다. 이 네 종에서 가장 높은 F1을 내는 절단값을 고르거나 원본 주석에서 구조를 삭제하지 않았다.

[공식 전이인자 표시와의 대조](../../results/zoysia/README.md)에서 *Zoysia*의 반복 비율 50% 이상 참조 일치 구조 중 `/TE`가 있는 것은 Helixer 2,719개 중 80개, TransGenic 2,575개 중 73개였다. 이 표시는 참조와 같은 구조에서 확인했다.

## 집계 기준과 자료

1. [Red 마스크](../inputs.tsv)의 반복 구간이 CDS에서 차지하는 비율을 사용했다. UTR(비번역 영역)과 intron(인트론)은 제외하고 중복 염기는 한 번만 센다. Red는 전이인자의 종류나 실제 유전자의 존재를 판정하지 않는다.
2. [구조별 근거 집계](support.tsv)에서 `exact`는 가닥과 CDS 전 구간 일치다. 나머지는 같은 가닥 CDS 중첩, 반대 가닥 CDS만 중첩, 코딩 유전자 범위만 중첩, 범위 밖 순으로 분리했다. 두 자료 중 어느 하나라도 한 염기 이상 겹치면 가상 필터에서 그 예측을 남긴다. 이 자료는 주석 없이 조립한 StringTie exon과 표적 속을 제외한 miniprot 투영이다. 분자 수준의 독립적인 장독 검증과 구분한다.
3. [조건별 50% 집계](repeat_detail.tsv)의 `source_reuse`는 이 두 자료가 예측에 이용된 경로를 표시한다. `neither`는 두 자료 모두 미사용, `protein`은 단백질, `both`는 두 자료 모두 직접 또는 원래 주석을 통해 사용한 경우다. *Zoysia* 장독 단독은 이 두 자료와 다른 입력이다.
4. [반복 구간과 길이별 점수](strata.tsv), [차이의 구성과 95% 구간](gap.tsv), [필터별 종 평균](filter_means.tsv)은 서로 다른 질문을 다룬다. 반복서열 한 염기 이상, 25% 이상, 50% 이상, 80% 이상, 100% 모두 공개한다. 차이의 구간은 종별 수치다. 네 종의 95% 구간을 따로 더하지 않는다.
5. [네 도구의 교차 집계](membership.tsv)는 고유 CDS 구조 224,613개를 15,984행에 요약했다. `HEL_alone_of_four`는 `HEL_without_TG_DN`에 포함된다. 두 값을 더하지 않는다. `outside_unobserved_ge50`은 반복 비율 50% 이상이고 코딩 범위 밖이며 두 근거가 모두 없는 경우다. `unobserved_ge50`에는 참조 일치도 포함될 수 있다.
6. [검증 해시](CHECKED.json)를 대조한 뒤 [요약 코드](summary.py)를 실행하면 세 표가 재생성된다. 원본 점수와 97개 조건의 분모, 일치 수 및 가상 필터의 제거 수를 대조했다. 채점 전후 DNA 도구 4종의 분포 384개와 다섯 절단값에 대한 종별 개수 차이 및 95% 구간 20개가 일치했다.

## 재실행

[원래 경로와 환경](../../execution/RUNBOOK.md)을 설정한 뒤 [고정 코드](https://github.com/wyim-pgl/transgenic/blob/f3bb8daf552a7a1244f995b9f914b546c4682762/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_repeat_support.py)와 [교차 집계](../dna_membership.py)를 쓴다. 등록 및 완료 파일의 해시를 그대로 확인하고 출력 폴더는 따로 만든다.

```bash
export PYTHONPATH="$W/src/f3bb8daf552a7a1244f995b9f914b546c4682762:$PYTHONPATH"
frozen="$W/runtime/runs_final18.tsv"
"$P" -u "$W/src/f3bb8daf552a7a1244f995b9f914b546c4682762/plant_repeat_support.py" \
  "$B" "$W/manifest" "$W/repeat/inputs.tsv" "$frozen" e7a8cd9a9c33738480d7067a1b2eacfd2ce71d1bf46d66483ca619dbdc928c03 \
  "$W/panel" fcbf46df5a587f2a03c9b8446eaea53701db28918dd5571d5254d2eba7c38767 "$W/repeat/support"
"$P" -u "$W/src/a7173a08665a45ef5d242527e9be3c4ee89d08b8/dna_membership.py" \
  "$B" "$W/manifest" "$W/repeat/inputs.tsv" "$frozen" "$W/panel" "$W/repeat/support" \
  556191f054e4ec942d8968fe1ec673e767193d7024cfad847ba202eb8e5c3694 "$W/repeat/membership.tsv"
```

`membership.tsv`와 `support`의 결과를 이 폴더에 나란히 두고 `python3 summary.py`로 실행한다. `../count_gap.tsv`의 사전 집계와 일치하는지도 확인한다.

세 범주의 블록별 비교를 다시 계산하려면 위 환경에서 새 출력 경로를 사용한다.

```bash
"$P" stratified.py "$B" "$W/manifest" "$W/repeat/inputs.tsv" "$frozen" "$W/panel" "$W/repeat/bands32"
```
