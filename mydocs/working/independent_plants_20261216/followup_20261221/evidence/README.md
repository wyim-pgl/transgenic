# 반복서열 후보에서 관측된 RNA와 단백질 도메인

**Helixer의 검토 후보 1,937개 중 331개에는 기존 RNA의 read(판독된 서열)가 겹쳤다.** 이 중 252개에서 한 위치에만 매핑된 신뢰도 높은 정렬을 확인했다. 기존 표의 `unobserved`는 StringTie로 조립한 exon(엑손)과 이종 단백질 투영 모두가 겹치지 않은 경우다. 조립본에 들어가지 않은 정렬은 이 범주에서도 관측될 수 있다.

## 첫 번째 확인에 사용한 자료

- [검토 후보 5,095개](../../repeat/evidence/candidate_registry.tsv)는 원래 네 DNA 도구 중 한 곳에만 있는 CDS(단백질 코딩 영역) 구조로 한정했다. 길이의 절반 이상이 반복서열이며 참조 코딩 유전자 범위 밖이고 위 두 자료가 어느 가닥에서도 겹치지 않은 경우다. 도구 간 중복 여부와 참조 주석을 가리지 않고 같은 반복 비율과 두 자료의 중첩 조건을 적용한 [가상 필터 대상 10,273개](filter_reproduction.tsv)는 별도로 추적한다.
- [기존 RNA 정렬](../../execution/matched_rna.tsv)은 종마다 2천만 쌍이다. [관측 코드](short_support.py)는 일차 정렬 중 CDS에 실제로 겹친 구간을 집계한다. 두 가닥 모두에서 한 염기 이상 겹칠 수 있고, 같은 fragment(하나의 절편)에서 얻은 두 read의 이름이 같으면 한 번만 센다. `unique`는 각 정렬에서 `NH=1`이고 `30 ≤ MAPQ < 255`인 경우다. CDS 중첩에만 근거하면 반대 가닥 전사나 주변 전사와 구분하기 어렵다.
- splice junction(엑손 사이 연결)은 두 경계를 정확히 가로지르고 `XS`가 예측 가닥과 같은 경우만 별도 집계한다. Helixer 후보 중 CDS에 intron(인트론)이 있는 1,414개에서 이 기준과 고유 정렬 기준을 모두 충족한 접합부가 하나 이상 있는 구조는 17개였다. 전체 전사체나 독립 분자 수를 판정하는 기준으로 쓰지 않는다.
- 종별 원본은 [*Vitis*](baseline/Vpi.tsv), [*Periploca*](baseline/Pse.tsv), [*Zoysia*](baseline/Zjp.tsv), [*Cyperus*](baseline/Cro.tsv)다. Helixer 후보 중 고유 정렬이 겹치는 수는 각각 155/707, 34/610, 21/204, 42/416이다. 키는 종, 도구, 단백질 ID 세 개다. 후보의 길이나 발현 여부로 선별하지 않았다.

## 서로 다른 근거를 구분했다

[원본 단백질](te_inputs.tsv) 414,354개에 [TEsorter와 식물 REXdb](classify_domains.sh)를 적용했다. [분류가 있는 단백질](screen.cls.tsv)은 5,020개였고 [도메인 검출](screen.dom.tsv)은 5,693건이었다. 한 단백질에서 여러 도메인이 나타날 수 있다. 도메인이 검출된 전사체라도 전이인자 유래의 기능성 유전자, 반복서열 및 기존 참조의 주석 차이를 추가로 확인해야 한다.

[추가 RNA 자료 43건](short_runs.tsv)은 [후속 설계](../DESIGN.md)에 따라 별도로 정렬했다. 기존 입력의 정렬, 추가 라이브러리의 정렬, [*Vitis* 잎의 장독 read](leaf_all.tsv), 근연종 [GMAP 투영](../gmap/DESIGN.md)을 구분한다. [원래 분자 식별자](../provenance/README.md)가 없는 자료로 독립 분자 수를 추정하지 않는다. 원래 예측 파일과 채점 결과를 보존한다.

## 추가 RNA 정렬 43건

기존 정렬 또는 추가 정렬에서 고유 RNA read가 겹친 Helixer 후보는 **686/1,937개(35.4%)**였다. 원래 정렬에서 확인한 252개에 추가 자료에서만 찾은 434개가 더해졌다. 종별로는 *Vitis* 357/707, *Periploca* 66/610, *Zoysia* 79/204, *Cyperus* 184/416이었다. 각 종의 시료와 조직, 서열 분석량이 다르다.

추가 RNA의 일차 정렬이 CDS에 겹친 Helixer 후보는 742개다. 이 중 633개에서 고유 정렬이 확인됐고, 199개에는 기존 고유 정렬도 있었다. intron이 있는 1,414개 중 79개는 추가 자료에서 한 개 이상, 18개는 모든 접합부에 가닥과 양 끝이 일치하는 고유 정렬이 있었다. 모든 경계가 서로 다른 read와 다른 라이브러리에서 관측될 수도 있다. [구조별 정렬 수](../results/review_support.tsv)

네 도구의 후보 5,095개를 같은 방식으로 확인했다. 기존 또는 추가 자료에서 고유 정렬이 겹친 수는 TransGenic 260/556, ANNEVO 170/600, Tiberius 495/2,002였다. 반복 비율이 높은 참조 일치 구조 14,460개 중 원래 RNA 조립 및 단백질 투영이 모두 겹치지 않았던 426개를 별도 대조군으로 유지했다. 이 집단에 속한 Helixer 정답 120개 중 73개에서도 고유 RNA 정렬이 보였다.

### 한 라이브러리에서 얼마나 넓게 관측됐나

**추가 RNA의 고유 정렬이 CDS와 한 염기 이상 겹친 Helixer 후보 633개 중 291개는 한 라이브러리의 고유 정렬이 CDS 절반 이상을 덮었다.** 그중 73개에서는 CDS 전체를 덮었다. 분모 1,937개는 그대로 유지했다. 같은 반복 비율과 조립·단백질 조건에서 참조와 정확히 일치한 Helixer 구조 120개에서도 고유 정렬을 같은 방식으로 확인했다. 한 염기 이상 겹친 구조는 70개, 절반 이상 덮인 구조는 44개, 전체가 덮인 구조는 17개였다. [종과 도구별 관측 범위](../results/rna_coverage.tsv)

- 각 라이브러리에서 여러 read가 덮은 CDS 염기를 중복 없이 센 뒤 가장 넓은 관측값을 사용했다. 서로 다른 라이브러리의 부분 관측을 더해 전 구간 관측으로 계산하지 않았다. 모든 접합부를 한 라이브러리에서 확인한 Helixer 후보는 17개였다. 위의 전 구간 관측 73개와 접합부 17개는 별도 조건이며 합산하지 않는다.
- [집계 코드](rna_coverage.py)는 [CDS 길이](coding_lengths.tsv)와 신규 정렬의 `peak_unique_bp`를 대조한다. `any_bp`, `half_or_more`, `full`은 서로 포함된다. `all_in_one_library`와 `all_across_libraries`는 `multi`를 분모로 쓴다. `species=all`은 도구별로 네 종의 구조 수를 합한 행이다. 이 대조는 자료를 확인한 뒤 관측 범위를 설명하기 위해 추가했다. 필터에는 적용하지 않았다.

### 가상 필터의 손익

![후보의 RNA 관측과 Helixer 가상 필터의 손익](figure/rna_evidence.png)

**A** 괄호는 도구별 후보 수다. 원은 원래 고유 정렬만, 사각형은 원래 자료와 추가 자료 중 어느 한 곳에서라도 고유 정렬이 겹친 비율이다. **B** Helixer 전체에서 참조와 불일치한 구조가 줄어든 수를 가로축에, 함께 잃은 참조 일치 구조 수를 세로축에 표시했다. 원본에는 필터를 적용하지 않았다. [그림 입력과 코드](figure/) · [벡터 그림](figure/rna_evidence.svg)

- 기존 가상 필터는 CDS에서 반복서열이 절반 이상이고 조립된 exon 및 단백질 투영과의 중첩이 모두 없는 예측을 가정상 제외한다. 어느 도구에서만 예측했는지와 참조 정답은 결정에 쓰지 않는다. 이 조건의 Helixer 예측은 3,737개로, 검토 후보 1,937개를 포함한다.
- 원래 조건만 적용하면 참조 불일치 3,617개와 정답 120개가 빠진다. 기존·추가 RNA의 합집합에서 고유 정렬이 보인 구조를 남기면 각각 **2,096개와 47개**가 빠진다. 정확한 구조를 모두 잃는 참조 유전자는 114개에서 45개로 줄어든다. 일차 정렬이면 모두 보호할 때는 불일치 1,915개와 정답 42개가 빠지고 유전자 40개가 정답을 모두 잃는다.
- 네 종의 전사체 F1 평균은 Helixer 원본 0.3059, 기존 가상 필터 0.3102, 합집합의 고유 정렬을 보호할 때 0.3089, 일차 정렬을 모두 보호할 때 0.3086이다. 정답을 더 남기면 불일치도 더 남는다. 참조 불일치 수는 실제 오탐 수를 뜻하지 않는다. [종별 비교 96행](../results/rna_filter_species.tsv) · [도구별 평균 24행](../results/rna_filter_means.tsv)

### 자료와 재현 방법

[검증한 원본](archives.tsv) 1,029,820,981쌍에서 fastp 처리 후 1,020,291,025쌍이 남았다. HISAT2 정렬에서 1,709,477,509개의 일차 read가 매핑됐다. 분모는 남은 쌍 수의 두 배다. [정렬 43건의 검증표](alignment_receipts.tsv)에는 run, BioSample, 원본 쌍 수와 필터 후 쌍 수, 일차 정렬 수, 정렬 파일과 구조별 표의 SHA-256을 담았다. *Cyperus*의 12개 run은 같은 BioSample이다. *Vitis*의 추가 RNA 중에는 참조와 관련된 자료가 있다. [자료 출처](../provenance/README.md)

1. [정렬 코드](align.sh)와 [완전성 검사](finish_alignment.py)로 입력, 종료 기록, 정렬 통계, 모든 구조 ID를 대조했다. [라이브러리별 표](libraries/)의 `review.tsv`와 `screen.tsv`는 각각 검토 집합과 가상 필터 집합이다. 시료가 같아도 각 run을 따로 집계하고 `unique_samples`에서 BioSample 중복을 제거했다.
2. `evidence` 폴더에서 아래 명령을 실행하면 [검토 집합 19,555개](../results/review_support.tsv)와 [필터 집합 10,273개](../results/screen_support.tsv)를 다시 만들고 두 집합의 키와 최초 분모를 검증할 수 있다. `unique_runs` 등 접두어가 없는 관측 수는 추가 43건만 합한 값이다. `old_`는 원래 정렬이다.
3. [가상 채점 코드](protect.py)는 먼저 보호할 구조를 결정하고, 그 뒤에 참조 일치 여부를 읽는다. 원본 1 Mb 구간을 10,000회 짝지어 재표본 추출했다. 표의 `low`와 `high`는 원본 F1에 대한 변화량의 95% 구간이다. `removed_fp`는 참조 불일치, `removed_tp`는 참조 정답, `lost_genes`는 마지막 정답까지 사라진 참조 유전자 수다. `original_`은 원본 정렬만 이용하고 `both_`는 두 자료의 합집합을 사용한다. [처음 결정한 조건](../DESIGN.md)

```bash
set -euo pipefail
mkdir recheck
python3 -B combine.py . recheck 8f44dfb8b08d17914fe2b796380c54fdcdee0ca5ef599168b431b0c22bc391ea
cmp recheck/review_support.tsv ../results/review_support.tsv
cmp recheck/screen_support.tsv ../results/screen_support.tsv
```

### 근연종 CDS, RNA와 전이인자 도메인의 교차 대조

주 비교의 기증종과 GMAP 한 위치 조건을 사용했다. **Helixer 후보 중 110/1,937개에서 GMAP의 CDS가 같은 가닥으로 겹쳤고, 한 구조에서만 전체 CDS 경계가 일치했다.** 110개 중 49개에는 원래 또는 추가 RNA에서 고유 정렬도 있었다. 기증종과 타깃 간에 구조가 달라질 수 있고, 기증 유전자 자체가 반복서열일 수도 있다. GMAP 불일치와 일치는 각각 오탐과 정답을 확정하는 기준이 될 수 없다. [종·도구별 관측](../results/observations.tsv) · [대조군별 합계](../results/evidence_totals.tsv)

- **모든 CDS 경계가 일치한 세 후보.** Helixer의 잔디 후보 `p26667`은 `Zjn_chr17`의 5,337,991–5,338,614 구간이다. 624 bp 중 544 bp가 반복서열이다. 기증종 *Z. matrella*의 `Zmw_sc03107.1.g00020.1.es.mkhc`를 매핑하면 같은 단일 구간이 나온다. GFF3의 가닥은 같지만 GMAP의 방향 판정은 `indeterminate`였고 이 위치에 원래 및 추가 RNA 일차 정렬은 없었다. ANNEVO의 포도 후보 `p5695`에서는 Gypsy 도메인이 검출됐다. Tiberius의 포도 후보 `p14993`에서는 추가 RNA 라이브러리 14개에 고유 정렬이 있었다. TransGenic DNA 단독 후보에는 이 조건의 완전 일치가 없었다.
- [기증 유전자별 대응](../results/exact_candidate_sources.tsv)은 `reference.gff3`와 기증종 원래 ID, `gmap.gff3`의 모든 CDS, `Allele.ctg.table`의 타깃 염색체를 다시 대조한 자료다. 표의 위치는 1부터 시작하며 양 끝을 포함한다. 매핑 일치율과 coverage(질의에서 정렬된 비율)는 GMAP mRNA 행의 값이다. 예를 들어 Tiberius와 일치한 942 bp는 2,193 bp 질의가 정렬된 전체 경로 중 GMAP이 CDS로 표시한 구간이다.
- **도메인 검출.** Helixer 후보 33개, TransGenic DNA 단독 25개, ANNEVO 100개, Tiberius 167개에서 전이인자 단백질과 유사한 도메인이 관측됐다. Helixer의 33개 중 11개에는 고유 RNA 정렬이 있었다. 나머지 22개도 관측한 자료에서 고유 정렬이 확인되지 않은 경우다. 전이인자 활성과 단백질 코딩 기능을 구별하려면 다른 근거가 필요하다. [도구별 전체 입력과 검출](../results/domain_counts.tsv)
- **보정 후 겹침이 사라진 사례.** 원래 Helixer 후보 중 OMArk가 `Consistent_Full`로 분류하고 두 가지 보정을 적용한 결과에 중첩이 없는 [46개](../results/review_46.tsv)를 확인했다. 12개에서 고유 RNA 정렬이, 10개에서 같은 가닥의 GMAP 중첩이 있었다. 이 두 집합은 중복될 수 있다. 38개 다중 구간 구조 중 한 개에서 추가 RNA가 접합부를 지지했다. GMAP의 모든 CDS 경계가 일치한 사례는 없었다.

[후보별 5,095행](../results/candidates.tsv)의 `gm_cds`는 원래 CDS, `gm_exons`는 exon 전체를 코딩 범위로 사용한 비교다. `identical`은 염색체·가닥·전체 구간 일치, `same_strand`는 같은 가닥의 다른 구조와 중첩, `opposite_only`는 반대 가닥에서만 중첩, `none`은 어느 가닥에도 중첩이 없는 경우다. [결합 코드](evidence_table.py)는 세 표의 해시와 후보별 키를 확인한다. 위 명령으로 `recheck`를 만든 뒤 `python3 -B evidence_table.py recheck`로 결합 표를 재현할 수 있다.
