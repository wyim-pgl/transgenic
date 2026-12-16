# 독립 종 후보를 고른 근거

2026-12-16 · [실행 계획](../../plans/benchmark_independent_species_plan_20261216.md) · [Helixer 77종과 기존 9종](../../tech/helixer_training_species_overlap_20261215.md)

**이전 검색에 사용한 단백질까지 대조한 뒤 *Vitis piasezkii*, *Periploca sepium*, *Zoysia japonica*, *Cyperus rotundus*를 제안한다.** 네 종 모두 비교 도구의 공개 개발·평가 종 목록과 두 단백질 자료에서 종 단위 일치가 없었다. *Vitis*는 같은 속의 *V. vinifera*가 개발 목록에 있다. 이 종을 뺀 세 종의 차이도 별도로 제시한다. 새 종에서의 정확도는 측정하지 않았다.

## 파일을 읽는 순서

1. [species_exposure.tsv](species_exposure.tsv)에서 종별 사용 이력을 확인한다. Helixer의 개발 77종과 시험 13종, Tiberius 연구의 54종 및 TransGenic의 9종을 합치고 중복을 제거한 120종이다. `not_listed`는 그 자료에 종명이 없다는 뜻이다. [corpus_9.tsv](corpus_9.tsv)는 TransGenic 원본 18개의 파일명·버전·체크섬을 기록한다.
2. [prior_protein_exposure.tsv](prior_protein_exposure.tsv)는 기존 OrthoDB 및 Swiss-Prot 단백질 수와 훈련용 cache(미리 계산해 둔 입력)에서의 정렬 구간 수를 구분한다. 후보의 NCBI taxon ID(분류 번호)가 각 원본의 계통 경로에 있으면 하위 분류까지 포함했다. 이름이 바뀌거나 합쳐진 과거 번호의 처리와 공개되지 않은 학습 이력은 최종 등록 전 다시 확인한다.
3. [assembly_candidates.tsv](assembly_candidates.tsv)에서 `candidate` 4종, 단백질 이력 확인으로 바뀐 `superseded` 3종, 조건을 충족하지 못한 `not_eligible` 4종을 구분했다. [nuclear_inputs.tsv](nuclear_inputs.tsv)는 예정된 핵 염색체 수·길이, 파일명과 공개 MD5를 담는다. [rna_candidates.tsv](rna_candidates.tsv)의 각 행은 후보 연구 안의 run(시퀀싱 기록) 한 건이다. 실제 사용할 전체 파일 목록은 pilot(절차 시험) 후 해시와 함께 고정한다.
4. [run_matrix.tsv](run_matrix.tsv)의 각 행은 한 종에서 한 도구·입력 조합을 뜻한다. `proposed` 12건은 DNA 전용, `requires_input_validation` 8건은 RNA 변환 검증 대기다. 두 집합 모두 실행 전이다.

## 원래 후보를 교체한 이유

[초기 4종안](https://github.com/wyim-pgl/transgenic/blob/8df87e58bb49644a9b2e4007ebec5191353ecd17/mydocs/plans/benchmark_independent_species_plan_20261216.md)에서 세 종은 TransGenic의 학습 대상 유전체 목록에 없었으나 과거 OrthoDB 자료에 그 종의 단백질이 있었다. 해당 단백질의 정렬 구간은 학습용 9종 각각에서 확인됐다.

| 초기 후보 | OrthoDB 단백질 수 | 학습 cache의 정렬 구간 수 | 그중 학습 구간 제외 표시가 없는 수 |
|---|---:|---:|---:|
| *Thlaspi arvense* | 25,047 | 366,205 | 180,890 |
| *Juglans regia* | 30,244 | 545,137 | 268,756 |
| *Paspalum vaginatum* | 30,299 | 491,913 | 249,431 |
| *Cyperus rotundus* | 0 | 0 | 0 |

단백질 한 개가 여러 구간에 정렬될 수 있다. 위의 수는 염기 수, 유전자 수, 학습 중 실제로 선택된 횟수와 다르다. [입력 생성 코드](../../../src/transgenic/evidence/b6_tracks.py#L18-L41)는 학습마다 일부 단백질을 제외할 수 있다. [단백질 채널](../../../src/transgenic/evidence/b6_tracks.py#L121-L134)은 각 염기를 덮은 서로 다른 출처의 수를 변환해서 담는다. 단백질 원서열이나 표적 유전체의 정답 주석이 그대로 입력된 것으로 해석하지 않는다. 이전 검색 자료의 간접적인 영향까지 줄이기 위해 세 종을 교체했다.

## 확인 절차와 범위

- 과거 [단백질 자료 식별 기록](../../../notes/b6_blastx_lineage_preflight_20260914.md)에 따라 OrthoDB 12와 식물 Swiss-Prot의 원본별 등록 수를 읽었다. OrthoDB의 관측 분류 번호는 408개, Swiss-Prot은 2,208개였다. OrthoDB의 총 12,115,085개 서열과 분류 번호별 수가 별도 필터 기록과 일치했다. 두 계통표의 SHA-256은 각각 `812449ea6b4c8d21b095efeb1767bd23e6622d07e781768d84b718c0bf2c71d5`, `402bca970569cc2c0192ba185c12c8fcaed99ecafd71f46a5e19f4f2789615ce`였다.
- Pronghorn CPU 작업 `6343127`은 학습 입력 455개 파일의 해시와 총 653,922,028행을 확인했다. [학습 입력의 단백질 출처 필드](../../../src/transgenic/evidence/b6_obs_cache.py#L224-L255)를 기준으로 구분한 3,703개 조합, 179,472,762개 정렬 구간 중 89,137,041개에는 학습 구간 제외 표시가 없었다. 잘못된 상태는 0건이다. 부모 작업과 batch가 `COMPLETED 0:0`였고 프로그램 출력·종료 표시·개수·빈 오류 로그를 확인했다. `.extern`에만 `OUT_OF_MEMORY 0:125`가 기록됐다. 소요 71초, batch MaxRSS 742,824 KiB, GPU 사용 0시간이다.
- 입력 목록 SHA-256은 `11b4c757c46d062490aa8d54534d0b3f865ce3577cf064ae738ceded09f42718`, 집계 로그는 `9e4f8f34d85bf3e35f72db6d7955f01e5cdcdc04a8e81694711363ae17e93bd4`다. DuckDB 1.5.5에서 다음 쿼리의 `?`에 검증한 455개 Parquet 파일 목록을 전달했다. `organism`의 첫 밑줄 앞 번호를 OrthoDB 계통표에 연결했다.

```sql
SELECT species, organism, count(*) AS blocks,
       count(*) FILTER (WHERE NOT train_tiles_excluded) AS unflagged,
       count(*) FILTER (WHERE molecule_state IS DISTINCT FROM 'train_track'
         OR source IS DISTINCT FROM 'protein' OR row_type IS DISTINCT FROM 'track'
         OR coalesce(organism, '') = '' OR train_tiles_excluded IS NULL) AS invalid
FROM read_parquet(?)
WHERE kind = 'protein'
GROUP BY species, organism
ORDER BY species, organism
```

- [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/genome/)의 Mesangiospermae 분류 번호 `1437183`에서 염색체 수준 이상이고 주석이 있는 조립본 701개를 추가 검색했다. NCBI 조립 보고서의 MD5를 확인하고 `assembled-molecule`이면서 `Chromosome`인 항목을 합쳤다. *Z. japonica*는 [Plant GARDEN의 20개 염색체](https://plantgarden.jp/ja/list/t309978/genome/t309978.G001)와 [같은 버전의 서열·주석 파일 목록](https://plantgarden.jp/en/download/t309978/t309978.G001/)을 사용한 추정이다. *C. rotundus*는 [별도 주석](https://doi.org/10.6084/m9.figshare.29435915.v3)이 필요하다.
- ENA 등록 자료는 [계획서의 검색 조건](../../plans/benchmark_independent_species_plan_20261216.md)을 따랐다. 네 종에서 입력과 검증의 예시 8건은 study ID와 sample ID가 각각 모두 다르다. 같은 생물 재료의 재등록, 품종 차이, 표적 주석 제작 참여, 실제 정렬 가능성은 확인 전이다. 이 단계에서 새 조립본과 RNA 원자료를 내려받거나 채점하지 않았다.
