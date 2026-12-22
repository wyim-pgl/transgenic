# 식물 네 종의 GMAP 벤치마크와 후속 검증

2026-12-22 PST · **[추가 분석 Excel 33개 시트](followup.xlsx)** · [GMAP 전용 Excel 16개 시트](gmap/gmap_benchmark.xlsx) · [원래 평가](../STATUS.md) · [분석 설계](DESIGN.md)

## 근연종 CDS를 이용하면 어느 종에서 정확도가 높아지나

**포도와 잔디에서는 GMAP의 정확한 CDS 구조 F1이 Helixer와 TransGenic DNA 단독보다 높았다.** 네 종을 같은 가중치로 평균한 F1은 GMAP 0.1502, TransGenic DNA 0.2729, Helixer 0.3059였다. GMAP은 기증종의 기존 CDS(단백질 코딩 서열)와 주석을 사용한다. 기증종 선택과 입력 조건이 다른 결과를 별도로 표시했다.

[종별 결과](gmap/README.md) · [네 종 평균](gmap/results/four_species.tsv) · [타깃별 비교 42행](gmap/results/target_comparison.tsv) · [기증종과 타깃의 두 GFF3](gmap/RUN.md)

![기증종별 매핑률, CDS 구조 F1과 DNA 단독 도구와의 차이](gmap/figure/gmap_transfer.png)

- 같은 속의 기증종을 쓴 포도와 잔디에서 GMAP F1은 각각 0.3683과 0.2115였다. 다른 속의 기증종을 쓴 *Periploca*와 *Cyperus*에서는 0.0138과 0.0072였다. 기증종을 교체한 보조 비교는 각각 0.0454와 0.1249였다. 같은 속의 기증종을 이용한 보조 비교에서도 *Cyperus*의 F1은 두 DNA 도구보다 낮았다.
- TransGenic DNA 단독과 짝지어 비교하면 GMAP에서만 일치한 CDS 구조는 15,486개였다. GMAP에만 있던 참조 불일치도 113,099개였다. 두 값을 모두 함께 확인할 수 있다. [교집합과 차이](gmap/results/correct_overlap.tsv)
- 여섯 기증쌍에서 나온 대표 단백질 199,413개를 BUSCO에 입력했다. OMArk는 197,877개를 판정했다. 6 aa(아미노산) 미만인 1,536개는 판정 불가로 분리했다. [단백질 지표](gmap/results/proteomes.tsv) · [짧은 단백질](gmap/results/below_index_k.tsv)

## Helixer의 반복서열 예측을 얼마나 의심해야 하나

**반복서열만으로 Helixer와 TransGenic의 차이를 설명할 수 없다.** [반복서열과 겹치지 않은 구조](../repeat/evidence/README.md)에서도 Helixer의 평균 F1이 4.18%p 높았다. Helixer만 예측하고 참조 코딩 유전자 범위 밖에 있던 반복서열 후보 1,937개 중 686개에서 기존 또는 추가 자료의 고유 RNA 정렬이 겹쳤다. 이 후보들은 조립된 exon 및 단백질 투영과는 겹치지 않았다. 같은 가닥의 GMAP CDS와 겹친 구조가 110개였고 그중 한 개는 전체 경계가 일치했다. 전이인자와 유사한 도메인이 있는 단백질은 33개였다.

기존 가상 필터를 적용한 것으로 계산하면 Helixer의 참조 불일치 3,617개와 정답 120개가 제외됐다. 고유 RNA 정렬이 하나라도 겹친 구조를 남기면 각각 2,096개와 47개가 제외됐다. 원본은 보존했다. 전체 구조의 진위를 확정하지 않았다. [원본과 추가 RNA 자료](evidence/README.md) · [후보별 5,095행](results/candidates.tsv) · [종별 필터 손익](results/rna_filter_species.tsv)

![고유 RNA 정렬의 관측 비율과 가상 필터 손익](evidence/figure/rna_evidence.png)

## 시간이 초과된 OMArk 대조의 최종 결과

**원래 OMArk와 ID 인덱스를 추가한 OMArk의 최종 판정이 모두 일치했다.** miniprot 4개 집합의 단백질 10,402,698개와 종별 보존 유전자군 50,534건을 ID별로 비교했다. 원래 방식의 새 실행 네 건은 26시간 2분 52초에서 30시간 32분 51초이 걸렸다. 36개 파일 쌍 중 32쌍은 파일 내용이 그대로 같았고 단백질별 목록 4쌍만 기록 순서가 달랐다. [대조 방법](omark/README.md) · [분류별 건수](omark/class_counts.tsv) · [파일별 해시](omark/native_comparison.tsv)

## 장독으로 확인할 수 있는 범위

**NCBI와 ENA의 공개 변환본 6건은 같은 등록 안에서 모든 서열과 순서가 일치했다.** 잔디의 중복 등록 한 건을 제외한 검증 후보 5건은 70,984,296개 read(판독 서열)다. 파일별 순번으로는 한 분자를 여러 번 읽었는지 구분할 수 없다. 독립 분자 지지율과 이를 요구하는 공동 판정은 `NA`로 유지했다. 원본 분자 번호와 주석 제작 이력을 검증할 자료가 있어야 재개할 수 있다. [공개 장독 감사](provenance/README.md) · [전수 대조](provenance/ordered_reads.tsv)

## 재현 자료

이 폴더의 [고정 파일 목록](SHA256SUMS)에는 표, 그림, 보고서, 검사 코드의 SHA-256이 있다. 원본을 받은 직후 이 폴더에서 `sha256sum --strict -c SHA256SUMS`로 확인한다. Excel을 다시 만들면 내부 저장 시각에 따라 파일 해시가 달라질 수 있으므로, 재생성 결과의 수치는 코드에서 원본 TSV와 대조한다.

- [24개 GMAP 조건](gmap/runs.tsv)과 [파일 120건의 해시](gmap/file_manifest.tsv), [43개 추가 RNA의 정렬과 집계 해시](evidence/alignment_receipts.tsv), [원래 OMArk 실행 내역](omark/native_jobs.tsv)을 구분했다. Slurm의 [후속 작업 41건](slurm.tsv)에서는 본체와 batch가 정상 종료했다. 외부 단계인 `extern`에서만 메모리 경고를 확인했다. 원래 OMArk 분류 네 건은 pgl-gpu에서 따로 실행했다.
- [통합표 생성 코드](assemble_followup.py)는 연구실의 `xlsx_three_line.py --multi`를 사용한다. 이 폴더에서 `python3 -B assemble_followup.py`를 실행하면 33개 시트의 238,081개 셀을 원본 TSV와 대조한다. GMAP만 재생성하려면 `--gmap`을 붙인다. Excel에서 `four_species`는 주 비교 네 종의 합계와 평균, `target_comparison`은 기증종과 타깃을 구분한 직접 비교다. `candidates`는 후보별 관측 결과, `native_comparison`은 원본 OMArk의 검증 내역이다.
- [원래 97개 예측](../execution/predictions.tsv), [단백질 101개 집합](../results/protein/verified_jobs.tsv)과 [원래 통합표](../results/plant_benchmark.xlsx)를 덮어쓰지 않았다.
