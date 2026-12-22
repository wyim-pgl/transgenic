# 식물 4종 벤치마크 결과

2026-12-19 21:57 PST · [Excel 통합표 32개 시트](results/plant_benchmark.xlsx) · [사전 등록 조건](PROTOCOL.md) · [종별 예측 수](execution/verified_counts.tsv) · [고정 파일과 해시](execution/predictions.tsv)

**네 종의 DNA 단독 전사체 F1은 Helixer 0.3059, TransGenic 0.2729였다.** 참조와 예측 양쪽에서 CDS(단백질 코딩 영역)와 반복서열이 한 염기도 겹치지 않는 구조만 비교해도 Helixer의 평균 F1이 4.18%p 높았다. 같은 조건에서 네 종 모두 Helixer가 더 높았다. [구간별 짝 비교](repeat/evidence/paired_by_repeat.tsv)

## 2026-12-22 원래 OMArk의 최종 분류 대조

**네 종의 miniprot 단백질 10,402,698개와 보존 유전자군 50,534건에서 최종 판정 차이는 0건이었다.** [원래 OMArk를 다시 실행한 결과](followup_20261221/omark/README.md)에서 두 가지 ID 조회 방식의 개별 판정과 분류 합계를 모두 확인했다. 기존 점수는 유지했다. [6개 공개 장독 파일](followup_20261221/provenance/ordered_reads.tsv)의 서열과 순서는 등록별로 일치했으며 개별 분자 번호는 남아 있지 않았다.

[후속 결과와 재현 자료](followup_20261221/README.md) · [추가 분석 통합표](followup_20261221/followup.xlsx)

## 2026-12-21 근연종 CDS 투영과 RNA 후속 확인

**같은 속의 기증종을 사용한 두 주 비교에서 GMAP의 전사체 F1은 포도 0.3683, 잔디 0.2115였다.** 다른 속의 두 주 비교에서는 *Periploca* 0.0138, *Cyperus* 0.0072였다. 주 비교 네 종 평균은 0.1502였다. [GMAP 보고서](followup_20261221/gmap/README.md) · [종별·조건별 Excel](followup_20261221/gmap/gmap_benchmark.xlsx) · [그림](followup_20261221/gmap/figure/gmap_transfer.png)

- 같은 종의 타깃 서열 단독과 기증종의 기존 주석을 쓰는 방법은 입력이 다르다. GMAP에서 기증종을 추가로 바꾼 두 경우와 여러 위치를 허용한 결과는 따로 기록했다. [입력과 원본 파일](followup_20261221/gmap/file_manifest.tsv). 기존 예측 97개와 단백질 101개 집합의 점수는 그대로 유지했다.
- [기존 RNA 정렬과 추가 43개 라이브러리](followup_20261221/evidence/README.md)를 직접 대조했다. Helixer 검토 후보 1,937개 중 686개에 고유 정렬이 겹쳤다. 추가 자료에서만 관측된 후보는 434개였다. 같은 가닥에서 기증종의 GMAP CDS와 겹친 구조는 110개이고 모든 CDS 경계가 일치한 경우는 한 개였다. [후보별 자료](followup_20261221/results/candidates.tsv)
- Helixer에 가상 필터를 적용하되 두 RNA 자료 중 어느 한 곳에서라도 고유 정렬이 있으면 남길 때, 참조 불일치 2,096개와 정답 47개가 제외됐다. 이 값을 실제 오탐 수로 쓰지 않는다. 원본은 보존했다. [네 방법의 비교](followup_20261221/results/rna_filter_means.tsv)

## 구조 평가 97개

- [DNA 단독](results/overview.tsv)에서 ANNEVO는 0.4010, Tiberius는 0.3840이었다. [RNA 및 단백질 통합](results/README.md)에서 TransGenic은 0.3536, BRAKER3는 0.3952였다. 단백질 단독 TransGenic은 0.3431이었다. [도구별 그림](results/figure/structural_comparison.png) · [종별 점수](results/structural.tsv) · [평균 차이와 95% 구간](results/macro.tsv)
- Helixer에 TransGenic의 두 가지 보정을 함께 적용한 탐색 결과는 0.3188이었다. F1은 네 종 모두 올랐다. 정확한 구조 308개가 순감소했다. 복원한 유전자도 손상된 유전자보다 많았던 종은 두 종이었다. [15개 보정 조합과 두 조건을 동시에 만족한 종](results/refinement.tsv)

## 반복서열과 과잉 예측

**2026-12-21 추가 확인.** [원래 RNA 정렬](followup_20261221/evidence/README.md)에서 Helixer 후보 1,937개 중 331개에 read가 겹쳤다. 아래의 관측 기준은 조립된 RNA와 단백질 투영에 한정된다.

- Helixer는 TransGenic보다 21,966개를 더 예측했다. 정확한 구조가 6,891개, 참조 불일치가 15,075개 더 많았다. CDS의 절반 이상이 반복서열인 범주의 순차이는 5,290개였다. [원래 예측의 구성](repeat/README.md)
- [네 도구의 예측을 대조](repeat/evidence/README.md)해 Helixer만 예측하고, CDS 반복 비율이 50% 이상이고, 참조 코딩 유전자 범위 밖이며, StringTie로 조립한 exon과 단백질 투영이 어느 가닥에도 겹치지 않는 1,937개를 구분했다. [*Vitis* 잎의 후속 장독 대조](repeat/evidence/leaf/README.md)에서 이 종의 후보 707개 중 25개에 장독이 겹쳤다.
- 원본은 보존했다. Helixer에서 반복 비율만으로 제외하면 평균 F1이 0.2992로 내려갔다. 조립한 exon이나 이종 단백질 투영이 겹친 구조를 남겨 두면 불일치 3,617개와 정확한 구조 120개가 빠지고 평균 F1은 0.3102가 된다. [필터 후 손익](repeat/evidence/filter_means.tsv) · [종별 그림](repeat/evidence/figure/filter_effect.png)

## 반복서열 후보의 단백질 근거

[단백질과 구조를 직접 대조](repeat/evidence/protein_support.md)했다. 두 방법 중 Helixer에만 완전한 BUSCO 640개 중 427개는 모든 검출 단백질의 CDS가 반복서열과 전혀 겹치지 않았다. 모든 검출이 반복 비율 50% 이상인 경우는 6개였다. Helixer의 1,937개 후보에만 의존한 완전한 그룹은 없었다.

- [보정 전후](repeat/evidence/refinement_overlap.md)에는 Helixer 고유 검토 후보 중 108개가 같은 구조로 남고 589개는 다른 구조와 겹쳤다. 겹침이 없는 1,240개 중 원래 OMArk 계통 일치가 337개였다. [네 도구의 후보 5,095개](repeat/evidence/candidate_registry.tsv) · [네 패널 그림](repeat/evidence/comparison/repeat_evidence.png)
- [후보별 판정](repeat/evidence/candidate_retention.tsv)과 [원래 분모](repeat/evidence/protein_support.tsv)는 별도로 기록했다. 반복 비율과 단백질 분류만으로 미주석 유전자의 존재를 판정하지 않는다.

## 단백질 평가 101개

- [예측 97개와 참조 4개](results/protein/README.md)에서 입력 12,959,534개 중 12,959,522개를 OMArk가 판정했다. [길이 미달 12개](results/protein/below_index_k.tsv)는 판정 불가로 분리했다. [원래 분모](results/protein/proteomes.tsv) · [전수 대조](results/protein/coverage.tsv)
- [네 종의 평균](results/protein/protein_means.tsv)에서 Helixer와 TransGenic DNA 단독의 BUSCO 완전성은 각각 90.54%, 83.26%였다. OMArk 계통 일관성은 각각 84.08%, 91.22%였다. [보정 전후 단백질 비교](results/protein/helixer_quality.md)
- [공식 단백질과의 대조](results/zoysia/README.md)에서 *Zoysia* 염색체 CDS 49,103개는 전부 일치했다. 같은 유전자의 공식 단백질에서도 완전한 BUSCO는 574/1,614개였다. 반복 비율 50% 이상인 Helixer 참조 일치 2,719개 중 공식 전이인자 표시가 붙은 구조는 80개였다.

[최종 작업 확인](results/protein/OMARK_LOOKUP.md)에서 대형 miniprot 투영에 대한 기존 OMArk 조회 방식은 네 종 모두 18시간에 시간 초과됐다. 검증된 HMMER 검색만 사용해 후속 과정을 모두 별도로 계산한 4건은 정상 종료했다. 두 실행의 [BUSCO 상세 표 및 OMAmer 10,402,698개 검색 행](results/protein/projection_comparison.tsv)은 실행 시각을 제외하면 일치했다. 시간 초과된 대조군에는 최종 분류가 없었다. 12월 22일에는 정상 완료한 검색 결과를 공통 입력으로 사용해 [원래 OMArk의 분류를 별도 검증](followup_20261221/omark/native_comparison.tsv)했다. [단백질 평가 및 검산의 단계별 이력](results/protein/slurm_steps.tsv)은 Excel과 별도로 제공한다.

## 검증한 출력

[DeltaAI의 본실험](execution/delta/gpu_time.tsv)은 74.7156 GPU시간, 시험을 포함하면 74.8614 GPU시간이다. [작업별 산출물](execution/delta/verified_decoding.tsv)과 [시간 계산 기준](execution/delta/README.md)을 함께 기록했다.

- [예측 수 표](execution/verified_counts.tsv)는 *Vitis piasezkii*, *Periploca sepium*, *Zoysia japonica*, *Cyperus rotundus* 순으로 97/97건의 검증 여부와 예측 수를 기록한다. `NA`는 등록 대상에 없는 조건이다. 실제 점수는 [종별 구조 지표](results/structural.tsv)와 [네 종 평균](results/overview.tsv)에서 확인한다.
- [전장 예측](manifest/runs.tsv)은 DNA 단독 16건, 장독 단독 1건, 단백질 12건, RNA와 단백질 통합 8건, 외부 예측 보정 60건이다. [외부 주석 20건](execution/external_gff_checked.tsv)과 보정 결과를 각각 점검했다. [GALBA 복구 절차](execution/GALBA_ID_QC.md)와 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/179e00b64b3fff704b2ce42646a15bd645b0777e/projects/transgenic/updates/2026-12-18_galba-join.md)에 네 종의 결과 및 점검 방법을 기록했다.
- TransGenic DNA 단독은 핵 염색체 47,334개 창의 점수로 해독했다. ANNEVO 보정은 네 종에서 A1(경계 점수 보정) 98,403개, B(합성 채널) 99,169개, Hybrid(두 방식 결합) 101,459개다. *Zoysia*의 장독 단독 결과는 27,767개다.
- [실행 순서](execution/RUNBOOK.md) · [명령과 환경](execution/README.md) · [DNA 자료 검증](execution/delta/README.md) · [DeltaAI 실행 명세](execution/delta_jobs.tsv)

## 외부 도구의 검증

- [BRAKER3의 전체 산출물](execution/br3_verified.tsv)은 104개 염색체, 유전자 94,930개, 전사체 106,124개, CDS 구간 523,812개다. 4개 작업의 본체와 batch가 정상 종료했다. extern의 메모리 신호를 기록하고 GFF3·GTF의 CDS 수, 단백질 및 코딩서열 수와 해시를 대조했다. *Vitis*에서는 64개 스레드 관련 경고가 있었으며 GeneMark와 BRAKER의 완료 기록을 확인했다.
- [GALBA용 *Vitis* 정렬 검증](execution/galba_vpi_alignment.tsv)에서 12,024,281개 질의의 ID를 전수 대조했다. 정렬 9,927,662개와 미정렬 2,096,619개였다. [검사 명령](execution/check_galba_source27.sbatch)에서 모든 정렬의 끝까지 읽고 원본 단백질과 정렬 해시를 계산했다. 이 파일은 GALBA 최종 유전자 예측이 아니다. 저자는 *Vitis*가 시간 초과될 때에만 이 정렬 결과를 사용하고 모든 후속 단계를 새 폴더에서 다시 계산하는 방안을 승인했다.

## 단백질 입력

- [miniprot 묶음별 실행 기록](execution/verified_miniprot_shards.tsv)에서 48건 중 48건의 본체와 batch, 로그, 압축 파일, 정렬 수, SHA-256을 대조했다. `extern`에서만 메모리 신호가 있었고 실제 작업이 모두 정상 종료한 경우 이를 별도 기록했다. 48 GiB 메모리 한도를 넘어 본체 작업이 중단된 묶음 5 네 건, 묶음 8 두 건, 묶음 10 한 건의 부분 결과를 격리했다. 210 GiB 및 `-K 128k`로 각각의 전체 입력을 처음부터 다시 제출했다. 재실행한 7건 모두 입력 전체의 정렬 수와 압축 파일을 확인했다.
- [선별 수와 입력 해시](execution/protein_projection.tsv)의 `accepted`는 B6 조건을 통과한 고유 최상위 정렬 수다. `unique_cds`는 같은 가닥과 CDS(코딩 영역) 구간의 중복을 제거한 투영 수다. 한 유전자 위치에 여러 투영이 겹칠 수 있다. 네 종의 단백질 질의 합계 48,369,536개에서 28,646,156개를 선별했다. 종별로 중복을 제거한 투영 수의 합은 10,402,698개다. `placements_sha256`은 묶음별 기록을 한 종씩 골라 묶음 번호순으로 정렬한 파일의 해시다.
- *Periploca*에서 32개 창을 단백질 단독 및 RNA 통합으로 각각 두 번씩 계산했다. 두 조건의 DNA 계산을 공유할 때에도 따로 계산할 때와 경계 및 구간 점수가 같았다. 두 출력을 별도로 검사하고 [실행 명세](execution/delta_jobs.tsv)의 `paired` 작업 시간은 한 번만 집계한다.

## 자료와 판정

- 총 8천만 쌍의 short RNA를 종별로 2천만 쌍씩 [정렬](execution/matched_rna.tsv)했다. 각 종의 동일한 BAM을 BRAKER3 입력과 StringTie 조립에 썼다. 조립 입력은 전사체 구조 한 종류당 한 단위로, 실제 장독과 별도로 구분한다.
- [검증용 장독](execution/RNA_QC.md)의 [공개 SRA 식별 정보](execution/spot_counts.tsv)를 확인했다. 검증 후보 5건의 70,984,296개 모두 이름이 단순 순번이었다. 원래 분자 구분자와 주석 제작 이력을 확인한 뒤에만 공동 1차 지표에 사용할 수 있다. 저자 결정으로 [유료 원본 전송](original_rna/README.md)은 보류했다. read 2개에서 관측한 구조 수는 독립적인 분자 2개의 검증 결과와 구분한다. 현재는 4종 공동 판정이 미확정이다.
- 2026-12-18 13:31 PST에 고정한 97개 파일로 구조 채점과 검산을 완료했다. 외부 입력 보정은 입력 자체 및 TransGenic의 DNA 단독과 짝지어 비교한다. 1 Mb 단위로 각 염색체에서 같은 구간을 10,000회 복원 추출한다. 같은 종은 도구 간에 같은 표본을 쓰고 종마다 다른 표본을 뽑는다. 참조 파일 혼입, 중복 경로, 누락된 조건과 손상된 파일을 거부한다.
- 단백질 지표는 같은 Sylvan 이미지의 BUSCO 6.1.0과 `embryophyta_odb10` 1,614개, OMAmer 2.1.2와 OMArk 0.5.0 및 LUCA 2.0.3을 사용한다. 버전 차이 경고를 확인해 기존 *Arabidopsis* 참조 단백질 27,206개로 시험했다. OMAmer 검색 본문과 OMArk 요약 해시가 기존 결과와 같았다. 비교 자료는 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/d8b36e3c1f46f727e550c64500b222801dddf922/projects/transgenic/updates/2026-12-17b_pacbio-identifiers.md)와 [TODO](https://github.com/wyim-pgl/transgenic/blob/main/.atl/todo.md)에도 기록했다.
