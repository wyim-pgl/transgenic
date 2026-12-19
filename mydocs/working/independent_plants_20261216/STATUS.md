# 식물 4종 벤치마크 실행 현황

2026-12-18 17:25 PST · [사전 등록 조건](PROTOCOL.md) · [종별 예측 수](execution/verified_counts.tsv) · [출력별 SHA-256](execution/predictions.tsv)

[Excel 통합표](results/plant_benchmark.xlsx) · [도구별 성능 그림](results/figure/structural_comparison.png) · [가상 필터 그림](repeat/evidence/figure/filter_effect.png)

**[97개 조건의 구조 채점](results/README.md)을 완료했다.** DNA 단독의 네 종 평균 전사체 F1은 ANNEVO 0.4010, Tiberius 0.3840, Helixer 0.3059, TransGenic 0.2729였다. 단백질 단독 TransGenic은 0.3431, RNA와 단백질 통합은 0.3536, BRAKER3는 0.3952였다. [25개 방법 요약](results/overview.tsv) · [종별 정밀도와 재현율](results/structural.tsv) · [네 종 평균 차이와 95% 구간](results/macro.tsv)

[CDS와 반복서열이 겹치지 않는 범주](repeat/evidence/paired_by_repeat.tsv)에서도 평균 전사체 F1은 Helixer가 4.18%p 높았다. [외부 예측 보정](results/refinement.tsv)은 네 종 중 최소 세 종에서 F1 차이의 95% 구간 하한이 0보다 높고 복원한 유전자가 손상된 유전자보다 많아야 한다는 구조 조건을 충족한 조합이 없었다.

네 종의 Helixer 예측 수가 TransGenic DNA 단독보다 21,966개 많았다. 그중 정확 일치 구조의 순차이는 6,891개다. [반복 비율과 예측 길이](repeat/README.md)를 먼저 기록하고 채점 후 가상 필터의 정답 손실과 참조 불일치 감소를 추가로 대조했다. [반복서열과 근거를 대조한 결과](repeat/evidence/README.md), 다른 세 도구에서 같은 구조를 예측하지 않았고 반복 비율 50% 이상, 코딩 유전자 범위 밖, RNA와 단백질 중첩 없음에 모두 해당한 Helixer 구조는 1,937개였다. 원본은 그대로 두었다.

[공식 단백질과 주석 대조](results/zoysia/README.md)에서 *Zoysia*의 참조 단백질 49,103개를 다시 확인했다. 원래 번역과 공식 염색체 대응 단백질의 BUSCO 그룹별 판정은 모두 같았다. [잎 장독 대조](repeat/evidence/leaf/README.md)에서는 *Vitis*의 Helixer 고유 후보 707개 중 25개에 장독이 겹쳤다.

## 검증한 출력

[DeltaAI의 본실험](execution/delta/gpu_time.tsv)은 74.7156 GPU시간, 시험을 포함하면 74.8614 GPU시간이다. [작업별 산출물](execution/delta/verified_decoding.tsv)과 [시간 계산 기준](execution/delta/README.md)을 함께 기록했다.

- [종별 표](execution/verified_counts.tsv)의 열은 *Vitis piasezkii*, *Periploca sepium*, *Zoysia japonica*, *Cyperus rotundus* 순이다. `waiting`은 최종 경로에 파일이 없는 상태로 실행 중인 작업도 포함한다. `unverified`는 최종 경로에 파일이 있으나 아직 검증을 마치지 않은 상태다. `NA`는 등록 대상에 없는 조건이다.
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
