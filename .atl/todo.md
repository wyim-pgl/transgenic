# TransGenic 진행 과제

## 2026-12-16~18 독립 4종 실험 진행

- [x] 21:49 PST 저자가 `ssh gpu`에서 micromamba 설치, 매니페스트와 문서 작성 및 벤치마크 실행을 요청했다. GB10 보조 사용을 허용했다. 기존 작업과 구분해 `exp/independent-plants-20261216`에서 실행한다.
- [x] 기존 Step 0의 정량 결과를 대조했다. 개발 표의 참조 검출 수와 정확 일치 수, 빈 타일과 오검출 전사체 수를 분리한다. P4b는 대표 CDS를 복원한 두 사례다. [검토 기록](../mydocs/working/step0_audit_20261216/README.md)
- [x] [조립본·환경 및 97건 매니페스트](https://github.com/wyim-pgl/transgenic/blob/800f75fdb38f6b0712890594fc419c799dbfab43/mydocs/working/independent_plants_20261216/PROTOCOL.md) 고정. 핵 염색체와 주석 대조, RNA 배정, 표적 속 단백질 제외 방침을 확인했다.
- [x] [RNA 51건 검증 및 두 종 장독 대조](https://github.com/wyim-pgl/transgenic/blob/6ead697efeacbcdae1f2cc6f550ccd7b280d8e93/mydocs/working/independent_plants_20261216/execution/RNA_QC.md). 네 종 모두 short RNA 2천만 쌍씩 추출했다.
- [x] [48개 단백질 입력 검증](https://github.com/wyim-pgl/transgenic/blob/ef569b2f12ee6904082860da79e37ed2a84bf3ce/mydocs/working/independent_plants_20261216/execution/verified_miniprot_shards.tsv). `6343408`·`6343409` 및 중단 후 처음부터 재실행한 `6343434`·`6343492`·`6343530_40`에서 본체, batch, 로그, 48,369,536개 질의, 파일과 GB10 선별 결과를 대조했다. 모두 `extern`에만 메모리 신호가 있었다. 네 종의 투영과 입력 배열 검증 완료.
- [x] 22:49 PST 저자가 DeltaAI 잔여 할당 병행 사용을 허용했다. GH200 시험 `3801461` 성공. pgl-gpu, GB10, Pronghorn CPU와 병행하며 TransGenic 재학습은 하지 않는다.
- [x] [DeltaAI DNA 추론 검증](https://github.com/wyim-pgl/transgenic/blob/c0111227e5eb1009e664674b4ebaf22695eb6cd1/mydocs/working/independent_plants_20261216/execution/delta/README.md). `3801507` 36개 작업에서 47,334개 창, 1,502개 파일의 해시를 확인했다. 실행 시간은 9.17 GPU시간이다.
- [x] ANNEVO 104개 염색체, 전사체 93,127개와 계층·좌표·해시를 확인했다.
- [x] Helixer 104개 염색체 117,663개 유전자, Tiberius *Zoysia*·*Cyperus* 합계 54,242개 유전자의 계층과 수를 검증했다.
- [x] Tiberius *Vitis* 32,076개 및 *Periploca* 21,549개 등 4종 107,867개와 모든 염색체를 대조했다.
- [x] [BRAKER3 네 종 검증](https://github.com/wyim-pgl/transgenic/blob/a58b0009cd0397f0f3f2aa32dad064a749b50736/mydocs/working/independent_plants_20261216/execution/br3_verified.tsv). `6343474_1`, `6343450_3`, `6343455_2`, `6343470_0` 본체·batch 정상이고 extern 단계에서만 메모리 신호였다.
- [x] [GALBA ID 충돌 재현과 수정](https://github.com/wyim-pgl/transgenic/blob/511aa7af39ed93e37273344b7aab55407a0d09bb/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). `6343444_1`은 원본 35개 ID 중복 및 최종 14개 부모 불일치로 격리했다. 실데이터 진단에서 좌표와 순서를 보존하고 54,340개 gene·59,760개 transcript의 ID가 각각 고유해졌다.
- [x] [*Cyperus* 수정본 검증](https://github.com/wyim-pgl/transgenic/blob/89165c0fbcdc58a7c692b3f0d66c7facffd403d8/mydocs/working/independent_plants_20261216/execution/gal_verified.tsv). `6343818_1`에서 전체 원본부터 다시 처리했다. 두 차례 병합과 54개 염색체의 최종 산출물 4종이 일치했다. 부모 구간을 벗어나는 전사체 14개가 0개가 됐다.
- [x] [*Cyperus* GALBA 보정 3개](https://github.com/wyim-pgl/transgenic/blob/31b1e113cdc6d28c4b9051c4e67f70b61cc27bf0/mydocs/working/independent_plants_20261216/STATUS.md). `3811888` 7개 작업과 8,947개 창을 검증했다.
- [x] [*Vitis* 복구 검증](https://github.com/wyim-pgl/transgenic/blob/0f344dfc8d21dadfd516953741b9cb7900f4e10a/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). `6343444_3` 시간 초과 뒤 `6343759`에서 확인한 정렬만 사용하고 `6343879_3`의 새 경로에서 모든 후속 과정과 결과를 대조했다.
- [x] [*Vitis* 보정 결과](https://github.com/wyim-pgl/transgenic/blob/de67d9ba8ee37784f6037c857e7f0a3bd229ff6b/mydocs/working/independent_plants_20261216/STATUS.md). `3813233`의 13개 작업과 3개 출력을 확인했다. [위키](https://github.com/wyim-pgl/wiki/blob/179e00b64b3fff704b2ce42646a15bd645b0777e/projects/transgenic/updates/2026-12-18_galba-join.md)에 네 종 GALBA 검증을 기록했다.
- [x] *Zoysia*·*Cyperus*·*Periploca*의 DNA 단독 및 ANNEVO 보정 3종, *Zoysia* 장독 단독 결과의 전체 염색체와 병합을 검증했다.
- [ ] [실행 절차](https://github.com/wyim-pgl/transgenic/blob/d08b13ea17f8e2213850bfe073a777596186ee28/mydocs/working/independent_plants_20261216/execution/RUNBOOK.md)에 따라 남은 조건의 예측, 해시, 짝 비교 및 단백질 평가를 마치고 미확정 항목을 구분한다.
- [x] [설치 현황과 중간 결과](https://github.com/wyim-pgl/wiki/blob/fd8886d9d9b6462f270854f21d3c2ae3dc54e1b8/projects/transgenic/updates/2026-12-16e_step0-independent.md) 및 [NCBI 원본과 비용](https://github.com/wyim-pgl/transgenic/blob/610c233d56257f40a3041f61a790c158f38050e3/mydocs/working/independent_plants_20261216/original_rna/README.md)을 기록했다. 원본 이전은 요청하지 않았다.
- [x] [공개 PacBio 10개 파일의 전체 식별 정보](https://github.com/wyim-pgl/transgenic/blob/3681dd13ade306b6f3a146032eb024fd08330b11/mydocs/working/independent_plants_20261216/execution/RNA_QC.md) 및 [위키](https://github.com/wyim-pgl/wiki/blob/d8b36e3c1f46f727e550c64500b222801dddf922/projects/transgenic/updates/2026-12-17b_pacbio-identifiers.md)에 입력, 검증 후보, 중복 대조의 차이를 정리했다.
- [x] 12월 17일 저자 결정으로 AWS·GCP 원본 BAM 유료 전달을 보류한다. 중복 등록은 한 표본으로 구분했다. 독립 분자와 원래 주석 제작 이력이 불명확한 경우 장독 지지율은 미확정이다. 그 경우 4종 종합 판정도 보류한다.
- [x] ANNEVO 보정·DNA 단독 3종 `3801653`, `3801673`, `3801852`, *Periploca* Helixer 보정 `3801854`, *Zoysia* Tiberius 보정 `3801891`과 장독 단독 `3801795`를 검증했다. *Periploca* 단백질 입력과 통합 입력의 시험 `3802830`에서 32개 창 전부 재계산했다.
- [x] [50개 출력과 검증 현황](https://github.com/wyim-pgl/transgenic/blob/f443c2c7e91044cadfca560ff3e4b491bdfa1237/mydocs/working/independent_plants_20261216/STATUS.md). *Vitis* ANNEVO 보정 `3801976`, Helixer 보정 `3801983`·`3802215`·`3802399`, *Cyperus* Tiberius 보정 `3802338` 모두 검증했다.
- [x] [59개 검증 결과](https://github.com/wyim-pgl/transgenic/blob/53d2c6bb911a7f8c4dab2c428fe7684891198105/mydocs/working/independent_plants_20261216/STATUS.md). Tiberius 보정 *Vitis* `3802863`, *Periploca* `3803178` 및 단백질 단독과 RNA 통합 *Periploca* `3802845`의 모든 파일과 종료 상태를 확인했다.
- [x] [75개 출력 검증](https://github.com/wyim-pgl/transgenic/blob/7619f6691d894ce57c44a8c6097a92b67729b558/mydocs/working/independent_plants_20261216/STATUS.md). 단백질 및 RNA 조건 `3803182`·`3803484`와 *Cyperus* 및 *Periploca* BRAKER3 보정 `3803825`·`3804518`에서 전체 창과 염색체를 확인했다.
- [x] [81개 검증](https://github.com/wyim-pgl/transgenic/blob/511aa7af39ed93e37273344b7aab55407a0d09bb/mydocs/working/independent_plants_20261216/STATUS.md). `3804308`과 `3805033`의 모든 조각과 최종 GFF3를 확인했다.
- [x] [네 종의 첫 병합 검증](https://github.com/wyim-pgl/transgenic/blob/414dbcabdac7bfb975fd11159d0d4ba88a77f264/mydocs/working/independent_plants_20261216/execution/galba_first_join.tsv). 모든 종에서 유전자 및 전사체 ID가 고유하다. `6343946`에서 *Cyperus* 원시 정렬 전체를 확인했다.
- [x] [예측 97건 고정](https://github.com/wyim-pgl/transgenic/blob/fd0b75b5f76c342c118f9cec44f4f588c18aab84/mydocs/working/independent_plants_20261216/execution/predictions.tsv). GALBA 원본과 보정 16건을 포함한다. [GPU 사용량](https://github.com/wyim-pgl/transgenic/blob/fd0b75b5f76c342c118f9cec44f4f588c18aab84/mydocs/working/independent_plants_20261216/execution/delta/gpu_time.tsv)은 DeltaAI 본실험 74.7156 GPU시간, 시험 포함 74.8614 GPU시간이다.
- [x] [구조 채점 97건 및 33건의 별도 집계](https://github.com/wyim-pgl/transgenic/blob/374e8087385e7be9c3781953aecd436a7fd2a859/mydocs/working/independent_plants_20261216/results/README.md). 종별 153개, 네 종 평균 차이 38개와 장독 결측을 대조했다.
- [ ] [101개 단백질 명세](https://github.com/wyim-pgl/transgenic/blob/374e8087385e7be9c3781953aecd436a7fd2a859/mydocs/working/independent_plants_20261216/results/protein/registry.tsv). Pronghorn `6344555` 및 `6344561`의 각 단계, 로그, BUSCO 및 OMArk 산출물과 해시를 검증한다.
- [ ] 구조 및 가상 필터를 한눈에 비교할 자료와 위키를 갱신한다.
- [ ] 종별 대표 후보 선정, 원고 제출, 기존 보관 자료 처리와 새 유료 자원 신청은 별도 결정으로 남긴다.
- [x] [62개 출력 검증](https://github.com/wyim-pgl/transgenic/blob/f6341dab5dc7848c0a59d4df9f3f4f534486d296/mydocs/working/independent_plants_20261216/STATUS.md). *Cyperus*의 `3802867`, `6343474_1`과 54개 염색체 파일을 대조했다. [반복서열 및 CDS 길이 분포](https://github.com/wyim-pgl/transgenic/blob/b06d3f511a39bae442aa678c00c9e5a1856578aa/mydocs/working/independent_plants_20261216/repeat/README.md)는 정답 주석을 읽지 않고 두 구현에서 160개 집계가 일치하는지 확인했다.
- [x] *Periploca* 단백질 12개 묶음 `6343861`과 `6343876_2`의 재조합 파일. 이전 파일 미사용, 새 정렬 전체 해시 일치.
- [x] *Periploca* `6343876_2`의 두 차례 ID 검사와 최종 산출물 4종을 확인했다. 부모 구간 불일치는 16개에서 0개로 줄었다.
- [x] [*Periploca* 보정 3건 확인](https://github.com/wyim-pgl/transgenic/blob/6145042aba48dfba1c26512c874904446d173f46/mydocs/working/independent_plants_20261216/STATUS.md). `3812188`의 9개 작업과 12,414개 창을 확인했다.
- [x] *Zoysia* `6343884`·`6343888` 12개 묶음의 본체와 batch, 원본 단백질 전체, 결합 해시를 확인했다.
- [x] [*Zoysia* GALBA 복구와 네 종 대조](https://github.com/wyim-pgl/transgenic/blob/eccd7e5d1b3f72158999277feea0f79fca94350d/mydocs/working/independent_plants_20261216/execution/GALBA_ID_QC.md). `6343940_0` 두 차례 병합, 20개 염색체와 최종 산출물 4종을 확인했다.
- [x] *Zoysia* 보정 `3813372`의 7개 묶음 및 3개 출력, 20개 염색체를 대조했다.
- [x] [DNA 단독 네 도구의 구조별 교차 집계](https://github.com/wyim-pgl/transgenic/blob/a7173a08665a45ef5d242527e9be3c4ee89d08b8/mydocs/working/independent_plants_20261216/repeat/DESIGN.md). 로컬과 pgl-gpu에서 가닥, 경계, 원본 셀 누락과 합성 97개 조건을 검증했다.
- [x] [DNA 4개 방법의 고유 구조 224,613개 교차 점검](https://github.com/wyim-pgl/transgenic/blob/dd91b894d8c58649c8f228f8a68065579ee2b8b9/mydocs/working/independent_plants_20261216/repeat/evidence/dna_overlap.tsv). 모든 도구에서 근거별 합계가 원래 집계와 일치했다.
- [x] [반복서열 가상 필터 검증](https://github.com/wyim-pgl/transgenic/blob/dd91b894d8c58649c8f228f8a68065579ee2b8b9/mydocs/working/independent_plants_20261216/repeat/evidence/README.md). 97개 조건에 같은 가상 필터 10종과 원본을 대조했다. 원본 구조, 점수와 판정 기준은 변경하지 않았다.

## 2026-12-16 현재 진행과 다음 작업

새 후속 작업은 발견 즉시 여기에 추가한다. 막힌 항목에는 이유와 재개 조건을 적고, 검증이 끝난 항목에만 완료 표시를 한다. 재시도 전에 [quarantine](quarantine.md)을 읽는다. 아래 과거 날짜의 대기 기록보다 이 절과 [최신 진행 기록](../notes/b6_wp5_prep_20261022/PROGRESS.md#ep4-long-20261216)을 우선한다.

### Ep4의 긴 구간 오검출

- [x] 기존 학습 자료 2,160개를 별도 검산하고 기준값을 고정했다. [개발 평가](https://github.com/wyim-pgl/transgenic/blob/2166123ae65a72b38ac0a05070941743639f2aed/mydocs/working/ep4_long_20261216/README.md)에서 102개 창의 전사체 F1이 0.3315에서 0.3912로 올랐다. 13개 기준을 모두 통과했다.
- [x] 기존 [holdout 102개](https://github.com/wyim-pgl/transgenic/blob/ff82c746054b6e3835ecda434c7c73ff7c5722c3/mydocs/working/ep4_long_20261216/README.md)에서 네 조건을 통과했다. K=5 대비 전사체 F1 0.4101 → 0.4381. 염기 정밀도는 0.7806 → 0.7680으로 낮아졌다.
- [x] Chr4 604개 타일 재현과 GFF3 검증 완료. 전사체 F1 0.5496 → 0.5743, 누락 719 → 651개.
- [x] [Chr5 878개와 Chr4·Chr5 합산](https://github.com/wyim-pgl/transgenic/blob/8d530a80afba3dcde2dd33a2ed9cb26820768df3/mydocs/working/ep4_long_20261216/README.md) 완료. DNA 전장 F1은 보정과 필터 0.5862, Helixer 0.6432다. 지정 시험 5개 블록에서는 각각 0.6181, 0.6667이었다. 원래 학습과 겹치는 구간과 겹치지 않는 구간을 나눴다.
- [x] [융합 오류 확인](https://github.com/wyim-pgl/transgenic/blob/8d530a80afba3dcde2dd33a2ed9cb26820768df3/mydocs/working/ep4_long_20261216/chrom/fusion_changes.tsv) 완료. 78개에서 114개로 늘었다. 새 조합 41개는 모두 기존 위치라 필터 적용에서 제외됐다. 현재 기준값을 조정해도 직접 거를 수 없다.
- [ ] **후속 설계 결정**. 보정 전 두 구조 이상에 걸친 30개와 한 구조만 겹친 11개를 구분해, 학습 자료에서 이웃 유전자 융합과 정상적인 단일 유전자 복원을 가를 수 있는지 검토한다. 별도 실험으로 진행하려면 비교 대상과 허용할 정답 손실·융합 기준을 먼저 정한다. 이번 결과로 기본 모델을 교체하지 않는다.

### Helixer·Tiberius·BRAKER3 비교

- [x] [종 목록과 단백질 기록](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/working/benchmark_independent_species_20261216/README.md)을 대조하고 [4종 20건 계획](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/plans/benchmark_independent_species_plan_20261216.md)을 작성했다. 새 종은 아직 실행 전이다.
- [ ] **본 실험 확정 전**. 저자가 종, 같은 속 단백질 제외 범위, 허용 격차·비용을 결정한다. *Vitis* 동속 비교, *Periploca* 주석과 검증 자료 중복, *Zoysia* 좌표·이용 조건, *Cyperus* 주석 사용 조건을 확인한다.
- [ ] **실행 승인 후**. 기존 종에서 TransGenic RNA 입력 변환, Tiberius 버전·가중치, BRAKER3와 전 과정 시간·저장 공간을 확인한다. 참조와 입력을 분리하고 자료·코드·평가 기준을 사전 고정한 뒤 새 종을 한 번 평가한다.

### 기존 결정 대기

- [ ] [#78 WP5](https://github.com/wyim-pgl/transgenic/issues/78). C5 자료와 정렬은 준비했다. B6 후보와 C2 평가 GPU 예산이 확정되면 고정된 유전자 위치 300개에서 C2·B6·C5를 비교한다.
- [ ] [#76 학습 자료](https://github.com/wyim-pgl/transgenic/issues/76). 양방향 마스킹 코드는 마련했다. 다음 코퍼스 구축 때 적용할 범위를 정한다.
- [ ] [#77 저장소](https://github.com/wyim-pgl/transgenic/issues/77). Pronghorn 사본 732 GiB의 보관 또는 아카이브 결정까지 현재 사본을 유지한다.
- [ ] [#75 AWS](https://github.com/wyim-pgl/transgenic/issues/75). CloudBank 사용 여부와 GPU 종류를 확정해야 한다. 당장은 보류한다.

### GitHub 이슈와 실제 남은 일

2026-12-16 13:00 PST에 [열린 이슈 33건](../mydocs/working/open_issues_20261216.tsv)을 확인했다. 이슈 상태와 실험 상태를 따로 기록한다. 위 네 가지 결정은 #75~#78에 해당한다. [#73](https://github.com/wyim-pgl/transgenic/issues/73)은 GitHub에서 열려 있으나 파일럿은 [판정 2/10](https://github.com/wyim-pgl/transgenic/blob/0a8b84ea5e13f06169bc1c0e2f13303b6e3b966c/mydocs/working/trackb_3760923_gate_20261213.tsv)으로 끝났다.

나머지 28건은 앞선 계획에서 이어진 항목이다. 지금 실행할 때는 기존 완료 기록과 선행 조건을 먼저 대조한다. 이슈가 열려 있다는 이유로 학습을 다시 돌리거나 제출 파일을 갱신하지 않는다.

- 입력 출처와 B1 평가 7건. #9, #10, #23, #25~#28.
- B5 학습·자원·문법 제약 6건. #18~#20, #48, #51, #52.
- 고정 예산 평가와 B7 비교 3건. #29~#31. [B7의 기존 설계](https://github.com/wyim-pgl/transgenic/issues/30)는 B5, *A. thaliana*와 옥수수, Tiberius 1.1.7을 지정했다. 새 Ep4 4종 계획이 이를 대체하지 않는다.
- C2 결정·라벨·학습 3건. #32~#34.
- 결과 재생성, 수치 검증, 원고와 제출 준비 6건. #35~#40.
- 조건부 후속 실험 3건. #41~#43.

## 이전 진행 이력

- [x] **2026-12-16 Ep4 고정 특징과 FP32 보정층 2 epochs 완료.** 네 조건 모두 긴 구간 기준 미달. 미사용 시험 자료 보존 및 기존 Ep4 유지. [결과와 후속 과제](../notes/b6_wp5_prep_20261022/PROGRESS.md#2026-12-16-ep4-boundary-decision)

- [x] **2026-12-15 Ath 학습 구간별 점수 및 추가 검출 정밀도 평가.** Chr4·Chr5 총 1,482개 타일을 확인했다. 추가 검출 보정은 dev 기준 미달. 기존 Ep4 유지, 미사용 시험 자료 보존. [완료와 다음 단계](../notes/b6_wp5_prep_20261022/PROGRESS.md#2026-12-15-ath-training-exposure)

- [x] **2026-12-14 Ep4 K-best 및 dev 추가 검출 실험 완료.** Chr4 정확한 유전자 50개 순증가, 누락 수 유지. K=5의 다음 단계 진입을 보류하고 기존 Ep4 유지. [완료·차단·다음 연구](../notes/b6_wp5_prep_20261022/PROGRESS.md#2026-12-14-ep4-k-best)

- [x] **2026-12-09 Ponytail 감사 후속 수정 7건 완료.** 로컬 브랜치 `fix/ponytail-audit-20261209` 커밋 `f3e2b78`에 수정과 검증을 보존했다. 관련 테스트 202개와 subtest 5개 통과. 보관된 Chr5 GFF3의 CDS base F1 재계산을 완료했다. 이 수정에 사용한 신규 GPU job은 없다. [검증 기록](../mydocs/plans/archives/20261209_ponytail_fixes.md)

- [x] 2026-12-05 Chr4 Epoch 2 재검증. EV 누락 1,260개 중 모든 valid 타일의 마지막 예측 좌표 밖 645개, 한 타일 안에 전부 들어간 경우 518개, 일부 겹침 94개, 병합 손실 3개. EV 공백에 DN 560개를 추가해 456개를 회수했다(2,868 → 3,324/4,128). CDS base Sn 72.5 → 82.8%, Sp 90.0 → 88.6%. [탐색적 평가, 누락 목록 및 재현 코드](https://github.com/wyim-pgl/transgenic/blob/08dd44f4e061cbc0600b62dab46374e68ea751b0/mydocs/working/chr4_ep2_recall.md)

## 2026-11-26 현재 체크리스트 (이 절이 현재 지시; 아래는 이전 기록. 2026-11-16 에 시작한 절)

- [x] 12-02 Stage I Step 2.5r V2 Hard Gate **8/8 ALL_PASSED** (`0` DeltaAI GPU-h, `pgl-gpu` `Step25BiPtrModelV2`, `step25v2_best_dev.pt` sha256 `516cf6d6…`): `STEP1_COHORT_180`에서 `ptr_p0_acc(0bp) = 0.4694` DN / `0.4841` EV (`with_chains 0.5552`), `bnd_role_f1_cal = 0.4111` / `0.4492`, `step25_denovo_v2s = 0.6288 / 0.4853 / 0.3917`, `step25_evidence_v2s = 0.6730 / 0.5414 / 0.4610` (무보정 `step25_evidence` `gffcompare cds_only` `67.21/50.74/52.81%` > Helixer), `empty_ctrl_fp = 0/12`, `after_mismatch_genes = 0`. ([STEP25_GATE_REPORT_20261202.md](../notes/b6_wp5_prep_20261022/STEP25_GATE_REPORT_20261202.md))
- [x] **12-04 Stage II Step 3 Epoch 1–2 (`DeltaAI ghx4` job `3714718`) COMPLETED (`1-02:05:30` = `104.37 GPU-h`, 잔여 `425 GPU-h`):** `STEP3_TRAINING_DONE upd=3976 best_score=1.2401` (`Epoch 1 sc=1.2078`, `Epoch 2 sc=1.2401 | DN fe1=0.8535 ptr0=0.6666 bnd_cal=0.5365 | EV fe1=0.8551 ptr0=0.6863 bnd_cal=0.5699`). `best_valid.pt` (`dad2f549…`) `pgl-gpu` 전송·검증 완료.
- ~~[ ] 12-04 Stage II Step 3 Epoch 3–4 연장 학습 제출~~ → 아래 유효 미완료 목록 `#72`로 통합.
- [x] **12-05 `pgl-gpu` Step 3 Epoch 2 (`best_valid.pt`) Stage 1–3 전체 완료 (`STEP4_UNIFIED_PIPELINE_DONE`, `0` DeltaAI GPU-h):**
  - Stage 1 `5/5` 완료 → **`b2_tau0.85_poe1_lam0.05` 선정 (`obj=0.52837`)**; Stage 2 3종 완료: `cohort180` (`180/180`, EV `0.7025/0.6053/0.5383/0.2394/0.2521` — `bp/boundary/interval` Helixer 상회, `tx_exact/ic` 추격), `valid_clean_240` (`240/240`, EV `0.6850/0.6248/0.5576/0.2214/0.2581 > Helixer` 전 지표), `test_t1_clean_multitier_ev` (`102/102`, C0 EV: DN `0.7228/0.5429/0.4573`, EV `0.7058/0.5810/0.5340/0.3354/0.3013`, `gffcompare 70.59/53.90/57.20/29.49/22.30/26.60 > Helixer` 전체·`30k`·`61k`; 단 `129k` 단독은 `Helixer` 우위).
  - Stage 3 `A. thaliana Chr4` `604/604` (`37,694.2s`) 완료: DN `3,001` genes (`0.8054/0.7132/0.6234/0.2199/0.2362`, `BUSCO C:9.3% [216]`, `OMArk HOG S:10.60%/A:81.71% [P:11.66%]`), EV `3,045` genes (`0.8031/0.7566/0.6949/0.3248/0.3329`, `BUSCO C:10.3% [239]`, `OMArk HOG S:13.39%/A:84.53% [P:7.16%]`) vs Ref `4,128` (`BUSCO 16.6% [386]`, `OMArk HOG 15.47%/A:94.28%`) & Helixer `4,186` (`0.9566/0.8982/0.8613/0.6260/0.6220`, `BUSCO 16.5% [383]`, `OMArk HOG 17.31%/A:94.39%`). 실측 진단: `EV` 적중 정밀도는 `92.4%` (`Base Sp 90.0%`)이나 `61k` 타일 `max_end` 중앙값이 `38,303 bp`(DN `43,113`)에서 조기 정지 + `dead_end 20/24`타일로 `Ref` 유전자 `69.5% (2,868/4,128)`만 포괄.
  - (`12-04` 완료) `pronghorn` job **`6337144` COMPLETED (`24:12`)** C0 EV 추출 + SHA-256 일치 `pgl-gpu` 이관·검증 완료(`512` chain slots 일관) + `ALL_STEP4_UNIT_TESTS_PASSED`.
- [x] **12-05 후속 검증·개선 규율 — 사전 분리·CPU 감사 완료 (`pronghorn 6337813` & `pgl-gpu` CPU, `0` DeltaAI GPU-h):** `Chr4` `reconcile` 비병목 확인(`0.8031→0.8039`) 및 조기 종료(`726/1,267`)·`cohort180 'u'`(`31/59` 근거 유)·`valid240 129k Q4`(`0.849`) 감사 완료; 비오염 `dev_multitier_t1clean_ev`(`102`), `dev_multitier_t1clean_rc_ev`(`102`), `holdout_multitier_t1clean_fresh_ev`(`102`) C0 추출·무겹침·SHA-256 사전 등록([CLEAN_DEV_HOLDOUT_PREREG_20261205.md](../notes/b6_wp5_prep_20261022/CLEAN_DEV_HOLDOUT_PREREG_20261205.md)).
- [x] **12-06 `wg_recall_fix_20261205` `Chr1` + `Chr4` 전장(`DN`) 결과 확인 및 로컬 반영:** `C4_B2` `0.8054 → 0.8440` (`Sn 0.831/Sp 0.893`, `Missed loci 1,234 → 841`), `C4_D2` `0.8636` (`Sn 0.8674/Sp 0.8906`, `Missed loci 669`, `3,619` genes).
- [x] **12-06 `dev_rc_seggate_20261205` Phase 1 완료 (`dev` + `dev_rc` + `dev_fwd_b2_eos05` + `cohort180`, `pgl-gpu`):** `HyenaDNA` 좌측 결손 기각(`FWD`/`RC` 모두 `Q1 > Q4`), `Track A-2 seg_logits>=0.50` (`EV 0.7319→0.8155`, `DN 0.6868→0.7082`) 및 `B2 eos>=0.5 + seg_logits>=0.50` (`EV 0.8195`, `DN 0.7219`) 게이트 통과·고정([FROZEN_HOLDOUT_DECISION_20261206.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/FROZEN_HOLDOUT_DECISION_20261206.md)).
- [x] **12-06 Phase 2a 비접촉 `holdout_multitier_t1clean_fresh_ev` (`N=102`) 단일 검증 완료 (`pgl-gpu`):** `Track A-2 seg_logits >= 0.50` (`eos=0.0`) 양 모드 `PREREG PASS` (`DN 0.7210→0.7568`, `EV 0.7567→0.7865 / 0.7059 / 0.6606 / 0.3715 / 0.4047` vs `Helixer 0.6519 / 0.4879 / 0.4601 / 0.2899 / 0.3082`, `emp_fp=3/12`); `B2 eos>=0.5 + seg>=0.50`는 `DN` `PASS` (`0.7608`) / `EV` `FAIL` (`0.7709`, `ic -0.0060`) ([HOLDOUT_RESULTS_20261206.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/HOLDOUT_RESULTS_20261206.md)).
- [x] **12-06 Phase 2b `Chr4 EV B2` (`eval_chr4_ev_b2.py`, `pgl-gpu`) 완료 & `BUSCO/OMArk` 검증:** `604/604` (`valid 575→594`, `dead_end 20→1`, `fb 167`, `max_end` `38.3→55.4 kb`), **`cds_bp_f1 0.8031→0.8613`**, `bf1 0.7906`, `iv 0.7219`, `tx 0.3410`, `ic 0.3423`, `Base Sn 72.5→83.0% / Sp 89.5%`, `Missed loci 1,265→797`, `Ref` 적중 `3,329/4,128`, `BUSCO C:11.3% (263)`, `OMArk HOG S:15.11% / A:83.58%` ([CHR4_EV_B2_RESULTS_20261206.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/CHR4_EV_B2_RESULTS_20261206.md)).
- [x] **12-07 `Chr4` 전장 `EV + DN (base/B2/D2)` `seg_logits >= 0.50` 및 `BUSCO`/`OMArk` 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h):** [`eval_chr4_seggate.py`](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/eval_chr4_seggate.py) (`6/6 OK`, `PARITY_OK` `ev_b2`/`ev_base`/`dn_base`/`dn_b2`/`dn_d2`) — `ev_b2_seg050`: `0.8801`, `bf1 0.8014`, `iv 0.7322`, `tx 0.3480`, `ic 0.3484`, `Base 82.5/94.3`, `Novel 105`, `BUSCO 11.3% (263)`, **`OMArk A:88.08%`**; **`dn_d2_seg050`**: **`0.8806`**, `bf1 0.7637`, `iv 0.6645`, `tx 0.2358`, `ic 0.2528`, `Base 84.7/91.7`, `Novel 144`, `BUSCO 10.3% (240)`, **`OMArk A:84.15%`** ([CHR4_EV_B2_RESULTS_20261206.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/CHR4_EV_B2_RESULTS_20261206.md) §3–4).
- [x] **12-07 무재학습 경계·융합 진단 & Step 2 Semi-Markov Boundary-DAG 디코더 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h):** `dev (N=102)` `bnd_logits` 회수율(`DN 87/81/93/90%`) vs `beam=2`(`37–56%`) 분해 + `Chr4 bridge_fused`(`P(IG+UTR) med 0.653`) 분석 후, Phase-Exact DAG ([`step2_dag_decoder.py`](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/step2_dag_decoder.py), `14/14 OK`)로 `dev` (`DN tx=0.2910/ic=0.3145`, `EV tx=0.4223/ic=0.4205`), 비접촉 `holdout` (`DN tx=0.3003/ic=0.3630`, `EV tx=0.4074/ic=0.4158`), 전장 `Chr4` (`dag_de_novo tx=0.4674/ic=0.5011 / BUSCO 343 / OMArk A:97.81%`, `dag_evidence_on tx=0.6492/ic=0.6775 / BUSCO 378 / OMArk A:97.90% > Helixer 0.6260/0.6220`, 미접촉 `1-Mb` `tx=0.6943/ic=0.7445`, 내부 `* = 0`) 실증 ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md)).
- [x] **12-07 DAG 오류 감사 · 단편 필터(`DagConfig v2`) · 양방향 `FWD+RC` 밀집 앙상블(`w_rc=0.25, max_bnd_boost=0.15`) `dev`·`holdout`·`Chr4` 검증 완료 (`pgl-gpu`, `0` DeltaAI GPU-h, `18/18` 단위 테스트 OK):** `holdout` 분해(`DN tx 0.3003→0.3049→0.3596`, `EV tx 0.4074→0.4107→0.4329`) 후 `Chr4` `dag_de_novo (FWD+RC)` `cds_bp 0.9225 / tx 0.5163 / ic 0.5517 / 정확 2,173 / BUSCO 355 / OMArk A:98.48%` (`1-Mb 0.5815/0.6397`), **`dag_evidence_on (FWD+RC)` `cds_bp 0.9478 / tx 0.6670 / ic 0.6926 / 정확 2,921 / BUSCO 380 / OMArk A:98.54%`** (`1-Mb 0.7132/0.7609`, 전사체·인트론체인·정확Ref 수 모두 `Helixer 0.6260/0.6220/2,871` 상회) ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §4).
- [x] **12-07 후속 무재학습 검증 완료 (`Chr4` 잔여 오차 감사 + 다종 `cohort180` · `valid_clean_240` 일반화, `pgl-gpu`, `18/18 OK`):** `Chr4 ev_rc` 구조 오차 `658` vs `Helixer 911` (`366` 단독 정확, `missed 489` 중 `Helixer` 정확 `111`); **`cohort180` (`9`종 `N=180`)** `DN tx 0.3325 / EV tx 0.3843 / ic 0.4012` (`with_chains 0.4500/0.5714`, 양 모드 `Helixer 0.3177/0.3254` 상회); **`valid_clean_240` (`N=240`)** `DN tx 0.2823 / EV tx 0.3360 / ic 0.3911` (`Helixer 0.1403/0.1698` 상회) ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §4c–4d).
### 2026-12-09 핸드오프 후 즉시 실행 순서 (`.atl/resume.md` 연계)
- [x] **`pgl-gpu` `task-2692` (`Chr4 EV B2+seg050`, `RUN_B5=1`) 정상 완료 (`exit 0`, `5h51m54s`):** `ev_b2_raw` `0.8731 / tx 0.3574 / Ref 3,350 (pre-merge 1,740)` → `ev_b2_seg050` `0.8847 / tx 0.3637 / ic 0.3591 / Ref 3,325 / Novel 89 / BUSCO 11.6% (269) / OMArk A:88.78%`, 요약 파일 로컬 수집 완료(`results/ep4_3727029_phase_b_20261209/chr4_ev_{b2,seggate}/`, [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §9).
- [x] **`#74` (`Step 2 DAG evidence_on`) `CandC` 보정 & CPU 4종 OOF 검증 완료:** `default_dag_config("evidence_on")` (`debias_seg_alpha=0.60, gene_open_pen=25.0, cand_per_mb=1500, max_p_ig=0.25`) 고정 및 `dev`/`holdout`/`cohort180`/`valid240` 단일 샷 검증 완료([`diag_74_candc/`](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/ep4_3727029_20261209/diag_74_candc/)); 잔여 `evidence_proj` 격차는 `#73` 재학습 이관.
- [x] **`#73` Ep4 감사 & Track B 밀집 헤드 재학습 파이프라인 구현·CPU 스모크 완료 (`0` GPU 사용):** [`step3_trackb_retrain_20261209/`](../notes/b6_wp5_prep_20261022/step3_trackb_retrain_20261209/) (`trackb_retrain_loss.py`, `train_step3_trackb_ddp.py`, `run_trackb_retrain_dtai.sbatch`, `run_trackb_retrain_cloudbank.sh`, `test_step3_trackb_retrain.py`) 구현 및 `6/6` 단위 테스트 + 실 Ep4 `451.5M` CPU 스모크(`80GB` & `48GB`) 통과; GPU 학습 제출 승인 대기.
- [x] **`#72` Phase B2 완결 (`Chr4 DN D2+seg050`, `task-2894`, `6h8m52s` 정상 완료 `exit 0`):** `dn_d2_raw` (`683` 타일, `3,612` genes) `0.8812 / tx 0.2631 / Ref 3,513 / pre-merge 1,384 (33.53%)` → **`dn_d2_seg050`** (`3,401` genes, `PARITY_OK`) **`cds_bp_f1 0.8967 / bf1 0.7836 / iv 0.6899 / tx 0.2683 / ic 0.2789 / Base 86.7/92.9 / Ref 3,453 / Novel 98/3338 / BUSCO 11.0% (257) / OMArk A:86.53%`** (Ep2 `0.8806 / 0.2358 / BUSCO 240 / A:84.15%` 대비 전 지표 개선). 요약 파일 [`chr4_dn_seggate/`](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/ep4_3727029_phase_b_20261209/chr4_dn_seggate/) 이관·문서 갱신 완료.

### 현재 유효 미완료 6건 (GitHub [`#73`–`#78`](https://github.com/wyim-pgl/transgenic/issues) & [ISSUE.md](../ISSUE.md) 1:1 대응)
- [x] **[#72](https://github.com/wyim-pgl/transgenic/issues/72) `DeltaAI 3727029` (`step3-ep34-v2`, Epoch 3–4 연장) 완료 및 `pgl-gpu` 재평가(Phase A · Phase B1 · Phase B2-EV · Phase B2-DN 전체 완료):** `3727029` `COMPLETED 0:0` (`TRAINING_DONE upd=7952 sc=1.2673`). **Phase A** `Chr4 EV tx 0.6823 / ic 0.7065 / exact 2,982` (`fused 60→20`), `Chr5 DN 4.13-Mb test tx 0.5738 / exact 599`. **Phase B1** `holdout EV B2+seg050 0.7709→0.8043`, `Chr5 test DN D2+seg050 tx 0.2595→0.3161 / exact 281→345`. **Phase B2** `Chr4 EV B2+seg050 0.8847 / tx 0.3637 / exact pre 1,740 / BUSCO 269` + **`Chr4 DN D2+seg050 0.8967 / tx 0.2683 / ic 0.2789 / exact pre 1,384 / BUSCO 257 / OMArk A:86.53%`**.
- [ ] **[#73](https://github.com/wyim-pgl/transgenic/issues/73) Track B 밀집 헤드 재학습 (`ponytail-review` 1~6 수정·실 `451.5M` 저장/재개 검증·`0` GPU 사전 분해 완료 → `DeltaAI ghx4-interactive` 스모크 진행 중, 승인 상한 `160 GPU-h` / 잔여 `321 h`):** [`step3_trackb_retrain_20261209/`](../notes/b6_wp5_prep_20261022/step3_trackb_retrain_20261209/) (`SHA256SUMS` `5/5 OK`, `test_step3_trackb_retrain.py` **`8/8 OK`**, `test_diag_trackb_preflight.py` **`3/3 OK`**, `REAL_451M_48GB_RESUME_PARITY_OK saved_keys=560 ep4_keys=468 resume=(1, 3, 5, 0.42) max_diff=0.00e+00`, [`diag_trackb_preflight.py`](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/diag_trackb_preflight.py) `ELAPSED=81.52s`, `JSON_EXACT_MATCH_OK`). `step_00500`/`epoch_01` DAG 게이트 및 `ghx4-interactive` 스모크 수행.
- [x] **[#74](https://github.com/wyim-pgl/transgenic/issues/74) `Step 2 DAG evidence_on` 무재학습 보정 `CandC` 완료 (`debias_seg_alpha=0.60, gene_open_pen=25.0`), 잔여 `evidence_proj` 격차 `#73` 이관:** Ep4 4종 OOF CPU 재검증(`dev 0.8397`, `holdout 0.7716 [hits 117/147 무손실]`, `cohort180 0.7596 [tx 0.4000]`, `valid240 0.8033 [tx 0.3714]`) 완료 및 종결.
- [ ] **[#75](https://github.com/wyim-pgl/transgenic/issues/75) AWS CloudBank 이관 및 `48GB (--freeze-hyena-to-2)` vs `80GB (p4de)` 실행 경로 결정:** `~/.aws` 자격증명 및 예산/인스턴스 저자 승인 대기(`cloudbank_aws_20261202/`, `~38.5 GB` 스테이징 완료).
- [ ] **[#76](https://github.com/wyim-pgl/transgenic/issues/76) ISSUE T1 단방향 돌출 평가 게이트 및 차기 코퍼스 양방향 마스킹 반영 (`c4e73ef` 코드 반영 완료):** `build_b5.py`·`leakage.py` 양방향 돌출 마스킹 및 `report_b5_database.py` (`t1_overhang_audit`/`eval_split_gated`) 구현·검증 완료(`76 passed`), 적용 범위 및 차기 코퍼스 재구축 저자 결정 대기.
- [ ] **[#77](https://github.com/wyim-pgl/transgenic/issues/77) `pronghorn` `merged/b6_v1` (`732 GiB`, `DeltaAI HDD` 동일 해시 사본 보유) 유지/아카이브 결정:** 저자 승인 대기.
- [ ] **[#78](https://github.com/wyim-pgl/transgenic/issues/78) WP5 파일럿 완결 (`c5_specification RESOLVED` 반영 `c4e73ef`):** B6 본모델 확정(`#72`/`#73`) + `A-ONT1`/`A-CCS23` 정렬 + `C2 pilot` GPU 비용 승인 후 고정 `300`-loci `wp5_evaluate.py` (`87b8f33`) 실행.
- [x] **12-08 Post-`#85` (`f336502`) 캐시 재검증 & 비-`Chr4` 미접촉 `A. thaliana Chr5` (`4.13-Mb` `test` + `32` 동원체 빈 타일) 검증 완료 (`0` DeltaAI GPU-h):** `eval_step2_dag_oof.py` 다중 `--test-blocks`·빈 타일/유전자 간 FP 감사 + `compare_chrom_arms.py` + `pgl-gpu` `31/31 OK` (`outrigger-env` `30 passed, 1 skipped`); `f336502` 캐시 DAG·`dev` 1:1 경계 분해 무회귀 확인 후, `Chr5` 미접촉 `4.13-Mb test` (`1,027` Ref)에서 `dag_de_novo (FWD+RC)` `tx 0.5418 / ic 0.5782 / bp 0.9126` (`*=0`, `empty 1/32 [369 bp]`, `test_ig 37,947 bp`, `exact 564`) 달성 — `dn_d2_seg050` (`0.2595 / 0.2749 / 0.8829`, `*=345`, `empty 5/32 [3,936 bp]`, `test_ig 80,808 bp`, `exact 281`) 대비 전사체/인트론체인 F1 2배 이상·빈 구간 오예측 대폭 축소(`Helixer 0.6640 / 0.6555 / 0.9686`, `empty 5/32 [14,001 bp]`). ([DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §7).
- [x] **12-08 GitHub 미해결 53건 전수 감사 및 실행 가능 코드·게이트·문서·검증 테스트 수정 완료 (`c4e73ef`):** `#3`·`#6`·`#7`·`#8`·`#22`·`#24`·`#53`·`#69`·`#70`·`#71` 해결 및 기완료 `#5`·`#15`·`#21`·`#49`·`#54`·`#57`·`#59`·`#61` 포함 18건 종결; `#33`·`#34`·`#48`·`#51`·`#73`·`#74`·`#76`·`#78` 코드·테스트 반영(`347 passed + 103 live torch/accelerate/duckdb + 64 chain/panel + 19 Track 5`).
- [x] **12-08 스킬 기반 전체 코드 리뷰(`code-review` + `gstack-review` 6패스) · 신규 이슈 `#79`–`#85` 등록 및 전면 수정·검증 완료:** `merge_b5_databases.py` `--manifest`/DB 충돌·`--split-table` 검증·원자적 스테이징·SQL 이스케이프(`#79`), `constrained_decoding` `</s>` 0스텝 크래시·`run_genome_annotation` `v3`/예외 전파/문법 요약(`#48`)·`run_self_prompted.sh` Stage 1 `--model`(`#80`), `modeling_{Hyena,Heyna,NT}Transgenic`/`tokenization_transgenic`/`sequence`/`postprocess`/`fig3_infer_prompted`(`#81`), `b6_corpus_repair` T1 `blocks=`·`datasets`/`preprocess`/`standardize_gff`(`#82`), `train_HyenaSegment`(--no-freeze-encoder/--unit-weight, contig/block split, DDP)·`train_HyenaTransgenic`/T5(`#83`), `longread_run_all.sh` `IFS` 탭 붕괴 SHA-256 우회·`59_evidence_support` C0/S12d·`select_wang2020_b73_flnc`(`#84`), `step2_dag_decoder`(`-` 가닥 GSF/`gain_sc`/DP Pareto 길이)·`eval_step2_dag_oof`/`step4_pipeline`/형제 캐시 SHA-256 및 `pyproject.toml` pytest 3경로 탐색(`#85`) 수정. 검증: 로컬 `outrigger-env` **`580 passed, 23 torch-skipped`** + `revision/scripts/tests` 13종 **`229 passed`** + `pgl-gpu` 실 `torch/transformers/accelerate/duckdb` **`333 passed, 0 skipped`** + `test_step4_pipeline.py` **`ALL_STEP4_UNIT_TESTS_PASSED`**.
- [x] 12-02 Step 2 디코더 1-bp 좌표 게이트 완료 (`0` DeltaAI GPU-h, `pronghorn` CPU + `pgl-gpu` RTX 4090): `test_step2_coord_model.py` (`ALL_STEP2_UNIT_TESTS_PASSED`), Gate 2A 4-arm ablation 중 `A2_explicit_1bp_ptr_poe`만 유일하게 1-bp 돌파(`dev48 novel_fe1` `0.1178 → 0.6848`, `dev24 raw boundary_f1 = 0.2702`), 4대 수정 후 Gate 2B(`2,400`창=`1.2%` 코퍼스, `best@240`, `7.65 GB`, `2,224s`)에서 `dev12` `invalid` `6/24 → 0/12`, `raw_bf1 = 0.5419`, `empty_ctrl_fp = 0/12`. `STEP1_COHORT_180` 순수 `de novo`에서 `novel_fe1` **`0.1304 → 0.7793`**, `{0,9}` bias `0.5673 → 0.1971`, 무보정 `0-bp` `3.05% → 56.49%` (`v2s` `60.70%`), `raw boundary_f1` `0.0231 → 0.3712` (`Δ=+0.3481` CI `[+0.2872,+0.4090]`), `exact_fasta_92` `step2_denovo_v2s` `bf1=0.3852 > b6_denovo_v2s 0.3667`; 그러나 `ptr_p0_acc(0/±50)=0.250/0.363`, `48` empty + `12` invalid(`9`건 `txnum`, 중 `7`건 duplicate feature content) 및 Evidence-ON 미결합으로 Helixer(`tx=0.3177`, `ic=0.3254`) 추격 미달. ([STEP2_GATE_REPORT_20261201.md](../notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md))
- ~~[ ] 저자 결정: **Step 2.5 vs Step 3**~~ → 저자 "둘다 진행" 승인으로 Step 2.5/2.5r (`8/8`) 완료 및 Step 3 (`3714718`, ≤144 GPU-h) 제출 완료.
- [x] 12-01 Step 1 독립 `T1`-clean `N=180` 벤치마크 완료 (`epoch_22 + P + v2s + phase_fix`, 0 DeltaAI GPU-h): `exact_fasta=92` + `tier2_masked=88` (`COHORT_E12` 겹침 `0/60`), `b6_evidence_v2s`가 모든 지표에서 `b6_denovo_v2s` 유의 개선(`cds_bp_f1` `0.6192 → 0.6570`, `boundary_f1` `0.4206 → 0.4740`, `interval_f1` `0.3134 → 0.3792`, `cds_tx_exact` `0.1124 → 0.1559`, `ic_exact` `0.1013 → 0.1577`; `no_evidence` `0.0000` 통제), `cds_bp_f1`은 Helixer(`0.5284`) 유의 우위이나 `cds_tx_exact`(`0.3177`)·`ic_exact`(`0.3254`) 및 `novel_fe1`(`0.1304`)에서 1-bp 디코더 병목 재확인. ([STEP1_BENCHMARK_REPORT_20261201.md](../notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md))
- [x] 12-01 B6 low-digit 4에포크 설계 초안 Codex·Fable 리뷰(둘 다 REVISE, 제출 보류) + pgl-gpu 무학습 진단 3종(diag1a/1b/1c) + 정식 `D1 + D2` (`lowdigit_diag_20261201`, `probe.py` `majw` 수정 `08d229bd…` + 합성 스모크 통과; 인코더 `P_a`/`P_b` 선형 해독 가능, 디코더 `Dir` ~0.0065) + valid_rn132152 11창 대조 감사 + 종합 보고서([REVIEW_AND_ROADMAP_20261201.md](../notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md)) 완료.
- ~~[ ] 저자 결정: **Step 2**~~ → Step 2 게이트 완료(위 12-02 항목으로 대체).
- [x] 11-26 boundary refinement 코드 리뷰 2건 수정: 개발 평가기의 겹친 CDS 분모 계산과 v2s 의존 파일 복원. 338 tests PASS, 독립 리뷰 APPROVE, 동결 해시 유지. 로컬 수정이며 실제 데이터 재평가·배포·커밋은 하지 않음. [PROGRESS](../notes/b6_wp5_prep_20261022/PROGRESS.md) 마지막 코드 리뷰 수정 항목.
- [x] 11-20 B6 3613806 (→ 에포크 20) 완료·검증, 등록된 에포크 20 평가 완료(PARITY_OK, v2·v2s 양 split v1보다 나음, 새 좌표 끝자리 양 split 우연 이상). [PROGRESS](../notes/b6_wp5_prep_20261022/PROGRESS.md) 11-20 항목
- [x] 11-20 저자 결정: 생산 디코더 P, 경계 보정 v2s 채택, 에포크 21–22는 따로 설계.
- [x] 11-20 저자 승인: 마지막 구간 A안(STOP 없이 max_epochs 22까지), 시간 제한 48 h(ghx4 최대, 상한 192 GPU-h, 예상 ≈92). sbatch d7c285a4… 테스트 41/0, Codex 2차 승인, DeltaAI `ops/b6_a2_final_e22_a4b37ca_20261120/` 배치.
- [x] **(11-30 검증: COMPLETED 0:0, 11-27 10:45 CST, "final link verified", TRAINING_DONE, ≈91.3 GPU-h. B6 학습 종료)** 11-24 재제출: DeltaAI 3672189 (b6-a2-final, 에포크 21–22) 종료 확인**: (3664279는 SIF 경로 오타로 12초 만에 실패, 학습 미시작) `sacct -j 3672189 -X`, payload 로그 "final link verified", TRAINING_DONE, epoch_21 @43044, epoch_22 @45094. exit 4(TRAINING_DONE 없음)면 같은 스크립트를 그대로 재제출(저자 확인 필요).
- [x] (11-30 저자 결정: **에포크 22 사용**) 저자 결정: 배포 체크포인트(에포크 22 vs 20). 에포크 22 valid CDS 재현율 0.798(e20 0.857), 정밀도 0.852(e20 0.831); valid_rn132152 invalid 원인 확인은 요청 시.
- [x] (11-30 15:10 PST 등록 확정 208ade22…, Codex 3차 승인; 16:12 PST 실행 완료, 전 단계 RC 0, 보고함) 3672189 종료 후: 에포크 22 평가 등록을 출력 전에 확정(E20 등록의 치환, 디코더 P, 보정 v2s, 60개 구간 다섯 번째 재사용) → fetch 43044 45094 → 평가.
- [x] pronghorn `evidence/` 용량 정리 (a) 인벤토리, 읽기 전용: `notes/evidence_cleanup_20261118/HANDOFF.md` (2026-11-18, 사용자가 a 선택) → [INVENTORY.md](../notes/evidence_cleanup_20261118/INVENTORY.md) 11-18 완료. b6_prepare 2,747 GiB: 유지 123 / 이관(3613806 후) 1,451 / 삭제 후보 440 / 보류(merged) 732. b6_prepare 밖 폴더는 사용자 결정으로 job 6270398 이 pgl-gpu 이관 중(학습·A2 불필요, C0 재현·WP5 cage 재검증 시 복원).
- ~~[ ] 저자 결정: `merged/b6_v1` (732 GiB, DeltaAI HDD에 같은 해시 사본) 유지/이관.~~ → 상단 **`#77`**로 등록·통합.
- [x] (12-01 02:04 PST 완료: 삭제 26, 이관 37, FAIL 0) pronghorn job 6334475 (b6_prepare 정리, 11-30 저자 승인) 종료 확인: move.log ALL_DONE, FAIL 0, RECEIPT.tsv.
- [x] (11-30 저자 "진행해") 저자 결정: b6_prepare 하위 항목 이관·삭제 (INVENTORY §0·§1). B6 학습은 11-27 종료됨. 저자 결정 후 진행.
- [x] 11-13 B6 3551245 (→ 에포크 16) 완료·검증. 11-16 에포크 16 디코더 감사 + v1 보정 평가 완료. [PROGRESS](../notes/b6_wp5_prep_20261022/PROGRESS.md)
- [x] 11-16 좌표 끝자리 진단(타깃 균일 / teacher forcing 자리별 정확도 / 공개 모델 대조).
- [x] 11-16 경계 보정 v2·v2s 설계(Codex 승인)→구현→Codex 승인→등록·고정→에포크 16 회고 평가.
- [x] **3613806 (→ 에포크 20, STOP 40995) 종료 확인**: `sacct -j 3613806 -X`, payload 로그 "stage stop verified", STAGE_STOP epoch_20, TRAINING_DONE 없음, epoch_17…20 + step companions. 11-16 12:30 PST 현재 PENDING. → ISSUE W1
- [x] 11-16 13:36 PST 에포크 20 등록 확정 (A2_DECODE_MODES_PREREG_E20 b13ec877…, Codex R1 REVISE→R2 APPROVE), pgl-gpu a2/run_e20_20261116 + tf_digits_e20_20261116 배치.
- [x] 3613806 종료 후 `runner_v2` fetch 34845 36895 38945 40995 → probe → `decision_audit_ckpt.py --epoch-label epoch_20` → `PREREG_SHA=b13ec877… bash run_e20_20261116/run_e20_B6.sh` (probe·감사·analyze·v2 네 방식·r5·자리별 정확도 한 번에).
- [x] 에포크 20 에서 frozen_v2 네 방식 평가(등록 문서 그대로, 재조정 금지) + 자리별 정확도(tf_digits.py; 마지막 자리가 0.10 을 벗어나는지).
- [x] 저자 결정 요청: production 디코더(P 권고), 보정 규칙 채택 여부. → ISSUE W2, W3
- [x] (12-01 감사 완료: 단방향 경계 돌출로 train 유전자가 valid 3.49%·test 3.61% 타일에 무마스킹 포함됨; valid/test 유전자의 train 유입은 0, COHORT_E12 valid 12창 겹침 0) train 행 5,663개가 valid/test 행과 유전체상 겹친다는 관찰 확인(누출 마스킹 설계와 대조). → ISSUE T1
- ~~[ ] ISSUE T1 평가/차기 코퍼스 게이트 반영: 전체 valid/test 또는 논문(NBT 등) 벤치마크 채점 시 경계 돌출 타일 제외 또는 `gene_split in ('valid','test')` 유전자만 채점(차기 코퍼스는 양방향 마스킹 적용; 저자 결정). → ISSUE T1~~ → 상단 **`#76`**으로 등록·통합.
- [x] 에포크 21–22 구간 설계: STOP 45094 는 에포크 경계가 아님(별도 설계 필요). → ISSUE T2
- [x] (12-02 Step 2 / Step 2.5r V2 / Step 3 기록 `main` 커밋·푸시 완료) 저자가 요청하면 notes/.atl 커밋.


정본: [resume](resume.md), [B6 진행 기록](../notes/b6_pilot_resume_20261020/PROGRESS.md). 기존 승인 범위의 다음 실행 가능한 항목을 추가 승인 없이 이어간다. 과학적·소유권·자원 게이트는 유지한다. 과거 상세 완료 체크리스트는 [10-20 기록](todo_history_20261020.md)에 보존했다.

- [x] B6 3459748 replay equal:true (10-27, ≤5 GPU-h validation); C2 submitted 3469437 (pending). Next: C2 replay → monitor both to 8,199 → probes.
- [x] Storage: nvme quota raised to 1000G (10-26); guard PASS (projected 567.9 GiB); pilot archive move shelved (script revised after Codex r8 REJECT, unreviewed). Run ops/storage_guard_20261026 guard before C2/retry/Stage-2 links.
- ~~[ ] **10-25 A2 Stage 1 (승인: 200 GPU-h 상한)** ... **B6 제출 DeltaAI 3459748** ...~~ → (12-07 정리: `3613806`/`3672189`/Step 2.5r V2/`3714718`/`3727029`로 대체·진행, 남은 `C2/B6/WP5` 평가는 상단 **`#78`**에 통합.)
- ~~[ ] 10-25 amendment 초안 Codex 재리뷰 → 저자에게 최종본 제시 ...~~ → (12-07 정리: `Step 2.5r V2`·`Step 2 DAG` 평가 체계 전환으로 대체 완료.)
- ~~[ ] **10-21 우선순위: ccloop으로 현재 B6/C2 모델 학습·검증 완성.** ...~~ → (12-07 정리: B6 잔여 학습은 **`#72`/`#73`**, 최종 `C2/B6/C5` 통합은 **`#78`**로 이관.)
- [x] 현재모델ccloop 첫계획교차검토: Claude300초timeout 후Kimi대체검토 수락. 실제모델완료/게이트통과로해석하지않음.
- [x] DeltaCPU scorer23105376: 고정gffcompare0.12.6 바이너리SHA결속·실제x86/0GPU synthetic chain fixture PASS,7초/COMPLETED0:0. 공유C2final4099meta재확인.
- [x] **10-22 WP5 준비 1·2번 완료**(`b6-wp5-prep-20261022` 87b8f33, Codex APPROVE, 72 passed; [기록](../notes/b6_wp5_prep_20261022/PROGRESS.md)). - [x] 저자 결정 8개 반영(WP5_AUTHOR_DECISIONS_20261022.json). - [x] ID 대응표 추출 6209305·고정 edb9bb6(Codex APPROVE). (미완료 `C5 명세 / C2 pilot / A-ONT1·A-CCS23 정렬 / B6 최종`은 상단 **`#78`**로 등록·통합.)
- ~~[ ] WP5 readiness ... B6final4099미생성 ...~~ → 상단 **`#78`**로 등록·통합.

- [x] C2 컴파일 이력 복구198ce14, 실제4GPU3369694/3370048 정확일치 PASS, 본학습3379630의4099/final/epoch평가/DONE/accounting/controller complete 확인. 원본200·진단256 보존.
- [x] B5 preflight 실패3309786의 시험용 dangling symlink 원인 재현·정확한 소유 링크만 정리. 후속3309787–90 취소 확인.
- [x] (12-07 정리: B6 학습으로 전환되어 신규 B5 잡 미제출 유지; ~~[ ] B5 전체 preflight·checkpoint/재개 조건 미통과~~)
- [x] B6 Task1 fresh0→410/snapshot400/newprocess400→410 evidence-on 증명도구 e2bee04. 같은 빈 상태 falseREADY 결함 수정·독립검토 PASS, 실제host3.6·NGC6contract+22proof PASS.
- [x] Task2 fixed B5epoch09–11 archive 설정·독립검토·nativefixture·3425279 제출. epoch09 verified/removed 영수증 및 protected12–14/latest/best 보존 확인. NVMe107.5GiB 실측으로100GiB 및 독립copy-peak 게이트 충족.
- [x] Task2 epoch09–11 전체 검증 이관/원본 정리 완료.3425279 COMPLETED0:0,1h59m31s,39.46GiB. protected12–14/latest/best 보존, NVMe133.83GiB. 추가 복구 잡 없음.
- [x] Task3 immutable proof release/staging/actualCPUchecks/소스·환경·liveidentity·storage 확인, 새4GPU 증명 **3425703** 제출.
- [x] Task3 실제 B6 GPU 증명3425703의 READY/비교 passed=true·모델/optimizer/scheduler/4rank RNG/compilehistory 정확일치·parent/batch/extern COMPLETED0:0 확인(3h22m26s). 10-21 11:33PDT [실측](../notes/b6_pilot_resume_20261020/LIVE_STATUS_20261021.json). C2 증명으로 대체하지 않았다.
- [x] Task4 독립 B6 controller/producer 구현8b13234 및 취소경쟁 수정2a48265, report50a7fac. 독립검토 PASS; 실제host3.6와NGC36/36 PASS. production release staging 완료.
- [x] Task4 실제proof3425703·소스/이미지/receipt/heldidentity에 결속된 설정 독립검토/native검사 PASS→init/watch PID1501642,waiting_validation,error없음.
- [x] Task4 B6 증명통과 후 구held3345918→3345917 취소·검증된410 in-place 활성화·본학습 **3429921** 자동 제출. Controller waiting_production/error없음.
- [x] (12-07 정리: `3429921` 본학습은 `3613806`/`3672189` 및 Step 3 `3714718`/`3727029`로 대체 완료; ~~[ ] Task4 본학습3429921 accepted410→4099·평가/final/DONE/정상종료 확인~~)
- [x] Delta CPU 공식 사용법·cpu1core/1G/10min 읽기 전용preflight 준비. 로그인·공유NVMe/HDD 양방향R/W·파일정리·Python3.9 stdlibfixture1PASS 확인.
- [x] Delta CPU 사용자 승인통지→bilv-delta-cpu/1,000core-hours 실측→test-only PASS→실제preflight23104942 COMPLETED0:0/7초/1CPU/0GPU. 공유경로와helper해시 PASS. 이후 필요한CPU작업에사용가능; 완료아카이브중복실행없음.
- [x] `/graphify` 대규모 경고 후 사용자 **전체** 선택, 감지2,696파일. 코드1,688개AST 추출 완료.
- [x] Graphify 문서/논문/이미지1,008개130묶음 전체 읽기·SHA/범위 검증 완료. Gemini429 이후 Codex host 분석. 사용량 카운터가 제공되지 않아 실제 토큰 비용은 unknown으로 기록.
- [x] Graphify JSON748개 보완(733 구조 파싱+15 상세 fallback),2vendor C++ 부분 파싱 경고 기록.18,577노드/38,057관계/1,874군집. 잘못된 Markdown 링크·다중 관계 손실 수정과 독립검토 PASS, 브라우저/CLI/최종 연결 대상 검증 PASS. HTML/JSON/report/benchmark/manifest/cost 기록 완료.
- [x] B6 운영 기록 main a777258 및 구현 branch50a7fac 별도 atomic push·원격SHA 대조 완료. 구현은 main에 병합하지 않음.
- [x] Graphify 최종 산출물·아카이브 완료/최신 상태 main9ffb8fd 커밋·푸시·원격SHA 일치 확인. GRAPH_PUSH_RECEIPT.json에 기록. 후속 기록 정리 tip은 git log -1로 확인한다.
