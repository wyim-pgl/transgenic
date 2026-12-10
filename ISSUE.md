# ISSUE — transgenic_local 이슈 등록부

마지막 갱신: 2026-12-09 PST (`HEAD c86f9be` → `#72` Phase A/B1/B2 전체 완료 · `#74 CandC` 보정 & `#73` Track B 재학습 코드/CPU 검증 완료 · 전역 논문 집필 원칙 동기화). 현재 상태는 [.atl/resume.md](.atl/resume.md) 및 [resume.md](resume.md), 할 일은 [.atl/todo.md](.atl/todo.md) 및 [TODO.md](TODO.md), 일일 기록은 [mydocs/orders/20261209.md](mydocs/orders/20261209.md),
근거 수치는 [PROGRESS.md](notes/b6_wp5_prep_20261022/PROGRESS.md) 및 [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md). 여기에는 확인된 유효 미완료 이슈 6건(GitHub [`#73`–`#78`](https://github.com/wyim-pgl/transgenic/issues)) 및 부분 수정 완료된 레거시 대기 항목·종결 기록을 관리한다.

## Blocker
없음 (`#72` Phase A·B1·B2 완료 · `#74` 무재학습 보정 및 `#73` 재학습 파이프라인 구현 완료; `#73` GPU 실행 및 `#75`–`#78` 저자 결정/예산 승인 대기).

## In Progress (실행 중)
없음 (`pgl-gpu task-2894` 정상 완료 `exit 0`, 활성 원격 GPU 평가 없음).

## Waiting (자원·저자 결정 대기 — GitHub `#73`–`#78` 및 외부 의존 오픈 이슈)
- **[#73](https://github.com/wyim-pgl/transgenic/issues/73) Track B 밀집 헤드 재학습 — 파이프라인 구현 및 실 `451.5M` CPU 스모크 완료, DeltaAI/CloudBank GPU 실행 승인 대기.** Ep4 감사에서 `dev de_novo` 누락(`64`, 단일엑손 `21/64`, `129k 17`, `p_dn_ig=0.397`)과 `Chr4` 층화(`<300bp 14.4%`, `10+ex 53.4% vs 77.6%`, `+/- 53.0% vs 57.4%`) 확인 후 [`step3_trackb_retrain_20261209/`](notes/b6_wp5_prep_20261022/step3_trackb_retrain_20261209/) 구현(Focal+배경 OHEM, `W_SEG[0]=0.45`, `stop 1.25x`, `evidence_proj`+`Hyena.4..11` 해동 / 48GB `--freeze-hyena-to-2`, 선택적 Hyena grad ckpt, `129k 2x`, 밀집 `val_score`). `test_step3_trackb_retrain.py` `6/6 OK` 및 실 Ep4 체크포인트 CPU 스모크(`80GB 263,154,027 / 8 ckpt`, `48GB 239,106,027 / 2 ckpt`) 검증 완료; GPU 학습 제출(`DeltaAI ghx4` 또는 AWS) 저자 승인 대기.
- **[#74](https://github.com/wyim-pgl/transgenic/issues/74) `Step 2 DAG evidence_on` 무재학습 정밀도 보정 `CandC` 반영 완료, 잔여 `evidence_proj` 격차 `#73` 재학습 이관.** Ep4 `dev (N=102)` 오차 감사 후 [`step2_dag_decoder.py`](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/step2_dag_decoder.py) `default_dag_config("evidence_on")`을 `CandC` (`debias_seg_alpha=0.60, gene_open_pen=25.0, cand_per_mb=1500, max_p_ig=0.25`)로 고정하고 CPU 단일 샷 4종 OOF 검증 완료([`diag_74_candc/`](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/ep4_3727029_20261209/diag_74_candc/)): `dev` `0.8397 (P 0.823, tx 0.4367)`, `holdout` `0.7716 (P 0.709, ic 0.4659, hits 117/147 무손실)`, `cohort180` `0.7596 (P 0.884, tx 0.4000, ic 0.4277)`, `valid240` `0.8033 (P 0.842, tx 0.3714, ic 0.4456)` (`CandA`는 `cohort180`/`valid240` 재현율 하락으로 기각). 잔여 `ev:with_chains`(`Vvinifera 35 vs 21`)·`<empty>` 배경 채널 오검출은 동결 `evidence_proj` 때문이며 `#73`에서 해소.
- **[#75](https://github.com/wyim-pgl/transgenic/issues/75) AWS CloudBank 이관·자격증명 및 `48 GB`(`--freeze-hyena-to-2`) vs `80 GB`(`p4de`) 실행 경로 결정 (저자 대기).** `~/.aws` `NoCredentials` 및 `dtai` `NO_DTAI_AWS`. 포터블 데이터 `~38.5 GB` 실측 및 `aws-cli/2.43.2`·[cloudbank_aws_20261022/...] 완료; Track B 재학습을 AWS로 보낼 경우 자격증명·인스턴스 예산 승인 필요.
- **[#76](https://github.com/wyim-pgl/transgenic/issues/76) ISSUE T1 — 양방향 돌출 마스킹 코드·평가 게이트 반영(`c4e73ef`), 코퍼스 재구축·평가 규칙 적용 결정 대기.** `build_b5.py` (`is_cross_block_overhang`, `tile_leak_ids`) + `leakage.py` 양방향 마스킹 및 `report_b5_database.py` (`t1_overhang_audit`, `eval_split_gated`) 구현·검증(`76 passed`). 논문/전체 평가 적용 범위 및 차기 코퍼스 재구축 시점은 저자 결정 대기.
- **[#77](https://github.com/wyim-pgl/transgenic/issues/77) `pronghorn` `merged/b6_v1` (`732 GiB`) 유지/이관 결정 (저자 대기).** `b6_prepare` 정리는 완료(`pronghorn 6334475`, `0 FAIL`), `DeltaAI HDD` 동일 해시 사본 존재([INVENTORY.md](notes/evidence_cleanup_20261118/INVENTORY.md)).
- **[#78](https://github.com/wyim-pgl/transgenic/issues/78) WP5 파일럿 준비 완결 — `C5` 명세 `RESOLVED` 반영(`c4e73ef`), `A-ONT1`/`A-CCS23` 정렬·`C2 pilot` GPU 비용 승인 및 `C2/B6/C5` 고정 `300`-loci 평가 대기.** `WP5_INPUT_SCORE_MANIFEST.json`의 `c5_specification`을 승인된 `C5_PARAMS.b6_v1.json`과 동기화(`unresolved: []`, 잔여 `51`건은 실행/정렬/B6 모델 의존).
- **부분 코드·테스트 수정 완료(실행/저자 결정 대기 유지):** `#33` (`tests/test_b6_evlabel.py`), `#34` (`preprocess.py` 1-based 수정·`train/train_HyenaSegment.py` 14-class/--no-freeze-encoder/--unit-weight/DDP/contig split 및 `tests/test_legacy_c2_segment.py`), `#48` (`run_genome_annotation.py` `v3=`/문법 요약·`validate_gsf` v3·`constrained_decoding` `</s>` 0스텝 수정·`O(N)` prefix 캐시 `5.53x` 가속 — 전체 GPU A24 벤치마크 대기).

## To Go (바로 할 수 있음)
없음 (`#72` Phase B2-DN 완료·수집까지 포함해 로컬/CPU 실행 가능 항목 0건 — `#73` Track B GPU 재학습 실행 및 `#75`–`#78` 저자 승인 대기).

## 알려진 한계 (조치 불필요, 해석 시 주의)
- 같은 60개 창을 에포크 8/12/16 (그리고 20) 에서 재사용: 추세 확인이지 독립 검증이 아니다. valid 는 엄격한 보류 자료가 아니다.
- 에포크 16 의 v2/v2s 평가는 회고적(설계 전에 e16 무보정·v1 수치를 봤다).
- v2/v2s 는 위상(phase) 글자를 고치지 않는다(보정 전에도 train 35/55, valid 31/39 유전자에서 불일치).
- r5 `refine_info` 의 `genes` 는 `<empty>` 를 유전자로 센다(등록 결과에는 영향 없음: 빈 출력은 평가에서 넘기지 않음). r5 는 고정이라 수정하지 않았다.
- pgl-gpu 디스크 97 % 사용(여유 ≈45 GB). 에포크 20 체크포인트 fetch 는 ≈11 GB.

## Resolved (과거 현황 포함)
- 2026-12-09 — **[#72](https://github.com/wyim-pgl/transgenic/issues/72) `DeltaAI 3727029` (`step3-ep34-v2`, Epoch 3–4 연장) Phase A·B1·B2 전체 완료:** `3727029 COMPLETED 0:0` (`TRAINING_DONE upd=7952 sc=1.2673`), Phase A (`Chr4 EV tx 0.6823 / ic 0.7065 / exact 2,982`, `Chr5 DN test tx 0.5738`), Phase B1 (`holdout EV B2+seg050 0.8043`, `Chr5 DN test D2+seg050 0.3161`), Phase B2 (`Chr4 EV B2+seg050 0.8847 / tx 0.3637 / BUSCO 269 / OMArk A:88.78%` + **`Chr4 DN D2+seg050` `0.8967 / bf1 0.7836 / iv 0.6899 / tx 0.2683 / ic 0.2789 / Base 86.7/92.9 / Ref 3,453 / pre-merge 1,384 / BUSCO 257 / OMArk A:86.53%`**, `PARITY_OK`). `#74 CandC` 보정 및 `#73` Track B 파이프라인/스모크 완료(`c86f9be`).
- 2026-12-08 — Post-`#85` (`f336502`) 캐시 재검증 + 비-`Chr4` 미접촉 `A. thaliana Chr5` (`4.13-Mb test` + `32` 동원체 빈 타일) 검증 완료(`0` DeltaAI GPU-h, `31/31` GPU 단위 테스트 OK, 로컬 `30 passed, 1 skipped`): `dag_de_novo (FWD+RC)` `tx 0.5418 / ic 0.5782 / bp 0.9126` (`*=0`, `empty 1/32 [369 bp]`) vs `dn_d2_seg050` (`0.2595 / 0.2749 / 0.8829`, `*=345`, `empty 5/32 [3,936 bp]`).
- 2026-12-08 — 스킬 기반 전체 코드 리뷰(`code-review` + `gstack-review` 6패스)로 신규 등록한 **`#79`–`#85`** 7건 전면 수정·회귀 테스트 추가·검증 완료(`#34`/`#48`/`#72`–`#74`/`#76` 코드 경화 포함; 커밋 `f336502`, 로컬 `outrigger-env` **`580 passed, 23 skipped`** + `revision/scripts/tests` 13종 **`229 passed`** + `pgl-gpu` live **`333 passed, 0 skipped`** + `test_step4_pipeline.py` **`ALL_STEP4_UNIT_TESTS_PASSED`**).
- 2026-12-08 — 미해결 53건 전수 감사 후 로컬 수정 가능 코드·게이트·문서·검증 테스트 전면 반영·종결(`c4e73ef`): `#3`·`#6`·`#7`·`#8`·`#22`·`#24`·`#53`·`#69`·`#70`·`#71` 신규 수정 완료 및 기완료 `#5`·`#15`·`#21`·`#49`·`#54`·`#57`·`#59`·`#61` 포함 18건 종결; `#33`·`#34`·`#48`·`#51`·`#73`·`#74`·`#76`·`#78` 코드·테스트·DAG 보정 반영(`347 passed + 103 live torch/accelerate/duckdb + 64 chain/panel + 19 Track 5`).
- 2026-12-07 — `Step 2 DAG` + 단편 억제(`DagConfig v2`) + `FWD+RC` 앙상블(`w_rc=0.25, max_bnd_boost=0.15`)로 `dev`·`holdout`·`cohort180`·`valid_clean_240`·`Chr4` (`dag_evidence_on` `tx_f1 0.6670 > Helixer 0.6260`, `dag_de_novo 0.5163`, `*=0`) 검증 완료(`91e8620`, `18/18 OK`).
- 2026-12-05 — Step 3 Epoch 1–2 (`3714718`, `104.37 GPU-h`) COMPLETED (`STEP3_TRAINING_DONE upd=3976 best_score=1.2401`) 및 `pgl-gpu` Stage 1–3 완료, `clean_eval_20261205/` 추출(`6337813`, `6337144`) 완료.
- 2026-12-02 — Step 2 + Step 2.5 / Step 2.5r V2 (`8/8 ALL_PASSED`) + Step 3 `DeltaAI` staging (`3714718`) 산출물·보고서·추적 문서 `main` 커밋·`origin` 푸시 반영.
- 2026-12-01 — `notes/b6_wp5_prep_20261022` 12-01 진단·Step 1 벤치마크 및 `.atl` 기록 `main` 커밋·`origin` 푸시; B6 `3613806`(E20)·`3672189`(E22, W1–W4/T2 대체 완료)·`valid_rn132152` 원인 확인 완료.
- 2026-11-16 — 좌표 끝자리 쏠림 원인이 DB 타깃이 아님을 확인; v2/v2s에서 같은 전사체 안 CDS–UTR 겹침 0.
- 2026-11-12 — 경계 보정 r4 코드 리뷰 지적 10건 r5로 수정·고정.
