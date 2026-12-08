# ISSUE — transgenic_local 이슈 등록부

마지막 갱신: 2026-12-07 PST. 현재 상태는 [.atl/resume.md](.atl/resume.md), 할 일은 [.atl/todo.md](.atl/todo.md),
근거 수치는 [PROGRESS.md](notes/b6_wp5_prep_20261022/PROGRESS.md) 및 [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md). 여기에는 확인된 유효 미완료 이슈 7건(GitHub [`#72`–`#78`](https://github.com/wyim-pgl/transgenic/issues))과 종결 기록만 적는다.

## Blocker
없음 (무재학습 실행 가능 작업 전부 완료; 현재 자원 완료 또는 저자 결정 대기).

## In Progress (실행 중)
- **[#72](https://github.com/wyim-pgl/transgenic/issues/72) Step 3 Epoch 3–4 연장 학습 (`DeltaAI 3727029`, `step3-ep34-v2`) 완료 대기 및 후속 Stage 4 / Step 2 DAG (`FWD+RC`) 재평가.** `RUNNING` (`Start 2026-12-07T21:40:53 CST`, `Elapsed 02:41:17`, `[Step3 ep=3/4 upd=4350/7952] loss=1.965 peak_vram=60.58GB`, `--epochs 4 --resume auto`, 30분 데몬 크론 `task-400` 감시 중). 완료 및 `TRAINING_DONE` 확인 시 `best_valid.pt`·`train_history.json`을 `pgl-gpu`로 회수하여 `cohort180`·`holdout`·`valid_clean_240`·`Chr4` (`604`타일 + 미접촉 `1.03-Mb`, `BUSCO`/`OMArk`)를 `Step 2 DAG (FWD+RC)` 및 `B2+seg>=0.50`로 재평가(병합 전 `Chr4` 정확 복원 `1,251/4,128` Epoch 2 기준 대비 개선 측정).

## Waiting (자원·저자 결정 대기 — GitHub `#73`–`#78`)
- **[#73](https://github.com/wyim-pgl/transgenic/issues/73) Track B 밀집 헤드 재학습 — `Chr4` `de_novo` 격차(`-15.07%p tx_f1` vs EV) 및 EV 누락 `489` 유전자 해소 (`3727029` 결과 의존).** [chr4_dag_gap_audit.json](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/diag_20261207/chr4_oof_rc/chr4_dag_gap_audit.json): `dag_evidence_on (FWD+RC)`는 `tx_f1 0.6670`, `exact 2,921`, `inexact 658`(`Helixer 911` 대비 `-253`), `missed 489`(`single 265 + multi 224`, 중 `Helixer` 정확 `111`), `cds_bp_f1 0.9478`(vs `Helixer 0.9566`). `dag_de_novo (FWD+RC)`는 `tx_f1 0.5163`, `exact 2,173`, `inexact 1,092`(`splice 610`), `missed 747`. `3727029` 회수 후 dense 경계(`seg_logits` + `bnd_logits`) 개선 여부에 따라 경계/간기 대조 학습, `evidence_proj` / `Hyena` 해동, `129k` 가중 재학습 설계 예정.
- **[#74](https://github.com/wyim-pgl/transgenic/issues/74) `Step 2 DAG evidence_on` 미공개 `holdout` 단편 과검출 정밀도(`bp_p 0.674` vs `Track A-2 0.781`) 개선.** `DEV_BOUNDARY_AND_DAG_DIAG_20261207.md` §4a: `EV DAG (FWD+RC)`가 `holdout`에서 `tx_f1 0.4329`(`118/147` 적중)를 기록했으나 `bp_p 0.674` (`185` pred vs `147` Ref)로 `seg>=0.50` (`0.781`, `135` pred)에 비해 과예측. `holdout` 비튜닝 원칙 유지하에 `dev (N=102)` (`209` vs `163`)·Ep3–4 후 교정 필요.
- **[#75](https://github.com/wyim-pgl/transgenic/issues/75) AWS CloudBank 이관·자격증명 및 `48 GB`(`--freeze-hyena-to-2`) vs `80 GB`(`p4de`) 실행 경로 결정 (저자 대기).** `~/.aws` `NoCredentials` 및 `dtai` `NO_DTAI_AWS`. 포터블 데이터 `~38.5 GB` 실측 및 `aws-cli/2.43.2`·[cloudbank_aws_20261202/](notes/b6_wp5_prep_20261022/cloudbank_aws_20261202) 준비 완료; Track B 재학습을 AWS로 보낼 경우 자격증명·인스턴스 예산 승인 필요.
- **[#76](https://github.com/wyim-pgl/transgenic/issues/76) ISSUE T1 — 단방향 경계 돌출로 `valid 3.49%`·`test 3.61%` 행에 `train` CDS 무마스킹 혼입 (저자 결정·평가 게이트 필요).** 2026-12-01 `b5_full_b6_v1.db` 감사 결과 `valid`/`test` → `train` 유입은 **`0`건**(가중치 오염 없음, `COHORT_E12` `0/12`, `clean_eval_20261205/` 분리 완료). 단 `61,440`/`129,024`-nt 블록 경계 타일의 단방향 `SPLIT_RANK` 마스킹으로 인접 `train` 유전자 `5,663`행이 `valid 901/25,801 (3.49%)`, `test 1,746/48,343 (3.61%)`에 포함됨([#59](https://github.com/wyim-pgl/transgenic/issues/59)·[#61](https://github.com/wyim-pgl/transgenic/issues/61) 연계). 논문/전체 평가 시 `gene_split in ('valid','test')` 필터·돌출 타일 제외 및 차기 코퍼스 양방향 마스킹 반영 결정 필요.
- **[#77](https://github.com/wyim-pgl/transgenic/issues/77) `pronghorn` `merged/b6_v1` (`732 GiB`) 유지/이관 결정 (저자 대기).** `b6_prepare` 정리는 완료(`pronghorn 6334475`, `0 FAIL`), `DeltaAI HDD` 동일 해시 사본 존재([INVENTORY.md](notes/evidence_cleanup_20261118/INVENTORY.md)). C0 재추출 대비 유지 vs 아카이브 결정 필요.
- **[#78](https://github.com/wyim-pgl/transgenic/issues/78) WP5 파일럿 준비 완결 — `C5` 명세 검토·`A-ONT1`/`A-CCS23` 정렬·`C2 pilot` GPU 비용 승인 및 `C2/B6/C5` 고정 `300`-loci 평가 (저자·B6 본모델 완료 대기).** `WP5_INPUT_SCORE_MANIFEST.json` (`87b8f33`) 및 `wp5_evaluate.py` (`72 passed`, Codex `APPROVE`) 배치 완료(과거 10-21/10-25 Task4·A2 대기 항목은 Step 3 `3714718`/`3727029`로 대체).

## To Go (바로 할 수 있음)
현재 0건 (`pgl-gpu` 무재학습 진단·`DagConfig v2` + `FWD+RC` 앙상블·다종 `cohort180`/`valid240`·`Chr4` 전장 검증 완료; 후속 진행은 `#72` `3727029` 완료 또는 `#74`–`#78` 결정에 의존).

## 알려진 한계 (조치 불필요, 해석 시 주의)
- 같은 60개 창을 에포크 8/12/16 (그리고 20) 에서 재사용: 추세 확인이지 독립 검증이 아니다. valid 는 엄격한 보류 자료가 아니다.
- 에포크 16 의 v2/v2s 평가는 회고적(설계 전에 e16 무보정·v1 수치를 봤다).
- v2/v2s 는 위상(phase) 글자를 고치지 않는다(보정 전에도 train 35/55, valid 31/39 유전자에서 불일치).
- r5 `refine_info` 의 `genes` 는 `<empty>` 를 유전자로 센다(등록 결과에는 영향 없음: 빈 출력은 평가에서 넘기지 않음). r5 는 고정이라 수정하지 않았다.
- pgl-gpu 디스크 97 % 사용(여유 ≈45 GB). 에포크 20 체크포인트 fetch 는 ≈11 GB.

## Resolved (과거 현황 포함)
- 2026-12-07 — `Step 2 DAG` + 단편 억제(`DagConfig v2`) + `FWD+RC` 앙상블(`w_rc=0.25, max_bnd_boost=0.15`)로 `dev`·`holdout`·`cohort180`·`valid_clean_240`·`Chr4` (`dag_evidence_on` `tx_f1 0.6670 > Helixer 0.6260`, `dag_de_novo 0.5163`, `*=0`) 검증 완료(`91e8620`, `18/18 OK`).
- 2026-12-05 — Step 3 Epoch 1–2 (`3714718`, `104.37 GPU-h`) COMPLETED (`STEP3_TRAINING_DONE upd=3976 best_score=1.2401`) 및 `pgl-gpu` Stage 1–3 완료, `clean_eval_20261205/` 추출(`6337813`, `6337144`) 완료.
- 2026-12-02 — Step 2 + Step 2.5 / Step 2.5r V2 (`8/8 ALL_PASSED`) + Step 3 `DeltaAI` staging (`3714718`) 산출물·보고서·추적 문서 `main` 커밋·`origin` 푸시 반영.
- 2026-12-01 — `notes/b6_wp5_prep_20261022` 12-01 진단·Step 1 벤치마크 및 `.atl` 기록 `main` 커밋·`origin` 푸시; B6 `3613806`(E20)·`3672189`(E22, W1–W4/T2 대체 완료)·`valid_rn132152` 원인 확인 완료.
- 2026-11-16 — 좌표 끝자리 쏠림 원인이 DB 타깃이 아님을 확인; v2/v2s에서 같은 전사체 안 CDS–UTR 겹침 0.
- 2026-11-12 — 경계 보정 r4 코드 리뷰 지적 10건 r5로 수정·고정.
