# ISSUE — transgenic_local 이슈 등록부

마지막 갱신: 2026-12-02 PST. 현재 상태는 [.atl/resume.md](.atl/resume.md), 할 일은 [.atl/todo.md](.atl/todo.md),
근거 수치는 [PROGRESS.md](notes/b6_wp5_prep_20261022/PROGRESS.md) (12-01, 12-02 항목). 여기에는 확인된 이슈만 적는다.

## Blocker
없음.

## Waiting (의존성 또는 결정 대기)
- **2026-12-02 Step 2.5r V2 & Step 3 현황.** **Stage I Step 2.5r V2 (`Step25BiPtrModelV2`, `0` DeltaAI GPU-h)에서 `STEP1_COHORT_180` Hard Gate `8 / 8 ALL_PASSED` 달성**([STEP25_GATE_REPORT_20261202.md](notes/b6_wp5_prep_20261022/STEP25_GATE_REPORT_20261202.md), `step25v2_best_dev.pt` sha256 `516cf6d6…`): `ptr_p0_acc(0bp) = 0.4694` DN / `0.4841` EV, `bnd_role_f1_cal = 0.4111` / `0.4492`, `step25_denovo_v2s = 0.6288 / 0.4853 / 0.3917`, `step25_evidence_v2s = 0.6730 / 0.5414 / 0.4610` (`step25_evidence` raw `gffcompare cds_only` `67.21/50.74/52.81%` > Helixer `52.80/47.38/49.23%`), `empty_ctrl_fp = 0/12`, `after_mismatch_genes = 0`. 이어서 `L>65535` halo-cuDNN(`2.18s`), `step3_t1_clean_indices.json`(`n_train=190,808` / `n_valid_clean=240`, sha256 `3403df30…`), `--dry-run`(`STEP3_DRY_RUN_PASSED`), `sbatch --test-only`를 통과해 **Stage II Step 3 전체 3-tier DDP 학습 잡 `DeltaAI 3714718` 제출(PENDING Priority, `--time=1-12:00:00` = `144` GPU-h 상한, 잔여 `530` GPU-h 중 `>= 386` GPU-h 보존)**. 잔여 저자 결정: (1) `T1` 평가 필터/차기 코퍼스 규칙, (2) `merged/b6_v1`(732 GiB) 유지/이관, (3) CloudBank 승인 시 `38.5 GB` 이관 및 `48 GB` vs `80 GB` 실행 경로 확정.
- **2026-12-02 Step 2 현황 (완료).** **Step 2 디코더 1-bp 좌표 게이트(Gate 2A + Gate 2B + `N=180` 순수 `de novo` 평가, `0` DeltaAI GPU-h)** 완료: [STEP2_GATE_REPORT_20261201.md](notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md). `A2_explicit_1bp_ptr_poe`가 `novel_fe1` `0.1304 → 0.7793`, raw `boundary_f1` `0.0231 → 0.3712` (`0-bp` `3.05% → 56.49%`), `exact_fasta_92` `step2_denovo_v2s` `bf1 = 0.3852 > b6_denovo_v2s 0.3667`로 1-bp 병목 돌파를 입증. (후속 Step 2.5r V2 및 Step 3 `3714718` 진행으로 대체.)
- **2026-12-01 현황.** `B6_LOWDIGIT_ARM_DESIGN_20261201.md` (`K/W` 4에포크 이어 학습, ≈371 GPU-h)는 Codex·Fable 리뷰 모두 **REVISE**(제출 보류). 12-01 무학습 진단(`diag1a/1b/1c` + 정식 `D1 + D2`), `valid_rn132152` 감사, `ISSUE T1` 코퍼스 겹침 감사에 이어 **Step 1 독립 `T1`-clean `N=180` 벤치마크(`epoch_22 + P + v2s + phase_fix`, 0 DeltaAI GPU-h)** 완료: [STEP1_BENCHMARK_REPORT_20261201.md](notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md), 종합 로드맵 [REVIEW_AND_ROADMAP_20261201.md](notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md).
- **2026-11-23 현황 (아래 W1–W4, T2 를 대체).** 3613806 완료·검증(에포크 20). 에포크 20 등록 평가 완료. 저자 결정 11-20: 생산 디코더 P (W2 종결),
  경계 보정 v2s 채택 (W3 종결), 마지막 구간 A안 (W4·T2 종결: STOP 없는 `b6_final_link.sbatch`). **완료(11-27 10:45 CST, 11-30 검증, TRAINING_DONE, ≈91.3 GPU-h; B6 학습 종료. 다음은 에포크 22 평가 등록): DeltaAI 3672189 (11-24 재제출; 3664279는 SIF 경로 오타로 시작 직후 실패, 에포크 21–22, 제한 48 h,
  상한 192 GPU-h, 예상 ≈92).** 새 좌표 끝자리 정확도는 에포크 20 에서 양 split 모두 우연 이상(0.125 / 0.138). 종료 뒤 에포크 22 평가는 새 등록이 먼저다.
- **2026-11-30 현황.** B6 학습 종료(TRAINING_DONE, 22 에포크). 등록된 에포크 22 평가 완료: PARITY_OK, v2·v2s 기준 충족, 끝자리 정확도는 train 이 다시 "at chance"(0.119) 라 양 split 기준 미충족. valid 구간 하나(valid_rn132152)가 invalid. **11-30 저자 결정: 배포 체크포인트는 에포크 22** (디코더 P, 보정 v2s).
- **W1. 학습 작업 3613806 대기 중.** DeltaAI, B6 에포크 17–20 (STOP 40995, ≤192 GPU-h). 11-16 12:30 PST 실측
  PENDING (Priority); 13:36 PST 재확인 PENDING. 에포크 20 등록은 확정·배치 완료(b13ec877…), 실행만 남았다. 확인: `ssh pronghorn 'ssh -o BatchMode=yes dtai "sacct -j 3613806 -X"'`.
  pronghorn→dtai 연결은 저자 로그인 후 12 h 만 유지된다(만료 시 저자가 Duo 로 재로그인). 출처: PROGRESS 11-16.
- **W2. production 디코더 결정 (저자).** P / R′ / R2. 에포크 16 근거로 P 유지 권고(R′·R2 는 train 2창만 다르고 TP 0).
- **W3. 경계 보정 규칙 채택 여부 (저자).** v2·v2s 가 에포크 16 회고 평가에서 v1 보다 나음. 에포크 20 전향 결과를 본 뒤 결정 권고.
- **W4. 에포크 21–22 구간 승인·설계 (저자).** 아래 T2 가 먼저.

## To Go (바로 할 수 있음)
- **T1. [원인 규명 완료 · 평가 게이트 필요] 경계 돌출 valid/test 타일의 train 유전자 무마스킹 포함.** 12-01 `pronghorn` (`corpus/b5_full_b6_v1.db`) 읽기 전용 감사 결과, `5,663`개 겹침 `train` 행(`valid_only` 2,051, `test_only` 3,612)은 100% `'train'` `1,032,192`-nt `tile_blocks` 내부에 있으며 `valid`/`test` 고유 유전자가 `train`에 유입된 사례는 **0건**(B6 가중치 오염 없음, `COHORT_E12` valid 12창 겹침도 `0/12`). 그러나 `61,440`/`129,024`-nt 타일이 블록 경계를 걸칠 때 `gc.tile_split`이 타일 전체를 `valid`/`test`로 승격시키면서도 단방향 마스킹(`SPLIT_RANK[gene_split] > SPLIT_RANK[tile_split]`) 때문에 인접 `train` 블록 돌출부의 `train` 유전자(`gene_split='train'`)가 무마스킹(`3,881`행이 CDS 직접 공유, 이 중 `3,837`행 공유 CDS `0% N`)으로 `valid` `901/25,801`행(`3.49%`, 고유 유전자 `1,364/22,713 = 6.01%`) 및 `test` `1,746/48,343`행(`3.61%`, `2,304/54,265 = 4.25%`)에 함께 라벨링된다. 영향: 전체 `valid`/`test` 또는 논문 벤치마크 채점 시 돌출 타일 제외 또는 `gene_split in ('valid','test')` 필터가 필수이며, 차기 코퍼스 빌드에서는 양방향 마스킹 필요.
- **T2. STOP 45094 는 에포크 경계가 아니다** (49,194·22/24 = 45,094.5). 에포크 21–22 구간은 현재 sbatch 로 제출할 수 없고 별도 설계가 필요하다.
  출처: PROGRESS 11-02 Codex round 1.
- **T3. `.atl/resume.md` / `todo.md` 의 11-02 이전 블록은 과거 기록.** 맨 위 2026-11-16 블록만 현재 상태다.

## In Progress
- **P1. B6 가 새 좌표의 마지막 자리를 모른다 (`epoch_22` 디코더 병목 확정; Step 2 게이트 `A2_explicit_1bp_ptr_poe`로 `de novo` `novel_fe1 = 0.7793` 돌파, `ptr_p0_acc`·recall 및 본학습 통합 미완).** teacher forcing 새 좌표 끝자리 정확도는 e8/e12/e16 ≈0.10, e20 0.125/0.138, e22 0.119/0.138(train `at chance`, `{0,9}` 예측 56–59%). 공개 모델은 0.80. 12-01 무학습 진단(`diag1a/1b/1c` + 정식 `D1 + D2`, 모두 `epoch_22`): (1) `D1`(`dna_dep_summary.json`, `CHECK.json` `maxdiff = 0.0`): 염기 이동 `Dir(s)` train `0.00654` / valid `0.00632`(완전 추적의 ~0.65%, 첫 좌표 `+4.58e-5`/`+2.61e-5`로 0과 구별 불가), `Diag 1A` 스왑 `ΔNLL = +0.04`, `Diag 1C` `6,144` bp 크롭 끝자리 `0.123`/`0.129`; (2) `D2`(`probe_result.json`, `probe.py` `08d229bd…`): 인코더 `downsample_states`에서 `P_a` 염기 정체성 `-3..+5` 연속 9개 위치 선형 해독(최대 `0.8484` vs 조성 대조 `0.4567`), `P_b` 코돈 위상 통제 `r vs r+3` 경계 오프셋 start `0.6676` / end `0.6549`(스왑 대조 `0.4636`/`0.4484`, 차이 CI95 `> 0`) 선형 해독 가능. (3) **Step 1 (`T1`-clean `N=180`, 0 DeltaAI GPU-h):** Evidence-ON이 `novel_fe2`(`0.4042→0.4569` in `with_chains`, `ΔNLL=+0.2002`)·`novel_fe3` 및 전체 F1(`b6_evidence_v2s` `cds_bp_f1=0.6570` vs `helixer` `0.5284`)을 유의하게 개선했으나, `novel_fe1`은 여전히 **`0.1304`**(`with_chains` `0.1248`)에 머물러 `v2s` 의존(`96/170` `v1_fallback`) 및 exact transcript(`0.1559` vs Helixer `0.3177`)·intron-chain(`0.1577` vs `0.3254`) 열위의 직접 원인이 디코더 1-bp 병목임이 재확인됨. (4) **Step 2 게이트 (12-02 완료, `0` DeltaAI GPU-h):** `A2_explicit_1bp_ptr_poe` (`2,400`창=`1.2%` 코퍼스, `240` joint updates, 순수 `de novo`)가 `N=180`에서 `novel_fe1`을 **`0.7793`**(`{0,9}` bias `0.1971`), 무보정 `0-bp` 경계를 `3.05% → 56.49%` (`raw boundary_f1` `0.0231 → 0.3712`, `exact_fasta_92` `v2s` `0.3852 > b6_denovo_v2s 0.3667`)로 끌어올렸으나, `ptr_p0_acc(0/±50) = 0.250/0.363`, `48` empty + `12` invalid(`9`건 `txnum`), Evidence-ON 미결합으로 Helixer 추격 미달 → Step 2.5(`0` GPU-h) 및 Step 3 본학습 결정 대기. 상세: [STEP2_GATE_REPORT_20261201.md](notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md), [STEP1_BENCHMARK_REPORT_20261201.md](notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md), [REVIEW_AND_ROADMAP_20261201.md](notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md).

## 알려진 한계 (조치 불필요, 해석 시 주의)
- 같은 60개 창을 에포크 8/12/16 (그리고 20) 에서 재사용: 추세 확인이지 독립 검증이 아니다. valid 는 엄격한 보류 자료가 아니다.
- 에포크 16 의 v2/v2s 평가는 회고적(설계 전에 e16 무보정·v1 수치를 봤다).
- v2/v2s 는 위상(phase) 글자를 고치지 않는다(보정 전에도 train 35/55, valid 31/39 유전자에서 불일치).
- r5 `refine_info` 의 `genes` 는 `<empty>` 를 유전자로 센다(등록 결과에는 영향 없음: 빈 출력은 평가에서 넘기지 않음). r5 는 고정이라 수정하지 않았다.
- pgl-gpu 디스크 97 % 사용(여유 ≈45 GB). 에포크 20 체크포인트 fetch 는 ≈11 GB.

## Resolved
- 2026-12-02 — Step 2 + Step 2.5 / Step 2.5r V2 (`8/8 ALL_PASSED`) + Step 3 `DeltaAI` staging (`3714718`) 산출물·보고서·추적 문서 `main` 커밋·`origin` 푸시 반영.
- 2026-12-01 — `notes/b6_wp5_prep_20261022` 12-01 진단·Step 1 벤치마크 및 `.atl` 기록 `main` 커밋·`origin` 푸시.
- 2026-12-01 — 에포크 22 valid 재현율 하락(−0.059) 및 `valid_rn132152` invalid 원인 확인: Gene 2 중복 이소폼(`tx 1 == tx 2`)으로 `gsf_txnum_normalize` 거부됨. 나머지 11개 valid 창에서는 `P`·`v2s` 전 지표 e20 대비 개선(`v2s` 정확 엑손 재현율 `0.461 → 0.493`). PROGRESS 12-01.
- 2026-11-16 — 좌표 끝자리 쏠림의 원인이 학습 타깃이 아님을 확인(DB 표본 균일). PROGRESS 11-16.
- 2026-11-16 — v1 보정의 CDS–UTR 겹침(train 33/55, valid 23/39): v2/v2s 에서 같은 전사체 안 겹침 0. `run_e16_20261116/refine_v2/result.json`.
- 2026-11-16 — pronghorn→dtai 연결 만료(11-13)로 상태 확인 불가: 저자 재로그인으로 해결. 재발 가능(W1 참고).
- 2026-11-12 — 경계 보정 r4 코드 리뷰 지적 10건: r5 로 수정·고정, 등록된 e12 결과 불변 확인.
