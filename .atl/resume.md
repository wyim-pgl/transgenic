# Resume — 현재 B6/C2 모델 완성 우선 / B6 본학습 대기 / Delta CPU 사용 가능

**2026-11-26 코드 리뷰 수정:** boundary refinement 개발 평가기의 겹친 CDS 분모 계산 수정, v2s 의존 파일 3개 복원. 338 tests PASS / 독립 리뷰 APPROVE / 동결 해시 유지. 로컬 수정, 미커밋·미배포이며 실제 데이터 재평가는 하지 않았다. 아래 학습 상태는 이번 작업에서 재확인하지 않음. 상세: [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) 마지막 코드 리뷰 수정 항목.

📌 **2026-12-01 PST 최신 (이 블록이 현재 상태):** 실행 중인 클러스터/GPU 작업 없음(DeltaAI 잔여 530 GPU-h; **Step 1 독립 `T1`-clean `N=180` 벤치마크 완료, 0 DeltaAI GPU-h**). `B6_LOWDIGIT_ARM_DESIGN_20261201.md` (`K/W` 4에포크 이어 학습, ≈371 GPU-h)는 Codex·Fable 모두 **REVISE**(현 설계대로 제출 비권고). 종합 로드맵: [REVIEW_AND_ROADMAP_20261201.md](../notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md), Step 1 상세 보고서: [STEP1_BENCHMARK_REPORT_20261201.md](../notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md).
- **12-01 Step 1 독립 `T1`-clean `N=180` 벤치마크 완료 (`epoch_22 + P + v2s + phase_fix`, 0 DeltaAI GPU-h):**
  - *코호트:* `gate1=7,851 → gate4=369 → gate5a=368 → gate5c=92 exact_fasta + 88 tier2_masked = 180` (`COHORT_E12` 겹침 `0/60`; `with_chains=29`, `tracks_only=62`, `no_evidence=89`).
  - *Evidence-ON vs De Novo (`all_180`, 2,000× paired bootstrap `seed=20261201`):* `b6_evidence_v2s`가 모든 지표에서 유의 개선(`cds_bp_f1` `0.6192 → 0.6570`, `Δ=+0.0372` CI `[+0.0073,+0.0697]`; `boundary_f1` `0.4206 → 0.4740`, `Δ=+0.0535`; `interval_f1` `0.3134 → 0.3792`, `Δ=+0.0657`; `cds_tx_exact` `0.1124 → 0.1559`, `Δ=+0.0438`; `intron_chain_exact` `0.1013 → 0.1577`, `Δ=+0.0570`). `no_evidence`(`N=89`)는 모든 지표 차이 `0.0000`으로 인과 통제 통과; `dedup_tx`는 rescued `0`건으로 차이 없음; `phase_fix`는 불일치 `93/90 → 0`건 해소.
  - *vs Helixer (`land_plant.h5`):* `cds_bp_f1`은 B6가 유의 우위(`0.6570` vs `0.5284`, `Δ=+0.1303` CI `[+0.0474,+0.2162]`; `exact_fasta_92` `0.6173` vs `0.5351`), `boundary_f1`은 동등권(`0.4740` vs `0.4930`, NS; `with_chains` `0.6091` vs `0.5978`), 반면 정확 엑손·전사체·인트론체인 F1은 Helixer 우위(`interval_f1` `0.4711` vs `0.3792`, `cds_tx_exact` `0.3177` vs `0.1559`, `intron_chain_exact` `0.3254` vs `0.1577`).
  - *Teacher-forced 끝자리:* `all_180` `novel_fe1 = 0.1304` (denovo/evidence 동일, `{0,9}` `0.567/0.546`; `with_chains`에서도 `0.1230 → 0.1248`, 반면 `novel_fe2` `0.4042 → 0.4569` `ΔNLL=+0.2002`).
- **12-01 무학습 병목 진단·감사 완료(0 DeltaAI GPU-h, 모두 `epoch_22`):**
  1. *끝자리 병목 탐색(`diag1a/1b/1c`) + 정식 `D1 + D2` 완료(`lowdigit_diag_20261201/results/`):*
     - **인코더(`D2`, `probe.py` `08d229bd…` + 합성 스모크 통과):** `P_a` 염기 정체성 `-3..+5` 연속 9개 위치 선형 해독(최대 `0.8484` vs 대조 `0.4567`); `P_b` 코돈 위상 통제 `r vs r+3` 경계 오프셋도 start `0.6676` / end `0.6549` (스왑 대조 `0.4636`/`0.4484`, 차이 CI95 `> 0`)로 **선형 해독 가능**.
     - **디코더(`D1`, `CHECK.json` `maxdiff = 0.0`):** `Dir(s)` train `0.00654` / valid `0.00632` (완전 추적의 ~0.65%, 첫 좌표 `+4.58e-5`/`+2.61e-5`로 0과 구별 불가).
     - **결론:** 병목은 인코더 6× 다운샘플링 정보 소실이 아니라 **디코더 측(cross-attention / 6-bp bin 내 오프셋 활용·자기회귀 좌표 표현)**에 있음.
  2. *`valid_rn132152` 감사:* Gene 2 중복 이소폼(`tx 1 == tx 2`)으로 `gsf_txnum_normalize` 거부됨이 원인; 나머지 11개 valid 창에서는 `P`·`v2s` 전 지표가 e20 대비 개선(`v2s` 정확 엑손 재현율 `0.461 → 0.493`).
  3. *`ISSUE T1` 코퍼스 감사(`pronghorn` `b5_full_b6_v1.db`):* `valid`/`test` 고유 유전자의 `train` 누출 **0건**(B6 가중치 오염 없음, `COHORT_E12` valid 12창 겹침 `0/12`). 단, 경계 돌출 타일의 단방향 마스킹 때문에 무마스킹 `train` 유전자가 `valid` 3.49%(901행)·`test` 3.61%(1,746행)에 함께 라벨링됨 → 전체 `valid`/`test`·논문 벤치마크 채점 시 `gene_split in ('valid','test')` 필터(또는 돌출 타일 제외) 필수.
- **저자 결정 대기:** (1) **Step 2: `D1+D2` + Step 1 결과를 반영한 디코더 1-bp 좌표 타깃 개선 방향, `pgl-gpu` 소규모 과적합 게이트 착수 여부, 잔여 530 DeltaAI GPU-h 배분**, (2) `merged/b6_v1`(732 GiB) 유지/이관, (3) `T1` 평가 필터 및 로컬 변경 커밋 여부. 정본: [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md).

📌 **2026-12-01 02:10 PST 최신 (이전 블록):** 실행 중인 작업 없음. B6 학습 종료(에포크 22 = 배포 체크포인트, 디코더 P, 보정 v2s), 에포크 22 등록 평가 완료, pronghorn b6_prepare 정리 완료(job 6334475: 삭제 440.5 GiB, pgl-gpu 이관 1,340 GiB, FAIL 0; pgl fileset 71 %). 운영 C0 DB 본체는 이제 pgl-gpu `/data/sda1/wyim/archive/transgenic_b6prepare_20261130/` 에만 있다(복원 명령은 RECEIPT.tsv). **저자 결정 대기:** `merged/b6_v1`(732 GiB) 유지/이관. 정본: [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md).

📌 **2026-11-30 16:35 PST:** 기록 커밋 40afd02 (main, push 안 함). 배포 체크포인트 = 에포크 22 (저자 11-30). **pronghorn job 6334475 (b6prep_cleanup) 실행 중**: b6_prepare 삭제 후보 26개 삭제(완료) + 운영 C0 본체 28개·HSP 큰 파일을 pgl-gpu `/data/sda1/wyim/archive/transgenic_b6prepare_20261130/` 로 tar 이관(진행 중, 약 10 h 예상). 확인: `ssh pronghorn 'tail /data/gpfs/assoc/pgl/data/disk_survey_20261118/b6prepare_to_gpu_20261130/move.log'` (끝나면 ALL_DONE; FAIL 줄이 있으면 원본은 남아 있고 같은 스크립트를 다시 제출하면 이어감). `merged/b6_v1`(732 GiB)은 판단 보류로 그대로.

📌 **2026-11-30 16:15 PST 최신 (이 블록이 현재 상태):** **B6 학습 종료(22 에포크) + 등록된 에포크 22 평가 완료.** 실행 중인 작업 없음(DeltaAI, pgl-gpu).
- 결과(등록 208ade22…, pgl-gpu `a2/run_e22_20261130`, `a2/tf_digits_e22_20261130`): PARITY_OK 60/60, P 유효 47/48(valid 구간 valid_rn132152 가 invalid 로 바뀜), R′ = R2 = P. CDS P/R train 0.890/0.688, valid 0.852/0.798 (e20 valid 0.831/0.857). v2·v2s 양 split 에서 v1 보다 나음(valid 경계 재현율 v2s 0.528, e20 0.586). 새 좌표 끝자리: train 0.119 "at chance", valid 0.138 "above chance" → 등록 규칙상 "에포크 22 에서 우연 이상"이 아님(e20 에서는 양쪽 모두 이상).
- **저자 결정 대기:** (1) 배포 체크포인트 → **11-30 결정: 에포크 22**, (2) b6_prepare 하위 항목 이관·삭제([INVENTORY](../notes/evidence_cleanup_20261118/INVENTORY.md)), (3) notes/.atl 커밋.
- 미확인: valid 재현율 하락(−0.059)이 invalid 구간 하나 때문인지.
- 정본: [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) 11-30 항목들.

📌 **2026-11-30 15:12 PST:** 에포크 22 등록 **확정** ([등록](../notes/b6_wp5_prep_20261022/A2_DECODE_MODES_PREREG_E22_20261130.md) 208ade22…, Codex 3차 승인). pgl-gpu 에서 fetch(43044, 45094) → `run_e22_B6.sh` 실행 중: `ssh gpu 'tail /home/pgl/scratch1/wyim/wp5_decode/a2/run_e22_20261130/run.nohup'` (끝나면 CHAIN_RC 줄). 결과: `a2/run_e22_20261130/{audit,refine,refine_v2}`, `a2/tf_digits_e22_20261130/`. 끝나면 결과 보고 → PROGRESS/todo/ISSUE 기록.

📌 **2026-11-30 16:31 CST 최신 (이 블록이 현재 상태):** **B6 학습 종료.** 3672189 COMPLETED 0:0 (11-27 10:45 CST, 22 h 50 m, ≈91.3 GPU-h; 연장 누적 ≈640 ≤ 672). payload "final link verified", `TRAINING_DONE`, epoch_21 @43044, epoch_22 @45094 직접 확인. de novo 검증 손실 에포크 20/21/22 = 0.4873 / 0.4859 / 0.4857 (best = 에포크 22). DeltaAI 에 실행 중인 작업 없음. **다음:** 에포크 22 평가 등록을 출력 전에 확정(디코더 P, 보정 v2s, 60개 구간 다섯 번째 재사용, Codex 검토) → pgl-gpu fetch 43044 45094 → 평가. 저자 결정 대기: b6_prepare 하위 항목 이관·삭제, notes 커밋. 아래 11-26 블록의 "RUNNING" 은 이전 상태다.

📌 **2026-11-26 20:01 CST 최신 (handoff; 이 블록이 현재 상태, 아래 블록은 이전 기록):**
- **학습(직접 확인, 11-26 20:01 CST):** DeltaAI **3672189** (b6-a2-final, 에포크 21–22) RUNNING. 11-26 11:55:31 시작(gh111), 경과 8 h 05 m. payload 로그 "start check ok: epoch_20 at 40995". train.log 마지막 줄 global_step 42,480. 아직 `epoch_end` 줄 없음, `epoch_21`/`TRAINING_DONE` 없음. 에포크 21 끝은 43,044, 에포크 22 끝은 45,094. 예상 종료 11-27 오전 11시 무렵 CST(추정). 제한 48 h(상한 192 GPU-h, 예상 ≈92; 저자 확인 11-23).
  - train.log 의 `"epoch": 20` 은 0부터 세는 번호로 21번째 에포크라고 읽었다(**미확인 가정**; `epoch_end` 줄이 나오면 확정).
  - 3664279(11-23 제출)는 내 제출 명령의 SIF 경로 오타로 시작 12초 만에 실패(학습 미시작). → [.atl/quarantine.md](quarantine.md) §1s.
- **확인 명령:** `ssh pronghorn 'ssh -o BatchMode=yes dtai "sacct -j 3672189 -X -n -o JobID,State,Start,End,Elapsed; tail -5 /work/nvme/bilv/wcyim/transgenic/b6_prep_20260925/logs/b6-a2-final-3672189.out"'`. 연결은 저자 로그인 후 12 h 유효(마지막 로그인 11-26; 만료 시 저자에게 `ssh pronghorn` → `ssh -fN dtai` 요청).
- **종료 판정(Slurm 상태가 아니라 payload):** stdout 에 "final link verified", `runs/b6_a2_bridge/B6/TRAINING_DONE`, `epoch_21` @43044(pending 18), `epoch_22` @45094(pending 12), STAGE_STOP 40995 그대로. exit 4(TRAINING_DONE 없음)면 같은 스크립트를 그대로 재제출하되 **저자 확인을 다시 받는다**. 제출 변수는 `sacct -j 3672189 -X -P -o SubmitLine%2000` 에서 복사한다.
- **다음 실행:** (1) 3672189 종료 검증 → PROGRESS/todo/ISSUE 기록. (2) 에포크 22 평가 등록을 **출력 전에** 확정(E20 등록 [A2_DECODE_MODES_PREREG_E20](../notes/b6_wp5_prep_20261022/A2_DECODE_MODES_PREREG_E20_20261116.md) 의 치환, 디코더 P, 보정 v2s, 60개 구간 다섯 번째 재사용, Codex 검토) → pgl-gpu 에서 `fetch_a2_ckpts.sh B6 … 43044 45094` → `run_e20_B6.sh` 를 본뜬 실행. (3) 저자 결정 대기: b6_prepare 하위 항목 이관·삭제([INVENTORY](../notes/evidence_cleanup_20261118/INVENTORY.md) §0·§1), 학습 종료 뒤.
- **이 세션의 백그라운드 작업:** 모두 이 세션에 묶인 `sacct` 대기 루프이고 새 세션에서 다시 붙을 수 없다. 필요한 것은 없다(위 확인 명령으로 대체). bolq2em6g·b1cm3ds4d 는 메모리 부족으로 중단됨(11-26 통지). bjivpqjw8(3672189)·brbw2kwts(3664279)·bnkz0xnkl(3613806)·bwijr1z0j 의 현재 상태는 확인하지 않았다. Codex/Kimi/ccloop/tmux 작업은 없다. pronghorn·pgl-gpu 에 이 세션이 띄운 실행 중 작업도 없다(pgl-gpu 는 이번에 재확인하지 않음).
- **변경된 파일(커밋 안 함; 마지막 커밋 ecf8a63):** `.atl/{resume,todo,intent,quarantine}.md`, `ISSUE.md`, `CLAUDE.md`, 루트 pointer 4개, `notes/b6_wp5_prep_20261022/PROGRESS.md`; untracked: `B6_FINAL_LINK_E22_DESIGN_20261120.md`, `b6_final_link_20261120/`, `a2_e20_prep/`, `A2_DECODE_MODES_PREREG_E20_20261116.md(.sha256)`, `notes/evidence_cleanup_20261118/`.
- **정본:** [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) (11-20, 11-23, 11-24, 11-26 항목) → [TODO](todo.md) → [quarantine](quarantine.md) → [ISSUE](../ISSUE.md) → [intent](intent.md).

📌 **2026-11-24 12:20 CST:** 3664279는 제출 명령의 SIF 경로 오타로 시작 12초 만에 실패(학습 미시작, 실행 폴더 변화 없음). 경로를 고쳐 같은 스크립트로 **3672189** 재제출, PENDING. 아래 블록의 3664279는 3672189로 읽는다. SIF는 `/work/nvme/bilv/wcyim/containers/transgenic-ngc-26.08.sif`.

📌 **2026-11-23 11:54 CST 최신 (이 블록이 현재 상태):**
- **학습:** 3613806 COMPLETED 0:0 (11-19 23:59 CST, 에포크 20 @40,995, 검증 손실 0.4873, 매 에포크 최저). **마지막 구간(에포크 21–22) DeltaAI 3664279 제출(11-23), PENDING.** STOP 없이 max_epochs 22에서 스스로 끝나고 TRAINING_DONE을 쓴다. 제한 48 h(상한 192 GPU-h, 예상 ≈92; 저자 확인 11-23). 스크립트 `ops/b6_a2_final_e22_a4b37ca_20261120/b6_final_link.sbatch` (d7c285a4…), [설계](../notes/b6_wp5_prep_20261022/B6_FINAL_LINK_E22_DESIGN_20261120.md).
- **에포크 20 등록 평가 완료(11-20):** PARITY_OK 60/60, P 유효 47/48, valid CDS P/R 0.831/0.857. v2·v2s가 양 split에서 v1보다 나음(valid 경계 재현율 v2s 0.586). 새 좌표 끝자리 정확도 train 0.125 / valid 0.138, 양쪽 모두 우연 이상(처음).
- **저자 결정(11-20):** 생산 디코더 P, 경계 보정 v2s 채택.
- **다음 실행:** (1) 3664279 종료 확인: payload "final link verified", TRAINING_DONE, epoch_21 @43044, epoch_22 @45094. exit 4면 같은 스크립트 재제출(저자 확인). (2) 에포크 22 평가 등록을 출력 전에 확정 → fetch 43044 45094 → 평가. (3) 저자 결정 대기: b6_prepare 하위 항목 이관·삭제([INVENTORY](../notes/evidence_cleanup_20261118/INVENTORY.md) §0·§1), 학습 종료 뒤 권장.
- **기타:** pgl-gpu HDD `/data/sda1`은 pgl 그룹 공유 스크래치(11-18, gid=1000, dirty 플래그 해제). pronghorn `evidence/`는 b6_prepare, longread_align_v1/Athaliana, cage_v1만 남음(나머지는 pgl-gpu `/data/sda1/wyim/archive/transgenic_evidence_20261118/`).
- **정본:** [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) (11-20, 11-23 항목).

📌 **2026-11-18 22:00 PST:** 3613806 RUNNING (11-18 02:39 시작). pronghorn `evidence/` 인벤토리 완료(읽기 전용): [INVENTORY](../notes/evidence_cleanup_20261118/INVENTORY.md). b6_prepare 밖 폴더는 job 6270398 이 pgl-gpu로 이관 중(영수증 `disk_survey_20261118/tg_evidence_to_gpu/RECEIPT.tsv`); 학습·A2 평가는 영향 없음, C0 재현·WP5 cage 재검증 때 복원 필요. b6_prepare 하위 이관·삭제는 저자 결정 대기.

📌 **2026-11-16 13:36 PST 갱신:** 3613806 여전히 PENDING (Priority, 시작 예정 N/A). 에포크 20 등록 **확정** ([등록](../notes/b6_wp5_prep_20261022/A2_DECODE_MODES_PREREG_E20_20261116.md) b13ec877…, Codex APPROVE), pgl-gpu `a2/run_e20_20261116/run_e20_B6.sh` 배치. 종료 확인 → fetch 34845 36895 38945 40995 → `PREREG_SHA=b13ec877… bash run_e20_B6.sh`. 상세 PROGRESS 11-16 13:36.

📌 **2026-11-16 12:30 PST 최신 (이 블록이 현재 상태; 아래 블록들은 이전 기록):**
- **학습:** B6 `runs/b6_a2_bridge/B6` 에포크 16 완료 — DeltaAI 3551245 COMPLETED 0:0 (step 32,796, eval_loss 0.5052, 매 에포크 is_best). 다음 구간 **3613806** (STOP 40995 = 에포크 20, ≤192 GPU-h, 저자 승인 11-16) 은 11-16 12:30 PST 실측 **PENDING (Priority)**. 누적 연장 예산 ≈366 / 672 GPU-h, 계정 bilv-dtai-gh 잔여 802 h. 이 세션에는 3613806 감시가 없다 — 상태는 `sacct -j 3613806 -X` 로 직접 확인. pronghorn→dtai ControlMaster 는 로그인 후 12 h 만 유지(11-16 07:51 PST 로그인): 만료되면 저자가 `ssh pronghorn; ssh -fN dtai` (Duo).
- **에포크 16 등록 분석 완료** ([등록](../notes/b6_wp5_prep_20261022/A2_DECODE_MODES_PREREG_E16_20261116.md) e45bbf84…, Codex APPROVE): PARITY_OK 60/60. P 유효 예측 44/48 (e12 34), 대조 0/12; valid CDS 정밀도/재현율 0.798/0.809 (e12 0.699/0.526), train 0.834/0.643. R′=R2 는 train 2창만 다르고 둘 다 TP 0 → **P 유지 권고, 저자 결정 대기**.
- **경계 문제 진단:** 학습 타깃 좌표 끝자리는 균일(DB 확인). teacher forcing 에서 처음 나오는 좌표의 **마지막 자리 정확도 ≈0.10 = 무작위** (e8/e12/e16, train·valid 동일), 십의 자리 0.21→0.30, 백의 자리 0.51→0.71. 같은 6× 축소 구조의 공개 모델은 0.80 (입력 이동 대조로 암기 아님 확인) → **구조 한계가 아니라 B6 학습 상태**.
- **경계 사후 보정 v2 / v2s 등록·고정** ([등록](../notes/b6_wp5_prep_20261022/a2_boundary_refine_20261107/PREREG_BOUNDARY_REFINE_V2_20261116.md) ea64648c…, [설계](../notes/b6_wp5_prep_20261022/a2_boundary_refine_20261107/DESIGN_BOUNDARY_REFINE_V2_20261116.md)): 고정 코드 pgl-gpu `a2/boundary_refine_20261107/frozen_v2/` (SHA256SUMS_v2, 테스트 174). 에포크 16 **회고 평가** (`run_e16_20261116/refine_v2/result.json` e1d90846…): 경계 재현율 train v1 0.238 / v2 0.287 / v2s 0.427, valid 0.253 / 0.297 / 0.472; 둘 다 "v1보다 낫다" 충족. **전향 평가는 에포크 20**. 어떤 규칙도 출력에 채택되지 않았다(저자 결정).
- **정본:** [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) (11-16 항목들). 이 파일 → [TODO](todo.md) → PROGRESS → [quarantine](quarantine.md) → 루트 [ISSUE.md](../ISSUE.md) 순서로 읽는다.
- **다음 실행:** (1) 3613806 종료 확인(STAGE_STOP epoch_20 @40995, "stage stop verified") → (2) 에포크 20 디코더 감사 등록(E16 등록과 같은 형식, 출력 전) → fetch/probe/audit → (3) frozen_v2 로 네 방식 평가 + `a2/tf_digits_20261116/tf_digits.py` 로 자리별 정확도 → (4) 저자에게 디코더·보정 규칙 결정 요청.

📌 **2026-11-02 최신:** B6 연장 3480041 COMPLETED (epoch 8 @16,398, 182.36 GPU-h), C2 3469437 COMPLETED (epoch 4 @8,199, 95.46 GPU-h). **어떤 데이터로 학습했는지는 [A2_RUN_DATA_MANIFEST.md](../notes/b6_wp5_prep_20261022/A2_RUN_DATA_MANIFEST.md) / `.json`만 본다** (B6 = 실제 9종 corpus + evidence ON; C2 = 같은 데이터, evidence OFF 대조군; config 차이는 `arm`뿐; c0 provenance 28/28 해시 일치). 진행 기록: notes/b6_wp5_prep_20261022/PROGRESS.md.

🧊 **2026-10-26 (이전):** A2 Stage 1 진행 중. B6 bridge 학습 **DeltaAI 3459748** 대기(ghx4 4GPU, 25 h, 4,000→8,199, 4,099 bitwise replay 게이트, 예상 시작 10-31). 코드 `repo_b6_a2_a4b37ca`(bridge a4b37ca, Codex APPROVE), probe wrapper a103abe(APPROVE). C2는 B6 replay 통과 후 제출. 상한 200 GPU-h. 정본: [WP5/A2 기록](../notes/b6_wp5_prep_20261022/PROGRESS.md), ccloop `~/.local/state/ccloop/transgenic-model-progress-20261024`.

현재 실행 정본: [B6 진행 기록](../notes/b6_pilot_resume_20261020/PROGRESS.md). 이 파일 → [TODO](todo.md) → 정본 진행 기록 → [quarantine](quarantine.md) 순서로 읽는다. C2의 상세 정본은 [기존 handoff](../notes/RESTART_HANDOFF_20261012.md)와 [C2 기록](../notes/C2_REPLAY_PROGRESS_20261012.md)다. 이전 상태는 [10-20 이전 resume](resume_history_20261020.md)에 보존했다.

## 사용자 지시와 범위

이미 승인된 파일럿·체크포인트 검증 이관을 계속하고 검증 통과 후 후속 실행에 승인을 다시 묻지 않는다. 과학적 동일성·소유권·예산·100GiB 게이트는 유지한다. 구현 브랜치는 main에 병합하지 않는다. 모든 변경을 푸시하고 재시작 문서를 갱신하라는 기존 지시가 유효하다. 사용자는 `/graphify` 범위를 **전체**로 선택했다. Delta CPU1,000core-hours는 신청했고 크레딧 처리가 끝나면 알리기로 했다.

**10-21 최신 지시:** CPU 리소스 승인을 통지했고 실제 CPU 잡 검증까지 완료했다. 사용자는 ccloop으로 현재 모델을 완성하는 데 집중하라고 지시했다. 네 종(rice/Arabidopsis/soybean/sorghum)의 Helixer 우월성 목표는 사용자가 일시중지했으며 새 모델 설계·벤치마크 확장은 보류한다. 그 후속 평가 요구(BUSCO, BLAST mapping, OMArk, CDS/mRNA/exon/UTR)는 보존한다. 현재 B6/C2 학습·재개·WP5 검증과 기존 과학적 게이트를 우선하며 ccloop 기록은 [현재 모델 작업](../notes/ccloop_current_model_20261021/PROGRESS.md)에 연결한다.

## 현재 상태 — 2026-10-21 11:33 PDT (B6 실측; 그 외 항목은 10-20 확인)

- **C2 파일럿 완료:** 검증3369694/3370048 PASS → 본학습3379630,4099/4099, parent/batch/extern COMPLETED0:0. 최종은 `runs/c2_compile_history_validation/3370048/resumed/step_04099`; periodic latest4000은 정상. controller `ops/c2_in_place_198ce14_20261012` complete/revision22, 감시는 정상 종료했다. 재시작·재제출 금지. 원본200·진단256 보존. WP6 전체학습 완료를 뜻하지 않는다.
- **B6 증명3425703 PASS → 본학습3429921 Priority 대기:** 실제4GPU fresh0→410/snapshot400/new-process400→410의 모델·optimizer·scheduler·4rank RNG·compilehistory 동일성 검증 PASS. parent/batch/extern COMPLETED0:0, 실행3h22m26s. 검증된410(epoch0)을 in-place 활성화하고 구3345918→3345917을 순서대로 취소했다. 본학습3429921은4GPU/64CPU/48h/no-requeue로 자동 제출됐으며, 실측 시점에는 PENDING/Priority·elapsed0으로 아직 실행 전이다. 목표4099. 중복제출 금지. [최신 실측/검증 영수증](../notes/b6_pilot_resume_20261020/LIVE_STATUS_20261021.json).
- **B6 도구:** 구현 worktree `/tmp/b6-pilot-proof-20261020`, branch `b6-pilot-proof-20261020`,HEAD50a7fac. Proof e2bee04 독립검토/실제host3.6/NGC6contract+22proof PASS. Continuation2a48265/report50a7fac 독립검토와 실제NGC36/36 PASS. 새 immutable releases `ops/b6_history_proof_e2bee04_20261020`, `ops/b6_continuation_50a7fac_20261020`. Controller `ops/b6_in_place_50a7fac_20261020` watch PID1501642 정상(45초poll). 10-21 11:33PDT journal waiting_production/revision1291/error없음, production link3429921 한 개. [시작영수증](../notes/b6_pilot_resume_20261020/CONTROLLER_START.json).
- **아카이브3425279 완료:** 10-20 18:34:32 PDT, 1h59m31s, parent/batch/extern COMPLETED0:0. B5 epoch09–11 총42,370,570,227B(39.46GiB)를 HDD에 검증 이관하고 원본을 정리했다.12–14/latest/best는 보존했다. NVMe 실제 여유133.83GiB. 후속 복구 잡은 제출하지 않았다. [부모 검수](../notes/b6_pilot_resume_20261020/archive/PARENT_ACCEPTANCE.json).
- **Delta CPU 활성화·실제0GPU PASS:** 계정bilv-delta-cpu, 최초잔액1,000core-hours. 준비된1core/1GiB/10min metadata preflight **23104942**는cn103에서7초 실행 후 parent/batch/extern COMPLETED0:0. 실제AllocTRES cpu1/mem1G/node1, GPU없음; 공유NVMe/HDD 접근·작은helper해시 확인. accounts의후속정수표시는999이며 jobcharge표시는0.00SU(정밀차감량은 반올림으로 확정하지 않음). [안내/증거](../notes/delta_cpu_20261020/USAGE.md).
- **현재모델 ccloop:** 첫계획검토round1 수락. Claude Fable5.1 요청은300초timeout→규정된KimiK3 대체검토 성공(실제backend모델명은응답에서확인불가). 단일B6잡유지·WP5준비를진행하되 모델완료판정은아님. CPU scorer **23105376**도7초/0GPU/COMPLETED0:0; 고정gffcompare0.12.6의정확/변형intron-chain fixture 통과. [진행·검토](../notes/ccloop_current_model_20261021/PROGRESS.md). 11:58PDT B6계속Priority,watchrevision1321/error없음,NVMe116.54GiB/GPU계정1624hours.
- **B5:**3309786의 preflight 실패 원인인 C2 호스트 시험 dangling symlink만 제거·대상보존 확인.3309787–90 취소. 전체 preflight/재개 조건 미통과, 새 학습잡 없음.
- **Graphify 전체 완료:** 감지2,696파일(코드 분류1,688 + 문서·논문·이미지1,008) 처리.18,577노드/38,057관계/1,874군집. [HTML](../graphify-out/graph.html), [보고서](../graphify-out/GRAPH_REPORT.md), [JSON](../graphify-out/graph.json), [검증](../graphify-out/VERIFICATION.json). 브라우저 렌더링/CLI 질의/연결 대상 검증 PASS. Gemini 한도 초과 후 Codex host130묶음으로 처리했다. JSON748개도 구조 파싱으로 보완했다.2개 vendor C++ 부분 파싱·일부 파일 전체 단위 인용·원시 참조 진단은 보고서에 명시했다. 그래프는 생성 시점의 main 작업 폴더 스냅샷이며 이후 완료 기록은 다음 update 대상이다.

## 다음 실행

1. B6 본학습3429921의 실제 Slurm 상태와 단일 감시PID1501642/journal을 확인한다. 검증3425703과 구held잡 퇴역·410 활성화는 완료했으므로 반복하지 않는다. 기존 잡이 할당되면 실행 시 게이트를 확인하고4099까지 이어가며 epoch평가/final/DONE/정상 종료를 검증한다. 중복제출·중복감시 시작 금지.
2. 아카이브3425279와 DeltaCPU preflight23104942는 완료했으므로 반복하지 않는다. 이후 필요한CPU전용 검사·복사·평가에 bilv-delta-cpu/cpu를 사용하되 구체작업의 환경·입력·예산을 먼저 확인한다. ARM NGC학습환경은 x86 CPU에 그대로 옮기지 않는다.
3. Graphify 질의는 완성된 graph.json을 사용한다. 재구축 요청이 없으면 전체 추출을 다시 실행하지 않는다.10개 빈 의미 파일과2개 부분 파싱 코드는 manifest에 완료로 찍지 않았다. 캐시·원본 chunk·로컬 재현 스크립트는 graphify-out의 ignored 경로에 남아 있다.
4. 진행 기록/네 재시작 문서 갱신, main 운영 기록과 구현 브랜치를 별도로 커밋·푸시한다. main과 source/구현 브랜치를 병합하지 않는다.

SSH: local→pronghorn(wyim)→dtai(wcyim). DeltaCPU는 pronghorn의 ControlPath `/data/gpfs/home/wyim/.ssh/cm-delta-cpu`를 재사용한다. 큰 staging payload는 stdin으로 전달한다. 무거운 모델/실제입력 해시는 allocation 안에서만 실행한다. 소스는 `/work/nvme/bilv/wcyim/transgenic/repo_b6_198ce14`(SOURCE_COMMIT198ce14, snapshot4f12c97), 프로젝트22169/ddn_ssd 기준이다.

원격 보존: main 산출물 커밋9ffb8fd 및 구현 branch50a7fac 푸시·원격SHA 대조 완료. [영수증](../notes/b6_pilot_resume_20261020/GRAPH_PUSH_RECEIPT.json). 이후 체크리스트 정리 커밋 tip은 git log -1로 확인한다.
