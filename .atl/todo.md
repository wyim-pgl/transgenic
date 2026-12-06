# TODO — B6 파일럿 연속 실행 / Delta CPU / 전체 Graphify

- [x] 2026-12-05 Chr4 Epoch 2 재검증. EV 누락 1,260개 중 모든 valid 타일의 마지막 예측 좌표 밖 645개, 한 타일 안에 전부 들어간 경우 518개, 일부 겹침 94개, 병합 손실 3개. EV 공백에 DN 560개를 추가해 456개를 회수했다(2,868 → 3,324/4,128). CDS base Sn 72.5 → 82.8%, Sp 90.0 → 88.6%. [탐색적 평가, 누락 목록 및 재현 코드](https://github.com/wyim-pgl/transgenic/blob/08dd44f4e061cbc0600b62dab46374e68ea751b0/mydocs/working/chr4_ep2_recall.md)

## 2026-11-26 현재 체크리스트 (이 절이 현재 지시; 아래는 이전 기록. 2026-11-16 에 시작한 절)

- [x] 12-02 Stage I Step 2.5r V2 Hard Gate **8/8 ALL_PASSED** (`0` DeltaAI GPU-h, `pgl-gpu` `Step25BiPtrModelV2`, `step25v2_best_dev.pt` sha256 `516cf6d6…`): `STEP1_COHORT_180`에서 `ptr_p0_acc(0bp) = 0.4694` DN / `0.4841` EV (`with_chains 0.5552`), `bnd_role_f1_cal = 0.4111` / `0.4492`, `step25_denovo_v2s = 0.6288 / 0.4853 / 0.3917`, `step25_evidence_v2s = 0.6730 / 0.5414 / 0.4610` (무보정 `step25_evidence` `gffcompare cds_only` `67.21/50.74/52.81%` > Helixer), `empty_ctrl_fp = 0/12`, `after_mismatch_genes = 0`. ([STEP25_GATE_REPORT_20261202.md](../notes/b6_wp5_prep_20261022/STEP25_GATE_REPORT_20261202.md))
- [x] **12-04 Stage II Step 3 Epoch 1–2 (`DeltaAI ghx4` job `3714718`) COMPLETED (`1-02:05:30` = `104.37 GPU-h`, 잔여 `425 GPU-h`):** `STEP3_TRAINING_DONE upd=3976 best_score=1.2401` (`Epoch 1 sc=1.2078`, `Epoch 2 sc=1.2401 | DN fe1=0.8535 ptr0=0.6666 bnd_cal=0.5365 | EV fe1=0.8551 ptr0=0.6863 bnd_cal=0.5699`). `best_valid.pt` (`dad2f549…`) `pgl-gpu` 전송·검증 완료.
- [ ] **12-04 Stage II Step 3 Epoch 3–4 연장 학습 (`DeltaAI ghx4` job `3727029` PENDING Priority):** 저자 승인("계속 훈련해")으로 `runs/step3_biptr_v2_ep34_20261204/` (`--epochs 4 --resume auto`, `--time=1-12:00:00`, 예상 `~104.4 GPU-h`, 잔여 `~320 GPU-h` 보존) 제출 완료 → 완료 후 `best_valid.pt` 회수 및 Stage 4 재평가.
- [x] **12-05 `pgl-gpu` Step 3 Epoch 2 (`best_valid.pt`) Stage 1–3 전체 완료 (`STEP4_UNIFIED_PIPELINE_DONE`, `0` DeltaAI GPU-h):**
  - Stage 1 `5/5` 완료 → **`b2_tau0.85_poe1_lam0.05` 선정 (`obj=0.52837`)**; Stage 2 3종 완료: `cohort180` (`180/180`, EV `0.7025/0.6053/0.5383/0.2394/0.2521` — `bp/boundary/interval` Helixer 상회, `tx_exact/ic` 추격), `valid_clean_240` (`240/240`, EV `0.6850/0.6248/0.5576/0.2214/0.2581 > Helixer` 전 지표), `test_t1_clean_multitier_ev` (`102/102`, C0 EV: DN `0.7228/0.5429/0.4573`, EV `0.7058/0.5810/0.5340/0.3354/0.3013`, `gffcompare 70.59/53.90/57.20/29.49/22.30/26.60 > Helixer` 전체·`30k`·`61k`; 단 `129k` 단독은 `Helixer` 우위).
  - Stage 3 `A. thaliana Chr4` `604/604` (`37,694.2s`) 완료: DN `3,001` genes (`0.8054/0.7132/0.6234/0.2199/0.2362`, `BUSCO C:9.3% [216]`, `OMArk HOG S:10.60%/A:81.71% [P:11.66%]`), EV `3,045` genes (`0.8031/0.7566/0.6949/0.3248/0.3329`, `BUSCO C:10.3% [239]`, `OMArk HOG S:13.39%/A:84.53% [P:7.16%]`) vs Ref `4,128` (`BUSCO 16.6% [386]`, `OMArk HOG 15.47%/A:94.28%`) & Helixer `4,186` (`0.9566/0.8982/0.8613/0.6260/0.6220`, `BUSCO 16.5% [383]`, `OMArk HOG 17.31%/A:94.39%`). 실측 진단: `EV` 적중 정밀도는 `92.4%` (`Base Sp 90.0%`)이나 `61k` 타일 `max_end` 중앙값이 `38,303 bp`(DN `43,113`)에서 조기 정지 + `dead_end 20/24`타일로 `Ref` 유전자 `69.5% (2,868/4,128)`만 포괄.
  - (`12-04` 완료) `pronghorn` job **`6337144` COMPLETED (`24:12`)** C0 EV 추출 + SHA-256 일치 `pgl-gpu` 이관·검증 완료(`512` chain slots 일관) + `ALL_STEP4_UNIT_TESTS_PASSED`.
- [x] **12-05 후속 검증·개선 규율 — 사전 분리·CPU 감사 완료 (`pronghorn 6337813` & `pgl-gpu` CPU, `0` DeltaAI GPU-h):** `Chr4` `reconcile` 비병목 확인(`0.8031→0.8039`) 및 조기 종료(`726/1,267`)·`cohort180 'u'`(`31/59` 근거 유)·`valid240 129k Q4`(`0.849`) 감사 완료; 비오염 `dev_multitier_t1clean_ev`(`102`), `dev_multitier_t1clean_rc_ev`(`102`), `holdout_multitier_t1clean_fresh_ev`(`102`) C0 추출·무겹침·SHA-256 사전 등록([CLEAN_DEV_HOLDOUT_PREREG_20261205.md](../notes/b6_wp5_prep_20261022/CLEAN_DEV_HOLDOUT_PREREG_20261205.md)).
- [x] **12-06 `wg_recall_fix_20261205` `Chr1` + `Chr4` 전장(`DN`) 결과 확인 및 로컬 반영:** `C4_B2` `0.8054 → 0.8440` (`Sn 0.831/Sp 0.893`, `Missed loci 1,234 → 841`), `C4_D2` `0.8636` (`Sn 0.8674/Sp 0.8906`, `Missed loci 669`, `3,619` genes).
- [ ] **12-06 `dev_rc_seggate_20261205` 실행 & 게이트 평가 (`pgl-gpu PID 3649847` 실행 중):** (1) Phase 1 (`Helixer dev` + `cohort180 seg_logits` + `dev_fwd` + `dev_rc` + `dev_fwd_b2_eos05` + `analyze_dev_rc_seggate.py`) 완료 → (2) `holdout_multitier_t1clean_fresh`에서 통과 규칙 단일 평가 → (3) `eval_chr4_ev_b2.py` (`Chr4 EV B2`) 실행 → (4) `DeltaAI 3727029`(`Ep3-4`) 완료 후 단일 변수 모델 게이트 집행.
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
- [ ] 저자 결정: `merged/b6_v1` (732 GiB, DeltaAI HDD에 같은 해시 사본) 유지/이관.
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
- [ ] ISSUE T1 평가/차기 코퍼스 게이트 반영: 전체 valid/test 또는 논문(NBT 등) 벤치마크 채점 시 경계 돌출 타일 제외 또는 `gene_split in ('valid','test')` 유전자만 채점(차기 코퍼스는 양방향 마스킹 적용; 저자 결정). → ISSUE T1
- [x] 에포크 21–22 구간 설계: STOP 45094 는 에포크 경계가 아님(별도 설계 필요). → ISSUE T2
- [x] (12-02 Step 2 / Step 2.5r V2 / Step 3 기록 `main` 커밋·푸시 완료) 저자가 요청하면 notes/.atl 커밋.


정본: [resume](resume.md), [B6 진행 기록](../notes/b6_pilot_resume_20261020/PROGRESS.md). 기존 승인 범위의 다음 실행 가능한 항목을 추가 승인 없이 이어간다. 과학적·소유권·자원 게이트는 유지한다. 과거 상세 완료 체크리스트는 [10-20 기록](todo_history_20261020.md)에 보존했다.

- [x] B6 3459748 replay equal:true (10-27, ≤5 GPU-h validation); C2 submitted 3469437 (pending). Next: C2 replay → monitor both to 8,199 → probes.
- [x] Storage: nvme quota raised to 1000G (10-26); guard PASS (projected 567.9 GiB); pilot archive move shelved (script revised after Codex r8 REJECT, unreviewed). Run ops/storage_guard_20261026 guard before C2/retry/Stage-2 links.
- [ ] **10-25 A2 Stage 1 (승인: 200 GPU-h 상한)**: ✅ bridge a4b37ca Codex APPROVE(8차) · ✅ nvme 이관(23202166, 여유≈170GB) · ✅ probe wrapper a103abe APPROVE · ✅ snapshot `repo_b6_a2_a4b37ca` 스테이징·사전검사 · ✅ **B6 제출 DeltaAI 3459748**(25 h, STOP 8199, 예상 시작 10-31) → B6 `BRIDGE_REPLAY.json` equal:true 확인 → C2 제출(같은 명령, ARM=C2) → epoch 3/4 probe+decode endpoint(wrapper a103abe, txnum-v1 주, frozen 병기) → 저자 보고. 재시도는 남은 GPU-h/4로 --time 축소. 사용 GPU-h 0.016. [기록](../notes/b6_wp5_prep_20261022/PROGRESS.md), [스테이징](../notes/b6_wp5_prep_20261022/STAGING_A2_a4b37ca_20261026.md)
- [ ] 10-25 amendment 초안 Codex 재리뷰 → 저자에게 최종본 제시. txnum-v1 채점 채택: Codex가 위임받아 채택(규칙 3.5). 과거 frozen grammar 디코드 영향 감사.
- [ ] **10-21 우선순위: ccloop으로 현재 B6/C2 모델 학습·검증 완성.** 현재 모델의 미완료 단계만 교차 검토하고 다음 실행 가능한 작업을 수행한다. 네 종 Helixer 확장 목표는 사용자 일시중지이며 BUSCO/BLAST/OMArk/CDS/mRNA/exon/UTR 요구는 보존한다. [ccloop 진행 기록](../notes/ccloop_current_model_20261021/PROGRESS.md).
- [x] 현재모델ccloop 첫계획교차검토: Claude300초timeout 후Kimi대체검토 수락. 실제모델완료/게이트통과로해석하지않음.
- [x] DeltaCPU scorer23105376: 고정gffcompare0.12.6 바이너리SHA결속·실제x86/0GPU synthetic chain fixture PASS,7초/COMPLETED0:0. 공유C2final4099meta재확인.
- [x] **10-22 WP5 준비 1·2번 완료**(`b6-wp5-prep-20261022` 87b8f33, Codex APPROVE, 72 passed; [기록](../notes/b6_wp5_prep_20261022/PROGRESS.md)). - [x] 저자 결정 8개 반영(WP5_AUTHOR_DECISIONS_20261022.json). - [x] ID 대응표 추출 6209305·고정 edb9bb6(Codex APPROVE). - [ ] C5 명세 검토 - [ ] C2 pilot 예측(GPU, 비용 추정 후 승인) - [ ] 채점용 A-ONT1/A-CCS23 pilot 정렬 - [ ] B6 최종(3429921) (원래 항목:(B6 최종 전 GPU 없이). writer 위임: worktree `/tmp/b6-wp5-prep`, 브랜치 `b6-wp5-prep-20261022`(from 198ce14). (1) 300 pilot 유전자좌 입력·채점 목록 `notes/b6_wp5_prep_20261022/WP5_INPUT_SCORE_MANIFEST.json`(fail-closed, 입력/채점 소인 검사, C2 final·B6/C5 자리표시, WP2c 산출물), (2) `revision/scripts/b6/wp5_evaluate.py`(GFFCompare 개수 → pooled F1, paired locus bootstrap, G1/G2 판정, 합성 300 유전자좌 시험). 동결 문서에 없는 규칙은 기본값 없이 필수 인자로 두고 사용자 결정. 다음: Codex 리뷰.
- [ ] WP5 readiness: 고정300loci/pairedbootstrap/G1/G2와C2/B6fixed-step·C5·입력/스코어링분리·실행환경을결속한다. 기존MVP50전용평가기그대로사용금지. B6final4099미생성; 준비근거와부족한연결을현재모델진행기록에남긴다.

- [x] C2 컴파일 이력 복구198ce14, 실제4GPU3369694/3370048 정확일치 PASS, 본학습3379630의4099/final/epoch평가/DONE/accounting/controller complete 확인. 원본200·진단256 보존.
- [x] B5 preflight 실패3309786의 시험용 dangling symlink 원인 재현·정확한 소유 링크만 정리. 후속3309787–90 취소 확인.
- [ ] B5 전체 preflight·checkpoint/재개 조건 미통과. 새로운 B5 잡은 아직 제출하지 않는다.
- [x] B6 Task1 fresh0→410/snapshot400/newprocess400→410 evidence-on 증명도구 e2bee04. 같은 빈 상태 falseREADY 결함 수정·독립검토 PASS, 실제host3.6·NGC6contract+22proof PASS.
- [x] Task2 fixed B5epoch09–11 archive 설정·독립검토·nativefixture·3425279 제출. epoch09 verified/removed 영수증 및 protected12–14/latest/best 보존 확인. NVMe107.5GiB 실측으로100GiB 및 독립copy-peak 게이트 충족.
- [x] Task2 epoch09–11 전체 검증 이관/원본 정리 완료.3425279 COMPLETED0:0,1h59m31s,39.46GiB. protected12–14/latest/best 보존, NVMe133.83GiB. 추가 복구 잡 없음.
- [x] Task3 immutable proof release/staging/actualCPUchecks/소스·환경·liveidentity·storage 확인, 새4GPU 증명 **3425703** 제출.
- [x] Task3 실제 B6 GPU 증명3425703의 READY/비교 passed=true·모델/optimizer/scheduler/4rank RNG/compilehistory 정확일치·parent/batch/extern COMPLETED0:0 확인(3h22m26s). 10-21 11:33PDT [실측](../notes/b6_pilot_resume_20261020/LIVE_STATUS_20261021.json). C2 증명으로 대체하지 않았다.
- [x] Task4 독립 B6 controller/producer 구현8b13234 및 취소경쟁 수정2a48265, report50a7fac. 독립검토 PASS; 실제host3.6와NGC36/36 PASS. production release staging 완료.
- [x] Task4 실제proof3425703·소스/이미지/receipt/heldidentity에 결속된 설정 독립검토/native검사 PASS→init/watch PID1501642,waiting_validation,error없음.
- [x] Task4 B6 증명통과 후 구held3345918→3345917 취소·검증된410 in-place 활성화·본학습 **3429921** 자동 제출. Controller waiting_production/error없음.
- [ ] Task4 본학습3429921 accepted410→4099·평가/final/DONE/정상종료 확인. 10-21 11:33PDT 현재 PENDING/Priority·elapsed0으로 본학습은 아직 실행 전. 단일 감시 정상이며 중복제출하지 않는다.
- [x] Delta CPU 공식 사용법·cpu1core/1G/10min 읽기 전용preflight 준비. 로그인·공유NVMe/HDD 양방향R/W·파일정리·Python3.9 stdlibfixture1PASS 확인.
- [x] Delta CPU 사용자 승인통지→bilv-delta-cpu/1,000core-hours 실측→test-only PASS→실제preflight23104942 COMPLETED0:0/7초/1CPU/0GPU. 공유경로와helper해시 PASS. 이후 필요한CPU작업에사용가능; 완료아카이브중복실행없음.
- [x] `/graphify` 대규모 경고 후 사용자 **전체** 선택, 감지2,696파일. 코드1,688개AST 추출 완료.
- [x] Graphify 문서/논문/이미지1,008개130묶음 전체 읽기·SHA/범위 검증 완료. Gemini429 이후 Codex host 분석. 사용량 카운터가 제공되지 않아 실제 토큰 비용은 unknown으로 기록.
- [x] Graphify JSON748개 보완(733 구조 파싱+15 상세 fallback),2vendor C++ 부분 파싱 경고 기록.18,577노드/38,057관계/1,874군집. 잘못된 Markdown 링크·다중 관계 손실 수정과 독립검토 PASS, 브라우저/CLI/최종 연결 대상 검증 PASS. HTML/JSON/report/benchmark/manifest/cost 기록 완료.
- [x] B6 운영 기록 main a777258 및 구현 branch50a7fac 별도 atomic push·원격SHA 대조 완료. 구현은 main에 병합하지 않음.
- [x] Graphify 최종 산출물·아카이브 완료/최신 상태 main9ffb8fd 커밋·푸시·원격SHA 일치 확인. GRAPH_PUSH_RECEIPT.json에 기록. 후속 기록 정리 tip은 git log -1로 확인한다.
