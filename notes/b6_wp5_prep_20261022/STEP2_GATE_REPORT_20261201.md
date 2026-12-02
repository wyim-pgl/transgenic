# Step 2 디코더 1-bp 좌표 정밀도 게이트 보고서 (Gate 2A + Gate 2B + `N = 180` 전향 평가, 0 DeltaAI GPU-h)

- **작성일:** 2026-12-02 (PST; Gate 2 실험 수행 2026-12-01 ~ 12-02)
- **기저 체크포인트 및 조건:** B6 `epoch_22` (update `45,094`, model SHA-256 `da780969ff736726380a4bb51cb9d0d30987a76bcc39e09d069116f6034da630`) 위에 **순수 de novo 모드(`evidence_tracks = 0`, `chains` 미사용)**로 Step 2 좌표 정밀도 모듈을 결합해 학습·평가
- **DeltaAI GPU-h 사용량:** **`0` GPU-h** (`530` GPU-h 잔액 전액 미사용; 데이터셋 추출은 `pronghorn` CPU `cpu-s1-pgl-0`, 단위 테스트 · Gate 2A 4-arm ablation · Gate 2B 학습 · Cohort 180 추론/`v2s`/phase 재계산/`gffcompare v0.12.6`/2,000× paired bootstrap은 모두 `pgl-gpu` 단일 RTX 4090 24 GB에서 수행)
- **출처 아티팩트 (모든 수치 직접 관측 기반):**
  - [step2_data_manifest.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/step2_data_manifest.json)
  - [gate2a_ablation_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/gate2a_ablation_summary.json)
  - [gate2b_train_history.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/gate2b_train_history.json)
  - [step2_tf_digits_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/step2_tf_digits_180_summary.json)
  - [step2_score_180_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/step2_score_180_summary.json)
  - 스크립트: [build_step2_datasets.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/build_step2_datasets.py), [run_build_step2_datasets.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/run_build_step2_datasets.sh), [step2_coord_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/step2_coord_model.py), [test_step2_coord_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/test_step2_coord_model.py), [run_gate2a_ablation.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/run_gate2a_ablation.py), [run_gate2b_train.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/run_gate2b_train.py), [eval_step2_180.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/eval_step2_180.py)
  - 비교 기준 보고서: [STEP1_BENCHMARK_REPORT_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md), [REVIEW_AND_ROADMAP_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/REVIEW_AND_ROADMAP_20261201.md)

---

## 1. Executive Summary & 핵심 판정

1. **Gate 2A 4-arm ablation에서 `A2_explicit_1bp_ptr_poe`가 유일하게 1-bp 좌표 디코딩 병목을 돌파:**
   - 동일 소규모 코퍼스(`train_gate2a_72`, `dev_valid_48`, `empty_ctrl_12`)에서 4개 구조를 비교한 결과, 연속학습 대조군(`A0_ctrl_cont`), cross-attention 6-bp 감독(`A1_pe_skip_ptr_attn`), mixed-radix 표현(`A3_mixed_radix_bin_offset`)은 `dev_valid_48`에서 무보정 `raw boundary_f1`이 모두 `0.0000 ~ 0.0278`에 정체했다.
   - 반면 **`A2_explicit_1bp_ptr_poe`**는 `dev_valid_48` `novel_fe1`을 **`0.1178 → 0.6848`**, 무보정 생성 `raw boundary_f1`을 **`0.2702@200` (`interval_f1 0.1638`)**, `dist_median`을 **`0.0 bp@300`**으로 끌어올리며 `empty_ctrl_fp = 0/12`를 유지했다(최대 VRAM `9.72 GB`).
2. **Gate 2A Run 1 진단에서 도출한 4대 구조적 결함 수정 후 Gate 2B(`2,400`창, `240` joint updates) 안정화:**
   - (1) `TOK_BOS`/`TOK_GENE`에서 첫 좌표 접두사 파싱 누락 수정, (2) `Explicit1bpPointerHead` 내 `bnd_logits_b.detach()` + `1.0 * loss_bnd`로 30,721-way 포인터 역전파에 의한 경계 역할 붕괴(`bnd_role_f1: 0.000 → 0.266@240`) 해소, (3) 비스케일 `pe_raw`를 포인터 키(`k_bin`)에 직접 입력, (4) `plen`별 `beta_poe[6]` + 질량 보존 `fuse_poe_logits` + 보수적 Phase-2 unfreezing 적용.
   - 결과(`gate2b_train_history.json`, `2,224.0s` = 약 37.1분, peak VRAM `7.65 GB`): `best@240`에서 `dev_valid_48` `novel_fe1 = 0.7748`, `bnd_role_f1 = 0.2663`, `gen_dev12` **`9 non-empty-valid / 3 empty / 0 invalid`** (Gate 2A `6/24` invalid에서 **`0/12`**로 해소), `raw boundary_f1 = 0.5419`, `raw interval_f1 = 0.3846`, `dist_median = 0 bp`, `empty_ctrl_fp = 0/12` 달성.
3. **독립 `T1`-clean `STEP1_COHORT_180` (`N = 180`) 순수 `de novo` 전향 평가 — 성공과 잔존 한계:**
   - **결정적 성공 (디코더 1-bp 병목 자체 해소):**
     - Teacher-forced `novel_fe1` (`n = 2,623`, `all_180`): **`0.1304 → 0.7793`**, `{0,9}` 예측 편향 **`0.5673 → 0.1971`**.
     - 무보정 생성(`step2_denovo` vs `b6_denovo` on `all_180`): `0-bp` 정확 경계 비율 **`3.05% → 56.49%`** (`v2s`: `60.70%`), `dist_median` **`11 bp → 0 bp`**, `boundary_f1` **`0.0231 → 0.3712`** (`Δ = +0.3481`, 95% CI `[+0.2872, +0.4090]`), `interval_f1` **`0.0000 → 0.2477`** (`Δ = +0.2476`, CI `[+0.1977, +0.2983]`), `cds_tx_exact` `0.0000 → 0.0327` (`7/156/272`), `intron_chain_exact` `0.0000 → 0.0714` (`11/102/206`).
     - unmasked FASTA-exact 부분집합(`exact_fasta_92`)에서는 `step2_denovo_v2s`의 `boundary_f1`(**`0.3852`**)과 `interval_f1`(**`0.2834`**)이 `b6_denovo_v2s` (`0.3667` / `0.2720`, `med = 3.0 bp`)를 포인트 추정치에서 상회했다.
     - `empty_ctrl_fp = 0/12`, `v2s` 후 `phase_fix`는 CDS phase 불일치 `86 → 0`건(`100%`) 해소.
   - **Helixer 대비 여전히 부족한 지점과 정확한 원인 (과장 없이 기술):**
     - `all_180`에서 `step2_denovo_v2s`는 여전히 **Helixer에 크게 뒤진다**: `boundary_f1` `0.3991` vs `0.4930`, `interval_f1` `0.2894` vs `0.4711` (`Δ = -0.1798`, CI `[-0.2764, -0.0858]`), `cds_tx_exact` `0.0841` (`18/156/272`) vs `0.3177` (`61/112/272`), `intron_chain_exact` `0.0974` (`15/102/206`) vs `0.3254` (`48/89/206`).
     - 또한 **`b6_denovo_v2s`** 대비 `step2_denovo_v2s`는 유전자/베이스 재현율 하락(`cds_bp_recall` `0.5678 → 0.4969`, `empty = 48` + `invalid = 12` vs `b6_denovo` `43` + `4`)으로 `cds_bp_f1` `0.5891` vs `0.6192` (`Δ = -0.0307`, NS)를 기록했다.
     - **원인:** (1) `2,400`창(전체 코퍼스 `196,774`창의 약 **`1.2%`**)에서 단 `240` joint updates만 학습해 **`ptr_p0_acc(0 / ±50)`이 `0.250 / 0.363`** 수준에 머물고 `24.8%`의 경계가 `>50 bp` 오차를 보임, (2) `invalid = 12`창 중 **`9`건**이 Alt-UTR(`five_prime_UTR*` / `three_prime_UTR*`) 중복 feature content에 의한 `txnum normalisation refused`로 발생(`dedup_rescued = 0`), (3) 이번 Gate 2는 **순수 de novo 전용**이어서 Evidence-ON 경로를 결합하지 않았다(`b6_evidence_v2s` 대비 `-0.068..-0.090`).

---

## 2. 데이터셋 · 아키텍처 · 단위 테스트 검증

### 2.1 Gate 2 데이터셋 구성 (`step2_data_manifest.json`)
`build_step2_datasets.py`가 `pronghorn` `corpus/b5_full_b6_v1.db`에서 `ISSUE T1` 기준(`split='valid'`은 전 구간 `T1`-clean, `split='train'`은 `b5_full_b6_v1.db` train split에서 `30,720`-nt forward 창 추출)으로 구축:

| 데이터셋 | 창 수 (`n`) | Coding / Empty | 구성 및 용도 | 파일 크기 / SHA-256 |
|---|---:|---:|---|---|
| **`dev_valid_48`** | `48` | `48 / 0` | `T1`-clean valid (`STEP1_COHORT_180` 및 `COHORT_E12`와 비중첩), 7종(`Gmax 10, Ppatens 10, Ptrichocarpa 10, Vvinifera 10, Sbicolor 6, Osativa 1, Sitalica 1`) | `1,501,395` B / `4e980afb...` |
| **`train_gate2a_72`** | `72` | `64 / 8` | 9종 균등(종별 8창; `Athaliana 8/0`, 나머지 8종 각 `7/1`), Gate 2A 4-arm ablation용 | `2,253,557` B / `66cde169...` |
| **`train_gate2b_2400`** | `2,400` | `2,160 / 240` | 9종 균형(`Athaliana 209`, `Bdistachyon 273`, 나머지 7종 각 `274`), Gate 2B 단기 학습용 (`196,774`의 약 `1.2%`) | `75,286,001` B / `f139c819...` |

### 2.2 Step 2 모델 설계 (`step2_coord_model.py`) 및 단위 테스트 (`test_step2_coord_model.py`)
`D1 + D2` 진단 결론("인코더 `downsample_states`에 1-bp 염기/경계 오프셋 정보가 보존되어 있으나 디코더가 이를 읽지 못함")에 따라 4개 비교군을 단일 래퍼 `Step2CoordModel`로 구현:
- **`A0_ctrl_cont`:** 추가 모듈 없이 동일 하이퍼파라미터/순서로 연속 학습하는 대조군.
- **`A1_pe_skip_ptr_attn`:** `BinDecimalPE` + `OneBpBoundaryAdapter`(1-bp conv + per-offset 6-bp skip + dense `N_ROLES=11` 경계 역할 예측 `loss_bnd`) + 디코더 상위 4개 cross-attention 층(heads 0,1)에 6-bp bin 인덱스 `j* = p* // 6` 직접 감독(`0.5 * loss_bnd + 0.5 * loss_ptr`, `layerdrop = 0.0`).
- **`A2_explicit_1bp_ptr_poe`:** `BinDecimalPE` + `OneBpBoundaryAdapter` + **`Explicit1bpPointerHead`** (`[M, L+1]` 1-bp 포인터 로짓 = 6-bp `k_bin` + 1-bp `k_fine` + `0.25 * log_softmax(bnd_logits_b.detach())`) + **`PrefixMarginalizer`**(십진 접두사 $\pi$에 대해 $p \in [0, 30720]$ 전수 합산으로 다음 자리 `0..9` 및 `stop` 로그확률 계산) + **`fuse_poe_logits`**(digit mass를 보존하는 per-`plen` softplus 가중 Product-of-Experts 결합) + `loss_gsf + 1.0 * loss_bnd + 1.0 * loss_ptr`.
- **`A3_mixed_radix_bin_offset`:** 십진 좌표 대신 `(p // 6, p % 6)` mixed-radix 표기로 변환 + `LocalBinGather`(예측 시점의 bin $j$ 주변 3-bin + 6-offset 1-bp 특징 주입).

- **단위 테스트 결과 (`pgl-gpu`, [test_step2_coord_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/test_step2_coord_model.py)):** `ALL_STEP2_UNIT_TESTS_PASSED` 직접 확인:
  1. `PrefixMarginalizer` vs brute-force 합산 및 chain-rule telescoping (`max err < 1e-4`),
  2. `encode_gsf_mixed_radix` / `decode_gsf_mixed_radix` 왕복 변환 및 `extract_coord_targets` 정확성,
  3. Zero-gate parity (`max_diff = 0.00e+00`) for `A1`, `A2`, `A3` vs 원 `epoch_22`,
  4. `generate_beam2` KV-cached vs uncached 완전 일치,
  5. `TOK_BOS`/`TOK_GENE` 첫 좌표 접두사 파싱,
  6. `layerdrop=0.0` 상태에서 10-step train-mode 안정성.

---

## 3. Gate 2A 4-Arm Ablation 결과 (`gate2a_ablation_summary.json`)

동일 `train_gate2a_72` 학습 → `dev_valid_48` teacher-forced 평가 + `dev24` + `empty_ctrl_12` beam-2 디코딩(`eval_180`과 별개, peak VRAM `9.72 ~ 14.36 GB`):

| Arm | Peak VRAM | Best Upd | `dev_valid_48` `novel_fe1` (`0 → best → 300`) | `dev_valid_48` `gsf_loss` (`0 → 300`) | `dev24` `raw boundary_f1` (`best / 300`) | `dev24` `raw interval_f1` (`best / 300`) | `dev24` `dist_med` (`best / 300`) | `dev24` `invalid` (`best / 300`) | `empty_ctrl_fp` (`300`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`A0_ctrl_cont`** | `14.36` GB | `100` | `0.1536 → 0.1363 → 0.1155` | `0.525 → 0.956` | `0.0278 / 0.0105` | `0.0000 / 0.0000` | `18 / 19` | `0 / 1` | `0/12` |
| **`A1_pe_skip_ptr_attn`** | `10.10` GB | `50` | `0.1536 → 0.1513 → 0.1363` | `0.525 → 0.619` | `0.0143 / 0.0220` | `0.0000 / 0.0000` | `22 / 39.5` | `0 / 0` | `1/12` |
| **`A2_explicit_1bp_ptr_poe`** | **`9.72`** GB | `200` | `0.1178 →` **`0.6848`** `→` **`0.6848`** | `0.531 → 0.698` | **`0.2702 / 0.2604`** | **`0.1638 / 0.1748`** | `23.0 /` **`0.0`** | `6 / 8` | **`0/12`** |
| **`A3_mixed_radix_bin_offset`** | `10.86` GB | `200` | `0.1178 → 0.6501* → 0.6547*` | `0.954 → 0.695` | `0.0000 / 0.0031` | `0.0000 / 0.0000` | `3986 / 2667` | `0 / 0` | `1/12` |

*\*`A3`의 `novel_fe1`은 mod-6 오프셋(`0..5`) 정확도이며, 상위 bin 자릿수 정확도는 `novel_fe2=0.1236`, `novel_fe3=0.2540`에 그쳐 `raw` 생성이 사실상 붕괴(`dist_med > 2,600 bp`)했다.*

- **Gate 2A 핵심 해석:**
  - `A0`는 `train` `novel_fe1`을 `0.5845`까지 암기했으나 `dev`에서는 `0.1155`로 오히려 하락하고 `gsf_loss`가 `0.525 → 0.956`으로 과적합했다.
  - `A1`은 cross-attention head가 `train` bin `p0`(`0.379`)를 일부 맞혔으나 `dev` `attn_bin_p0(0)`은 `0.057`에 그쳤고 `raw boundary_f1`은 `0.0220`으로 변화가 없었다.
  - **`A2`만이 유일하게 `dev` `novel_fe1`을 `0.6848`로, `raw boundary_f1`을 `0.2702`로, `dist_median`을 `0.0 bp`로 도약시켰다.** 다만 Gate 2A에서는 `A2`의 `bnd_role_f1 = 0.000`이었고 `dev24`에서 `invalid = 6/24` (`@200`), `8/24` (`@300`)가 발생해 원인 수정 후 Gate 2B로 넘어갔다.

---

## 4. Gate 2A Run 1 (`task-799`) 진단 기반 4대 외과적 수정 & Gate 2B 학습

### 4.1 Gate 2B 전 적용된 4대 구조/학습 수정 ([step2_coord_model.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/step2_coord_model.py), [run_gate2b_train.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/step2_gate_20261201/scripts/run_gate2b_train.py))
1. **`parse_coord_prefixes_batch` 첫 좌표 누락 수정:** `TOK_BOS`/`TOK_GENE` 토큰 직후에도 `in_num = True` (`active=True, plen=0, pval=0`)가 켜지도록 수정해 모든 유전자의 첫 좌표가 PoE 및 `loss_ptr`을 받도록 복원.
2. **`bnd_logits_b.detach()` + `1.0 * loss_bnd`:** `Explicit1bpPointerHead.score_batch_item`에서 `bnd_logits_b.detach()`를 사용해 `30,721`-way `loss_ptr` 역전파가 `bnd_logits`를 클래스 `0`(non-boundary)으로 붕괴시키던 현상을 제거 → **`bnd_role_f1: 0.000 → 0.266@240` (Cohort 180 `0.2728`)** 회복.
3. **비스케일 `pe_raw` 직접 전달:** `ptr_head.precompute_keys(m_enriched + pe_raw, f_1bp)`로 `k_bin`이 update 1부터 비에일리어싱(unaliased) 위치 인코딩을 온전히 받되 디코더 cross-attention 경로는 zero-gate로 점진 적응하도록 분리.
4. **Per-`plen` `beta_poe[6]` + 질량 보존 `fuse_poe_logits` + 보수적 Phase-2 unfreezing:** `w_poe = softplus(beta_poe)`를 `[0.15, 0.35, 0.75, 1.0, 1.0, 1.0]`으로 초기화하고 digit 확률 총합을 보존하는 PoE 결합을 적용했으며, Phase 1 (`120` updates, Step 2 모듈만 `6e-4`) 후 Phase 2 (`240` updates)에서 `Hyena 11` (`1.5e-6`), `downsample + decoder 10..11 + lm_head` (`3e-6`), Step 2 모듈(`3e-4`)만 보수적으로 해제 + `decoder.gradient_checkpointing_enable()` 적용.

### 4.2 Gate 2B 학습 추이 (`gate2b_train_history.json`, `train_gate2b_2400`)
- **총 실행:** `360` updates (`120` warmup + `240` joint, `grad_accum=16`), `2,224.0s` (약 37.1분), **peak VRAM `7.65 GB`**, 선정 체크포인트 **`best@240`** (`score = 0.9907`).

| Update | Phase | `dev48` `gsf_loss` | `dev48` `novel_fe1` | `dev48` `novel_fe2` | `dev48` `bnd_role_f1` | `dev48` `ptr_p0_acc` (`0 / ±10 / ±50`) | `dev12` Status (`nev/emp/inv`) | `empty_fp` | `dev12` raw `bp_f1 / bf1 / iv_f1` (`med`) | `dev12` v2s `bf1 / iv_f1` |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `0` | init | `0.5287` | `0.1085` | `0.3441` | `0.0001` | `0.000 / 0.001 / 0.012` | — | — | — | — |
| `120` | warmup | `0.4135` | `0.7275` | `0.6085` | `0.0000` | `0.164 / 0.185 / 0.261` | `7 / 3 / 2` | `0/12` | `0.5757 / 0.3761 / 0.2143` (`0`) | `0.4478 / 0.3214` |
| `180` | joint | `0.4016` | `0.7714` | `0.6328` | `0.1577` | `0.230 / 0.245 / 0.337` | `8 / 3 / 1` | `0/12` | `0.5785 / 0.4146 / 0.2909` (`0`) | `0.4451 / 0.3515` |
| **`240`** | **joint (best)** | `0.3884` | `0.7748` | `0.6386` | **`0.2663`** | `0.239 / 0.255 / 0.338` | **`9 / 3 / 0`** | **`0/12`** | **`0.6654 / 0.5419 / 0.3846` (`0`)** | **`0.5806 / 0.4615`** |
| `300` | joint | `0.3837` | `0.7887` | `0.6478` | `0.2585` | `0.256 / 0.268 / 0.350` | `8 / 3 / 1` | `0/12` | `0.6362 / 0.4646 / 0.3221` (`0`) | `0.5320 / 0.4027` |
| `360` | joint | **`0.3805`** | `0.7875` | **`0.6570`** | `0.2273` | **`0.277 / 0.291 / 0.367`** | `8 / 3 / 1` | `0/12` | `0.6109 / 0.4842 / 0.3636` (`0`) | `0.5123 / 0.4196` |

- `dev12` 기준 `invalid`가 Gate 2A `6/24` → Gate 2B `best@240` **`0/12`**로 해소되었고, `raw boundary_f1`이 `0.5419`까지 상승했으며 `ptr_p0_acc`는 `360` update까지 계속 단조 상승(`0.239 → 0.277`) 중이었다.

---

## 5. 독립 `STEP1_COHORT_180` (`N = 180`) 전향 평가 결과 (순수 `de novo`)

### 5.1 Teacher-Forced 자리별 정확도 & 포인터 정밀도 (`step2_tf_digits_180_summary.json`)

| Subset | `n_coding` | `n_novel` | `gsf_loss` | `nondigit_acc` | `novel_fe1` | `novel_fe2` | `novel_fe3` | `copy_fe1` | `{0,9}` bias | `bnd_role_f1` | `ptr_p0_acc` (`0 / ±1 / ±3 / ±10 / ±50`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`all_180`** (Step 2) | `180` | `2,623` | `0.4408` | `0.9085` | **`0.7793`** | **`0.6355`** | `0.6927` | `0.9913` | **`0.1971`** | `0.2728` | `0.2503 / 0.2516 / 0.2553 / 0.2722 / 0.3628` |
| *(비교: Step 1 `b6_denovo`)* | `180` | `2,623` | — | `0.9172` | *`0.1304`* | *`0.3477`* | *`0.6851`* | *`0.9931`* | *`0.5673`* | — | — |
| **`exact_fasta_92`** | `92` | `1,172` | `0.4968` | `0.9029` | **`0.7551`** | `0.5691` | `0.6630` | `0.9965` | `0.2022` | `0.2281` | `0.2270 / 0.2276 / 0.2318 / 0.2503 / 0.3459` |
| **`tier2_masked_88`** | `88` | `1,451` | `0.3823` | `0.9133` | **`0.7988`** | `0.6892` | `0.7167` | `0.9864` | `0.1930` | `0.3042` | `0.2698 / 0.2715 / 0.2749 / 0.2904 / 0.3769` |
| `with_chains` (참고 층) | `29` | `569` | `0.3777` | `0.9143` | `0.8260` | `0.6837` | `0.7083` | `0.9901` | `0.1705` | `0.3184` | `0.2776 / 0.2776 / 0.2776 / 0.2910 / 0.3836` |
| `tracks_only` (참고 층) | `62` | `859` | `0.4679` | `0.9140` | `0.7835` | `0.6368` | `0.7043` | `1.0000` | `0.2061` | `0.2697` | `0.2339 / 0.2339 / 0.2388 / 0.2583 / 0.3489` |
| `no_evidence` (참고 층) | `89` | `1,195` | `0.4425` | `0.9025` | `0.7540` | `0.6117` | `0.6770` | `0.9871` | `0.2033` | `0.2527` | `0.2493 / 0.2520 / 0.2566 / 0.2733 / 0.3630` |

<details>
<summary>종별 Teacher-Forced 지표 (all_180, N = 180)</summary>

| 종 (`n_coding`) | `n_novel` | `novel_fe1` | `novel_fe2` | `{0,9}` bias | `bnd_role_f1` | `ptr_p0_acc(0)` | `ptr_p0_acc(±50)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Athaliana` (`7`) | `36` | `0.5278` | `0.3889` | `0.2222` | `0.0153` | `0.0750` | `0.2750` |
| `Bdistachyon` (`20`) | `285` | `0.8175` | `0.6807` | `0.2316` | `0.2529` | `0.2515` | `0.3743` |
| `Gmax` (`31`) | `487` | `0.7762` | `0.6715` | `0.2012` | `0.2738` | `0.2769` | `0.3713` |
| `Osativa` (`20`) | `194` | `0.8196` | `0.5876` | `0.2216` | `0.1436` | `0.2523` | `0.3925` |
| `Ppatens` (`20`) | `341` | `0.7185` | `0.5279` | `0.1672` | `0.2781` | `0.1631` | `0.2790` |
| `Ptrichocarpa` (`20`) | `275` | `0.8109` | `0.6727` | `0.2000` | `0.3273` | `0.3302` | `0.4475` |
| `Sbicolor` (`20`) | `391` | `0.7749` | `0.6394` | `0.1995` | `0.3482` | `0.2541` | `0.3545` |
| `Sitalica` (`20`) | `311` | `0.8167` | `0.6913` | `0.1672` | `0.2748` | `0.2781` | `0.3736` |
| `Vvinifera` (`22`) | `303` | `0.7591` | `0.6205` | `0.1980` | `0.3072` | `0.2308` | `0.3626` |

</details>

- **핵심 관찰:** Teacher forcing에서 첫 번째 숫자 이전 위치(`p0`)만 주어졌을 때 30,721개 위치 중 정확한 1-bp(`±0 bp`) 지목 정확도 `ptr_p0_acc(0)`는 아직 **`0.2503`** (`±50 bp` 이내 **`0.3628`**)에 불과하지만, 앞선 자릿수(`fe3 → fe2`)가 부분 주어졌을 때 `PrefixMarginalizer` + PoE가 유효 1-bp 후보를 결합하면서 끝자리(`novel_fe1`)가 `0.1304 → 0.7793`까지 상승했다. 반대로 말하면 **첫 자리/십의 자리 수준(coarse localization)에서 `ptr_p0`가 빗나가면 후속 자릿수가 잘못된 6-bp bin 안에 고정되는 구조**이므로, `ptr_p0_acc`를 끌어올리는 것이 향후 구조/학습 확장의 핵심 과제다.

### 5.2 디코딩 상태, `invalid` 12건 내역, `v2s` 및 Phase 진단 (`step2_score_180_summary.json`)
- **디코딩 상태 (`all_180`):** `non-empty-valid = 120`, `empty = 48`, `invalid = 12`, `dedup_rescued = 0`, `empty_ctrl_fp = 0/12`. (`b6_denovo`는 `133 / 43 / 4`).
- **Cohort 180 `invalid = 12` 원인 분해 (`step2_decode_180.records.jsonl`):**
  - `txnum normalisation refused` = **`9`건**: 이 중 **`7`건**이 duplicate feature content(대부분 대안 UTR 이소폼 `five_prime_UTR*` / `three_prime_UTR*` 간 동일 구간 출력 + `CDS4/CDS2` 1건), **`2`건**이 unused features.
  - `grammar violation at token ('</s>')` = **`2`건**.
  - `invalid window coordinates` = **`1`건**.
  - 현재 `eval_step2_180.py`의 `dedup_isoforms_gsf`는 transcript plan 수준 중복만 제거해 `dedup_rescued = 0`이었으나, feature-content 중복 정규화(동일 `(start, end, strand, type)` feature 병합)를 추가하면 위 `7`건의 invalid 중 상당수를 즉시 회수할 수 있는 명확한 여지가 있다.
- **`v2s` & CDS phase 재계산:** `v2s` 대상 `152` 유전자 중 `orf = 59`, `v1_fallback = 93` (`role_conflicts = 0`, `lock_fail = 0`); `recompute_cds_phases`로 **`86 → 0`** 유전자(`100%`) CDS phase 불일치 제거.

### 5.3 경계 거리 해부 (`boundary_anatomy`, `step2_score_180_summary.json`)

| Cohort | Arm | `n_pred` (`matched`) | Exact `0 bp` | `≤ 6 bp` | `≤ 20 bp` | `≤ 50 bp` | `> 50 bp` | `median` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`all_180`** | **`step2_denovo`** (raw) | `1,177` (`1,055`) | **`56.49%`** | `59.91%` | `65.78%` | `75.17%` | `24.83%` | **`0.0` bp** |
| `all_180` | **`step2_denovo_v2s`** | `1,178` (`1,056`) | **`60.70%`** | `62.97%` | `66.67%` | `75.38%` | `24.62%` | **`0.0` bp** |
| `all_180` | `b6_denovo` (raw) | `1,423` (`1,313`) | `3.05%` | `36.79%` | `63.29%` | `73.42%` | `26.58%` | `11.0` bp |
| `all_180` | `b6_denovo_v2s` | `1,423` (`1,313`) | `55.37%` | `59.48%` | `65.88%` | `73.95%` | `26.05%` | `0.0` bp |
| `all_180` | `helixer` | `1,102` (`982`) | **`78.72%`** | `79.53%` | `79.94%` | `80.75%` | **`19.25%`** | `0.0` bp |
| **`exact_fasta_92`** | **`step2_denovo`** (raw) | `522` (`468`) | **`53.21%`** | `56.41%` | `62.61%` | `72.22%` | `27.78%` | **`0.0` bp** |
| `exact_fasta_92` | **`step2_denovo_v2s`** | `522` (`468`) | **`58.76%`** | `61.11%` | `64.32%` | `72.86%` | `27.14%` | **`0.0` bp** |
| `exact_fasta_92` | `b6_denovo` (raw) | `654` (`602`) | `2.82%` | `34.72%` | `60.13%` | `69.93%` | `30.07%` | `11.5` bp |
| `exact_fasta_92` | `b6_denovo_v2s` | `654` (`602`) | `47.51%` | `54.32%` | `61.79%` | `70.76%` | `29.24%` | `3.0` bp |
| `exact_fasta_92` | `helixer` | `462` (`418`) | **`80.62%`** | `82.30%` | `83.01%` | `84.21%` | **`15.79%`** | `0.0` bp |

- Step 2는 **`v2s` 없이도** 원 모델 자체의 0-bp 정확 경계 비율을 `3.05% → 56.49%` (`exact_fasta_92`: `2.82% → 53.21%`)로 끌어올려 `b6_denovo_v2s`(`55.37%` / `47.51%`)를 이미 능가한다. 반면 Helixer와 비교하면 **예측 경계 수 자체가 `1,177` vs `1,102`로 비슷한 가운데, `>50 bp` 대폭 오차/오탐 경계가 `24.8%` vs `19.2%`로 높고 `0-bp` 비율이 `60.7%` vs `78.7%`로 낮다.**

### 5.4 전향 벤치마크 비교표 (`all_180`, `exact_fasta_92`, `tier2_masked_88`)

| Cohort | Arm | CDS bp P / R / F1 | Boundary P / R / F1 | Interval P / R / F1 | `dist_med` | `cds_tx_exact` (`tp/pred/ref`, F1) | `intron_chain_exact` (`tp/pred/ref`, F1) | `mono_cds_exact` (`tp/pred/ref`, F1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`all_180`** (`N=180`) | **`step2_denovo`** (raw) | 0.7192 / 0.4988 / 0.5891 | 0.5064 / 0.2930 / 0.3712 | 0.3424 / 0.1940 / 0.2477 | **0** | 7/156/272 (0.0327) | 11/102/206 (0.0714) | 6/54/63 (0.1026) |
| `all_180` | **`step2_denovo_v2s`** | 0.7234 / 0.4969 / 0.5891 | 0.5441 / 0.3151 / 0.3991 | 0.4000 / 0.2267 / 0.2894 | **0.0** | 18/156/272 (0.0841) | 15/102/206 (0.0974) | 13/54/63 (0.2222) |
| `all_180` | `b6_denovo` (raw) | 0.6654 / 0.5584 / 0.6072 | 0.0281 / 0.0197 / 0.0231 | 0.0000 / 0.0000 / — | 11 | 0/173/272 (0.0000) | 0/110/206 (0.0000) | 0/63/63 (0.0000) |
| `all_180` | `b6_denovo_v2s` | 0.6807 / 0.5678 / 0.6192 | 0.5109 / 0.3574 / 0.4206 | 0.3852 / 0.2642 / 0.3134 | 0 | 25/173/272 (0.1124) | 16/110/206 (0.1013) | 15/63/63 (0.2381) |
| `all_180` | `b6_evidence_v2s` *(참고)* | **0.7418 / 0.5897 / 0.6570** | 0.5782 / **0.4017** / 0.4740 | 0.4676 / 0.3189 / 0.3792 | **0** | 35/177/272 (0.1559) | 25/111/206 (0.1577) | 17/66/63 (0.2636) |
| `all_180` | `helixer` | **0.8173** / 0.3904 / 0.5284 | **0.7015** / 0.3800 / **0.4930** | **0.6806 / 0.3602 / 0.4711** | **0.0** | **61/112/272 (0.3177)** | **48/89/206 (0.3254)** | **16/23/63 (0.3721)** |
| **`exact_fasta_92`** (`N=92`) | **`step2_denovo`** (raw) | 0.6729 / 0.4510 / 0.5401 | 0.4770 / 0.2748 / 0.3487 | 0.3257 / 0.1824 / 0.2338 | **0.0** | 3/70/141 (0.0284) | 3/44/108 (0.0395) | 2/26/33 (0.0678) |
| `exact_fasta_92` | **`step2_denovo_v2s`** | 0.6776 / 0.4496 / 0.5405 | 0.5268 / 0.3035 / **0.3852** | 0.3946 / 0.2210 / **0.2834** | **0.0** | 8/70/141 (0.0758) | 6/44/108 (**0.0789**) | 5/26/33 (0.1695) |
| `exact_fasta_92` | `b6_denovo` (raw) | 0.6147 / 0.5072 / 0.5558 | 0.0260 / 0.0188 / 0.0218 | 0.0000 / 0.0000 / — | 11.5 | 0/83/141 (0.0000) | 0/48/108 (0.0000) | 0/35/33 (0.0000) |
| `exact_fasta_92` | `b6_denovo_v2s` | 0.6286 / 0.5143 / 0.5657 | 0.4373 / 0.3157 / 0.3667 | 0.3293 / 0.2318 / 0.2720 | 3.0 | 10/83/141 (0.0893) | 6/48/108 (0.0769) | 6/35/33 (0.1765) |
| `exact_fasta_92` | `b6_evidence_v2s` *(참고)* | 0.7102 / **0.5459 / 0.6173** | 0.5542 / **0.3951** / 0.4613 | 0.4660 / 0.3240 / 0.3823 | **0.0** | 16/88/141 (0.1397) | 11/51/108 (0.1384) | 6/37/33 (0.1714) |
| `exact_fasta_92` | `helixer` | **0.8388** / 0.3928 / 0.5351 | **0.7294** / 0.3720 / **0.4927** | **0.6970 / 0.3455 / 0.4620** | **0.0** | **30/48/141 (0.3175)** | **22/35/108 (0.3077)** | **8/13/33 (0.3478)** |
| **`tier2_masked_88`** (`N=88`) | **`step2_denovo`** (raw) | 0.7569 / 0.5402 / 0.6305 | 0.5298 / 0.3076 / 0.3892 | 0.3556 / 0.2035 / 0.2588 | **0** | 4/86/131 (0.0369) | 8/58/98 (0.1026) | 4/28/30 (0.1379) |
| `tier2_masked_88` | **`step2_denovo_v2s`** | 0.7606 / 0.5378 / 0.6301 | 0.5579 / 0.3245 / 0.4103 | 0.4043 / 0.2313 / 0.2942 | **0.0** | 10/86/131 (0.0922) | 9/58/98 (0.1154) | 8/28/30 (0.2759) |
| `tier2_masked_88` | `b6_denovo_v2s` | 0.7242 / 0.6141 / 0.6646 | 0.5735 / 0.3910 / 0.4649 | 0.4326 / 0.2904 / 0.3476 | 0 | 15/90/131 (0.1357) | 10/62/98 (0.1250) | 9/28/30 (0.3103) |
| `tier2_masked_88` | `helixer` | **0.7993** / 0.3883 / 0.5227 | **0.6813** / 0.3865 / **0.4932** | **0.6687 / 0.3722 / 0.4782** | **0.0** | **31/64/131 (0.3179)** | **26/54/98 (0.3421)** | **8/10/30 (0.4000)** |

<details>
<summary>Evidence 층별(all_with_chains / all_tracks_only / all_no_evidence) & 종별 점수 비교</summary>

*주의: `step2_denovo*`는 모든 층에서 순수 de novo(증거 미입력)로 실행되었으므로 아래 표는 창 난이도별 층 비교를 나타낸다.*

| Stratum (`n`) | Arm | CDS bp F1 | Boundary F1 | Interval F1 | `cds_tx_exact` (`tp/pred/ref`) | `intron_chain_exact` (`tp/pred/ref`) |
|---|---|---:|---:|---:|---:|---:|
| `all_with_chains` (`29`) | `step2_denovo` / `step2_denovo_v2s` | `0.6908` / `0.6921` | `0.5198` / `0.5403` | `0.3737` / `0.4040` | `0.0270` / `0.0811` (`3/28/46`) | `0.1250` / `0.1562` (`5/24/40`) |
| `all_with_chains` (`29`) | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.7342` / **`0.7802`** | `0.4526` / **`0.6091`** | `0.3350` / `0.5388` | `0.0270` / `0.1795` | `0.0909` / `0.2687` |
| `all_tracks_only` (`62`) | `step2_denovo` / `step2_denovo_v2s` | `0.5242` / `0.5251` | `0.2600` / `0.3037` | `0.1573` / `0.2153` | `0.0455` / `0.1061` (`7/48/84`) | `0.0674` / `0.1124` (`5/28/61`) |
| `all_tracks_only` (`62`) | `b6_denovo_v2s` / `b6_evidence_v2s` | `0.5006` / **`0.5897`** | `0.4079` / `0.4624` | `0.3178` / `0.3766` | `0.1493` / `0.2090` | `0.1111` / `0.1778` |
| `all_no_evidence` (`89`) | `step2_denovo` / `step2_denovo_v2s` | `0.5863` / `0.5853` | `0.3645` / `0.3862` | `0.2394` / `0.2766` | `0.0270` / `0.0721` (`8/80/142`) | `0.0516` / `0.0645` (`5/50/105`) |
| `all_no_evidence` (`89`) | `b6_denovo_v2s` (`= b6_evidence_v2s`) | **`0.6489`** | `0.4126` | `0.2995` | `0.1181` | `0.1000` |

종별(`all_180`)에서 `step2_denovo_v2s`가 `b6_denovo_v2s`를 상회한 종: `Bdistachyon` (`bf1 0.4186 vs 0.3758`, `iv 0.3103 vs 0.3019`), `Osativa` (`bf1 0.2710 vs 0.2606`), `Ptrichocarpa` (`bf1 0.5885 vs 0.5805`, `ic 0.1622 vs 0.1053`), `Sitalica` (`cds_bp 0.7181 vs 0.5967`, `bf1 0.3693 vs 0.1970`, `iv 0.2286 vs 0.1463`), `Vvinifera` (`bf1 0.4274 vs 0.2914`, `iv 0.3229 vs 0.2049`, `ic 0.1212 vs 0.0645`). 반면 `Ppatens` (`bf1 0.2806 vs 0.4933`)와 `Sbicolor` (`0.4469 vs 0.5982`)에서는 empty/invalid 증가에 따른 recall 저하로 뒤처졌다.

</details>

### 5.5 `gffcompare v0.12.6` 및 2,000× Paired Bootstrap (`seed = 20261201`)

#### (A) `gffcompare v0.12.6` (`F1 (Sn / Sp)` in `%`)

| Cohort | Mode | Arm | Base | Exon | Intron | Intron Chain | Transcript | Locus | Matching IC / Tx / Loci | Missed Exons / Loci |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`all_180`** | `cds_only` | `step2_denovo` | 58.91 (49.9/71.9) | 31.86 (25.0/43.9) | 30.93 (23.9/43.8) | 6.93 (5.3/10.0) | 4.90 (3.9/6.6) | 5.90 (5.0/7.2) | 11 / 11 / 11 | `556/1038` / `104/220` |
| `all_180` | `cds_only` | **`step2_denovo_v2s`** | 58.91 (49.7/72.3) | 33.28 (26.1/45.9) | 34.78 (26.9/49.2) | 9.50 (7.3/13.6) | 6.75 (5.4/9.0) | 8.03 (6.8/9.8) | 15 / 15 / 15 | `554/1038` / `104/220` |
| `all_180` | `cds_only` | `b6_denovo` | 60.68 (55.8/66.5) | 2.37 (2.0/2.9) | 0.13 (0.1/0.2) | — (0.0/0.0) | — (0.0/0.0) | — (0.0/0.0) | 0 / 0 / 0 | `459/1038` / `96/220` |
| `all_180` | `cds_only` | `b6_denovo_v2s` | **61.94** (56.8/68.1) | 35.30 (29.8/43.3) | 37.73 (31.7/46.6) | 9.72 (7.8/12.9) | 6.73 (5.7/8.2) | 8.26 (7.3/9.5) | 16 / 16 / 16 | `459/1038` / `96/220` |
| `all_180` | `cds_only` | `helixer` | 52.80 (39.0/81.7) | **47.38** (36.3/68.2) | **49.23** (38.2/69.2) | **32.54** (23.3/53.9) | **24.45** (17.1/42.9) | **28.91** (21.8/42.9) | **48 / 48 / 48** | `620/1038` / `143/220` |
| **`all_180`** | `full_gff3` | `step2_denovo` | 55.69 (45.6/71.5) | 25.38 (19.4/36.7) | 29.33 (22.2/43.2) | 7.83 (5.6/13.0) | 6.18 (4.7/9.0) | 8.10 (6.9/9.8) | 15 / 15 / 15 | `633/1224` / `101/216` |
| `all_180` | `full_gff3` | **`step2_denovo_v2s`** | 55.57 (45.4/71.6) | 27.35 (21.0/39.2) | 32.99 (25.0/48.5) | 10.48 (7.5/17.4) | 8.18 (6.2/12.0) | 10.29 (8.8/12.4) | 20 / 20 / 19 | `632/1224` / `101/216` |
| `all_180` | `full_gff3` | `b6_denovo_v2s` | **59.77** (52.9/68.7) | 27.30 (22.5/34.7) | 34.79 (28.6/44.4) | 8.13 (6.0/12.6) | 6.21 (5.0/8.2) | 8.32 (7.4/9.5) | 16 / 16 / 16 | `504/1224` / `92/216` |
| `all_180` | `full_gff3` | `helixer` | 47.13 (34.3/75.3) | **37.78** (28.5/56.0) | **45.96** (35.4/65.5) | **23.48** (15.8/45.7) | **19.42** (13.1/37.5) | **25.57** (19.4/37.5) | **42 / 42 / 42** | `729/1224` / `138/216` |
| **`exact_fasta_92`** | `cds_only` | `step2_denovo_v2s` | 54.10 (45.0/67.8) | 32.44 (25.3/45.2) | 32.85 (25.7/45.5) | 7.64 (5.6/12.0) | 5.29 (4.0/7.8) | 6.56 (5.3/8.6) | 6 / 6 / 6 | `249/466` / `58/114` |
| `exact_fasta_92` | `cds_only` | `b6_denovo_v2s` | **56.57** (51.4/62.9) | 30.99 (26.4/37.5) | 32.53 (28.0/38.8) | 7.44 (5.6/11.1) | 4.92 (4.0/6.4) | 6.18 (5.3/7.4) | 6 / 6 / 6 | `203/466` / `54/114` |
| `exact_fasta_92` | `full_gff3` | `step2_denovo_v2s` | 51.30 (40.9/68.8) | 27.05 (21.0/38.0) | 30.53 (23.4/43.9) | 8.53 (5.9/15.4) | 6.66 (4.9/10.4) | 7.80 (6.4/10.0) | 8 / 8 / 7 | `271/544` / `55/110` |
| `exact_fasta_92` | `full_gff3` | `b6_denovo_v2s` | **55.74** (48.3/65.9) | 23.77 (20.0/29.3) | 30.12 (25.3/37.2) | 7.21 (5.1/12.3) | 5.44 (4.3/7.4) | 7.34 (6.4/8.6) | 7 / 7 / 7 | `217/544` / `50/110` |

*(주목: `all_180` `full_gff3`에서도 `step2_denovo_v2s`가 matching IC/Tx/Loci `20/20/19`로 `b6_denovo_v2s` `16/16/16`을 상회했고, `exact_fasta_92` `cds_only`/`full_gff3` 모두에서 Exon/Intron/IC/Tx/Locus F1%가 `b6_denovo_v2s`를 상회했다. 반면 `missed_loci`는 `104/220` vs `b6` `96/220`으로 높다.)*

#### (B) 2,000× Paired Locus Bootstrap Contrasts (`mean [95% CI]`; 볼드 = CI가 `0` 배제)

| Cohort | Contrast | `cds_bp_f1` | `boundary_f1` | `interval_f1` | `cds_tx_exact_f1` | `intron_chain_exact_f1` |
|---|---|---:|---:|---:|---:|---:|
| **`all_180`** (`N=180`) | **`step2_denovo - b6_denovo`** | -0.0188 [-0.0714, +0.0324] | **+0.3481 [+0.2872, +0.4090]** | **+0.2476 [+0.1977, +0.2983]** | **+0.0324 [+0.0095, +0.0571]** | **+0.0723 [+0.0340, +0.1165]** |
| `all_180` | `step2_denovo_v2s - b6_denovo_v2s` | -0.0307 [-0.0845, +0.0215] | -0.0212 [-0.0945, +0.0502] | -0.0241 [-0.0875, +0.0356] | -0.0288 [-0.0662, +0.0090] | -0.0035 [-0.0457, +0.0382] |
| `all_180` | `step2_denovo_v2s - step2_denovo` | +0.0000 [-0.0016, +0.0016] | **+0.0282 [+0.0146, +0.0430]** | **+0.0420 [+0.0184, +0.0663]** | **+0.0519 [+0.0241, +0.0828]** | **+0.0265 [+0.0062, +0.0556]** |
| `all_180` | `step2_denovo_v2s - helixer` | +0.0624 [-0.0385, +0.1667] | -0.0917 [-0.1952, +0.0091] | **-0.1798 [-0.2764, -0.0858]** | **-0.2331 [-0.2982, -0.1675]** | **-0.2270 [-0.3019, -0.1536]** |
| `all_180` | `step2_denovo_v2s - b6_evidence_v2s` | **-0.0680 [-0.1238, -0.0138]** | **-0.0747 [-0.1467, -0.0036]** | **-0.0897 [-0.1544, -0.0267]** | **-0.0726 [-0.1165, -0.0320]** | **-0.0604 [-0.1118, -0.0116]** |
| **`exact_fasta_92`** (`N=92`) | **`step2_denovo - b6_denovo`** | -0.0143 [-0.0767, +0.0472] | **+0.3252 [+0.2378, +0.4038]** | **+0.2319 [+0.1533, +0.3066]** | +0.0281 [+0.0000, +0.0639] | +0.0386 [+0.0000, +0.0863] |
| `exact_fasta_92` | `step2_denovo_v2s - b6_denovo_v2s` | -0.0238 [-0.0873, +0.0384] | +0.0212 [-0.0685, +0.1159] | +0.0127 [-0.0689, +0.0873] | -0.0123 [-0.0634, +0.0387] | +0.0021 [-0.0470, +0.0502] |
| `exact_fasta_92` | `step2_denovo_v2s - helixer` | +0.0075 [-0.1084, +0.1364] | **-0.1040 [-0.1958, -0.0010]** | **-0.1757 [-0.2716, -0.0746]** | **-0.2398 [-0.3308, -0.1517]** | **-0.2280 [-0.3375, -0.1225]** |

---

## 6. 종합 진단 및 다음 단계 권고 (Step 2.5 vs Step 3)

### 6.1 Step 2가 입증한 것과 남은 병목
1. **구조 가설 검증 완료:** `A2_explicit_1bp_ptr_poe` (`Explicit1bpPointerHead + PrefixMarginalizer + PoE`)는 `2,400`창(`1.2%` 코퍼스), `240` joint updates, `0` DeltaAI GPU-h만으로 **`b6_denovo`의 1-bp 좌표 불능(`novel_fe1 = 0.1304 → 0.7793`, raw `boundary_f1 = 0.0231 → 0.3712`, `0-bp` 비율 `3.05% → 56.49%`)을 직접 치료**했다.
2. **Helixer 추격에 남은 3가지 구체 병목:**
   - **(a) `ptr_p0_acc` 수렴 부족 (`0.2503 / 0.3628` @ 240 upd):** `gate2b_train_history.json`상 `ptr_p0_acc`는 `120 → 240 → 360` update까지 계속 상승(`0.164 → 0.239 → 0.277`)했으며, 단기 2,400창 학습만으로는 `24.8%`의 `>50 bp` 경계 이탈을 줄이기에 턱없이 부족하다.
   - **(b) `empty = 48` + `invalid = 12`로 인한 recall 손실:** `step2_denovo`는 `b6_denovo` 대비 정밀도는 높지만(`cds_bp_precision` `0.7192` vs `0.6654`, `boundary_precision` `0.5064` vs `0.0281`), `empty`/`invalid` 증가로 `cds_bp_recall`이 `0.5584 → 0.4988`로 하락했다. `invalid 12` 중 `7`건은 Alt-UTR feature content 중복이다.
   - **(c) Evidence-ON 미결합:** Step 1에서 `b6_evidence_v2s`는 `b6_denovo_v2s` 대비 전 지표 `+0.037..+0.066`을 더 얻었다. `A2` 구조가 Evidence-ON 입력까지 함께 사용하면 coarse localization(`ptr_p0`)과 recall이 동시 상승할 여지가 크다.

### 6.2 권고 실행 경로 (저자 결정 대기)
1. **Step 2.5 (`0` DeltaAI GPU-h, `pgl-gpu` CPU/GPU 1~2일):**
   - `txnum` 디코더/후처리에 **feature-content 중복 정규화**(동일 `(start, end, strand, type)` UTR/CDS feature 병합으로 `invalid` `9`건 중 `7`건 회수 검증) 적용 여부 점검.
   - `pgl-gpu`에서 `A2_explicit_1bp_ptr_poe`의 **`ptr_p0_acc` 수렴 한계 확인**(예: `2,400` 또는 `10,000`창에서 더 긴 joint updates + `Hyena` 상위/디코더 unfreezing 범위 및 **Evidence-ON `A2` 결합 가능성** 소규모 검증) — `0` DeltaAI GPU-h로 `ptr_p0` 상한과 recall 회복 가능성을 먼저 확인.
2. **Step 3 (`T1`-clean 전체 코퍼스 `A2` 본학습, DeltaAI GPU-h 지출 전 저자 승인 필수):**
   - Step 2.5 게이트 통과 후에만, `repo_b6_a2_a4b37ca`에 `A2_explicit_1bp_ptr_poe` 통합 + `ISSUE T1` 양방향 마스킹/`valid` 필터 적용 + Evidence-ON/De novo 겸용 학습을 잔여 **`530` DeltaAI GPU-h** 범위 내에서 예산 산정 및 저자 명시적 승인 후 진행.
