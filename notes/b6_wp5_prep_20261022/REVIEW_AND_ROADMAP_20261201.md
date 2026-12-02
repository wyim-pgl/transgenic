# Transgenic B6 중간 총괄 리뷰 · 병목 진단 통합 및 NBT 투고 로드맵 (2026-12-01)

본 문서는 2026-11-30 ~ 2026-12-01 기준 **B6 모델 학습 완료(`epoch_22`)**, **끝자리 병목 정식 진단(`D1 + D2`)**, **에포크 22 평가·감사(`valid_rn132152`, `ISSUE T1`)**, 그리고 **Nature Biotechnology / Nature Methods 수준 투고를 위한 전략·로드맵**을 검증된 수치와 근거 파일에 기반해 통합 정리한 보고서이다.

---

## 1. 현재 학습 현황 및 에포크별(e8 → e22) 결과 요약

### 1.1 모델 · 코퍼스 · 학습 완료 상태
- **모델 및 손실:** `B6TransgenicForConditionalGeneration` (DeltaAI `repo_b6_a2_a4b37ca` 내 `modeling_b6.py`, 손실 `b5_gsf_loss`; 인코더 출력 `downsample_states` 6× 축소 `1,536`차원 벡터에 디코더가 cross-attention).
- **학습 데이터 ([A2_RUN_DATA_MANIFEST.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/A2_RUN_DATA_MANIFEST.md)):** 9종 식물 코퍼스(`corpus/b5_full_b6_v1.db`, `196,774` samples/epoch) + 28개 `(종, 소스)` C0 증거(`evidence_c0.db`, EST/ONT/PacBio/protein).
- **B6 (Evidence ON):** 22에포크(`45,094` updates) 학습 완료(`TRAINING_DONE`, 2026-11-27 10:45 CST, job `3672189` 종료). 연장 구간(e9→e22) 누적 사용량은 **≈ 639.6 GPU-h** (상한 672 GPU-h 이내; DeltaAI 잔여 잔액 **530 GPU-h**).
- **C2 (Evidence OFF 대조군):** 동일 코퍼스/순서, 31개 증거 트랙 0 처리·체인 마스킹 조건으로 e4(`8,199` updates, job `3469437`, `95.46` GPU-h)에서 중단(이후 미연장).
- **2026-11-30 저자 확정 배포 구성:**
  - **체크포인트:** `epoch_22` (update `45,094`, model sha256 `da780969…`)
  - **프로덕션 디코더:** **`P`** (beam-2, `R′`/`R2` 미채택)
  - **경계 사후 보정:** **`v2s`** (ORF + UTR + CDS-flanked splice PWM 기반 동적 계획법, `K = 50`, `λ = 0.05`, fallback `pwm`; 단 A2 등록 평가상 NON-SCORING 보정 규칙)

### 1.2 A2 `b6_denovo` (DNA-only, 60창 재사용) 에포크별 추이
모든 A2 평가는 증거를 끈 **de novo 모드(`b6_denovo`)**에서 동일 60개 코호트(`COHORT_E12`: train 24 / valid 12 / pilot 12 / empty-control 12)를 재사용해 측정되었다(독립 검증이 아닌 종단 추세 지표).

| 지표 | e8 | e12 | e16 | e20 | e22 | 비고 |
|---|---:|---:|---:|---:|---:|---|
| **De novo val loss** | `0.5846` | `0.5320` | `0.5052` | `0.4873` | **`0.4857`** | 매 에포크 최저(`best_epoch=22`) |
| **P non-empty-valid (/48)** | `21` | `34` | `44` | `47` | `47` | empty controls `0/12` 유지 |
| **P train CDS P / R** | `0.611 / 0.220` | `0.860 / 0.437` | `0.834 / 0.643` | `0.827 / 0.631` | **`0.890 / 0.688`** | e22 train empty 0 |
| **P valid CDS P / R** | `0.473 / 0.303` | `0.699 / 0.526` | `0.798 / 0.809` | `0.831 / 0.857` | **`0.852 / 0.798`** | e22 `valid_rn132152` 1창 invalid |
| **`v2s` valid 경계 R** | — | — | `0.472` (회고) | `0.586` | **`0.528`** | e22 valid `v2s` CDS P/R `0.878 / 0.809` |
| **`v2s` valid 정확 엑손 R** | — | — | `0.312` (회고) | `0.423` | **`0.423`** | e22 train `v2s` CDS P/R `0.909 / 0.700` |
| **새 좌표 끝자리 정밀도 (train/valid)** | `0.126 / 0.100` | `0.104 / 0.097` | `0.098 / 0.121` | `0.125 / 0.138` | **`0.119 / 0.138`** | e22 train은 우연(`0.10`)과 통계적 구별 불가 |

> **11-30 ~ 12-01 스토리지 정리 현황 (`pronghorn` job `6334475`):** `b6_prepare`에서 `440.5 GiB` 삭제(26개), `1,340.1 GiB`를 `pgl-gpu` HDD(`/data/sda1/wyim/archive/transgenic_b6prepare_20261130/`)로 이관 완료(`FAIL 0`, pronghorn pgl fileset 사용률 `88% → 71%`). 단, **28개 운영 C0 DB 본체는 현재 `pgl-gpu` 단일 HDD에만 존재(백업 없음)**하며, `merged/b6_v1`(`732 GiB`, DeltaAI HDD에 동일 해시 사본 존재)은 유지/이관 저자 결정 대기 중이다.

---

## 2. 2026-12-01 핵심 리뷰 · 진단 · 감사 4대 결과 (0 DeltaAI GPU-h)

### ① `K/W` 4에포크 이어 학습 초안 Codex/Fable REVISE 및 `e22` 손실 사후 분석
- **초안 리뷰 ([B6_LOWDIGIT_ARM_DESIGN_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/B6_LOWDIGIT_ARM_DESIGN_20261201.md) §6):**
  - `epoch_22`에서 대조군(`K`)과 끝자리 가중치군(`W`)을 4에포크 이어 학습(≈ 371 GPU-h)하려던 초안은 Codex(9건) · Fable(9건) 모두 **REVISE(현 설계대로 제출 비권고)** 판정.
  - **코드 사실 오류 6건:** (1) 프로덕션 B6 손실은 `modeling_b6.py`의 `b5_gsf_loss`이며 digit:structure ratio penalty는 `no_grad` argmax 계수라 구배 0, (2) 4에포크는 `8,199` updates(`8,198` 아님), (3) scheduler는 `world_size = 4`로 인해 update당 4회 tick(틱 단위 미조정 시 1에포크 만에 LR 소진), (4) `epoch_22`에 rank당 12개 pending micro-batch 잔존, (5) `B6_CONFIG_REQUIRED`가 `max_epochs = 22`를 고정하고 메모리 게이트가 config를 해시함, (6) `tf_digits.py`는 epoch 3–22 테이블만 허용해 분기 체크포인트를 거부함.
  - **설계 결함:** (1) 손실 가중치가 병목이라는 근거 부재(공개 모델은 가중치 없이 끝자리 `0.80`), (2) weighted-mean 정규화 시 끝자리 가중치는 ~2.7배가 되는 반면 **모든 구조 토큰 가중치가 ~0.67배로 축소**, (3) LR `1e-5` 4에포크 감쇠는 끝자리가 거의 움직이지 않던 e19–e22 LR 프로파일의 단순 반복(2% warmup은 AdamW 2차 모멘트 적응에 과소), (4) McNemar 검정력은 양 split 기준 ≥ `+0.06` 이상 상승만 탐지 가능(`+0.02` 상승 시 검정력 ≈ `12%`), (5) 잔여 530 GPU-h 중 `371` GPU-h 소진 시 남은 `159` GPU-h로는 실패한 181 GPU-h 링크 1회 재시도조차 불가.
- **`e22.records.jsonl` 사후 분석 ([B6_LOWDIGIT_ARM_DESIGN_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/B6_LOWDIGIT_ARM_DESIGN_20261201.md) §7):**
  - `novel` 좌표(`train 850 / valid 610`)에서 끝자리의 평균 `-ln p(true)`는 **`2.26 / 2.26` nats** (`ln 10 = 2.30`에 근접)로 이미 **전체 숫자 손실의 50%(하위 두 자리 합산 83%)**를 차지함.
  - **십의 자리를 맞힌 경우에도 끝자리 정확도는 무작위 수준** (`train 0.121 vs 0.117`, `valid 0.136 vs 0.139`).
  - 끝자리 예측의 **`56%`(train `476/850`) / `59%`(valid `357/610`)가 `{0, 9}` 두 숫자에 고정**되어 있음.
  - 한편 **Codex CPU 진단**에서 원시 DNA의 스플라이스/개시/종결 모티프 규칙(gold prefix 제공)만으로 끝자리를 **`51.8%`(train) / `52.1%`(valid)** 맞힘 → **위치 정보는 입력 DNA에 충분히 존재함**이 확인됨.

---

### ② 끝자리 병목 무학습 진단 통합 (`diag1a/1b/1c` + 정식 `D1`·`D2`, 모두 `pgl-gpu` `epoch_22`)

#### (A) 탐색 진단 3종 (`pgl-gpu` `a2/lowdigit_diag_20261201/diag1{a,b,c}_*.json`)
1. **`Diag 1A` (타 창 Donor DNA 스왑, 36개 `COHORT_E12` 창):**
   - 끝자리(`fe=1`): `ΔNLL = nll(donor) − nll(true) = +0.0395` (train, `2.2624 → 2.3020`) / `+0.0417` (valid, `2.2590 → 2.3007`), `{0,9}` 비율은 스왑 후에도 `0.560/0.585 → 0.593/0.587` 유지.
   - 반면 십의 자리(`fe=2`) `ΔNLL = +0.8450 / +0.8737` (정확도 `0.4165/0.4230 → 0.1471/0.1689`), 백의 자리(`fe=3`) `ΔNLL = +1.5525 / +1.7554` (`0.7906/0.7738 → 0.3482/0.3295`).
2. **`Diag 1B` (탐색 선형 프로브):** `H_post_win3` 기준 `pos % 6` 정확도 `0.3295` (train→valid) / `0.3447 ± 0.0392` (5-fold CV) vs chance `0.1667` (단, 코돈 위상 `pos % 3` 혼입 가능성을 분리하기 위해 아래 정식 `D2` 설계·실행).
3. **`Diag 1C` (105개 `6,144` bp 단일유전자 크롭, `n = 1,277` novel 좌표):**
   - 직접 `6,144` bp 입력: `fe1 = 0.1229` (`mean_nll = 2.2658`, `{0,9}` `0.5920`; unmasked `Athaliana` `0.1320`), `fe2 = 0.3829`, `fe3 = 0.7680`.
   - 우측 N-패딩 `30,720` bp 입력: `fe1 = 0.1292` (unmasked `Athaliana` `0.1459`).
   - **해석:** 30 kb 다유전자 창 크기라는 추론 조건이 아니라 **`epoch_22` 가중치 자체에 1-bp 경계 디코딩 능력이 없음**을 확정.

#### (B) 정식 `D1`: 염기 단위 DNA 이동(`±1..5 bp`)에 대한 디코더 반응 ([PLAN.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/PLAN.md), [dna_dep_summary.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/results/dna_dep_summary.json))
- **무결성 게이트 ([CHECK.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/results/CHECK.json)):** `orig` 조건과 기존 `e22.records.jsonl` 간 `p(true)` 최대 절대 차이 **`0.0`** (`n = 1,722`, `ok: true`).
- **방향성 이동 통계량 `Dir(s)` (`s = 1..3` 통합, 완전 추적 = `+1.0`, 무방향/고정추측 = `0.0`):**
  - **Train (`n = 1,492`, 24 loci):** `mean = 0.00654`, 95% CI **`[0.00528, 0.00772]`** (`s=1`: `0.00190`, `s=2`: `0.00697`, `s=3`: `0.01598`).
  - **Valid (`n = 1,119`, 12 loci):** `mean = 0.00632`, 95% CI **`[0.00526, 0.00719]`** (`s=1`: `0.00166`, `s=2`: `0.00758`, `s=3`: `0.01352`).
  - `PLAN.md` 사전 기준상 판정은 **`"directional response to base-level shifts"`**이나, 효과 크기가 완전 추적(`+1.0`)의 **약 0.65% 수준**으로 극히 미약하다.
- **첫 좌표(`o == 0`, 선행 좌표 충돌 없는 clean prefix) vs 후속 좌표 분리:**
  - **첫 좌표:** train `+4.58e-5` (CI95 `[-0.00029, +0.00037]`, `n = 44`), valid `+2.61e-5` (CI95 `[-0.00029, +0.00028]`, `n = 19`) → **0과 통계적으로 구분 불가**.
  - **후속 좌표(선행 좌표 충돌 맥락):** train `0.00674` (`[0.00544, 0.00797]`, `n = 1,448`), valid `0.00643` (`[0.00538, 0.00737]`, `n = 1,100`).
- **`orig` vs `shuffle` 끝자리 성능:**
  - train `-ln p`: `2.2624 → 2.3116` (정확도 `0.1188 → 0.1024`).
  - valid `-ln p`: `2.2590 → 2.3069` (정확도 `0.1377 → 0.0934`).

#### (C) 정식 `D2`: 인코더 출력(`downsample_states`, 6-bp bin) 선형 프로브 ([probe.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/probe.py), [probe_result.json](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/lowdigit_diag_20261201/results/probe_result.json))
- `probe.py`의 `majw` 동률 처리 버그 수정(해시 `08d229bd…`, `SHA256SUMS` 4/4 일치) 및 합성 Null/Signal 스모크 검증 통과 후 실행.
- **`P_a` (6-bp bin 인코더 출력 `memory[j]` [1,536차원] → 오프셋 `o = -3..+8` 염기 정체성 4-class 선형 프로브):**
  - Composition control(bin 내 무작위 오프셋 염기) test 정확도 = **`0.4567`**, 통과 기준(`+0.10` 초과) = `0.5567`.
  - 오프셋 **`-3 .. +5` 연속 9개 위치**에서 기준을 크게 상회 (사전 기준 ≥ 6개 연속):

| 오프셋 `o` | `-3` | `-2` | `-1` | `0` | `+1` | `+2` | `+3` | `+4` | `+5` | `+6` | `+7` | `+8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Valid 정확도** | `0.7758` | `0.8297` | **`0.8484`** | **`0.8430`** | `0.8286` | `0.8006` | `0.7446` | `0.6697` | `0.5703` | `0.4163` | `0.3152` | `0.3169` |
| **Train 정확도** | `0.8420` | `0.8853` | `0.8968` | `0.8964` | `0.8826` | `0.8648` | `0.8076` | `0.7327` | `0.6361` | `0.4883` | `0.3971` | `0.4042` |

  - 판정: **`"position-specific base identity linearly decodable"`**.
- **`P_b` (경계 3개 bin PCA 64차원 → 코돈 위상 `mod 3` 통제 후 `r vs r+3` 판별):**
  - **`start`** (`n_train = 485`, `n_test = 343`, 12 valid loci):
    - `within_phase_acc = 0.6676` (CI95 **`[0.6289, 0.7066]`**)
    - 위상 내 스왑 대조군 `0.4636`, majority baseline `0.4781`
    - 대조군 대비 차이 95% CI: **`[+0.1416, +0.2765]`** (6-way 정확도 `0.2595` vs majority `0.1953`)
    - 판정: **`"boundary offset within codon phase linearly decodable"`**
  - **`end`** (`n_train = 484`, `n_test = 339`, 12 valid loci):
    - `within_phase_acc = 0.6549` (CI95 **`[0.5878, 0.7066]`**)
    - 위상 내 스왑 대조군 `0.4484`, majority baseline `0.5074`
    - 대조군 대비 차이 95% CI: **`[+0.1168, +0.2760]`** (6-way 정확도 `0.2360` vs majority `0.1829`)
    - 판정: **`"boundary offset within codon phase linearly decodable"`**

#### (D) `D1 + D2` 최종 병목 진단 결론
> **인코더는 단일 염기 정체성(~85%)과 코돈 위상(`mod 3`)을 넘어선 경계 오프셋 정보(`r vs r+3` ~65–67% vs 대조 ~45–46%)를 6-bp bin 벡터(`downsample_states`)에 선형적으로도 충분히 보존하고 있다.**
> 반면 디코더는 10~100 bp 수준의 영역은 잘 포착하면서도 단일 염기 위치(`Dir ~0.0065`, 첫 좌표 `~0`, 끝자리 `~0.12–0.14`)를 거의 읽어내지 못한다.
> 따라서 **병목은 인코더의 6× 다운샘플링 정보 소실이 아니라, 디코더 측(cross-attention의 6-bp bin 내 오프셋 활용 및 자기회귀 십진 좌표 표현)에 있다.** 이는 단순 손실 가중치(`K/W`) 실험을 보류하고 `D1 + D2`를 먼저 수행한 결정이 정확했음을 뒷받침한다.

---

### ③ `valid_rn132152` 무효화 및 `e22` valid 재현율 하락 감사
- **원인 (`pgl-gpu` 읽기 전용 감사):** `epoch_22` valid CDS 재현율이 `e20` 대비 `0.857 → 0.798`(`-0.059`, TP bp `42,752 → 39,815`)로 하락한 주원인은 **`valid_rn132152`**(`Ppatens`, 참조 유전자 3개, `4,350` CDS bp) 1개 창이 `invalid_gff`로 거부되었기 때문이다.
  - 해당 창의 Gene 2(`<tx3>`)가 `tx 1`과 `tx 2`에 **완전히 동일한 이소폼 구조**(`five_prime_UTR1|CDS1|...|CDS16|three_prime_UTR1`)를 중복 출력해 `gsf_txnum_normalize.normalize_block:84`(`duplicate isoforms`)에서 차단되었고, 이로 인해 e20 당시 이 창에서 얻던 `3,224` (`P`) / `3,353` (`v2s`) TP bp 및 `30`개 (`v2s`) 일치 경계가 일괄 0 처리되었다.
- **나머지 11개 valid 창 비교 (`ref_bp = 45,563`, `b_ref = 428`, `i_ref = 217`):**
  - `P` CDS P/R: `0.8447 / 0.8675` (e20) → **`0.8517 / 0.8738`** (e22, **`+287` TP bp**)
  - `v2s` 경계 P/R: `0.5968 / 0.6121` → **`0.6337 / 0.6145`**
  - `v2s` 정확 엑손(interval) R: `0.4608` (`100`) → **`0.4931` (`107`, `+7` 엑손)**
  - `v2s` CDS bp P/R: `0.8722 / 0.8815` → **`0.8783 / 0.8861`** (**`+213` TP bp**)
- **결론:** `valid_rn132152` 1창의 중복 이소폼 출력을 제외하면 **`epoch_22`는 `epoch_20`보다 모든 지표에서 일관되게 우월**하며, 배포 체크포인트 선택은 타당하다.

---

### ④ `ISSUE T1` 코퍼스 겹침 · 마스킹 감사 (`pronghorn` `b5_full_b6_v1.db`)
- **핵심 발견 (`5,663`개 겹침 `train` 행 감사):**
  - `valid`/`test` 고유 유전자가 `train` 분할에 유입된 사례는 **`0`건**이며, 모든 `5,663`개 겹침 `train` 행(`valid_only 2,051`, `test_only 3,612`)은 `100%` `'train'` `1,032,192`-nt `tile_blocks` 내부에 위치한다. **`COHORT_E12` valid 12창의 겹침도 `0 / 12`**로, 학습된 B6 가중치 오염 및 기존 A2 60창 결과 왜곡은 없다.
  - **원인 메커니즘:** `61,440`- / `129,024`-nt 타일이 블록 경계를 걸칠 때 `gc.tile_split`이 타일 전체를 `valid`/`test`로 승격시키지만, 단방향 마스킹(`SPLIT_RANK[gene_split] > SPLIT_RANK[tile_split]`) 규칙 때문에 인접 `'train'` 블록 돌출부의 `train` 유전자(`gene_split = 'train'`)가 마스킹되지 않은 채(`3,881/5,663`행이 CDS 직접 공유, 이 중 `3,837`행은 공유 CDS `0% N`) `valid`/`test` 타일에 함께 라벨링된다.
  - **영향 범위:** **`valid` `901 / 25,801`행(`3.49%`, 고유 유전자 `1,364 / 22,713 = 6.01%`)**, **`test` `1,746 / 48,343`행(`3.61%`, 고유 유전자 `2,304 / 54,265 = 4.25%`)**에 무마스킹 `train` 유전자가 포함된다.
  - **필수 조치:** 논문 벤치마크 또는 전체 `valid`/`test` 채점 시 **경계 돌출 타일 제외 또는 `gene_split in ('valid', 'test')` 필터링**이 필수이며, 차기 코퍼스 빌드 시에는 양방향 마스킹을 적용해야 한다.

---

## 3. Nature Biotechnology / Nature Methods 투고 전략, 5대 갭, 실행 로드맵 & 소요 시간

### 3.1 NBT / Nature Methods 투고 기준 5대 갭 요약
| 갭 | 현재 상태 (2026-12-01) | 투고 충족 수준 / 요구 조건 |
|---|---|---|
| **1. 단일 염기 · 정확 엑손 성능** | De novo 끝자리 `~0.12–0.14`, `v2s` 적용 후 valid 경계 R `0.528`, 정확 엑손 R `0.423` (11창 기준 `0.493`) | 모티프 사후 보정(`v2s`) 의존도 축소 및 모델 자체의 1-bp 경계/정확 엑손/다중 엑손 전사체 F1 대폭 제고 |
| **2. Evidence-ON vs OFF 이득 입증** | B6는 Evidence-ON으로 학습했으나 A2 평가는 모두 `b6_denovo`만 측정; C2(Evidence-OFF)는 e4 중단 | **동일 `epoch_22`에서 Evidence-ON vs de novo 직접 정면 비교** + (필요 시) 충분한 에포크의 C2 대조로 증거 통합의 독자적 이득 정량 입증 |
| **3. 독립 · 미학습 종 대규모 벤치마크 (+ T1 필터)** | 60창 5회 재사용 (`COHORT_E12`), `ISSUE T1` 경계 돌출 `3.5–3.6%` 확인 | **`T1` 클린 필터** 적용된 holdout 분할 + **미학습(unseen) 식물 2~3종** 대규모 벤치마크에서 SOTA 비교 |
| **4. 다중 이소폼 차별화** | 다중 이소폼 예측 극소수(주로 2 bp UTR 이동), e22 `valid_rn132152`는 중복 이소폼으로 `invalid_gff` | 중복 이소폼 방지/정규화 및 대안 스플라이싱(CDS 차이 이소폼) 정량 평가(기존 도구 대비 차별화 핵심 근거) |
| **5. 전장 GFF3 파이프라인 + phase 재계산** | `v2s` 보정 후 저장된 phase 문자가 33–35/55(train), 29/39(valid)에서 불일치 | 전장 염색체 슬라이딩 타일링 · 유전자 병합 · 중복 제거 · **CDS phase 재계산**이 통합된 end-to-end GFF3 생성기 |

### 3.2 단계별 실행 로드맵 · 소요 시간 · GPU 예산
현재 DeltaAI 잔여 잔액은 **530 GPU-h**, 로컬 워크스테이션/lab GPU 서버(`pgl-gpu`) 활용이 자유롭므로 **"0 GPU-h 탐색/기준선 확보 → 소규모 과적합 게이트 → 선별적 DeltaAI 학습 → 대규모 벤치마크"** 순서가 가장 안전하고 비용 효율적이다.

1. **Step 0 — 병목 진단 (`D1 + D2`) [완료, ~1시간, 0 DeltaAI GPU-h]**
   - `pgl-gpu`에서 `epoch_22` 대상 `D1 + D2` 완료 → **인코더 정보 보존 / 디코더 경계 오프셋 활용 병목 확정**.
2. **Step 1 — Evidence-ON vs de novo 직접 비교 & T1-클린 Helixer 정면 비교 [완료 (2026-12-01), 0 DeltaAI GPU-h → [STEP1_BENCHMARK_REPORT_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md)]**
   - **코호트 (`T1`-clean `N = 180`):** `gate1=7,851 → gate4=369 → gate5a=368 → gate5c=92 exact_fasta + 88 tier2_masked = 180` (`COHORT_E12` 겹침 `0/60`; `with_chains=29`, `tracks_only=62`, `no_evidence=89`).
   - **핵심 결과 (`epoch_22 + P + v2s + phase_fix`):**
     - **Evidence-ON vs De Novo (`all_180`):** `b6_evidence_v2s`가 모든 지표에서 유의 개선 (`cds_bp_f1` `0.6192 → 0.6570`, `Δ=+0.0372` CI `[+0.0073,+0.0697]`; `boundary_f1` `0.4206 → 0.4740`, `Δ=+0.0535`; `interval_f1` `0.3134 → 0.3792`, `Δ=+0.0657`; `cds_tx_exact` `0.1124 → 0.1559`, `Δ=+0.0438`; `intron_chain_exact` `0.1013 → 0.1577`, `Δ=+0.0570`). `no_evidence`(`N=89`)는 모든 지표 차이 `0.0000`으로 인과 통제 통과.
     - **vs Helixer (`land_plant.h5`):** B6는 **`cds_bp_f1`에서 Helixer를 유의 우위**(`0.6570` vs `0.5284`, `Δ=+0.1303` CI `[+0.0474,+0.2162]`, `exact_fasta_92` `0.6173` vs `0.5351`), `boundary_f1`은 동등권(`0.4740` vs `0.4930`, NS; `with_chains` `0.6091` vs `0.5978`), 반면 **정확 엑손·전사체·인트론체인 F1**은 Helixer가 우위(`interval_f1` `0.4711` vs `0.3792`, `cds_tx_exact` `0.3177` vs `0.1559`, `intron_chain_exact` `0.3254` vs `0.1577`).
     - **`v2s + phase_fix` 및 끝자리 병목:** `v2s`로 `dist_median` `11/8 → 0`, `phase_fix`로 CDS phase 불일치 `93/90 → 0`건 해소. 그러나 teacher-forced `novel_fe1`은 Evidence-ON에서도 **`0.1304`**(`with_chains` `0.1248`)에 머물러 Step 2 디코더 1-bp 병목 해소가 최우선 과제로 확정됨.
3. **Step 2 — `D1+D2` 기반 디코더/좌표 출력 타깃 개선 [게이트 완료 (2026-12-02), 0 DeltaAI GPU-h → [STEP2_GATE_REPORT_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md)]**
   - **단위 테스트 & Gate 2A 4-arm ablation (`train_gate2a_72`, `dev_valid_48`, `pgl-gpu`):** `test_step2_coord_model.py` (`ALL_STEP2_UNIT_TESTS_PASSED`, zero-gate parity `0.00e+00`) 통과. 4-arm 비교(`A0` 연속학습, `A1` cross-attn 6-bp 감독, `A2_explicit_1bp_ptr_poe`, `A3` mixed-radix) 중 **`A2`**만 유일하게 `dev48` `novel_fe1`을 `0.1178 → 0.6848`·`raw boundary_f1`을 `0.2702`로 돌파(`A0/A1/A3` raw `bf1 = 0.000–0.028`).
   - **4대 수정 후 Gate 2B (`train_gate2b_2400` = 코퍼스 `1.2%`, `240` joint upd, peak `7.65 GB`, `2,224s`):** `best@240`에서 `dev12` `invalid` `6/24 → 0/12`, `raw_bf1 = 0.5419`, `bnd_role_f1 = 0.266`, `empty_ctrl_fp = 0/12`.
   - **`STEP1_COHORT_180` 순수 `de novo` 전향 평가 (`best@240`):**
     - **성공:** `novel_fe1` **`0.1304 → 0.7793`**, `{0,9}` 편향 **`0.5673 → 0.1971`**, 무보정 `step2_denovo` `0-bp` 비율 **`3.05% → 56.49%`** (`v2s` `60.70%`), `dist_median = 0 bp`, `raw boundary_f1` **`0.0231 → 0.3712`** (`Δ=+0.3481` CI `[+0.2872,+0.4090]`), `interval_f1` **`0.0000 → 0.2477`**. `exact_fasta_92`에서는 `step2_denovo_v2s`(`bf1=0.3852`)가 `b6_denovo_v2s`(`0.3667`)를 포인트 추정치에서 상회.
     - **잔존 한계:** `all_180`에서 `step2_denovo_v2s`는 Helixer에 여전히 열위(`bf1` `0.3991` vs `0.4930`, `interval_f1` `0.2894` vs `0.4711`, `cds_tx_exact` `0.0841` vs `0.3177`, `ic_exact` `0.0974` vs `0.3254`). 원인: `240` updates / `1.2%` 코퍼스에서 `ptr_p0_acc(0/±50)`가 `0.250 / 0.363`에 머물고 `24.8%` `>50 bp` 경계 오차, `48` empty + `12` invalid(중 `7`건 Alt-UTR feature content 중복)로 인한 recall 하락(`0.4969` vs `0.5678`), Evidence-ON 미결합.
   - **다음 분기 (`Step 2.5r V2` 게이트 통과 및 `Step 3` 본학습 제출 완료, 2026-12-02):**
     - **Step 2.5 V1 (`Step25BiPtrModel`, `0` DeltaAI GPU-h):** `10,000`창 `T1`-clean 다중종 학습으로 `step25_evidence_v2s` (`0.4959 / 0.4007`)가 `b6_evidence_v2s`를 상회했으나 `de_novo`가 `0.4126 / 0.3095`로 Hard Gate `6/8` 미달(`ALL_PASSED: False`) → **DeltaAI 제출 전 Hard Stop**. 읽기 전용 진단에서 전층 디코더 미세조정으로 인한 `cds_bp_f1` 망각(`0.6192 → 0.5684`)과 `seg/bnd` 피드백·직접 원시 DNA Conv 미결합 원인을 규명함.
     - **Step 2.5r V2 (`Step25BiPtrModelV2`, `0` DeltaAI GPU-h → `8/8 ALL_PASSED`):** 원시 DNA `Conv1d(k=9)`, `seg/bnd -> m_enriched` 사전편향 보정 피드백, 33차원 구조 전이 포인터 점수 및 무망각 선택적 동결(`201.3M` params)을 적용해 **`STEP1_COHORT_180` 순수 전향 게이트 `8/8 ALL_PASSED`** 달성([STEP25_GATE_REPORT_20261202.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP25_GATE_REPORT_20261202.md)): `ptr_p0_acc(0bp) = 0.4694` DN / `0.4841` EV (`with_chains` `0.5552`), `bnd_role_f1_cal = 0.4111` DN / `0.4492` EV, `step25_denovo_v2s = 0.6288 / 0.4853 / 0.3917` (Helixer `bf1 0.4930` 동등권; `all_no_evidence` 전 지표 Helixer 상회), `step25_evidence_v2s = 0.6730 / 0.5414 / 0.4610` (무보정 `step25_evidence` `gffcompare cds_only` `67.21% / 50.74% / 52.81%`로 Helixer `52.80% / 47.38% / 49.23%` 상회), `empty_ctrl_fp = 0/12`, `after_mismatch_genes = 0`.
     - **Step 3 본학습 제출 (`DeltaAI ghx4` job `3714718` PENDING, 상한 `144` GPU-h / 잔여 `530` 중 `>= 386` GPU-h 보존):** `L > 65535` halo-cuDNN(`2.18s`/step) 적용 후 `T1`-clean 3-tier 매니페스트(`n_train = 190,808`, `n_valid_clean = 240`, sha256 `3403df30...`) 및 컨테이너 `--dry-run`(`STEP3_DRY_RUN_PASSED`)·`sbatch --test-only` 통과 뒤 단일 잡 제출 완료(`15:21 PST` 확인 시 `PENDING Priority`, 예상 시작 `2026-12-03T17:28:53 CST`).
     - **CloudBank 이관 · 48 GB GPU 실측 요약 (`12-02`):** Eager PyTorch DDP 코드(`train_step3_ddp.py`)와 `38.5 GB` 사전 캐시 번들(`corpus 23G`, `obs_cache 7.9G`, `genomes 4.1G`, `e22 2.1G`, `repo/ops ~1.4G`)로 `x86_64` 클라우드(`AWS p4de.24xlarge` 등 `80 GB` A100/H100)에 즉시 이관 가능. 단 `pgl-gpu` 실측 결과(`L = 129,024`: `Hyena 10..11` `21.70 GiB`, `Hyena 8..11` `23.54 GiB` OOM) 상 `48 GB`(`L40S`) 구동에는 `Hyena 8..9` 동결 또는 gradient checkpointing 필요.
4. **Step 3 후속 평가 · 전장(Whole-Genome) 파이프라인 · 다종 SOTA 벤치마크 [대기 중]**
   - **파이프라인:** 전장 염색체 타일 병합, 중복 이소폼 처리, `v2s` 및 **CDS phase 재계산**을 통합한 유효 GFF3 출력 파이프라인 구축.
   - **다종 벤치마크:** 학습 코호트 holdout(`T1`-clean) + **미학습(unseen) 식물 2~3종**에서 **Helixer, Tiberius, BRAKER3, GALBA**와 정면 비교.
   - **평가지표:** GFFCompare(base / exon / intron / intron-chain / transcript / locus F1), **BUSCO**, **OMArk**, 대안 이소폼 정확도, 증거 조건별(de novo vs short-read/long-read/protein) 성능 곡선 및 생물학적 실전 검증 사례(예: 기존 주석 오류 보정·신규 이소폼/유전자 발굴) 구축.

---

## 4. 저자 의사결정 체크리스트

1. **[완료] Step 1 (Evidence-ON vs de novo + T1-clean Helixer 비교, 0 DeltaAI GPU-h):**
   - `T1`-clean `N=180`(`exact_fasta=92`, `COHORT_E12` 겹침 `0/60`) 완료 → [STEP1_BENCHMARK_REPORT_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP1_BENCHMARK_REPORT_20261201.md).
2. **[완료] Step 2 게이트 (`A2_explicit_1bp_ptr_poe`, Gate 2A/2B + `N=180` 순수 `de novo`, 0 DeltaAI GPU-h):**
   - `novel_fe1` `0.1304 → 0.7793`, 무보정 `boundary_f1` `0.0231 → 0.3712` (`0-bp` `3.05% → 56.49%`, `exact_fasta_92` `v2s` `0.3852 > b6_denovo_v2s 0.3667`), 그러나 `ptr_p0_acc(0/±50) = 0.250/0.363` 및 recall(`48` empty + `12` invalid)로 Helixer(`tx=0.3177`, `ic=0.3254`) 추격 미달 → [STEP2_GATE_REPORT_20261201.md](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/STEP2_GATE_REPORT_20261201.md).
3. **Step 2.5 (`0` DeltaAI GPU-h) vs Step 3 (`T1`-clean 전체 코퍼스 `A2` 본학습, DeltaAI GPU-h 승인 필요) (다음 의사결정):**
   - 먼저 `pgl-gpu`에서 (a) Alt-UTR feature-content 중복 정규화로 `invalid 9/12` 중 `7`건 회수 여부, (b) `ptr_p0_acc` 장기 수렴 한계 및 `A2` Evidence-ON 결합 게이트를 `0` DeltaAI GPU-h로 검증할지, 그리고 잔여 **`530` DeltaAI GPU-h**의 Step 3 본학습 투입 범위 승인 여부.
3. **`ISSUE T1` 평가 필터 & 차기 코퍼스 규칙:**
   - 앞으로의 모든 코퍼스 단위·논문 벤치마크 평가에서 `gene_split in ('valid','test')`(또는 경계 돌출 타일 제외)를 필수 게이트로 채택할지.
4. **`merged/b6_v1` (`732 GiB` on pronghorn) 유지/이관:**
   - DeltaAI HDD에 동일 해시 사본이 존재하는 `merged/b6_v1`을 pronghorn에 유지(Evidence-ON 재디코딩 편의)할지 이관/정리할지.
5. **로컬 작업 변경분 커밋 여부:**
   - `notes/b6_wp5_prep_20261022/`(본 보고서·`lowdigit_diag_20261201/`·`PROGRESS.md` 등), `.atl/`, `ISSUE.md` 변경분을 로컬 브랜치에 기록 커밋할지(지시 전까지 미커밋 유지).
