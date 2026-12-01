# B6 A2 마지막 구간(에포크 21–22) 설계안 (2026-11-20, 초안, 저자 승인 전)

상태: 설계만 했다. sbatch 작성, 테스트, Codex 검토, 제출은 하지 않았다. GPU 작업은 저자가 GPU-h를 명시해
승인한 뒤에만 제출한다(CLAUDE.md "GPU").

## 1. 확인한 사실 (DeltaAI `repo_b6_a2_a4b37ca`, 11-20 직접 읽음)
- `configs/b6_400m_win_v3.json`: `max_epochs` 22, `patience` 3.
- 에포크당 rank별 micro-batch는 49,194개이고 누적(accumulation)은 24다. 에포크 끝의 update 번호는
  `floor(49194·e/24)`이다.
  - 에포크 21: 43,044 (pending micro 18)
  - 에포크 22: 45,094 (pending micro 12)
- 학습 루프(`train/train_HyenaTransgenic_B6.py` 1005–1066행): `for epoch in range(start_epoch, max_epochs)`가
  끝나면 `{"done": True, "reason": "max epochs"}`를 돌려주고 `layout.mark_done()`이 `TRAINING_DONE`을 쓴다.
  - 끝에서 남은 micro-batch를 따로 적용(flush)하는 코드는 없다. 에포크 22의 마지막 12개 micro-batch의
    기울기는 모델에 반영되지 않는다. `epoch_22` 모델은 update 45,094 시점의 가중치다.
  - 이것은 지금 코드의 기존 동작이다. 바꾸면 결과가 달라지므로 바꾸지 않는다.
- `--stop-at-global-step`은 그 update가 에포크를 닫을 때만 `epoch_NN`으로 멈춘다. 45,094는 update로는
  에포크 22의 마지막이지만 12개가 pending이라, STOP=45094로 주면 에포크 종료 평가 전에 `latest_state`로
  멈춘다. 43,044도 같다(pending 18). 그래서 기존 `b6_continue_link.sbatch`(sha256 ac1734e0…)는 두 값을
  거부한다.
- STOP 없이 `epoch_20`에서 재개할 때: `_resume_stage_state`는 stopper가 소진(bad_epochs ≥ patience)된
  경우에만 거부한다. 지금 stopper는 bad_epochs 0, best 0.48729(에포크 20)이므로 재개된다.
- 조기 종료 규칙: 남은 에포크가 2개이고 bad_epochs가 0이라, 두 번 다 나빠져도 2 < 3이다. 이 구간에서
  조기 종료는 일어날 수 없다. 끝은 항상 "max epochs"다.
- wrapper(40c96b8)는 이미 `epoch_22`를 "stage_stop 없이 온 것"만 받도록 되어 있다. companion 목록에도
  43044와 45094가 들어 있다(기존 sbatch의 `--epoch-step-companions`).
- 최근 구간 실측(3613806): 에포크당 11.3 h, 첫 에포크는 시작·재생(replay)을 포함해 11.5 h.
  de novo 검증 손실 0.4996 → 0.4942 → 0.4902 → 0.4873 (에포크 17–20, 매번 최저).
- 예산: 연장 구간 누적 ≈ 548 GPU-h (184.2 + 182.0 + 181.4), 명시 한도 ≤ 672. 마지막 구간은 ≤ 96으로
  적어 두었다. 계정 `bilv-dtai-gh` 잔여 621 GPU-h(11-20 `accounts`).

## 2. 선택지
### A. STOP 없는 마지막 구간 (권장)
`b6_continue_link.sbatch`에서 파생한 새 `b6_final_link.sbatch`를 만든다. 차이는 세 가지다.
1. `--stop-at-global-step`을 넘기지 않는다(`MODE=final`, `STOP` 환경변수 없음). trainer가 max_epochs에서
   스스로 끝내고 `TRAINING_DONE`을 쓴다.
2. 시작 전 조건: `epoch_20/meta.json`이 global_step 40995, pending_micro 0이고 `STAGE_STOP.json`이 40995
   기록이며 `TRAINING_DONE`이 없다.
3. 종료 검사(payload 자체 표시로 판정, Slurm 상태로 판정하지 않음):
   - `TRAINING_DONE`이 있다.
   - `epoch_21`과 `epoch_22`의 파일 세트가 완전하다(기존 검사와 같은 7+3개 파일, 비어 있지 않음).
   - `epoch_21/meta.json`: global_step 43044, pending_micro 18. `epoch_22/meta.json`: global_step 45094,
     pending_micro 12, `stage_stop` 없음.
   - companion `step_43044`, `step_45094`가 각 epoch를 가리킨다.
   - `STAGE_STOP.json`은 40995 기록 그대로다(새 stage stop 없음).
   - `BRIDGE_REPLAY.json` equal.
   - train.log의 epoch_end 21, 22 두 줄.
- 결과: 실행이 계획한 22 에포크로 끝난다. `best`는 검증 손실이 가장 낮은 에포크다.
- 절차: 테스트 먼저(`test_final_sbatch.sh`: 기존 sbatch에서는 실패, 새 sbatch에서는 통과) → Codex 검토 →
  DeltaAI에 읽기 전용 ops 폴더로 배치 → `sbatch --test-only` → 저자 승인 → 제출.
- trainer 코드는 바꾸지 않는다(`repo_b6_a2_a4b37ca` 그대로).

### B. 에포크 20에서 끝낸다
- GPU를 더 쓰지 않는다. 다만 검증 손실이 매 에포크 내려가는 중이고 조기 종료 규칙도 걸리지 않았다.
  등록된 계획(max_epochs 22)과 달라지므로 계획 변경으로 기록해야 한다. `TRAINING_DONE`은 쓰이지 않는다.

### C. 에포크 21에서 한 번 더 끊는다
- 43,044가 에포크를 닫지 않아 지금 코드로는 불가능하다. trainer를 고쳐야 하고 결과 동일성 증명이
  필요하다. 얻는 것이 없어 권하지 않는다.

## 3. 시간과 예산 (A안)
- 예상 소요: 11.5 + 11.3 ≈ 22.8 h, 마지막 평가·저장 포함 약 23 h.
- 적어 둔 ≤ 96 GPU-h는 4 GPU × 24 h다. 여유가 1 h 정도라 빠듯하다. 시간 제한에 걸리면 USR1 처리로
  `latest_state`를 쓰고 멈추므로 잃는 것은 없지만, 구간이 하나 더 필요해진다.
- **권장: 시간 제한 28 h (≤ 112 GPU-h).** 실제 사용은 약 92 GPU-h로 예상한다. 누적 상한은 548 + 112 =
  660 ≤ 672이고, 계정 잔여 621 GPU-h 안이다.
- 대안: 24 h (≤ 96 GPU-h, 원래 적은 값). 한 번에 끝나지 않을 위험이 있다.

## 4. 끝난 뒤
- 에포크 21·22 체크포인트는 `fetch_a2_ckpts.sh B6 … 43044 45094`로 받을 수 있다(표에 이미 있음).
- 에포크 22 평가는 출력 전에 새 등록이 필요하다(에포크 20 등록의 치환 방식. 같은 60개 구간의 다섯 번째
  재사용이라는 점을 적는다). 11-20 저자 결정에 따라 생산 디코더는 P, 경계 보정은 v2s다.

## 5. 저자에게 묻는 것
1. A안으로 진행할지.
2. 시간 제한과 예산: 28 h(≤ 112 GPU-h, 권장) 또는 24 h(≤ 96 GPU-h).
3. 승인하면 sbatch 작성 → 테스트 → Codex 검토 → `--test-only`까지 하고, 제출 직전에 한 번 더 확인받는다.
