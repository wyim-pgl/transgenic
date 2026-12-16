# TODO — pointer

할 일은 [.atl/todo.md](.atl/todo.md) 맨 위에서 확인한다. 실패한 접근과 재검토 조건은 [.atl/quarantine.md](.atl/quarantine.md)에 남긴다.
관련 문서: [ISSUE.md](ISSUE.md) · [.atl/resume.md](.atl/resume.md) · [mydocs/orders/20261209.md](mydocs/orders/20261209.md).
이 파일은 안내용이며 상세 내역을 중복 복제하지 않는다.

## 과거 실행 이력 (2026-12-09/10 기준)
1. **로컬·CPU 실행 가능 항목 0건 (`#72` Phase A/B1/B2 전체 완료):** `Chr4 EV B2+seg050` (`0.8847 / tx 0.3637 / BUSCO 269`) 및 `Chr4 DN D2+seg050` (`0.8967 / tx 0.2683 / Ref 3,453 / BUSCO 257`) 완료 및 [`chr4_dn_seggate/`](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/ep4_3727029_phase_b_20261209/chr4_dn_seggate/) 집계 완료.
2. **`#74` (`CandC`) 완료 & `#73` (`step3_trackb_retrain_20261209/`) 사전 검증·`ponytail-review` 1~6 수정 완료:** [`DEV_BOUNDARY_AND_DAG_DIAG_20261207.md`](notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §10c 참조; `8/8` + `41` (`37` on `pgl-gpu`) 단위 테스트·실 `451.5M` 저장/재개 `0`-diff 일치(`REAL_451M_48GB_RESUME_PARITY_OK`) + `0` GPU `dev`/`Chr4` 분해(`ELAPSED=81.52s`, `JSON_EXACT_MATCH_OK`) 검증 완료. DeltaAI `#73` 승인(`160 GPU-h` 상한)에 따라 `#72`/`#74` 종결 및 `ghx4-interactive` 스모크 진행 중(`#75`–`#78` 보류/대기).
