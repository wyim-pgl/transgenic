# resume — pointer

현재 상태 스냅샷의 정본은 [.atl/resume.md](.atl/resume.md) 이다 (맨 위 **2026-12-09 PST Context Handoff 스냅샷**). 읽는 순서:
[AGENTS.md](AGENTS.md) · [CLAUDE.md](CLAUDE.md) · [README.md](README.md) →
[.atl/resume.md](.atl/resume.md) → [.atl/todo.md](.atl/todo.md) ([TODO.md](TODO.md)) →
[ISSUE.md](ISSUE.md) → [.atl/quarantine.md](.atl/quarantine.md) ([QUARANTINE.md](QUARANTINE.md)) →
[.atl/intent.md](.atl/intent.md) ([INTENTION.md](INTENTION.md)) → [mydocs/orders/20261209.md](mydocs/orders/20261209.md) →
[PROGRESS.md](notes/b6_wp5_prep_20261022/PROGRESS.md).

## 2026-12-09 핸드오프 요약 (세션 재개 시 최우선 확인)
- **Git / 검증 상태:** 브랜치 `main`, `HEAD = 0fe5ad7` (`test_audit_ep4_phase_a.py` 로컬 `32 passed, 1 skipped`, `pgl-gpu` `33/33`). `/context-handoff` 규정에 따라 핸드오프 문서·`chr4_ev_seggate` 수집분은 미커밋 상태.
- **`#72` Phase B2 `Chr4 EV B2+seg050` (`task-2692`) 완료 (`exit 0`, `5h51m54s`):** `ev_b2_raw` `0.8731 / tx 0.3574 / Ref 3,350 (pre-merge 1,740)` → **`ev_b2_seg050` `cds_bp_f1 0.8847 / tx 0.3637 / ic 0.3591 / Ref 3,325 / BUSCO 11.6% (269) / OMArk A:88.78%`** (Ep2 `0.8801 / 0.3480 / BUSCO 263` 대비 전면 개선; `PARITY_OK`). 요약 파일은 `notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/results/ep4_3727029_phase_b_20261209/chr4_ev_{b2,seggate}/`로 이관 완료.
- **최신 완료 상태 (`2026-12-09/10`, 활성 GPU 작업 `0`건):** `#72` Phase B2 `Chr4 DN D2+seg050` (`task-2894`, `6h8m52s` 정상 완료 `0.8967 / tx 0.2683 / ic 0.2789 / Ref 3,453 / pre-merge 1,384 / BUSCO 257 / OMArk A:86.53%`) 및 `EV B2+seg050` (`0.8847 / tx 0.3637 / BUSCO 269`) 전체 완료; `#74` `CandC` CPU 4종 OOF 완료; `#73` Track B 재학습 파이프라인(`step3_trackb_retrain_20261209/`) 구현 및 실 `451.5M` CPU 스모크 통과(GPU 제출 승인 대기).
- **다음 작업:** `#73` Track B GPU 재학습 실행 승인 및 `#75`–`#78` 저자 결정([.atl/resume.md](.atl/resume.md), [.atl/todo.md](.atl/todo.md)).
- 반복하지 않을 접근의 현재 정본은 [.atl/quarantine.md](.atl/quarantine.md) 이며, 루트 [QUARANTINE.md](QUARANTINE.md) (대소문자 비구분 파일시스템상 `quarantine.md` 동일 파일)은 2026-10-12 이전 기록 + 현재 정본 포인터다.
