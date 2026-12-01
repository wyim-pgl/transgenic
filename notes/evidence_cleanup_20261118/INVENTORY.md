# pronghorn `evidence/` 인벤토리 (a) — 2026-11-18

대상: `/data/gpfs/assoc/pgl/data/Transgenic/evidence` (`$E`), 그 안의 `$PREP=b6_prepare_20260925`.
이 단계는 **읽기 전용**이었다. 지우기·옮기기·권한 변경 없음. 권고는 제안이고, 결정은 사용자 몫이다.

**도중 변경 (11-18 21:13 PST, 사용자 결정):** `b6_prepare_20260925`를 뺀 모든 폴더를 pgl-gpu로 옮기는 job
**6270398**이 시작됐다(큰 것부터, tar → `gpu:/data/sda1/wyim/archive/transgenic_evidence_20261118/<name>.tar`,
sha256 + `tar -d` 확인 후 원본 삭제, 영수증 `/data/gpfs/assoc/pgl/data/disk_survey_20261118/tg_evidence_to_gpu/RECEIPT.tsv`).
그래서 §2는 "어디로 갔나 / 복원이 필요한 경우"에 맞췄고, 권고는 §1 (`b6_prepare` 하위 항목)에 집중했다.

크기 단위: GiB, `du -sx` (GPFS 디스크 사용량). 근거 파일은 모두 `job_outputs/`에 있다(§4).

## 0. 합계

### `b6_prepare_20260925` (2,747 GiB) — 권고별

| 권고 | GiB | 항목 |
|---|---:|---|
| 유지 | 123 | corpus 22.2 · obs_cache/train_v1 + mmap_v1 57.9 · wp2c_b6_v1 19.0 · metadata 18.4 · source*/duckdb_runtime/logs/inputs/intervals/zero/bindings/스크립트 등 5.8 |
| pgl-gpu로 tar 이관 (3613806 종료 후) | 1,451 | production C0 28개 본체 1,344.3 · production HSP 9종 106.7 |
| 삭제 후보 | 440 | 병합에 안 쓴 C0 15개 188.3 · dryrun_20260929 174.9 · hsp_v3 실패/대체 73.5 · obs_cache oom 3.7 |
| 판단 보류 (저자) | 732 | merged/b6_v1 (DeltaAI HDD에 같은 해시 사본) |

### `b6_prepare` 밖 39개 폴더 (2,220 GiB, `DONE_TG` 측정)
사용자가 이미 **전부 pgl-gpu 이관**으로 결정했고 job 6270398이 진행 중이다. 이 중 B6 C0/WP5가 경로·해시로 기록한
폴더는 §2에 복원 계획과 함께 표시했다.

## 1. `b6_prepare_20260925` 하위 항목

공통 사실 (이번에 확인):
- **학습이 실제로 읽는 것:** `corpus/freeze.json`, `bindings/train_v1.pronghorn.json`, `verify_record`는 `b6_prepare` 밖 경로를
  하나도 참조하지 않는다(grep 결과 `b6_prepare_20260925`만). DeltaAI `verify_inputs`는 병합 DB, corpus, obs cache, interval
  manifest, zero list, C0 `.PROVENANCE.txt`/`.sha256` 사이드카만 재해시하며, DeltaAI에는 C0 DB 본체와 상위 정렬 파일이 없는데도
  PASS했다(3345916, 10-09, 782 s, record_sha256 `56d4849e…`). 따라서 **에포크 21–22 학습에는 `$PREP`의 corpus·obs_cache·
  intervals·zero·bindings와 DeltaAI 사본만 필요하다.**
- **C0 사이드카가 상위 입력을 해시로 기록한다:** C0 `.PROVENANCE.txt`의 `inputs`에 상위 파일의 절대경로 + sha256이 있다
  (예: Gmax protein C0 → `protein_alignments_a19/Gmax/Gmax.protein.gff.gz` sha `d91d2325…`). 이는 출처 기록이며, 학습 시점에
  다시 열지는 않는다. C0를 다시 만들 때(논문 재현)만 그 경로에 같은 바이트가 있어야 한다.
- **C0 `align/` 심링크 1,737개가 `$PREP` 밖을 가리킨다:** longread_align_v1 1,580 · audit_align_v1 105 · est_align 52
  (`b6prep_symlink_targets_by_folder.tsv`). 이관이 끝나면 모두 끊어진 링크가 된다. 학습·검증은 이 링크를 쓰지 않는다
  (DeltaAI에서는 끊어진 링크 408개를 지운 뒤 PASS: `removed_dangling_symlinks_20261004.txt`).

| 항목 | GiB | 무엇인가 (날짜, 만든 job) | 누가 쓰나 / 해시 결속 | 다시 만들기 (비용) | 다른 곳 사본 (해시 확인) | 권고 + 근거 |
|---|---:|---|---|---|---|---|
| `merged/b6_v1` | 732.3 | 28개 C0 병합 evidence DB `evidence_c0.db` (10-02, `merge_prod.sbatch` b6_merge_prod, 7.1 h·113 CPU-h) | **hash-bound**: bindings evidence_sha256 `22af410f…`. pronghorn bindings가 이 경로를 가리킴 | C0 28개가 있으면 7 h. C0 없으면 수천 CPU-h | DeltaAI HDD `merged/b6_v1/evidence_c0.db` 같은 크기, DeltaAI 재해시 `22af410f…` PASS (10-09). pronghorn 오늘 재해시: §3 | **판단 보류**: 학습은 DeltaAI 사본을 쓰므로 옮길 수 있으나, pronghorn 쪽 유일한 두 번째 사본이고 pgl-gpu는 백업 없는 단일 디스크다 |
| `c0/` production 28개 | 1,344.3 | 종×소스 C0 DB (09-25~10-02; ONT C0 최대 43 h, HSP 포함 전체 ≈4,000 CPU-h: b6_ont_c0 1,794 · b6_c0_n100 412 · b6_c0_n500 219 · b6_pb_c0 212 · b6_prot_c0 204 · b6_est_c0 9) | DB 본체는 학습에 불필요(병합 DB에 들어 있음). 사이드카(`.PROVENANCE.txt`/`.sha256`)는 **hash-bound** (verify가 재해시) | 상위 정렬(이번 이관 대상)이 복원돼야 가능. ≈4,000 CPU-h, 수일 | DeltaAI nvme/HDD에는 **사이드카만** 있음. 본체 사본 없음 | **이관 (3613806 후)**: 재병합·재현용 보관본. `out/*.c0.db` 본체만 tar로 옮기고 사이드카는 제자리에 둔다 (verify_upstream이 `../../c0/...` 사이드카를 연다) |
| `c0/` 병합 미사용 15개 | 188.3 | 대체된 C0: Athaliana_ont_v1 22.7, **Athaliana_ont_v2.oom_6172713 89.1** (OOM 실패 보존본), Gmax_ont_v1 20.9, Sitalica_ont_v1 21.1, Vvinifera_pacbio_v1 13.5 / _n100 13.5, Gmax_est_v1 2.6, Vvinifera_est_v1·_n100 2.4, Vvinifera_ont_v2 1.0, Gmax_ont_v2 0.9, Bdistachyon_est_v1 0.6, 빈 것 3개 | `merge_prod.sbatch` INPUTS 28개에 없음. production protein C0의 est_c0 결속도 production EST C0(n100/n500/v1)를 가리킴 | 같은 스크립트로 가능 | DeltaAI에 사이드카만 | **삭제 후보**: 병합·결속 어디에도 없음. 단 oom 보존본은 CLAUDE.md "실패 출력 보존" 규칙 대상이라 사용자 확인 필요 |
| `hsp_v3/` production 9종 | 106.7 | EST↔protein HSP 투영 (09-26~10-02, b6_hsp 10 job 764 CPU-h, Gmax 2 d 4 h) | protein C0 입력 (C0 사이드카에 결속). 학습은 안 읽음 | 764 CPU-h, 최대 52 h | DeltaAI `hsp_v3_sidecars`(사이드카만) | **이관 (3613806 후)**: C0 재현에만 필요 |
| `hsp_v3/` 실패·대체 | 73.5 | Gmax.oom_6173591 29.8, Gmax.timeout_6172729 15.6, Vvinifera.superseded_n100 14.3, Osativa.timeout_6172700 10.6, *.cancelled_n50 3.2 | 없음 | — | 없음 | **삭제 후보**: 실패/취소/대체 출력 (보존 규칙 → 사용자 확인) |
| `dryrun_20260929` | 174.9 | 09-29 1종 병합·obs cache 사전시험 (bdistachyon 45.7, bdistachyon_limited 46.1, sbicolor_v8 83.1) | 진단용, 입력 아님 (PROGRESS 09-29 "운영 C0는 읽기 전용, 출력은 dryrun만") | 각 1 h 미만 (병합 시험 34 min) | 없음 | **삭제 후보**: 결과는 PROGRESS에 기록됨, 재생성 쉬움 |
| `obs_cache/train_v1` + `train_v1.mmap_v1` | 57.9 | 학습 observation cache (10-03, source_v17) + 메모리 매핑 파생 (10-05, 6188561, source_v20) | **hash-bound** (cache_manifest `11b4c757…`) | 수 시간 | DeltaAI nvme 같은 경로. 오늘 pronghorn 재해시 vs DeltaAI sha 목록: §3 | **유지**: 학습 입력 |
| `obs_cache/*.oom_*`, spill | 3.7 | 10-02/03 OOM 실패 시도 | 없음 | — | 없음 | **삭제 후보** (보존 규칙 → 사용자 확인) |
| `corpus/` | 22.2 | B6 코퍼스 DB + `freeze.json` (09-27, 6173268) | **hash-bound** (corpus `6583b1b2…`, freeze `302f6bbb…`) | 2.4 h | DeltaAI nvme·HDD. §3 | **유지** |
| `wp2c_b6_v1` | 19.0 | WP2c read_ends 11.1 · completeness 7.9 · admitted_chains (10-23~11-07) | WP5 평가 입력. completeness PROVENANCE가 `cage_v1` 경로를 기록 | 미측정 | 확인 안 함 | **유지**: WP5 진행 중 |
| `metadata/` (+ fix 2개) | 18.4 | C0 메타데이터 (ONT 15.1, PacBio 2.1, EST 0.3; 09-25/26) | C0 `align/` 심링크가 가리킴, C0 입력 | 수 시간 | 없음 | **유지**: 작고, C0와 함께 두는 게 재현에 유리 |
| 나머지 작은 것 | 5.8 | source* 33개 4.4 (규칙상 변경 금지), duckdb_runtime, logs, inputs, intervals, zero, bindings, boundary_v2s, wp5_*, 스크립트, `b6-integration-9f003e1.bundle` 68 MB | intervals·zero는 **hash-bound** | — | intervals·zero DeltaAI에 있음 | **유지** |

## 2. 이관 중인 `b6_prepare` 밖 폴더 — 복원이 필요한 것

이관 상태는 §2.1 표의 "새 위치" 열. 복원 명령(영수증 형식): `ssh gpu cat <tar> | tar -C $E -xf -` → 같은 절대경로·같은 바이트로
돌아오므로 C0 사이드카의 sha256 기록과 다시 맞는다.

**결론:** 이관 대상 중 **에포크 21–22 학습과 A2 평가에 필요한 것은 없다** (freeze·bindings·verify가 참조하지 않음, DeltaAI에는
애초에 없음, `notes/b6_wp5_prep_20261022/a2_e20_prep`·`probe_scripts`·`A2_RUN_DATA_MANIFEST.json`·E20 등록 문서에도 참조 없음).
복원이 필요한 경우는 (1) C0/HSP 재생성(논문 재현), (2) WP5 입력 manifest 재검증·WP2c 재실행, (3) WP5 채점 정렬 재사용이다.

### 2.1 폴더별

| 폴더 | GiB | 무엇인가 | B6 결속 | 복원 필요 시점 | 새 위치 |
|---|---:|---|---|---|---|
| audit_align_v1 | 563 | read 감사 정렬 BAM (N 기본값; b6_audit_align 184 job, 2,309 CPU-h) | C0 PROVENANCE `--audit-root`·inputs (461 언급), C0 `align/` 심링크 105, metadata 38 | C0 재생성 | 아래 갱신 |
| longread_align_v1 | 551 | ONT/PacBio long-read 정렬 | C0 `align/` 심링크 **1,580**, C0 PROVENANCE 395, inputs/*tasks.json 175 | C0 재생성 | |
| protein_alignments | 207 | miniprot 단백질 정렬 (a19 필터 이전) | C0 PROVENANCE 9 | a19 재생성 | |
| cage_v1 | 203 | CAGE fastq (SRA PRJNA562289, PRJNA1087576) + `CAGE_INPUTS.b6_v1.tsv` | **WP5_INPUT_SCORE_MANIFEST.json이 경로+sha 고정** (`CAGE_INPUTS…tsv` sha `8c3318df…`, fastq 6개 경로; fastq 해시는 "pending"), wp2c completeness PROVENANCE 5 | WP5 manifest 재검증, WP2c 재실행 | |
| training | 188 | 학습 종 long-read 원자료 다운로드 (`training/ont/<Sp>/…`) | C0 PROVENANCE 383, inputs 172, metadata 175 | C0 재생성 (SRA 재다운로드도 가능) | |
| audit_align_n100 | 115 | `-N 100` 감사 정렬 (Gmax·Bdistachyon·Vvinifera; 727 CPU-h) | production C0 Gmax_*_n100·Bdistachyon_est_n100 PROVENANCE | C0 재생성 | |
| est_blastx | 111 | EST blastx (swissprot `preflight_20260914/swissprot/lineage.tsv` 포함) | protein C0 PROVENANCE 36, hsp_v3 99 | HSP·protein C0 재생성 | |
| protein_alignments_a19 | 81 | a19 필터 통과 miniprot GFF (09-26, b6_a19_filter/accept) | protein C0 inputs (경로+sha), zero list QC·obs_cache zero QC JSON에 경로 기록(26) | C0·zero list 재생성 | |
| audit_align_n500 | 48 | `-N 500` 감사 정렬 (Vvinifera; 639 CPU-h) | production C0 Vvinifera_*_n500 PROVENANCE | C0 재생성 | |
| pacbio | 40 | 비학습 종 PacBio 원자료 (Athaliana zhang2023, Zmays 4개) | 없음 (logs 24) | 없음 (SRA) | |
| ont | 26 | 비학습 종 ONT 원자료 (Athaliana cui2020·FLIC, Slycopersicum, Zmays) | C0 PROVENANCE 3 (Athaliana ONT) | C0 재생성 | |
| RETIRED_DO_NOT_USE | 20 | 폐기본 | 없음 | 없음 | |
| wp5_pilot_scoring_20261022 | 15 | WP5 pilot 채점용 정렬 (wp5_pilot_align 9 job, 15 CPU-h) | logs 122, metadata 1 | WP5 채점 재실행 | |
| protein | 12 | 단백질 DB (diamond, chunks_v1) | 없음 (b6_prepare 안) | a19 재생성 | |
| est | 8 | EST 원자료 (종별) | C0·hsp PROVENANCE 56 | C0 재생성 | |
| mvp_scoring_20260916 | 6 | 옛 MVP50 채점 | logs 35 | 없음 | |
| est_align / est_align_min121 | 2 / 2 | EST 정렬 BAM/PAF | **C0 EST `align/` 심링크 52** | C0 재생성 | |
| 나머지 22개 (각 ≤2) | ~24 | mvp_*, orientation_audit_v1, univec, qc, splits, est_followup_* 등 | 없음 | 없음 | |

### 2.2 이관 상태 (영수증 기준)

2026-11-18 22:20 PST 기준 `RECEIPT.tsv`는 아직 없다. 이관된 폴더는 **0개**. job 6270398은 첫 폴더 `audit_align_v1`을 전송 중이다
(`audit_align_v1.tar.partial`은 21:55에 265 GB, 약 100 MB/s). 따라서 §2.1의 모든 폴더는 **"이관 대기(move pending)"**이며, 원래
경로(`$E/<폴더>`)에 그대로 있다. 계산상 2.2 TiB를 전송하는 데 약 6–7 h가 걸리고, 폴더마다 gpu에서 다시 읽어 sha256과 `tar -d`로
확인하므로 전체 완료는 11-19 낮으로 예상한다. 끝나면 각 폴더의 새 위치는
`gpu:/data/sda1/wyim/archive/transgenic_evidence_20261118/<폴더>.tar`가 되고, 영수증 줄에 stream sha256과 복원 명령이 남는다.
이관 뒤에는 `$PREP/c0/*/align/` 심링크 1,737개가 끊어진다(학습 영향 없음, §1 참고).

## 3. 사본 해시 대조 (pronghorn 재해시 job 6270424 vs DeltaAI)

pronghorn 재해시 job 6270424 (cpu-s1-pgl-0, 16 cpu, 37 min, COMPLETED, 오류 0): 1,704개 파일. 결과는 `job_outputs/compare_copies_result.txt`,
`job_outputs/mmap_sidecar_check.txt`.

| 항목 | 파일 | pronghorn 오늘 해시 vs 기록 | DeltaAI 사본 |
|---|---:|---|---|
| merged/b6_v1/evidence_c0.db | 1 | `22af410f…` = `.sha256` 사이드카 = bindings evidence_sha256 | HDD 같은 크기. DeltaAI 재해시 `22af410f…` (verify_inputs 3345916, 10-09 PASS) |
| corpus (db, freeze) | 2 | `6583b1b2…`, `302f6bbb…` = PRESTAGE_SHA256 기록 | nvme 6/6·HDD 5/6 같은 크기 (HDD에 없는 1개는 `validate_c0.json`) |
| obs_cache/train_v1 | 511 | — | **511/511 sha 일치** (DeltaAI `obs_cache_train_v1.dtai.sha256`, 10-03), 크기 일치 |
| obs_cache/train_v1.mmap_v1 | 910 | 455/455 `.arrow`가 자체 사이드카와 일치 | 사이드카 455/455 동일, 910/910 크기 일치 |
| intervals | 27 | — | nvme·HDD 27/27 크기 일치 |
| zero | 54 | — | 48/54 크기 일치. `zero/Gmax/` 6개(3개 목록 + QC)는 DeltaAI nvme·HDD 어디에도 없다 (DeltaAI verify는 PASS; obs_cache/train_v1 안의 `zero.*.Gmax.qc.json`은 있음). pronghorn이 유일한 사본 |
| bindings | 3 | — | nvme 3/3 크기 일치 |
| C0 사이드카 | 160 | — | nvme·HDD 160/160 크기 일치 |
| hsp_v3 사이드카 | 32 | — | DeltaAI는 `hsp_v3_sidecars/`에 평평한 구조로 둬서 경로 대조 안 됨 |

크기·해시 불일치 **0개**. DeltaAI 쪽 해시는 기존 기록(10-03, 10-09)이고 오늘 다시 계산하지 않았다(§5).

## 4. 근거 파일

이 폴더: `inv_b6prep.sbatch` (job 6270423: 크기·파일 수·최신 mtime, 심링크, 텍스트 참조, 결속 파일 참조),
`hash_b6prep.sbatch` (job 6270424: corpus·intervals·zero·bindings·obs_cache·C0/HSP 사이드카·병합 DB sha256),
`compare_copies.py` (재해시 vs 기록 해시·DeltaAI sha 목록·DeltaAI 파일 크기). job 출력 원본은 pronghorn
`/data/gpfs/home/wyim/scratch/evidence_inventory_20261118/` (home, pgl quota 아님). 아래는 `job_outputs/`에 복사한 것.

| 파일 | 내용 |
|---|---|
| `pronghorn_mmap_sidecars.tsv`, `deltaai_mmap_sidecars.tsv` | mmap `.arrow.sha256` 사이드카 내용 (양쪽) |
| `b6prep_items_MB.tsv` | 하위 항목 MiB / 파일 수 / 최신 날짜 |
| `b6prep_symlinks.tsv`, `b6prep_symlink_targets_by_folder.tsv` | `$PREP` 아래 심링크와 대상 폴더 |
| `b6prep_textrefs_file_folder.tsv`, `b6prep_textrefs_by_folder.txt` | 20 MB 미만 텍스트 파일(source*·duckdb_runtime 제외)의 `Transgenic/evidence/<폴더>` 언급 |
| `b6prep_bound_refs*.tsv/txt` | freeze·bindings·C0 PROVENANCE의 외부 경로와 (11-18 21:35 시점) 존재 여부 (802개 모두 존재) |
| `b6prep_sha256.txt`, `pronghorn_sizes.tsv`, `hash_input_list.txt` | 재해시 결과와 크기 |
| `dtai_b6prep_filelist.tsv`, `deltaai_obs_cache_train_v1.dtai.sha256` | DeltaAI nvme/HDD 파일 목록(크기), DeltaAI obs cache sha 목록 (10-03) |
| `sacct_wyim_20260920_20261117.psv` | 생산 job 소요 시간 (비용 산정) |

참고: 이 폴더의 `evidence_*.txt` 14개(21:26–21:45 작성)는 같은 시간에 돈 **다른 세션**이 만든 것이다. 이 문서의 수치는
위 job 출력에서 나왔다. 두 결과가 겹치는 곳(병합 DB `22af410f…`, obs cache 511/910 파일, freeze `302f6bbb…`)은 서로 같다.

## 5. 확인하지 못한 것
- **DeltaAI 쪽 오늘자 재해시는 하지 않았다.** DeltaAI 해시 계산은 job으로만 돌려야 하는데 DeltaAI 짧은 job은 ghx4(GPU) 파티션이라
  GPU-h 승인이 필요하다. DeltaAI 쪽은 기존 기록(10-03 obs cache sha 목록, 10-09 verify_inputs 재해시)과 오늘 크기 비교로 대신했다.
- C0 DB 본체 1.3 TiB는 재해시하지 않았다(다른 곳에 사본이 없어 대조 대상이 없음).
- `source*`·`duckdb_runtime`의 코드와 파이썬 소스 안 경로, 상대경로 표기(`../`)는 텍스트 참조 집계에서 빠졌다.
- pgl-gpu: `/home/wyim/transgenic`(176 MB, 코드)와 이번 이관분 외에 evidence 사본 없음. gb10: `~/transgenic_data/evidence`는 비어 있음,
  `rsync_gb10.log`(09-08, 31 GB·47 파일)의 대상은 찾지 못했다.
- 상위 정렬 폴더들의 생성 비용 중 9월 20일 이전 job(longread 정렬, EST 정렬, 다운로드)은 sacct 범위 밖이라 세지 않았다.
- wp2c_b6_v1의 생성 비용·다른 사본은 확인하지 않았다.
