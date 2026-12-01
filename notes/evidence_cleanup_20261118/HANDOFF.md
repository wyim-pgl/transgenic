# Handoff: pronghorn `evidence/` 용량 정리, (a) 인벤토리 단계 (2026-11-18)

## 목적
pronghorn GPFS가 96 % 찼다(`/data/gpfs` 60 T 중 58 T 사용, 2.7 T 남음, 11-18 측정). 사용자가
`/data/gpfs/assoc/pgl/data/Transgenic/evidence`(약 5.3 T)를 줄이려 한다. 사용자는 바로 지우는 대신
**(a) 인벤토리 먼저**를 골랐다. 이번 단계는 **읽기 전용**이다. 결과 표를 사용자에게 보여 주고, 무엇을
옮기거나 지울지는 사용자가 정한다.

## 하지 말 것
- 지우기, 옮기기, 이름 바꾸기, 권한 바꾸기. 이번 단계에서는 아무것도 바꾸지 않는다.
- `b6_prepare_20260925/`의 내용 변경. B6 본학습이 진행 중이다(DeltaAI job 3613806, epochs 17–20, 11-18
  02:39 시작). freeze가 pronghorn 절대경로와 해시로 묶여 있다(CLAUDE.md "DeltaAI" 절).
- 기존 `source_v*` 변경(CLAUDE.md 규칙).
- 긴 CPU 작업을 login 노드에서 돌리기. `du`는 login에서 몇 분 걸리는 정도였다. 해시 계산이나 전체 파일
  목록은 Slurm job으로 돌린다. 파티션은 `cpu-s1-pgl-0` 또는 `cpu-s2-core-0`(account `cpu-s2-pgl-0`)만
  쓴다. **`cpu-s3-sponsored-0`는 절대 쓰지 않는다.** 시간 제한은 기본 13일이다.

## 이미 확인한 것 (11-18, `du -sh --apparent-size`)
| 폴더 | 크기 | B6 텍스트 파일 중 `evidence/<폴더>/`를 언급한 수 |
|---|---|---|
| b6_prepare_20260925 | 2.7 T | (자기 자신) |
| audit_align_v1 | 563 G | 26 |
| longread_align_v1 | 551 G | 26 |
| protein_alignments | 207 G | 15 |
| cage_v1 | 203 G | 1 |
| training | 188 G | 21 |
| audit_align_n100 | 115 G | 7 |
| est_blastx | 111 G | 31 |
| protein_alignments_a19 | 81 G | 63 |
| audit_align_n500 | 48 G | 3 |
| pacbio | 40 G | 0 |
| ont | 26 G | 1 |
| RETIRED_DO_NOT_USE | 20 G | 8 |
| wp5_pilot_scoring_20261022 | 15 G | 0 |
| protein | 12 G | 20 |
| est | 7.2 G | 40 |
| mvp_scoring_20260916 | 5.8 G | 0 |
| 나머지(est_align*, orientation_audit_v1, mvp_* 등) | 각 2 G 이하 | 미확인 |

`b6_prepare_20260925` 안의 큰 항목: c0 1.5 T, merged 733 G, hsp_v3 181 G, dryrun_20260929 175 G,
obs_cache 62 G, corpus 23 G, wp2c_b6_v1 20 G, metadata 19 G. `source_v*`는 각 약 127 MB이고 31개다.

언급 수 측정법: `b6_prepare_20260925` 아래 maxdepth 4, 20 MB 미만의 `*.json *.tsv *.md *.txt *.sha256 *.sh
*.sbatch` 파일 1,661개(source_v*와 `c0/*/*/*` 제외)를 대상으로 `grep -l "evidence/<폴더>/"`를 셌다.
**한계:**
- 언급이 곧 입력이라는 뜻은 아니다(출처 기록, 감사 로그일 수 있다).
- 상대경로, 심링크, 파이썬 코드, `/data/gpfs/...` 이외의 표기는 잡지 못한다.
- `evidence/` 밖(`Transgenic/transgenic/revision/` 등)과 이 저장소 notes에서의 참조는 보지 않았다.

## 해야 할 일: 폴더별 판정 표
위 표의 큰 폴더(대략 5 G 이상)와 `b6_prepare_20260925`의 하위 항목마다 다음을 채운다.
1. **무엇인가:** 만든 날짜, 만든 스크립트/job, 내용(정렬 BAM, 블라스트 결과, 원자료 다운로드 등).
   이 저장소의 `notes/`, `.atl/`, `ISSUE.md`, 그리고 `notes/b6_production_start_20260925/PROGRESS.md`,
   `notes/RESTART_HANDOFF_20261006.md`에서 찾는다.
2. **누가 쓰나:**
   - B6 freeze/manifest에 경로와 해시가 있는가(입력이면 hash-bound).
   - 이후 단계(epochs 21–22 링크, A2 평가, 논문 재현)에 필요한가.
   - 위 언급이 입력인지 기록일 뿐인지 파일을 열어 구분한다.
3. **다시 만들 수 있나:** 공개 원자료(SRA 등)에서 받은 것인지, 계산 비용이 얼마인지(job 기록의 elapsed,
   CPU-h).
4. **다른 곳에 사본이 있나:**
   - DeltaAI: `/work/nvme/bilv/wcyim/transgenic/b6_prep_20260925/`,
     `/work/hdd/bilv/wcyim/transgenic/b6_prep_20260925/merged/`. 해시가 같은지 확인하되, 해시 계산은
     job 안에서 한다.
   - pgl-gpu, gb10 등.
5. **권고:** 유지 / pgl-gpu HDD로 tar 이관 / 삭제 가능(재생성 쉬움 + 참조 없음) / 판단 보류. 근거를 한
   줄씩 단다.

권고는 제안일 뿐이다. 데이터 삭제와 결과에 영향을 주는 결정은 사용자 몫이다(CLAUDE.md).

## 이관 후보 목적지 (참고, 이번 단계에서는 쓰지 않음)
- pgl-gpu(`ssh gpu`) `/data/sda1`: WD 8 TB HDD, NTFS(ntfs3), 6.6 T 남음(11-17). 11-18에 fstab gid=1000으로
  pgl 그룹 공유 스크래치가 되었고, `ntfsfix -d`로 dirty 플래그를 지웠다.
  - NTFS는 심링크를 담지 못하므로 tar로 묶는다.
  - 단일 디스크이고 백업이 없다.
  - 사용 규칙은 `/data/sda1/README.md`. 내 공간은 `/data/sda1/wyim/archive/`.
- 11-17 pgl-gpu 이관 절차 선례: 대상마다 tar → `tar -d` 내용 비교 → 원본 삭제 → RECEIPT.tsv에 복원 명령
  기록. 스크립트는 `/home/pgl/scratch1/wyim/archive_move2_20261117.sh`.
- pronghorn→pgl-gpu 전송 속도는 측정하지 않았다. 이관 전에 작은 파일로 재 볼 것.

## 산출물
- `notes/evidence_cleanup_20261118/INVENTORY.md`: 폴더별 표(위 1–5)와 합계(유지 / 이관 / 삭제 후보별 용량).
- 근거가 된 명령과 출력은 같은 폴더에 둔다.
- 끝나면 `.atl/todo.md`, `.atl/resume.md`, `PROGRESS.md`(`notes/b6_wp5_prep_20261022/PROGRESS.md`)에 한
  줄씩 남긴다. 커밋은 사용자가 요청할 때만 한다.

## 접근
- pronghorn: `ssh pronghorn '...'`. 출력의 "Loading ..."/"utilities" 줄은 모듈 메시지이니 무시한다.
- DeltaAI: `ssh pronghorn 'ssh -o BatchMode=yes dtai "..."'`. ControlMaster는 사용자 로그인 뒤 12시간
  유효하다. 끊겼으면 사용자에게 `ssh pronghorn` → `ssh -fN dtai`(Duo)를 부탁한다.
- 동시에 진행 중인 일: B6 epoch-20 평가는 3613806 종료 후 시작한다(`.atl/todo.md` 맨 위). 이 인벤토리와
  섞지 않는다.
