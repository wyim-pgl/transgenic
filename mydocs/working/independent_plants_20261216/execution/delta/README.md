# 4종의 DNA 추론 검증

2026-12-17 01:00 PST. DeltaAI의 `3801507` 배열 36개가 모두 종료됐다. 작업별 본체·batch·extern 108개 행에서 `COMPLETED`와 `0:0`을 확인했다. 36개 작업의 GPU 실행 시간은 총 33,004초(9.1678 GPU시간)였다. 대기 시간과 별도 GPU 시험은 이 합계에서 제외했다.

- [실행 기록](ep4_dna_windows.tsv)은 각 작업의 염색체 창 수, 파일 수, 경과 시간, 최대 메모리와 매니페스트 해시를 담는다. 실행 중 GPU에 할당된 메모리는 최대 5,785,589,760 bytes였다.
- [개별 파일 기록](ep4_dna_cache.tsv)의 염색체 창 번호는 종별로 0부터 시작한다. 끝 번호는 포함하지 않는다. 원래 FASTA 순서대로 61,440 bp 창을 30,720 bp 간격으로 배치하고 마지막 창은 염색체 끝에 맞춘다. [실행 코드](https://github.com/wyim-pgl/transgenic/blob/55a4d3cbe25336d8960962e7c483958476c2ca4c/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_ep4_dna.py)
- *Vitis piasezkii* 17,073개, *Periploca sepium* 12,414개, *Zoysia japonica* 8,900개, *Cyperus rotundus* 8,947개다. 합계 47,334개 창을 1,502개 파일(127,962,631,584 bytes)에 저장했다. 각 파일을 쓰고 다시 읽어 경계와 구간 점수 배열이 일치하는지 검증했다. 등록한 파일 구간을 다시 펼쳐 종별 시작·끝 번호, 누락과 중복을 검사했다.
- 원본과 역상보 서열을 따로 BF16으로 추론했다. 두 결과를 0.75와 0.25로 합치며 경계 최대값 보정은 0.15다. 기존의 단일 창 계산과 FP16 저장 방식을 유지했다. [고정 조건](../../PROTOCOL.md)
- 원시 점수는 유전자 구조를 해독하기 전 단계다. A1과 DNA 단독은 동일한 점수를 읽는다. ANNEVO 입력을 처리하는 작업에서 DNA 단독 결과도 별도 파일 항목으로 저장한다. 이 항목은 외부 경계와 합성 채널을 받지 않는다.
- 경로 우선순위 점검 후 보정 작업 `3801637`을 실행 전에 철회했다. `sacct`의 경과 시간은 0초이며 로그와 산출물이 없었다. `3801647`에서 부모와 작업 프로세스의 실제 모듈 5개를 확인했다. DNA 32개 창의 내부 배열이 모두 기존과 바이트 단위로 같았다. 경로 변경 전후 4개 조건의 같은 32개 창을 압축 해제한 전체 해시도 같았다. [모듈 검증 수정](https://github.com/wyim-pgl/transgenic/commit/0b233ed0b01c5c790e3788272e67d1678abe98a0)
- [RNA 자료 검사](../RNA_QC.md) · [short RNA 정렬](../matched_rna.tsv) · [설치·실행 기록](../README.md) · [실험 진행 기록](https://github.com/wyim-pgl/transgenic/blob/main/notes/b6_wp5_prep_20261022/PROGRESS.md#independent-20261216)
## 두 입력에 공통인 DNA 계산

단백질 단독과 조립 RNA·단백질 통합에 같은 게놈 창이 들어간다. 두 조건을 한 작업에서 처리할 때 DNA에만 의존하는 Hyena 출력을 한 창 안에서만 공유한다. 순방향·역상보의 토큰을 각각 확인하고, 두 조건의 단백질 입력 해시를 같은 종의 miniprot 기록과 대조한다. 실험 증거와 디코딩은 조건마다 따로 계산한다. [구현](https://github.com/wyim-pgl/transgenic/blob/ada815a99a19f79f24253103fe475071b6378b01/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_share.py) · [실행 기록 검사](https://github.com/wyim-pgl/transgenic/commit/b20f8c2098d8a4fbf1d4c9318cf36bb34b75346b)

- 시험에는 *Arabidopsis thaliana* Chr4의 12,386,304–13,418,496 구간 1,032,192 bp와 별도 2만 단백질 표본을 썼다. 네 종의 검증 점수를 보거나 비교 도구 순위를 사용하는 과정은 없다.
- RTX 4090에서 33개 창의 두 조건별 경계와 구간 배열이 모두 일치했다. 누적 시간은 분리 계산 169.11초, 공통 계산 107.81초였다. 같은 GPU에 다른 작업도 실행 중이었으므로 이 수치를 전장 실행 시간 예측에 쓰지 않는다.
- [GH200 시험](https://github.com/wyim-pgl/transgenic/blob/ada815a99a19f79f24253103fe475071b6378b01/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_share_pilot.sbatch) `3802362`의 모든 단계가 정상 종료했다. 33개 창에서 두 배열뿐만 아니라 GSF(유전자 구조를 기록한 문자열)까지 같았다. [첫 창 예열 제외 누적 시간](replay_3802362.tsv)은 분리 46.99초, 공유 38.91초로 17.2% 감소했다. GPU 할당 메모리 최고값은 5,974,839,808 bytes였다.
- 본실험은 모든 조각의 처음과 마지막 창 및 각 염색체의 처음과 마지막 창에서 공통 계산 결과를 독립 계산과 다시 대조한다. 차이가 생긴 경우 출력 확정을 중단한다. `TG_PROT`와 `TG_EV`의 파일은 따로 남지만 작업 ID가 같으면 자원 합계에서는 한 번만 센다.
