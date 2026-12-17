# 4종의 DNA 추론 검증

2026-12-17 01:00 PST. DeltaAI의 `3801507` 배열 36개가 모두 종료됐다. 작업별 본체·batch·extern 108개 행에서 `COMPLETED`와 `0:0`을 확인했다. 36개 작업의 GPU 실행 시간은 총 33,004초(9.1678 GPU시간)였다. 대기 시간과 별도 GPU 시험은 이 합계에서 제외했다.

- [실행 기록](ep4_dna_windows.tsv)은 각 작업의 염색체 창 수, 파일 수, 경과 시간, 최대 메모리와 매니페스트 해시를 담는다. 실행 중 GPU에 할당된 메모리는 최대 5,785,589,760 bytes였다.
- [개별 파일 기록](ep4_dna_cache.tsv)의 염색체 창 번호는 종별로 0부터 시작한다. 끝 번호는 포함하지 않는다. 원래 FASTA 순서대로 61,440 bp 창을 30,720 bp 간격으로 배치하고 마지막 창은 염색체 끝에 맞춘다. [실행 코드](https://github.com/wyim-pgl/transgenic/blob/55a4d3cbe25336d8960962e7c483958476c2ca4c/notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_ep4_dna.py)
- *Vitis piasezkii* 17,073개, *Periploca sepium* 12,414개, *Zoysia japonica* 8,900개, *Cyperus rotundus* 8,947개다. 합계 47,334개 창을 1,502개 파일(127,962,631,584 bytes)에 저장했다. 각 파일을 쓰고 다시 읽어 경계와 구간 점수 배열이 일치하는지 검증했다. 등록한 파일 구간을 다시 펼쳐 종별 시작·끝 번호, 누락과 중복을 검사했다.
- 원본과 역상보 서열을 따로 BF16으로 추론했다. 두 결과를 0.75와 0.25로 합치며 경계 최대값 보정은 0.15다. 기존의 단일 창 계산과 FP16 저장 방식을 유지했다. [고정 조건](../../PROTOCOL.md)
- 원시 점수는 유전자 구조를 해독하기 전 단계다. A1과 DNA 단독은 동일한 점수를 읽는다. ANNEVO 입력을 처리하는 작업에서 DNA 단독 결과도 별도 파일 항목으로 저장한다. 이 항목은 외부 경계와 합성 채널을 받지 않는다.
- 경로 우선순위 점검 후 보정 작업 `3801637`을 실행 전에 철회했다. `sacct`의 경과 시간은 0초이며 로그와 산출물이 없었다. `3801647`에서 부모와 작업 프로세스의 실제 모듈 5개를 확인했다. DNA 32개 창의 내부 배열이 모두 기존과 바이트 단위로 같았다. 경로 변경 전후 4개 조건의 같은 32개 창을 압축 해제한 전체 해시도 같았다. [모듈 검증 수정](https://github.com/wyim-pgl/transgenic/commit/0b233ed0b01c5c790e3788272e67d1678abe98a0)
- [RNA 자료 검사](../RNA_QC.md) · [short RNA 정렬](../matched_rna.tsv) · [설치·실행 기록](../README.md) · [실험 진행 기록](https://github.com/wyim-pgl/transgenic/blob/main/notes/b6_wp5_prep_20261022/PROGRESS.md#independent-20261216)
