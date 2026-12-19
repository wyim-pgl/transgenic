# *Zoysia japonica* 참조에서 확인한 단백질 완전성과 전이인자 표시

2026-12-18. [대응 확인](source_check.tsv) · [BUSCO 대조](busco_check.tsv) · [정확한 구조 중 전이인자 표시 수](te_matches.tsv)

**염색체 주석을 번역한 단백질과 같은 유전자의 공식 배포 단백질에서 완전한 BUSCO는 모두 574/1,614개(35.6%)였다.** 1,614개 그룹에서 완전 단일, 중복, 부분, 미검출 판정이 각각 일치했다. 공식 배포 단백질 전체를 포함하면 615개(38.1%)였다. 관측된 낮은 완전성이 염색체 ID 변환이나 이번 번역 과정에서 생겼다는 근거는 없었다.

## 원본 대조

- [Kazusa Zoysia Genome Database](https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database/)의 Nagirizaki `ZJN_r1.1`에서 염색체 FASTA와 같은 좌표를 쓰는 `ZJN_r1.1_pseudomol.gff3.gz`가 주 평가용 참조다. `ZJN_r1.1.genes.gff.gz`의 좌표는 scaffold(조립된 서열 단위)에 있다. 두 파일의 좌표를 섞지 않았다.
- gffread 0.12.9로 20개 핵 염색체에서 CDS(단백질 코딩 영역)를 별도로 추출했다. [공식 CDS](https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database/ZJN_r1.1.cds.gz) 59,271개 중 염색체에 대응하는 49,103개에서 염기서열이 모두 일치했다. 45,304개는 ID가 같았다. 3,799개는 `Zjn_sc2` 또는 `Zjn_sc3` 뒤 네 자리와 유전자 ID를 그대로 두고 첫 숫자를 0으로 바꾼 후보와 연결됐다. 중복 없는 일대일 대응, CDS 전체와 `/TE` 표시의 일치를 모두 확인했다. 주 평가의 ID는 바꾸지 않았다.
- [공식 단백질](https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database/ZJN_r1.1.pep.gz)과 동결된 번역의 48,939개가 문자 그대로 같았다. 공식 단백질의 내부 정지 기호를 주 평가처럼 X로 표시하면 49,079개가 같았다. 나머지 24개 중 22개는 불확정 염기를 포함했다. 2개에서 단백질 길이가 달랐다. 이 차이가 전체 BUSCO 그룹별 판정에 미치는 영향은 0개였다.
- `frozen`은 원래 평가용 단백질, `placed`는 공식 단백질에서 같은 49,103개 ID를 선택한 것, `release`는 추가로 10,168개가 포함된 59,271개 전체다. 마지막 조건에서 기존 미검출 중 36개, 부분 검출 중 5개가 완전한 그룹으로 바뀌었다. 공식 배포 전체를 염색체 부분의 참조로 대체하지 않았다.

## 반복서열과 전이인자

`/TE`는 공식 파일에 붙은 전이인자 표시다. Red는 CDS와 반복서열이 겹치는 비율을 표시한다. 두 기준은 구분한다.

- 염색체 참조 49,103개 중 3,850개에 `/TE`가 있었다. CDS의 절반 이상이 Red 반복서열인 참조 13,752개 중 2,507개에 이 표시가 있었다.
- Helixer가 정확히 맞힌 5,469개 중 162개, TransGenic DNA 단독의 5,083개 중 156개에 `/TE`가 있었다. 반복 비율 50% 이상으로 한정하면 Helixer의 일치 구조 2,719개 중 80개, TransGenic의 2,575개 중 73개다. 이 범주에서 Helixer의 일치 구조가 144개 많았고 그중 7개가 표시된 구조의 순차이다.
- 표시는 공식 참조와 정확한 CDS 구조가 일치했을 때만 연결했다. `/TE`가 없는 구조의 기원이나 참조와 일치하지 않은 구조의 기능은 이 집계에서 판정하지 않는다. [네 종 비교](../../repeat/evidence/README.md)의 원래 점수와 후보 목록은 그대로 두었다.

## 재현

[별도 점검 명령](run_check.sh)과 [염색체 및 ID 대조](reference_check.py)를 사용한다. [실행 환경](../../execution/RUNBOOK.md)을 설정하고 이전 출력과 겹치지 않는 경로에서 실행한다. 공개 자료만 다시 내려받으며 원래 예측 파일은 읽기만 한다. BUSCO 6.1.0, `embryophyta_odb10` 1,614개, 고정한 Sylvan 이미지로 세 조건을 검사했다. Pronghorn 원래 평가와 pgl-gpu에서 다시 계산한 `frozen`의 요약 파일 SHA-256이 같았다. 그룹별 상세 표는 단백질 ID가 다르므로 ID 대신 그룹과 판정 유형을 대조했다.
