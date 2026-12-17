# 식물 4종 벤치마크 실행 현황

2026-12-17 04:34 PST · [평가 기준](PROTOCOL.md) · [입력 명세](manifest/runs.tsv) · [현재 출력별 상태와 SHA-256](execution/predictions.tsv)

**4종의 DNA 추론 47,334개 창을 모두 검증했고, 97개 조건 중 최종 GFF3 36개를 검증했다.** 창별 점수에서 염색체 단위로 구조를 확정한 뒤에만 GFF3 완료 수에 포함한다. 아직 파일을 쓰고 있거나 전송 중인 경우 `unverified`, 정해진 최종 경로에 파일이 없는 경우 `waiting`으로 표기한다. `waiting`에는 예측과 병합이 실행 중인 조건도 포함된다. 유전자 수만으로 모델의 정확도를 비교할 수 없다.

## 검증된 출력

DNA 단독 전장 예측이 네 종 모두 끝났다. TransGenic 95,697개, Helixer 117,663개, ANNEVO 93,127개 전사체다. ANNEVO 입력을 보정한 세 조건에서는 A1 98,403개, B 99,169개, Hybrid 101,459개를 확인했다. Tiberius는 네 번째 종인 *Periploca*를 진행 중이다.

- *Zoysia japonica*는 DNA 단독 28,225개, ANNEVO 27,620개, Tiberius 29,175개, Helixer 33,903개다. ANNEVO 보정에서는 A1 28,808개, B 28,787개, Hybrid 29,291개다. Tiberius 보정에서는 A1 28,824개, B 28,728개, Hybrid 29,234개다. 장독 단독 결과는 27,767개다. 20개 염색체의 8,900개 창을 해독했다.
- *Cyperus rotundus*는 DNA 단독 21,994개, ANNEVO 23,453개, Helixer 27,888개, Tiberius 25,067개다. ANNEVO 보정에서는 A1 22,789개, B 23,179개, Hybrid 23,834개다. 54개 염색체의 8,947개 창을 해독했다.
- *Vitis piasezkii*는 ANNEVO 23,582개, Helixer 32,519개, Tiberius 32,076개다. *Periploca sepium*은 DNA 단독 18,616개, ANNEVO 18,472개, Helixer 23,353개다. ANNEVO 보정 A1은 19,146개, B는 19,381개, Hybrid는 19,778개다. *Periploca*의 Helixer 보정에서는 A1 19,492개, B 19,738개, Hybrid 20,521개를 검증했다.
- [실행 순서](execution/RUNBOOK.md) · [실행 명령과 환경](execution/README.md) · [검증한 DNA 파일 범위](execution/delta/README.md) · [DeltaAI 작업](execution/delta_jobs.tsv) · [단백질 정렬 중 확인된 묶음](execution/verified_miniprot_shards.tsv). 단백질 정렬은 48개 중 45개를 검증했다. 묶음 8의 두 작업과 10의 한 작업에서 48 GiB 한도를 넘었다. 이 세 작업의 부분 파일을 격리하고 원본 입력을 210 GiB와 `-K 128k`로 다시 제출했다. 묶음 5의 네 건은 같은 방식으로 처음부터 다시 계산해 모두 검증했다. `extern` 단계에만 메모리 신호가 있는 경우 본체·batch의 정상 종료와 실행 로그, 정렬 수, 압축 파일을 확인했다.

## 단백질 입력

- [miniprot 선별 및 입력별 SHA-256](execution/protein_projection.tsv). *Periploca*와 *Cyperus*에는 같은 단백질 목록 12,115,085개를 사용했다. 조건을 만족한 최상위 정렬은 각각 7,106,611개와 7,134,905개다. 가닥과 CDS 구간의 중복을 제거한 투영 결과는 각각 2,492,402개와 2,605,224개다. 같은 locus(유전자 위치)에 여러 구조가 겹칠 수 있어 이 수를 유전자 수로 해석할 수 없다.
- *Periploca* 창 32개 모두를 단백질 단독 및 RNA 통합으로 각각 다시 계산했다. 두 조건이 DNA에만 의존하는 계산을 한 창 안에서 공유할 때도 경계 점수와 구간 점수가 일치했다. 단백질 단독과 통합 입력은 같은 작업으로 실행한다. 두 종류의 출력을 따로 확인하고 실행 시간은 한 번만 합산한다. `delta_jobs.tsv`의 `paired` 행에는 각각의 입력 파일 목록 해시를 실었다.
- *Periploca* 11개 및 *Cyperus* 54개 염색체의 단백질과 전사체 입력 배열 130개의 해시를 모두 대조했다. `verified_miniprot_shards.tsv`에서 종별로 12개 묶음을 모아 번호순으로 정렬한 파일이 `placements_sha256`의 원본이다.

## 자료와 판정

- 총 8천만 쌍의 short RNA를 종별로 2천만 쌍씩 [정렬](execution/matched_rna.tsv)했다. 각 종의 동일한 BAM을 BRAKER3 입력과 StringTie 조립에 썼다. 조립 입력은 전사체 구조 한 종류당 한 단위로, 실제 장독과 별도로 구분한다.
- [검증용 장독](execution/RNA_QC.md)의 [공개 SRA 식별 정보](execution/spot_counts.tsv)를 확인했다. 검증 후보 5건의 70,984,296개 모두 이름이 단순 순번이었다. 원래 분자 구분자와 주석 제작 이력을 확인한 뒤에만 공동 1차 지표에 사용할 수 있다. 저자 결정으로 [유료 원본 전송](original_rna/README.md)은 보류했다. read 2개에서 관측한 구조 수는 독립적인 분자 2개의 검증 결과와 구분한다. 현재는 4종 공동 판정이 미확정이다.
- 모든 예측을 고정한 뒤 한 번에 구조 점수를 계산한다. 외부 입력 보정은 입력 자체 및 TransGenic의 DNA 단독과 짝지어 비교한다. 1 Mb 단위로 각 염색체에서 같은 구간을 10,000회 복원 추출한다. 같은 종은 도구 간에 같은 표본을 쓰고 종마다 다른 표본을 뽑는다. 참조 파일 혼입, 중복 경로, 누락된 조건과 손상된 파일을 거부한다.
- 단백질 지표는 같은 Sylvan 이미지의 BUSCO 6.1.0과 `embryophyta_odb10` 1,614개, OMAmer 2.1.2와 OMArk 0.5.0 및 LUCA 2.0.3을 사용한다. 버전 차이 경고를 확인해 기존 *Arabidopsis* 참조 단백질 27,206개로 시험했다. OMAmer 검색 본문과 OMArk 요약 해시가 기존 결과와 같았다. 비교 자료는 [연구실 위키](https://github.com/wyim-pgl/wiki/blob/d8b36e3c1f46f727e550c64500b222801dddf922/projects/transgenic/updates/2026-12-17b_pacbio-identifiers.md)와 [TODO](https://github.com/wyim-pgl/transgenic/blob/main/.atl/todo.md)에도 기록했다.
