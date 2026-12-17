# 식물 4종 벤치마크 실행 기준

2026-12-16 저자가 pgl-gpu 설치·실행과 필요 시 GB10 사용을 승인했다. [조립본](manifest/assemblies.tsv) · [실행표](manifest/runs.tsv) · [RNA 역할](manifest/rna_roles.tsv) · [단백질 제외 목록](manifest/odb12_exclude.tsv) · [파일 해시](manifest/locked.sha256)

## 사전 고정

- *Vitis piasezkii*, *Periploca sepium*, *Zoysia japonica*, *Cyperus rotundus*의 핵 염색체 104개, 총 1,455,646,106 bp다. [기존 계획](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/plans/benchmark_independent_species_plan_20261216.md)의 종 선발과 입력 분리 기준을 유지한다. *Vitis*의 동속 학습 이력은 별도 표시한다.
- 등록한 97개 조합은 DNA 전용 16건, 별도 장독 입력 1건, 단백질 단독 12건, 단백질과 short RNA 8건, 외부 도구 5개 × 보정법 3개 × 4종 60건이다. 자료가 불충분한 조건에는 사유를 표시한다. 점수를 보고 종이나 방법을 바꾸지 않는다.
- 공통 입력은 핵 염색체 대문자 FASTA다. 주석은 평가용으로 분리한다. *Zoysia*는 [공식 보관소](https://genome.kazusa.or.jp/download/KazusaGenomeDatabase/Zoysia_Genome_Database/)의 `ZJN_r1.1.pseudomol.gz`와 `ZJN_r1.1_pseudomol.gff3.gz`를 쓴다. 기존 `ZJN_r1.1.genes.gff.gz`는 scaffold 좌표다. *Cyperus* [주석](https://doi.org/10.6084/m9.figshare.29435915.v3)은 연구실 검토용으로만 취급하며 이용 조건 확인 전에는 재배포하지 않는다. 두 종의 phase 결측은 그대로 유지하고 좌표를 비교한다.
- short RNA는 종마다 2천만 쌍을 각 라이브러리에서 균형 추출한다. 난수 초기값은 20261216이다. 긴 분자 입력은 *Zoysia* PRJNA1314844로 제한한다. 검증 RNA는 학습·입력·모델 선택에서 제외한다. 한 분자에서 유래한 여러 subread를 각각 독립 분자로 세지 않는다. 단백질은 기존 OrthoDB 12 필터본에서 표적 속을 추가로 제외한다. 파생 파일과 RNA 원자료 해시는 검증 후 단계별로 기록한다.
- Helixer는 공개 land_plant_v0.3_a_0080과 기본 양방향 겹침 설정을 쓴다. [ANNEVO v2.3.3](https://github.com/xjtu-omics/ANNEVO/tree/42c920f70f52f96c7c06c665a639ec47d9304fff)은 Magnoliopsida 기본 비중첩 추론으로 고정한다. [Tiberius v2.1.0](https://github.com/Gaius-Augustus/Tiberius/blob/v2.1.0/model_cfg/angiosperms.yaml)은 angiosperms, 길이 200,070이며 softmasking을 끈다. GALBA 1.0.11, BRAKER3 v3.0.8은 종마다 격리된 학습 설정을 쓴다.
- TransGenic은 기존 Ep4, 61,440 bp 창, 30,720 bp 이동, FWD+RC 점수 가중치 0.75/0.25, 경계 보강 0.15, 경계 여유 1,000 bp 및 기존 병합을 유지한다. K=5·추가 보정층은 제외한다. 장독 단독과 실제 증거 통합에는 evidence_on, 단백질 단독과 외부 주석 보정에는 de_novo decoder를 쓴다. A1은 경계 2.0, CDS 0.25다. B는 실제 RNA와 구분한 합성 ONT 입력이다. 두 방법을 함께 쓰는 Hybrid는 개발 빈 창 오검출 3/12로 탐색 범위에 둔다. RNA와 단백질 통합의 직접 비교는 같은 원자료와 변환 검증이 있을 때만 한다. 1세대 이소폼은 별도 *Arabidopsis* 진단이다.
- 공동 1차 지표는 가닥과 전체 CDS 구간의 일치를 보는 전사체 F1과 분리한 검증용 장독의 intron chain 지지율이다. 외부 주석 보정은 입력 도구 및 TransGenic 단독에 대한 차이와 회복·손실 수를 내고, 최종 산출물 고정 뒤 비교한다. 기존 계획의 1 Mb 단위 짝 bootstrap 10,000회, 95% 구간, 3%p 비열등 폭과 같은 3종 통과 조건을 적용한다. 결측은 통과에 포함하지 않는다.

등록한 매니페스트 SHA-256은 `2da7c6523bdc977191c2784cf98b3c72d68d533ae048e0efa9109b4b55378f89`이다. `manifest/nuclear_inputs.tsv`는 검색 시작 시의 후보 파일명이고, 실제 사용한 이름·좌표·해시는 위의 결정과 `manifest/assemblies.tsv`가 우선한다.
