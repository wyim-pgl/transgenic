# 4종의 RNA 입력과 독립적인 검증 자료

2026-12-17 PST · [공개 SRA 파일 대조](verified_sra.tsv) · [원본 BAM 후보와 전송 비용](../original_rna/README.md) · [실행 명령](README.md)

**Vitis 잎 한 시료에서 read 2개 이상이 같은 intron chain(인트론의 위치와 순서)을 보인 구조는 16,189개였다.** 이는 검증 자료의 범위를 보여 준다. 원본의 분자 구분과 주석 제작 이력은 확인 중이다. 전사체 정답 수와 모델의 예측 점수는 따로 산출한다.

## Vitis 자료의 범위

- [SRR33464596](https://www.ncbi.nlm.nih.gov/sra/SRR33464596)의 282,342개 중 280,564개(99.37%)가 정렬됐다. 19개 염색체에서 MAPQ(위치 신뢰도) 30 이상, 염기 일치율 95% 이상, read의 90% 이상 정렬과 단일 1차 정렬 조건을 통과한 것은 219,539개다. 염색체별 7,007~18,070개다. 원본 시료는 DVIT2027의 잎, 조립본은 Baishui-40이다.
- [집계표](lr_alignment_counts.tsv)에서 가닥을 판별한 spliced read(인트론을 건너 정렬한 서열)는 195,199개였다. 구간을 0부터 세고 끝점을 제외한 좌표로 변환했다. 염색체·가닥·경계를 묶어 중복을 제거하고 별도 구현에서 다시 합산했다. 관측한 105,974개 splice junction 중 78,621개, 51,155개 intron chain 중 16,189개가 2개 이상의 read에서 보였다. 3개 이상이 지지한 chain은 10,538개였다.
- 이 집계는 CDS(단백질 코딩 영역)로 자르기 전의 전체 read 구조다. UTR 차이가 있으면 같은 코딩 구조도 서로 다른 chain으로 보인다. 잎 이외의 발현과 유전자별 정확도는 이 자료만으로 추정하지 않는다. [샘플별 검증 내역](flcdna/SRR33464596.json)
- [추가 자료 조사](../original_rna/vpi_transcriptomic.tsv)에서 전사체 장독 1건과 Illumina 19건을 확인했다. 입력 집합 PRJNA1178252에 없는 Baishui-40 15건은 보조 분석 후보다. 점수 확인 후 유리한 검증용 자료를 고르는 일을 피하기 위해 동결한 주 분석과 분리한다.

## Zoysia 입력

- [PRJNA1314844](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1314844) Revio 전장 cDNA 4개 조직의 4,722,309개 중 4,492,659개가 정렬됐다. 입력용 필터(MAPQ 20, 일치율 98%, 정렬 비율 80% 이상) 통과 3,615,970개, 그중 가닥을 판별한 spliced read는 3,111,579개다. 검증용 SRR16979014, SRR16991519, SRR29758218은 이 입력에 들어가지 않았다. [원래 배정](../manifest/rna_roles.tsv)
- [ENA 파일 별칭](ena_run_aliases.tsv)과 [라이브러리 대응표](zjp_libraries.tsv)를 기준으로 양끝을 별도 등록한 24건을 12쌍으로 매칭한다. 한 read의 두 끝에서 순번·방향·바코드를 각각 검사한다. IP5 첫 1만 쌍의 일관된 짝 정렬은 7,878개였다. 두 번째 read를 한 칸 회전한 대조에서는 38개였다.
- *Arabidopsis*의 기존 BRAKER3 입력 BAM 한 개에서 참조 주석 없이 StringTie로 전사체 33,077개를 재구성했다. 7개 서열에서 가닥별 염기 및 splice 경계 채널 7개의 전체 배열이 독립 계산과 일치했다. 이 조건은 조립 전사체를 종류별로 한 번 세는 대리 입력이다. 실측 EST나 장독 분자 수와 구분한다.

## 재현 자료

[정렬](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/align_plant_flcdna.sh) · [자료 역할과 좌표 검사](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_flcdna.py) · [입력 변환](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_rna_tracks.py) · [등록번호별 QC](flcdna/)

공개 SRA 변환본 51개, 122,150,958,254 bytes 모두 vdb-validate와 NCBI MD5를 통과했다. 파일별 SHA-256도 함께 기록했다. 원본 제출 BAM의 해시는 별도로 관리한다.
