# 근연종 CDS를 GMAP으로 투영하는 별도 벤치마크

2026-12-21 09:31 PST. [ALLHiC 위키](https://github.com/tangerzhang/ALLHiC/wiki/ALLHiC%3A-identify-allelic-contigs)에서 연결한 [개발자 절차](https://github.com/tangerzhang/ALLHiC/issues/16)와 [대응표 코드](https://github.com/tangerzhang/ALLHiC/blob/4710d96b2872468dd0440798e7c793896503a936/scripts/gmap2AlleleTable.pl)를 확인했다. 타깃의 정답 주석은 예측과 분리한다. 앞서 등록한 [97개 조합과 계산 조건](../../PROTOCOL.md)은 유지한다.

## 입력과 출력

1. [근연종 자료](sources.tsv)에서 각 기증종의 CDS(단백질 코딩 서열), 원본 주석, 원본 게놈의 버전과 내용을 대조한다. 핵 유전체 단백질 코딩 유전자별로 가장 긴 CDS를 사용한다. 같은 길이는 ID 순으로 정한다. 같은 CDS가 서로 다른 기증 유전자에 있으면 각각 유지한다. 비번역 유전자, 명시된 pseudogene(위유전자), 기관 유전체를 제외한 내역을 기록한다. 좌표와 FASTA를 대조할 수 없는 입력은 원인을 확인하기 전까지 실행하지 않는다.
2. `reference.cds.fasta`에는 근연종 유전자의 CDS를 둔다. `reference.gff3`는 같은 유전자의 **근연종** 게놈 좌표다. 원본은 보존하고 두 파일의 ID를 공백 없는 공통 이름으로 연결한다. 대응표에 필요한 gene 레코드의 Name과 질의 ID가 정확히 일치해야 한다.
3. `gmap_build`의 입력은 기존 평가에서 확정한 종별 핵 염색체 전체다. `gmap -D ... -d DB -t ... -f 2 -n N reference.cds.fasta`의 `gmap.gff3`는 **타깃** 좌표다. 이 과정에 타깃 주석, 타깃의 RNA와 단백질을 넣지 않는다. 기증종의 주석에 의존하는 조건이므로 DNA 단독 비교와 분리한다. 기존 단백질 실험의 동속 제외 조건과도 다르다.
4. `gmap2AlleleTable.pl reference.gff3`는 위 두 GFF3에서 기증 유전자와 타깃 서열 ID의 대응표를 만든다. 원래 타깃이 이미 염색체급으로 조립돼 있으므로 여기서 contig(연속 서열)는 평가 대상 FASTA의 서열 한 개다. 연결된 염색체 수와 중복을 제거한 서열 집합 및 행의 대응을 별도 코드로 점검한다. 위치가 다른 두 경로가 같은 염색체에 놓이면 대응표의 열 한 개로 합쳐진다. Hi-C scaffold(조립 연결) 결과나 대립유전자 위상 정답이 없어 이 표의 정확도와 유전자 예측 F1을 구분한다.

## 기증종과 사전 고정한 조건

- 원본 유전자 구조 주석과 기존 CDS가 있는 주 비교 4쌍은 *Vitis vinifera*에서 *V. piasezkii*로, *Catharanthus roseus*에서 *Periploca sepium*으로, *Zoysia matrella*에서 *Z. japonica*로, *Carex rostrata*에서 *Cyperus rotundus*로 투영한다. 앞의 포도와 잔디는 동속, 나머지는 같은 과의 다른 속이다. 같은 과의 비교에서는 염색체 수준 주석을 우선했다.
- *Periploca*에는 같은 과의 scaffold 수준 *Nerium oleander*를 별도 대조한다. *Cyperus*는 [PGDD 2.0](https://plantgenome.uga.edu/genome/Cypes)의 *C. esculentus* CDS와 gene 단위 위치 파일도 별도로 확인한다. 이 파일은 위치 표에서 유래한 gene 좌표만 있으므로 원본 GFF3가 있는 주 비교와 구분한다. 개별 엑손을 추정해 기증종 원본 주석으로 쓰지 않는다.
- 매핑 경로 상한 N은 주 비교에서 유전자별 1개로 고정한다. 다중 위치 비교를 위해 2, 3, 4도 모두 보고한다. 이 상한은 배수성을 단정한 값이 아니다. 점수를 보고 기증종이나 N을 고르지 않는다.
- 유전자 구조는 GMAP이 실제로 출력한 CDS를 대상으로 한다. 별도 투영 비교에서는 질의가 CDS뿐인 점을 이용해 매핑된 exon 전체를 코딩 구간으로 간주한 결과도 구분한다. 같은 염색체, 가닥, 모든 구간이 같은 경우에만 정확 일치로 센다. 매핑이 없는 질의와 CDS가 없는 경로를 각각 보고한다. 같은 타깃 구조가 중복된 경우 기존 평가와 동일하게 한 번 센다.
- 비교 범위는 같은 네 종의 104개 핵 염색체다. 서열과 주석 해시, 질의 수, 미매핑 수, GFF3 계층, 좌표, 경로 상한과 대응표를 검증한 다음 [기존 구조 채점](../../results/README.md)과 공통 조건으로 평가한다. 정확한 CDS 구조와 intron chain(인트론 위치와 순서), CDS 염기 단위 지표를 분리한다. 1 Mb 블록을 같은 순서로 10,000회 짝지어 복원 추출한다. 동결한 비교 결과와 합산하거나 원래의 판정을 수정하지 않는다.
