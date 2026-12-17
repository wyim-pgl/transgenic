# 식물 4종 평가의 실행 순서와 검증 방법

[입력과 판정 기준](../PROTOCOL.md) · [97건의 파일 상태](predictions.tsv) · [DeltaAI 작업](delta_jobs.tsv) · [환경·명령](README.md) · [short RNA](matched_rna.tsv) · [장독 확인](RNA_QC.md) · [DNA 자료](delta/README.md)

각 작업은 완료된 입력의 해시를 확인한 뒤 별도 출력 폴더에 기록한다. 동일한 작업 이름을 다시 쓰거나 미완성 파일을 정상 입력에 섞지 않는다. 예측 실행에는 참조 주석 및 검증용 RNA를 주지 않는다. 서버별 경로는 이번 실행의 기록이다.

## 파일 배치

- pgl-gpu에서 `W=/home/pgl/scratch1/wyim/wp5_decode/a2/independent_20261216`은 로그·코드·입력 목록·중간 작업, `B=/data/sda1/wyim/transgenic_benchmark_20261216`은 원자료와 GFF3 결과다. `$B/prepped/<종>/nuclear.fa`는 104개 핵 염색체의 종별 파일이다. `$B/ref`의 주석은 채점 전까지 예측과 분리한다. 실험별 로그 및 종료 코드는 `$W/logs`에 있다.
- GB10의 `~/independent_20261216/data`는 RNA 준비, 장독 정렬과 단백질 정렬 선별에 쓴다. `lr_input`과 `lr_holdout`은 용도가 다르다. 원본 BAM의 유료 전달을 보류했다. 식별 정보가 부족한 subread(같은 분자를 반복 판독한 기록)는 독립 분자로 환산하지 않는다.
- Pronghorn은 `/data/gpfs/assoc/pgl/data/Transgenic/independent_plants_20261216` 아래 `dna`, `prot`, `mp`, `galba`, `braker`, `script`, `logs`로 구분했다. 고정된 스크립트는 해당 커밋의 `git archive`에서 추출했다.
- DeltaAI는 `/work/nvme/bilv/wcyim/transgenic/independent_plants_20261216`이다. Pronghorn의 기존 `dtai` 연결을 쓴다. `inputs`와 `manifest`에는 종별 FASTA, 검증을 마친 외부 예측과 입력 배열, 입력 해시 목록을 둔다. `results/TG_DN`에는 창별 점수와 파일 목록이 있다. 다른 `results/<도구>` 폴더에는 해독한 구조와 완료 명세가 있다.

## 입력별 처리

1. [RNA 원자료 검사](verified_sra.tsv)에서 SRA 등록번호, 크기, NCBI MD5, SHA-256과 vdb-validate 결과를 확인한다. `Zjp`의 [라이브러리 표](zjp_libraries.tsv)는 `$W/manifest/zjp_libraries.tsv`로 배치한다. [prepare_plant_pairs.sh](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/prepare_plant_pairs.sh)와 [align_plant_pairs.sh](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/align_plant_pairs.sh) 옆에 [plant_libraries.sh](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_libraries.sh)가 있어야 한다. 합계 2천만 쌍, 두 mate와 fastp 기록의 해시, BAM과 인덱스, splice 정렬 수 및 XS 태그, 참조 없는 StringTie 조립을 검사한다.
2. [miniprot](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_miniprot.sbatch)에 투입한 OrthoDB 12 단백질은 *Vitis* 12,024,281개, 나머지 각 12,115,085개다. [완료한 묶음](verified_miniprot_shards.tsv)에서 입력 수와 압축 파일, `##PAF`, mRNA와 CDS 수를 검증한다. [기존 B6 판정](../../../../revision/scripts/evidence/protein_accept.py)은 identity(단백질 정렬 일치율) 30% 이상, 단백질 범위 70% 이상, frameshift 0, GT–AG 또는 GC–AG, 최대 intron 200,000 bp를 사용한다. [선별](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_mp_accept.py)에서는 최상위 점수가 유일한 경우만 쓰고 21개 이상 위치에 걸친 protein query를 제외한다. [전장 투영](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_protein_tracks.py)은 같은 유기체의 중복 범위를 한 번 세어 채널 24에 넣는다. miniprot 자체는 중복을 뺀 CDS 투영이다. 한 locus에서 여러 정렬 구조를 낼 수 있으므로 유전자 예측기와 구분한다.
3. [GALBA](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_galba.sbatch)와 [BRAKER3](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_braker.sbatch)는 같은 Red 처리 게놈과 같은 단백질 집합을 사용한다. 반복 구간의 대소문자를 제외한 게놈 서열은 동일하다. 종과 도구마다 분리한 AUGUSTUS 설정을 쓰고 BRAKER3에만 short RNA BAM을 제공한다. 종료 상태와 출력을 확인한 뒤 GFF3를 대조한다.
4. [장독 처리](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_flcdna.py)와 [RNA 입력](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_rna_tracks.py)은 각각의 자료 역할, 가닥과 경계, 소스별 마스크를 검증한다. TransGenic의 RNA·단백질 조건은 같은 BAM에서 주석 없이 조립한 구조를 EST 슬롯의 대리 입력으로 넣는다. 전사체 구조 한 종류가 한 단위다. 원래 EST 분자 수나 RNA 발현량을 뜻하지 않는다. 단백질의 HSP 위상 채널은 비워 둔다.
5. 외부 도구의 [GFF3 검사](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_gff.py)를 마치면 해시를 양쪽 서버에서 대조한다. [보정](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_refine.py)은 실제로 불러온 모듈의 해시, DNA 파일과 외부 GFF3를 확인한다. A1은 DNA 점수와 외부 경계, B는 합성한 채널과 기존 decoder, Hybrid는 합성 채널과 경계를 함께 사용한다. [별도 입력 조건](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_channels.py)은 장독 단독, 단백질 단독, 조립 전사체와 단백질로 나뉜다.
6. 각 Slurm 작업에서 `sacct`의 본체와 모든 하위 단계, stdout·stderr와 도구 로그 끝, 파일 수·레코드 수·종료 표시와 해시를 확인한다. Pronghorn의 `.extern`에서만 메모리 신호가 발생한 경우 본체와 모든 프로그램 단계가 정상이고 파일이 완전할 때 이를 기록하고 사용한다. 본체가 실패하면 원인을 고치고 같은 입력 전체를 별도 출력 폴더에서 다시 처리해 검증한다.

## 합치기와 평가

[plant_merge.py](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_merge.py)는 해당 종의 모든 조각에서 순서와 좌표, 도구명, 완료 기록, SHA-256을 대조하고 기존의 1,000 bp 경계 여유와 중복 제거 기준을 적용한다. [plant_inventory.py](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_inventory.py)가 97개 파일의 근거를 모두 확인했을 때만 `PANEL_FROZEN`을 출력한다. 중간 집계에는 `SNAPSHOT`이 표시된다.

[구조 평가](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_panel.py)는 각 예측의 경로를 종 및 방법에 묶는다. [세부 지표](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_score.py)에서는 CDS가 gene을 직접 부모로 삼는 입력과 명시적으로 분리된 종결코돈을 처리한다. 알려지지 않은 phase를 이유로 정답 CDS를 버리지 않는다. 인트론 길이는 양수여야 한다. 예측 좌표가 같은 구조는 한 번만 세고 같은 가닥·같은 염색체에서 비교한다. 단백질 대표 서열은 유전자별 최장 CDS에서 뽑는다. 말단 종결코돈을 제거하고 내부 종결코돈은 따로 센 뒤 번역 결과에 X로 남긴다. [단백질 평가](../../../../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/plant_quality.py)에서는 동일한 lineage와 HOG 데이터베이스 및 분모를 대조한다.

장독 독립성이 확인되지 않은 항목은 `NA`다. 구조 비교와 1 Mb 블록별 10,000회 paired bootstrap(같은 표본을 반복 추출한 짝 비교)의 결과는 이와 별도로 기록한다. 독립 분자 기반 공동 지표를 확인하기 전까지 종합 비열등성이나 우월성을 선언하지 않는다.
