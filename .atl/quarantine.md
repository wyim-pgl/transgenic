# TransGenic quarantine — 반복하지 않을 접근과 재검토 조건

## 2026-12-30 DNA 단독 실험

- [후보 상한과 대조](../mydocs/working/independent_plants_20261216/dna_rank_20261230/README.md). 원래 TG_DN 창별 예측의 모든 정답을 보존해도 Helixer보다 5,598개 적다. 새 경로가 없는 단순 재병합으로 정답 수 역전을 기대하지 않는다.
- 여러 DNA 출력을 모두 합치면 6개 염색체에서 정확한 구조는 늘지만 F1이 0.2798로 하락한다. 후보의 독립적인 품질 판단이 있을 때 다시 비교한다. 240개 창의 개별 재표집은 겹침을 무시하므로 205개 구간 재표집 결과를 쓴다.

## 2026-12-30 donor와 창 재병합

- [4종 실험](../mydocs/working/independent_plants_20261216/trust_20261230/README.md)에서 Tile_DN은 fusion을 203개 줄였으나 정확한 전사체도 145개 잃었다. 창 중심 거리만으로 기본 병합을 대체하지 않는다. 후보별 splice 점수와 복수 chain이 확보되면 함께 비교한다.
- 같은 Ep4의 네 출력이 일치해도 ANN, TIB, BR3에 Gate를 일괄 적용하면 원래 입력의 F1이 낮아졌다. 새 근거가 있는 경우에만 별도 검증한다. Patch_HEL은 HEL을 입력으로 사용하며 4종 결과 확인 후 추가했으므로 새 자료에서 검증해야 한다.

## 2026-12-16 Step 0 확인 및 독립 종 비교

| 반복하지 않을 접근 | 근거 및 재개 조건 |
|---|---|
| 서로 다른 Helixer 예측 파일의 점수 혼용 | 참조가 같아도 시험 블록의 고유 CDS 구조가 Chr4 9개, Chr5 96개 달랐다. 같은 파일과 해시를 사용한다. |
| 개발 표의 검출 수를 정확 유전자 수로 해석 | 단백질 입력의 137/163은 일부 겹침, 정확한 구조는 88/163이다. 염기 하나 이상 겹친 수와 구조 일치 수를 분리한다. |
| Hybrid를 빈 구간 기준 통과로 기재 | 개발 자료에서 B 단독 2/12, Hybrid 3/12다. Hybrid는 탐색 결과로 구분하고 보정 전 입력과 짝지어 보고한다. |
| P4b 2/2 및 1/1을 대안 이소폼 고정밀도로 사용 | 한 구조가 중복이고 두 고유 구조 모두 TAIR10 대표 CDS와 같다. TAIR10 대안 CDS와 AtRTD3 전체 일치를 분리한다. |
| `ZJN_r1.1.genes.gff.gz`를 염색체 FASTA에 연결 | 이 파일은 scaffold 좌표다. 같은 릴리스의 염색체용 `ZJN_r1.1_pseudomol.gff3.gz`로 ID와 좌표를 확인한다. |
| 기존 CPU 로그의 열 번의 채점 예외를 누락된 예측으로 간주 | `score_test_block_cds` 호출에서 실패한 뒤 GFF3가 남았다. 후속 집계와 별도의 GFF3 채점 결과를 대조했다. |
| miniprot 정렬 실패 파일을 재사용 | Pronghorn `6343409_20–23`은 48 GiB batch에서 모두 23,851개 처리 후 메모리 부족으로 중단됐다. 별도 폴더에서 같은 단백질 전체를 `-K 128k`, 210 GiB로 재실행한다. 2만 단백질에서 이전 명령과 동일한 GFF를 확인했다. |
| Fastq 쌍의 해시 한 줄만으로 재개 | 두 mate와 fastp JSON을 모두 대조한다. 샘플 수와 이름, 명시된 mate 방향을 확인하고 총 2천만 쌍을 실제 완료한 경우만 완료 처리한다. |
| 다운로드한 SRA의 순번을 ZMW로 간주 | `SRR38033593` 등에서 보이는 연속 숫자만으로 분자 독립성을 정할 수 없다. 원본 식별자나 분자별 consensus 생성 이력을 확인한다. |
| 같은 연구의 등록번호 두 개를 독립 분자로 합산 | `SRR16979014`, `SRR16991519`의 read 전체를 순서대로 비교했다. 8,187,356개, 17,782,907,938 bp와 해시가 일치하므로 한 번만 검토한다. |
| *Zoysia* PRJNA604914를 등록별 양끝 read로 풀거나 한 라이브러리의 모든 바코드가 같다고 전제 | `pairsZjp19`에서 R1이 누락됐다. 한 accession에 한쪽 read만 있고 파일명 IP2의 R1과 R2는 연속된 등록도 아니다. `pairsZjp19b`는 IP1의 261번째 spot에서 관측 index가 달라 종료했다. [원본 파일명과 매칭 표](https://github.com/wyim-pgl/transgenic/blob/69fb8cd0f4c81215683dfd68f1a14e36179e4d0b/mydocs/working/independent_plants_20261216/execution/zjp_libraries.tsv)를 사용한다. 순번과 방향을 검사하고 양쪽 바코드 전체 순서가 같은 경우만 허용한다. |
| 경로에 이름이 같은 코드가 있어도 디스크의 파일 하나만 확인 | `3801637`은 실행 전에 철회했다. [실행 코드](https://github.com/wyim-pgl/transgenic/commit/0b233ed0b01c5c790e3788272e67d1678abe98a0)에서 고정 decoder 디렉터리를 앞에 두고 부모·작업 프로세스가 각각 불러온 모듈의 실제 해시를 검사한다. `3801647`은 32개 창의 DNA 바이트와 두 시험의 출력이 일치했다. |
| 등록 파일의 종류만 보고 모두 BAM으로 요청 | SRR21821661에 포함된 `Cyperus_esculentus.fasta`도 NCBI 종류에 bam으로 표기됐다. 원본 파일명과 MD5를 별도로 대조한다. |
| 독립 분자 지원을 단순 SRA read 수로 대체 | 2026-12-17 저자 결정으로 유료 원본 전송을 보류했다. read 기준은 별도 진단이며 분자 단위 독립성을 확인하기 전에는 4종의 종합 승리로 집계하지 않는다. |
| Vitis의 모든 단백질 파일에 같은 서열 수 가정 | 같은 속을 빼면서 0·3·11번 파일의 수가 달라졌다. `prot/batch_6343403/inputs.tsv`의 고정된 SHA-256과 파일별 서열 수를 대조한다. |
| BUSCO 오프라인 경로를 임의 이름 `/lineage`로 연결 | 6.1.0에서 `_odb12.2`가 자동으로 붙어 실패했다. 읽기 전용 `/embryophyta_odb10` 이름을 유지하고 `--opt-out-run-stats`를 명시한다. 첫 비교용 시험에 기본 익명 통계 전송 시도가 있었고 서버 응답은 404였다. |
| BED 간격이 0인데도 intron으로 세거나 미상 phase를 0으로 간주해 명시된 종결코돈을 빼는 방식 | GTF 순서, 부분 구조, 분리된 정지 코돈, 중복 부모, 0길이 intron 및 검증 파일 경로 바꿔치기를 반례로 재현하고 수정했다. 시험에는 합성 자료만 썼다. |
| miniprot 묶음 8의 부분 출력 사용 | 2026-12-17 `6343409_32`(*Zoysia*), `6343409_35`(*Vitis*)가 48 GiB의 batch에서 각각 479,932개와 485,109개 처리 뒤 메모리 한도를 넘었다. `mp/quarantine`으로 옮기고 `6343492_32,35`에 동일한 각 1,010,000개를 210 GiB, `-K 128k`로 처음부터 제출했다. 대체 작업의 전체 결과가 검증되기 전에는 승인한 정렬 목록에 넣지 않는다. |
| miniprot 묶음 10의 *Zoysia* 부분 파일 사용 | `6343409_40`의 batch가 777,233개에서 메모리 부족으로 중단됐다. 부분 파일은 `mp/quarantine/Zjp_10_6343409`에 격리했다. `6343530_40`은 210 GiB, `-K 128k`로 전체 단백질 1,010,000개를 새 경로에서 다시 처리한다. |
| 모든 PacBio 파일에 같은 VDB 컬럼이 있다고 가정 | `lrSpot24`에서 Zoysia 입력용 FASTQ 유래 파일에 `LINKAGE_GROUP`이 없어 중단했다. 부분 출력은 `lrSpot24_failed`로 격리했다. 물리 컬럼을 확인하고 파일에 없는 열과 비어 있는 열을 구분한 뒤 `lrSpot24b`에서 모두 처음부터 대조했다. ENA 전체 파일과 256 KiB 표본의 범위를 구분한다. |
| 반복서열과 겹치면 모두 오탐으로 분류하거나 구간별 신뢰한계를 더함 | 두 도구가 같은 위치의 다른 경계를 예측할 수 있다. 원본을 보존하고 참조 일치 및 RNA·단백질 겹침과 실제 정답 손실을 분리해 확인한다. 전체 차이는 동일한 블록의 원래 차이에서 직접 10,000회 재표집한다. |
| RTX 4090과 GH200의 출력을 교환하거나 중복 작업으로 대체 | *Vitis* 첫 32개 창의 점수 배열 비트열은 모두 달랐고 해독 결과도 한 창에서 달랐다. PyTorch 배포판도 달라 원인을 하드웨어 하나로 단정할 수 없다. 비교 중에는 동일한 GH200 설정을 유지한다. |
| GALBA 프로그램의 정상 종료만으로 유전자 구조 승인 | `6343444_1`의 원본 `archive/augustus.hints.gff`에서 35개 ID가 서로 다른 위치에 붙었다. `g458` 두 개의 CDS가 최종 `g431.t1`로 합쳐졌다. 한 레코드 삭제, 부모 경계 확장, GFF3만 수정하는 방법을 배제한다. 각 AUGUSTUS 병합에서 ID 유일성을 보장하고 원본과 좌표를 대조한 뒤 학습 및 후처리를 검증한다. |
| *Cyperus*의 합쳐진 GFF를 검증용 입력 조각으로 바로 재생 | 원본 조각에 있던 서열 시작 표지가 병합본에 없어 `rawJoin28`에서 헤더가 비어 중단됐다. 빈 출력은 격리했다. `rawJoin28b`에서 진단용 사본에 구분 주석을 복원해 재현했다. 이 파일은 비교에 쓰지 않는다. |
| *Periploca* `6343444_2`를 순서나 개수만 맞아 승인 | 전사체 16개에서 두 위치가 섞였다. 이전 결과는 격리했고 단백질 전체를 다시 정렬한다. 묶음 중 하나라도 검증에 실패하거나 재결합한 바이트열이 원래와 다르면 후속 입력으로 사용하지 않는다. |
| `6343444_0,3`의 부분 훈련 상태 사용 | Slurm 시간 초과로 최종 주석이 없었다. *Vitis*만 저자 승인을 받아 검증된 원시 정렬에서 재개한다. *Zoysia*는 원자료부터 다시 정렬한다. 최종 GFF3의 구조, 중복 ID, 입력 수, 해시와 본체·batch 검증 이전에는 채점하지 않는다. |
| OMAmer 검색 행 수와 전체 FASTA 수를 조건 없이 같다고 가정 | Pronghorn `6344561_9`의 입력 23,453개 중 4 aa인 2개가 빠져 본체 및 batch가 1로 종료했다. 2.1.2의 `SequenceReader.read`는 고정 DB의 k=6보다 짧은 입력을 검색하지 않는다. 101개 입력 전체 조사에서 5개 집합의 12개가 해당했다. 실패한 산출물은 사용하지 않는다. 전체 입력에서 다시 실행하고 6 aa 이상인 모든 ID 및 길이를 대조한다. 짧은 서열은 별도 표기하며 비율의 분모는 저자 결정을 따른다. |
| OMAmer 2.1.2의 `qseqlen`을 원래 아미노산 수와 같다고 검사 | `sequence_buffer.py`는 한 칸의 구분자를 포함해 기록한다. *Cyperus* 세 파일의 71,922행이 모두 1씩 길었다. `e4f8a55`가 고정된 버전과 DB 해시를 확인하고 그 차이를 검사한다. 다른 버전은 먼저 실제 출력과 대조한다. |
| miniprot 투영 249만~270만 개에 BUSCO 검색을 64개 동시 실행 | `6344555` 네 노드 모두 15:37 PST에 마지막 출력 이후 39분 이상 지났다. 세 노드의 HMMER thread가 `squashfs_cache_get` 대기 중이었고 작업 메모리 상한 214 GiB에 근접했다. 강제 종료가 노드 장애로 이어진 연구실 기록이 있어 수동 취소하지 않는다. `6344683`은 CPU 16개로 전체 입력을 새로 실행한다. 기존 산출물은 격리하고 종료 뒤 별도 확인한다. |
| BUSCO 6.1.0에서 대형 miniprot 입력의 HMMER 검색 1,614개 종료를 전체 완료로 간주 | `6344683`의 출력 집계는 대상마다 전체 배열을 반복해서 확인한다. 종별 5.1~5.9 GiB의 결과에서 시간이 길어진다. 원래 도구와 같은 순서 및 값이 유지되는지 별도 대조하고 전체 단계를 검증한다. 검색 종료만으로 결과 명세에 넣지 않는다. |
| `6344683`의 검색 완료를 단백질 평가 완료로 간주하거나 시간 초과 후 작업 폴더 전체를 재사용 | 네 작업의 12시간 상한이 지나 2026-12-19 03:41 PST에 `TIMEOUT`이었다. 저자 승인 후 `6344742`에서 각 1,614개 입력·행·종료 표시·체크섬을 대조했다. 인증된 검색과 해당 종료 기록만 새 폴더에 옮기고 나머지는 `6344751`, `6344755`에서 새로 처리한다. |
| 수백만 건의 단백질 ID를 반복 조회할 때 소형 입력의 소요 시간을 그대로 적용 | *Zoysia*에서 OMArk의 단백질군 ID 조회는 801,341회다. `list` 탐색을 반복하는 대신 순서 보존 인덱스만 작업 사본에 적용했다. [네 종의 참조 비교](https://github.com/wyim-pgl/transgenic/blob/2e6ccbe0ea63ed59ff7dac934ee090d5cf50fc24/mydocs/working/independent_plants_20261216/results/protein/OMARK_LOOKUP.md)에서 요약 해시가 일치했다. 다른 버전은 실제 코드와 대조한다. |
| `6344555_0`~`_2`의 메모리 신호를 extern 단독 경고로 처리 | 2026-12-19 09:51 PST에 본체는 `TIMEOUT`, batch는 `OUT_OF_MEMORY`이고 oom-kill 기록이 있었다. `_3`은 노드 장애와 자동 재시도 실패였다. 네 건 모두 제외하고 새 작업에서 전체 입력을 처리했다. |
| DNA 도구 고유의 모든 예측을 반복서열 검토 후보로 간주 | 초안의 `source_only`는 네 도구 중 단독, 반복 비율 50% 이상, 참조 코딩 범위 밖, RNA 및 단백질 중첩 없음의 교집합이었다. `unique_of_four`와 `unique_outside_unobserved_ge50`를 구분한다. 같은 구조가 보정 뒤 없더라도 가닥별 CDS 중첩을 대조한다. |
| `6344751`과 `6344755`에서 대형 투영의 OMAmer 검색 완료를 OMArk 분류 완료로 간주 | 원래 목록 조회 방식은 18시간에 종료됐다. 네 작업 모두 `TIMEOUT`, batch `CANCELLED 0:15`, OMArk 출력 없음. [대형 투영의 별도 재실행](https://github.com/wyim-pgl/transgenic/blob/a4927b49e275c3ae2f5072f119234623066b5444/mydocs/working/independent_plants_20261216/results/protein/OMARK_LOOKUP.md) `6344789` 4건이 정상 종료됐다. 12월 19일에 종료된 작업끼리 확인할 수 있었던 범위는 BUSCO 및 OMAmer 검색까지였다. [12월 22일 대조](https://github.com/wyim-pgl/transgenic/blob/100e637e1abe28cd8d0f819fea92b28e3f07a3a2/mydocs/working/independent_plants_20261216/followup_20261221/omark/README.md)에서 18시간 제한을 두지 않고 원래 OMArk를 공통 입력으로 다시 실행했다. 26시간 2분 52초~30시간 32분 51초 후 최종 ID별 판정이 모두 같았다. 대형 입력은 이 소요 시간을 고려한다. |
| 변환 SRA의 movie 또는 read group을 개별 분자 ID로 해석 | 2026-12-21. 원래 BAM 헤더에 관측 실행을 구분하는 PU와 CCS/SUBREAD 표시는 남지만 검증 5건의 행별 이름은 순번이다. Zjp 중복 런은 파일의 헤더 해시까지 같다. movie와 ZMW의 검증된 연결 및 주석 제작 이력 확인 전에는 독립 분자 수를 산정하지 않는다. |
| 기증종 CDS를 첫 phase와 무관하게 붙이거나 중복 전사체 ID를 덮어쓰기 | 2026-12-21. `donors47`에서 부분 CDS 2염기 차이를 발견했다. 포도 3개와 사초 1개는 첫 코돈의 1~2염기를 배포본에서 제외했다. 원래 FASTA의 frame과 GFF3 첫 phase를 확인하고 전사 방향 시작점에만 적용한다. `76ad103`은 중복 부모, 어긋난 가닥과 범위를 거부한다. |
| 165 MiB급 Kazusa 잔디 파일에 1,200초 고정 제한을 적용 | `gmSources47`에서 134,282,945/172,925,541 bytes로 중단했다. 같은 상한의 자동 재시도는 종료하고 7,200초에 별도 폴더로 처음부터 다시 받는다. 이전 미완성 파일은 제외한다. |
| GMAP의 유전자 전체 범위를 출력된 엑손의 양 끝으로 바로 간주하거나, 불일치가 있으면 경로를 삭제 | 2026-12-21. Vpi에서 `D023826.path1`의 경계가 달랐다. `6346114`로 4가지 설정의 질의 639건을 다시 매핑해 원래 출력과 행 단위로 전부 일치했다. [검증 절차](https://github.com/wyim-pgl/transgenic/blob/e3f2c4fb8d65d70a71db778a39e8fefa24a43a5f/mydocs/working/independent_plants_20261216/followup_20261221/gmap/replay.py)를 다른 기증종에도 그대로 적용한다. |
| fastp 로그의 정상적인 필터 제외 수를 실패로 간주 | 1.4.0의 정상적인 네 가지 `reads failed due to ...` 행을 개수까지 일치할 때만 분리한 뒤 실제 오류를 찾는다. `e3f2c4f`의 검사를 GB10 28건에서 확인했다. |
| ENA 다운로드가 HTTP 200이어도 무결성 확인 전에 사용 | 2026-12-21. SRR29758218과 SRR38033593의 SSL 연결이 각각 110,231,743 및 133,679,743 bytes에서 끊겼다. 두 파일은 격리하고 새 전송을 시작했다. [등록된 크기와 MD5](https://github.com/wyim-pgl/transgenic/blob/47ae0065915d3e5ad5275d1db9aafb7183d7e5cd/mydocs/working/independent_plants_20261216/followup_20261221/provenance/ena_files.tsv), 압축 초기 해시, 전체 행과 염기 수 및 순서를 확인한 뒤에만 비교한다. |
| 단백질 표 행 수만으로 주·보조 기증종과 검증 작업의 대응을 인정 | 2026-12-21. 교차 검토에서 의도적으로 중복하거나 섞은 표를 통과하는 문제를 재현했다. [수정본](https://github.com/wyim-pgl/transgenic/blob/1d5a2935da4d4823b8c0ce35cc3ffc82b36023be/mydocs/working/independent_plants_20261216/followup_20261221/gmap/check_comparison.py)은 6개 기증종의 정확한 집합과 역할, 입력 수, 분류 수 및 작업 해시를 확인한다. 실제 GMAP 채점 전 보완했다. |
| 공개 파일 다운로드 중간의 연결 종료를 완전한 파일로 오인 | 2026-12-21. GB10의 SRR21821661 첫 전송은 TLS 중단, SRR38033593의 HTTPS 전송 재연결은 403이었다. 이전 조각은 해석에 쓰지 않는다. 동일한 공개 파일의 크기와 MD5, 전체 염기와 순서 대조를 통과해야 한다. |
| 다운로드한 ENA FASTQ의 바이트 수와 앞부분만 대조 | 2026-12-21. SRR21821661의 첫 전체 HTTPS 전송은 크기와 접두 해시가 같았으나 MD5가 040a9a28b18058883ed889f4796f271f로 기대값 68ba08595741b6e8f750fef1bcb5675b와 달랐고 gzip 무결성 검사도 실패했다. 파일을 격리하고 공식 FTP에서 처음부터 수신한다. 전체 MD5와 FASTQ 구조, NCBI의 순서별 염기 해시를 모두 확인한다. |
| FTP/HTTPS 수신 중 서버 오류가 파일에 포함돼도 종단 도달을 성공으로 처리 | 2026-12-21. SRR21821661 및 SRR38033593 전송 중 XML `ConnectionClosedException`이 각각 198, 202 bytes 삽입된 사례를 확인했다. 오류본은 격리했다. 구간별 검증, 전체 원본 해시와 서열 순서 확인 전에는 채택하지 않는다. |
| 연속 접속이 끊어진 ENA 파일에서 크기가 늘어나는 것만 확인 | SRR29758218 다운로드 중 바이트 3,067,817,190부터 202 bytes의 XML이 확인돼 이 전송만 중단하고 격리했다. [범위 확인](https://github.com/wyim-pgl/transgenic/blob/15d50e398a9f8f1ceb7ac5a2dff23f5b6214e492/mydocs/working/independent_plants_20261216/followup_20261221/provenance/fetch_ena.py)과 전체 MD5 및 기존 NCBI 염기 해시를 확인한다. |
| ENA의 전송 프로토콜을 바꾸면 내용 삽입도 방지된다고 간주 | SRR21821661의 FTP 재수신에서도 916,957,033번째 바이트(0 기준)에 XML이 확인됐다. 그 수신만 중지하고 격리했다. 공개 파일을 바이트 범위별로 검증한 뒤 전체 해시를 확인한다. |
| 공개 파일의 첫 구간이 거부된 등록과 앞선 다른 등록을 같은 완료 상태로 표시 | 2026-12-21. SRR16979014의 첫 범위 요청 중 HTTP 403이 있었고 수신본은 비어 있었다. SRR21821661은 다른 파일로, 완료된 전체 해시와 별도 읽기 검사로 확인했다. 두 잔디 등록은 공개 FTP에서 바이트 범위를 검증하며 처음부터 다시 받는다. |

## 2026-12-16 다시 시도하기 전에 확인할 사항

실패한 방법, 판정 보류 사유와 잘못된 가정은 여기에 남기고, 실행할 후속 작업은 [TODO](todo.md)로 연결한다. 대안이 검증되면 기존 기록을 보존하고 해결 근거를 덧붙인다.

| 반복하지 않을 접근 | 근거와 재개 조건 |
|---|---|
| 개발 자료를 보며 보정 계수를 바꾸거나 미달한 보정층을 바로 채택 | [첫 실험](https://github.com/wyim-pgl/transgenic/blob/4b88475c1d4da4b5d85a1d2d4db4da2c69f2bb6c/mydocs/working/ep4_boundary_20261215/README.md)에서 긴 창 F1 0.2047, 염기 정밀도 0.81885로 기준 미달. [별도 필터](https://github.com/wyim-pgl/transgenic/blob/2166123ae65a72b38ac0a05070941743639f2aed/mydocs/working/ep4_long_20261216/README.md)는 학습 창만으로 정했다. holdout 또는 염색체 결과로 다시 튜닝하지 않는다. |
| 예측 문자열만 같으면 필터의 입력 점수도 같다고 판단 | 합성 자료에서 FP16 점수 한 개를 바꿨을 때 원래 예측이 같아도 제거 여부가 달라졌다. [204개 점수 파일 해시](https://github.com/wyim-pgl/transgenic/blob/eff2c55a8b5cbd91903b1be8d2dab81355f69529/mydocs/working/ep4_long_20261216/dev_logits.json)를 고정하고 해시로 확인한 바이트에서 직접 읽도록 수정했다. 파일 생성 당시 해시로 소급하지 않는다. |
| 코드 버전이 다른 폴더에서 이전 전체 해시 목록을 그대로 검사 | 새 파일이 추가되면 목록 자체의 해시가 다르다. 원래 릴리스에서 목록을 검증하고 새 릴리스에서 공유 소스와 추가 소스를 구분해 대조한다. [검증 기록](https://github.com/wyim-pgl/transgenic/blob/2166123ae65a72b38ac0a05070941743639f2aed/mydocs/working/ep4_long_20261216/README.md) |
| Helixer 개발 종 목록을 보고 TAIR10 전장이나 특정 시험 좌표가 학습됐다고 단정 | [공개 기록](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/tech/helixer_training_species_overlap_20261215.md)은 종과 버전까지 확인한다. 좌표별 판정은 실제 사용 구간이 있을 때만 한다. |
| 초기 4종에 단백질 이력이 없다고 가정 | *Thlaspi arvense*, *Juglans regia*, *Paspalum vaginatum*의 단백질 정렬이 [기존 학습용 입력](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/working/benchmark_independent_species_20261216/prior_protein_exposure.tsv)에 있었다. 세 종은 이 이력을 구분한 별도 비교에서만 고려한다. |
| Illumina BAM을 그대로 EST로 표시하거나 검증용 긴 전사체를 예측에 재사용 | 기존 종에서 변환 의미와 자료 분리가 입증될 때까지 BRAKER3와 동일 원자료 비교를 보류한다. [입력 조건](https://github.com/wyim-pgl/transgenic/blob/2c5c1883bd4b86a0ab68e58c373fd764b51521d0/mydocs/plans/benchmark_independent_species_plan_20261216.md) |
| Pronghorn의 종료 상태를 한 줄만 보고 재제출 또는 성공 처리 | CPU 집계 6343127의 본체와 batch는 `COMPLETED 0:0`, `.extern`만 `OUT_OF_MEMORY 0:125`였다. 오류 로그가 비고 455개 파일, 3,703행과 완료 표시가 일치했다. 같은 예외는 본체·실행 단계·전체 로그·출력을 모두 확인한 뒤 판단한다. |
| GitHub에서 열려 있는 이슈를 모두 즉시 재실행 | [열린 이슈 목록](../mydocs/working/open_issues_20261216.tsv)에는 1 epoch에서 종료한 #73과 과거 계획이 섞여 있다. 기존 기록, 선행 조건, 저자 결정 및 예산을 먼저 대조한다. #30~#31의 B7은 새 4종 비교와 구분한다. |
| 전사체 F1이 올랐다는 이유만으로 필터를 기본값으로 변경 | Chr4에서 정확 유전자가 121개 늘었지만 융합 전사체는 33개에서 50개로 늘었다. 융합 오류를 따로 확인하고, 새 변경은 학습·개발 자료로 사전 고정해 별도 검증한 뒤 판단한다. |
| 융합 오류를 새 위치 후보의 기준값만으로 해결하거나 타일 병합 탓으로 단정 | [두 염색체의 새 융합 조합 41개](https://github.com/wyim-pgl/transgenic/blob/8d530a80afba3dcde2dd33a2ed9cb26820768df3/mydocs/working/ep4_long_20261216/chrom/fusion_changes.tsv)는 모두 병합 전에 나타났고 기존 K=5 예측과 겹쳐 선별 대상에서 빠졌다. 30개는 두 구조 이상, 11개는 한 구조와만 겹쳤다. 새 가설은 기존 위치를 포함하는 학습 자료에서 먼저 검증한다. |

## 기존 격리 기록

현재상태는[resume](resume.md)/[handoff](../notes/RESTART_HANDOFF_20261012.md). 과거전체기록은[quarantine_history_20261012.md](quarantine_history_20261012.md)에보존했다. 실패방식과검증된대안을기록하며미완료실행은[todo](todo.md)에둔다.

| 반복하지 않을 접근 | 확인된 사실/대안 |
|---|---|
| MVP50 평가기를 WP5라고 이름만 바꿔 사용 | source198ce14의mvp_decode_panel은50좌위·MVP모델·8채널계약을강제한다. WP5는pilot300·B6 31채널+chain·fixed4099·C2/C5가필요하다. [현재감사](../notes/ccloop_current_model_20261021/WP5_READINESS_AUDIT.md)를따라별도연결·검증해야한다. |
| MVPbootstrap의5/95분위수를WP5의95%구간으로무검토재사용 | mvp_bootstrap.py:161-189는MVP의단측경계를반환한다. 동결A46규칙13의구간의미와대조·독립검토하고WP5통계시험으로확인해야하며임계값을임의로바꾸지않는다. |
| 문서의 끊어진 상대 Markdown 링크를 저장소 루트 파일로 자동 연결 | Graphify 병합 검토에서15개 잘못된 root fallback을 재현했다. Markdown 링크는 포함 문서 기준으로만 해석하고 실제 존재하는 그래프 대상에 연결한다. |
| 단순 Graph 재출력으로 같은 노드 쌍의 다른 관계를 버리기 | Graphify 초기 병합 검토에서 다중 관계 손실 발견. 검증된 original_links를 초기·군집명 출력 모두에 보존, multigraph 표시 및 최종38,057관계/연결 대상0누락 검증. |
| semantic 인용 위치 null을 정밀한 행 인용으로 꾸미기 | 실제로 읽은 파일 전체 범위만 명시하고 location_precision=whole_source로 표시한다. 기존 정밀한 행·페이지 인용은 유지한다. |
| 동일하게 빈 optimizer/scheduler/RNG를 두 checkpoint에서 비교해 READY | e2bee04는 실제 prepared model/optimizer/scheduler schema8파일 및 fullAdamW/four-deviceRNG/기존slot 보존을 독립 검증한다. 단순두파일동일성만으로 완전한 상태를 증명하지 않는다. |
| scancel --state=PENDING --user만으로 원자적 필터를 주장 | 일반scancel은 client snapshot을필터한뒤jobID RPC를보낼수있다.2a48265는 `--ctld`를추가해controller-side state/user필터를사용한다. JobHeldUser reason의원자적보장은없다. |
| Apptainer --containall의 작은 /tmp에서 다수 fixture copy | NGC최초20setup ENOSPC 재현. 소유host/tmp scratch를컨테이너/tmp에명시bind 후36/36PASS,원래실패로그보존/시험scratch정리. |
| epoch09가 정리된 archive3425279 wrapper를 처음부터 재실행 | wrapper는09/10/11고정및원본존재를검증한다. 중단시각epoch manifest/verified/removed와partial을읽어별도복구범위를검토한다. |
| 큰stagingpayload를중첩SSH argv에삽입 | 로컬MAX_ARG_STRLEN(E2BIG)로원격실행전에실패. payload는stdin,작은실행코드만argv로전달한다. |
| 호스트 전용 시험 symlink를 운영 bundle 아래 남기기 | B5 3309786은 C2 host smoke의 절대 `/work/nvme/...` 링크가 컨테이너 `/work` bind 안에서 dangling이 되어 preflight 실패. 10-20 동일 이미지/bind로 재현 후 소유 시험 링크만 제거, 대상 receipt 보존 검증. 실제 입력 검사 게이트를 완화하지 않는다. |
| 완료 C2의 `latest_state=4000`을 최종4099 미달로 판정 | 본학습3379630의 최종은 별도 `resumed/step_04099`; meta/global4099, PILOT_FINAL, PRUNE_EXEMPT, TRAINING_DONE와 allocated postflight receipt를 확인한다. controller complete이므로 재시작/중복제출 금지. |
| compiledcheckpoint키를baregrad/export키와직접대조 | Accelerator저장은_orig_mod.*; gradient/fixedexport는bare. 7266e14는값digest유지·명칭대조만정규화, 실제compile/NGC시험·독립검토PASS. |
| CUDA RNG를nonemptyuint8만확인 | 1byte상태도READY가될수있음. 7266e14는sourceencode_rng+4기기Philox검증, NGCCPU33시험PASS. |
| localRENAME_NOREPLACE성공을실제Lustre지원으로일반화 | 실제host새디렉터리/파일rename 모두EINVAL22. 기존targetEEXIST만으론지원증명아님; fallback금지. controller6e5f0f7의in-place v2방식으로원본이동없이해결. |
| destination없음확인후os.rename면덮어쓰기없다고가정 | 경쟁빈디렉터리가생기면교체됨. atomic no-replace필요,미지원시중단. |
| helpermanifest만검증하면임의phase.script도검토된것 | 실제제출스크립트가해당helper내정확한manifestmember인지결속해야함. |
| legacyvalidator반환tuple을strictJSONcollective에그대로전달 | 3369338첫forward전실패. validator/replay분리시험외dispatch경계시험필요; 전송직전validatedpair만list화. |
| CUDA label구간경계를3414/4096포함여부확인없이기억 | 실제guard1536*labels<5242880는최대3413; 구간<=3413/3414..4095/>=4096. metadata검사는완전한compilerledger증명아님. |
| mark_dynamic annotation만signature에기록 | 실제maybe_mark_dynamic은weak_dynamic_indices사용. 789ecf4는strong/weak별도결속·26시험PASS. |
| parameter/buffer registry만복원 | 일반__dict__속성shadowing및sharedstorage/offset도복원필요. 91c2737·12시험·독립리뷰PASS. |
| userquota로NVMe가용량계산 | bilv는group이아님; project22169/poolddn_ssd softlimit500GiB기준. 10-12재개사용349.4GiB. |
| 3364480 Slurm0만으로복구완료/본학습승격 | 첫forward통제실험만통과. 운영복구코드는미구현,전체checkpoint연속/재개정확일치필요. |
| 입력draw/RNG일치면재개결정성도일치한다고판정 | 3361666은입력tensor·모든RNG동일인데609모델tensor/optimizer불일치. 실제가중치/gradient대조. |
| 최근3/18guard수정이손실차이를만들었다고가정 | 동일조건old/new200→210은모델/optimizer/RNG까지정확일치. 원인은compilerhistory로분리됨. |
| DDPbucket재구성을원인이라고추측 | telemetry has_rebuilt_buckets=0. primed/reset대조로컴파일상태의존성확인. |
| 첫3DNA tier만재생하면legacy200복원충분 | rank3row3915(labels4501)추가compile은200이전. 모든기존특수화이력/첫hint를결속하고증명. |
| rank별서로다른event목록을독립DDPreplay | collective순서불일치위험. 동기화된전역slot별실제각rank companion사용. 임의padding처방금지. |
| 5primer증명에서event-only압축을자동일반화 | 압축전후정확일치추가증명필요. 처음샘플hint가fusion/수치결과에영향. |
| torch._dynamo.reset이diskcache도초기화한다고가정 | 실제NGCsource는filesystemcache미변경. reset통제에서는FX/AOT local/remote lookup을모든case에서동일하게끔. 운영설정무단변경금지. |
| weights만되돌리고priming완료 | parameter객체·None/new/nonpersistent전체bufferregistry·모든RNG·pendinggrads·mode복원. optimizer/scheduler/step진행금지. |
| 과거continuationcontroller3276938재시작 | 중단journal blocked_determinism/jobs[]. 새수정과검증receipt로새controller/저널설계. |
| 3361386 FAILED를새trainer장애로판정 | 의도적USR1으로256정상저장·종료. batch1은400최소시험조건미달. |
| 오래된종료잡을squeue -j로활성판정 | 종료ID는Invalid job id일수있음. squeue -u로활성목록,sacct로종료결과확인. |
| 786GB입력SHA를login에서실행 | 무거운검증은Slurm잡내실행. login은작은fixture/조회만. |
| hostPython을컨테이너Python과동일취급 | DeltaAI host3.6.15,NGC3.12. gzip.GzipFile로감싼tar(modew|)사용; w|gz의compresslevel인자미지원. |
| run전체rglob후cache만필터해증거수집 | 캐시순회55초timeout재현. root/case별필요json/jsonl/log/meta만명시수집. |
| NVMe→HDD mv만하면pool이바뀐다고가정 | 같은Lustre에서mv는SSDpool유지. 새HDD복사→해시/내구성확인→원본정리. |
| 과거빈index.lock때문에git add실패 | 09-14생성0byte·활성git/열린FD없음확인후 .git/index.lock.stale-20261012로보존이동. 활성잠금은제거하지않는다. |
| /tmp worktree를영구정본으로취급 | 브랜치커밋이정본. 없어지면worktree재생성. main에는구현브랜치병합하지않음. |
| pronghorn기본tmux서버kill | protocol불일치때전용socket codex-archive-20261009사용. 기존서버보호. |

추가고정규칙: pronghorn s1-pgl/s2-core만사용(s3-sponsored금지). Slurm.extern OOM0:125는저자지시에따라판정에서제외하되batch OOM은실제실패다. 증거DB786GB·원본checkpoint200·B5latest/best/최근epoch는보호한다. 사용자10-12명시승인에따라수정·검증후C2본학습에승인을다시묻지않는다.

## 2026-11-16 추가 (B6 에포크 16 / 경계 보정)

| 반복하지 않을 접근 | 확인된 사실/대안 |
|---|---|
| "예측 좌표 끝자리 쏠림은 학습 타깃이 뭉쳐 있어서"라는 가정 | 타깃은 균일(corpus DB 2% 표본, 끝자리 각 0.099–0.103). 쏠림은 모델이 마지막 자리를 모르는 상태에서 빔 탐색이 근소하게 높은 숫자를 고르기 때문. [PROGRESS](../notes/b6_wp5_prep_20261022/PROGRESS.md) 11-16. |
| teacher-forced 마지막 자리 정확도 ≈0.24 를 "염기 단위 신호가 있다"로 해석 | 앞에 나온 좌표를 베끼는 경우(UTR 끝 = CDS 시작)가 ≈1.0 이라 부풀려진 값. 처음 나오는 좌표만 보면 ≈0.10 (무작위). copy/novel 을 반드시 분리한다(`a2/tf_digits_20261116/copy_split.py`). |
| "6× 축소 구조라서 염기 단위 좌표가 불가능"이라는 가정 | 같은 축소 구조의 공개 모델(jlomas/HyenaTransgenic-768L12A6-400M)은 마지막 자리 0.80, 입력을 1/3/5 bp 밀면 예측도 따라 움직임. 구조 변경 arm 을 지금 추진할 근거 없음. 단 공개 모델 과제가 더 쉽다(단일 유전자 6 kb, 4자리). |
| 경계 보정 v1 (가장 가까운 모티프, ±15) 을 출력 규칙으로 사용 | 보정 후에도 경계의 ≈70 % 가 틀리고 CDS–UTR 겹침 유전자가 train 33/55, valid 23/39. v2/v2s 가 대체 후보(등록 ea64648c…). v1 은 비교 기준으로만 유지. |
| 전체 유전자 읽기틀(ORF) 조건을 ±15 bp 에서 사용 | 개발 자료(e12 train 31 유전자)에서 ORF 조합이 0개. ±50 에서 13개. v2 는 K = 50 + 실패 시 v1/pwm 보정. |
| R′ / R2 (강제 비어있지 않은 디코딩) 를 에포크 16 에서 production 으로 승격 | P 와 다른 곳은 train 2창뿐이고 둘 다 CDS 겹침 0 (예측 1,417 bp, TP 0). valid 에는 P 가 빈 창이 없어 차이가 날 수 없음. 임계값 0.5 를 e16 사후 관찰(n = 4)로 조정하지 않는다. |
| 평가기에서 "보정 반경 0"을 무보정 대조로 사용 | v2 는 반경 0 에서도 v1 k15 보정으로 떨어질 수 있다. 무보정·v1·v2·v2s 를 같은 원자료에서 각각 계산(`eval_refine_v2.py`). |
| pgl-gpu 컨테이너의 `python3` 로 pronghorn DuckDB 질의 | `_duckdb` 모듈은 cpython-311 용. `singularity exec -B /data/gpfs …micromamba.sif /data/gpfs/home/wyim/micromamba/bin/python` + `PYTHONPATH=$PREP/duckdb_runtime` 를 쓴다. |
| cohort 파일의 `rn` 으로 corpus DB 행을 조회 | cohort/diag 의 rn = DB rn − 1. 유전체 좌표(species, chromosome, start, fin)로 대응한다. |
| `codex exec` 를 stdin 연결한 채 실행 | 입력 대기로 멈춘다. 항상 `< /dev/null`. |

## §1s. 2026-11-24 — 제출 변수를 손으로 다시 적지 말 것 (3664279 실패)
- 마지막 구간 제출 명령에 `SIF=$W/containers/transgenic-ngc-26.08.sif` 로 적었다. 실제 위치는 `/work/nvme/bilv/wcyim/containers/…`(`transgenic/` 밖). 작업은 약 22 h 대기 뒤 시작 12초 만에 `sha256sum: … No such file` 로 실패했다. 학습은 시작되지 않았고 실행 폴더는 바뀌지 않았다.
- `sbatch --test-only` 는 `--export` 값의 경로를 검사하지 않으므로 이 오류를 잡지 못한다.
- **대신 할 것:** 직전 구간의 `sacct -j <id> -X -P -o SubmitLine%2000` 에서 변수를 복사하고, 제출 전에 `--export` 의 모든 경로를 `ls` 한다. 수정 제출 3672189 는 정상 시작(11-26).
- 근거: [PROGRESS.md](../notes/b6_wp5_prep_20261022/PROGRESS.md) 11-24 항목.

## §1t. 2026-12-08–09 — Step 2 DAG · 3727029 · 전장 평가 재발 방지
- **체크포인트 전환 시 무메타/구캐시 재사용 금지:** `eval_step2_dag_oof.py`·`eval_chr4_seggate.py`·`diag_dev_boundaries_and_chr4_bridges.py`에 새 `--ckpt`를 넘길 때는 반드시 새 `--out-dir`(또는 `--overwrite-cache`)와 최신 `--repo-dir src_head`·`--config src_head/configs/b6_400m_win_v3.json`을 함께 지정한다(`_dag_cache_utils.py` `meta.json` SHA-256 가드 우회 금지).
- **`eval_chr4_ev_b2.py` 비-Epoch-2 체크포인트 실행 시 `--parity-n 0`:** 기본 `--parity-ref-tiles`는 Epoch 2 `step4_step3_v2_20261204/whole_genome/tiles_progress.jsonl`이므로 Epoch 4 체크포인트에서 생략 시 tile 0에서 의도적으로 실패한다. 또한 `wg_recall_fix_20261205/run_arm.sh`는 Epoch 2 체크포인트·`src_40c96b8`·`SHA256SUMS`가 고정이므로 타 체크포인트는 `wg_recall_driver.py`를 직접 호출한다.
- **`diag_dev_boundaries_and_chr4_bridges.py --run-dev` 혼합 금지:** Epoch 4 `--ckpt`와 Epoch 2 기본 `--dev-base-records`/`--dev-b2-records`를 섞지 않는다(Phase B처럼 동일 체크포인트의 `records.jsonl`을 생성한 뒤 전달, 또는 밀집 `bnd_logits`만 볼 때는 `audit_ep4_phase_a.py dev-bnd` 사용).
- **다종 벤치마크에서 공격적 EV 필터(`max_p_ig=0.10, gene_open_pen=30.0`) 임의 적용 금지:** `dev`/`holdout` 정밀도만 소폭 높이고 다종 `cohort180`/`valid240` Ref 적중을 `-16/-19`건 잃는다(`DEV_BOUNDARY_AND_DAG_DIAG_20261207.md` §6). 잠긴 `default_dag_config`(`cand=1500, pen=23.0, max_p_ig=0.25`)만 사용한다.
- **미완료 전장 `tiles.jsonl` 중간 재개 오인 금지:** `eval_chr4_ev_b2.py`와 `wg_recall_driver.py`는 `summary.json` 없이 `tiles.jsonl` 일부만 남은 경우 중간 타일부터 재개하지 않는다(반드시 `summary.json` 존재 여부로 완료를 확인한 뒤 재실행한다).
- 근거: [DEV_BOUNDARY_AND_DAG_DIAG_20261207.md](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/DEV_BOUNDARY_AND_DAG_DIAG_20261207.md) §6–§9, [run_ep4_phase_b.sh](../notes/b6_wp5_prep_20261022/dev_rc_seggate_20261205/run_ep4_phase_b.sh).
