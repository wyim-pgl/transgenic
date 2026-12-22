# 공개 장독에서 확인한 정보와 독립 분자 수

2026-12-22 PST. **원본 BAM의 헤더(파일의 생성 정보)는 남아 있었지만 개별 read의 분자 번호는 남아 있지 않았다.** 검증용 5건 70,984,296개와 중복 확인용 1건 8,187,356개를 구분했다. 단순 read 수와 독립된 분자 수를 구분하는 기존 기준을 유지한다.

## 2026-12-22 전체 대조 결과

**공개된 두 형식에서 검증 후보 70,984,296개 read의 염기와 순서가 모두 일치했고, 이름은 모두 순번이었다.** 5개 파일의 총 길이는 157,553,100,560 bp다. 압축 파일의 전체 등록 MD5와 이전에 확인한 초기 262,144 bytes의 SHA-256도 대조했다. [등록별 서열 해시와 건수](ordered_reads.tsv) · [공개 파일과 입력 해시](ena_files.tsv)

- ENA FASTQ 6개(48,554,446,829 bytes)와 이전에 확보한 NCBI SRA 6개를 등록번호별로 대조했다. 중복 확인용 1건을 포함한 점검량은 79,171,652개 레코드다. 이름과 품질 줄을 확인하고 염기만 한 read에 한 줄씩 순서대로 이어서 만든 SHA-256이 같은 등록의 두 형식에서 일치했다. 품질 점수 자체를 두 형식 사이에서 비교한 값은 아니다.
- 잔디의 `SRR16979014`와 `SRR16991519`는 압축 파일의 해시가 다르지만 8,187,356개 서열과 순서, 17,782,907,938 bp가 전부 일치했다. 원래 BAM 헤더와 movie도 같았다. 분모에는 한 번만 포함했다.
- 포도와 *Periploca*, *Cyperus* 및 별도 잔디 두 연구를 합한 5건은 검증 후보다. 중복 확인 파일과 예측에 사용한 4건은 검증 분모에서 제외했다. 두 저장소의 변환본은 같은 기탁 자료다.
- 한 분자를 반복해 읽을 수 있다. 공개 파일의 순번만으로는 두 read가 서로 다른 분자에서 나온 것인지 확인할 수 없다. `molecules=NA`는 분자 수를 확인할 수 없다는 뜻이다. 독립 장독 지지율을 0으로 계산하거나 read 수로 대신하지 않는다. 무료 공개 자료만 사용했고 별도 원본 BAM 전송을 신청하지 않았다.

## 확인한 범위

- [BAM 헤더](bam_headers.tsv)는 원래 제출한 BAM 전체를 받은 결과가 아니다. [검사를 통과한 보관본](../../execution/verified_sra.tsv)의 해시를 대조하고 SRA Toolkit 3.4.1의 `kdbmeta`에서 `BAM_HEADER`를, `vdb-dump`에서 모든 테이블 이름을 확인했다. 6개 모두 SEQUENCE 한 개였다. [검사 명령](read_headers.sh)과 [등록번호 검사](verify_headers.py)를 함께 사용한다.
- [PacBio BAM 규격](https://pacbiofileformats.readthedocs.io/en/13.1/BAM.html)에 따르면 PU는 movie(장비의 한 번의 관측 실행)이고 zm은 ZMW(한 분자를 관측하는 웰) 번호다. movie만으로 그 안의 서로 다른 분자를 구별할 수 없다. [행별 검사](../../execution/spot_counts.tsv)에서 `NAME`은 모든 검증 자료에서 단순 순번이었다. 원래 분자 ID를 순번으로 대신하지 않았다.
- [공개 접근 결과](public_sources.tsv)는 2026-12-21에 조회했다. [ENA 파일 목록](https://ena-docs.readthedocs.io/en/latest/retrieval/programmatic-access/file-reports.html)에 제출 BAM 또는 별도 BAM 링크가 없었다. NCBI 공개 위치 조회도 6개 모두 정상화된 SRA 형식만 반환했다. 이전에 확인한 [원본 BAM 5개의 주소](../../original_rna/ncbi_originals.tsv)에 대한 익명 읽기는 모두 HTTP 403이었다. [NCBI의 파일 형식별 요청](https://www.ncbi.nlm.nih.gov/sra/docs/sradownload/)도 별도로 확인했다. `prefetch --type bam --max-size 1`에서 6개 모두 경로를 찾지 못했고 같은 환경에서 `--type sra`는 SRR33464596을 확인한 뒤 1 KiB 상한에서 다운로드를 건너뛰었다.
- 저자는 별도 보관 원본이 없다고 확인했다. [NCBI Cloud Data Delivery](https://www.ncbi.nlm.nih.gov/sra/docs/data-delivery/) 신청과 유료 저장·전송은 보류했다. 원본을 나중에 확보해도 독립성을 인정하려면 주석 제작과 중복 여부를 확인해야 한다.

## 공개 장독 등록을 재확인한 결과

2026-12-21 PST. 네 종을 각각 대상으로 [NCBI SRA](https://www.ncbi.nlm.nih.gov/sra/)의 `txid<ID>[Organism:exp] AND (PACBIO_SMRT[Platform] OR OXFORD_NANOPORE[Platform])`와 [ENA](https://www.ebi.ac.uk/ena/browser/advanced-search)의 같은 분류군 및 장비를 조회했다. [등록 25건](long_run_inventory.tsv)의 run, experiment, 플랫폼, 자료 종류, read 수와 총 염기 수가 양쪽에서 일치했다. 15건은 게놈 서열이고 전사체 10건은 이미 확인한 검증 5건, 중복 확인 1건과 예측 입력 4건이다. 다른 분류군이나 다른 저장소에 기탁된 자료까지 확인했다는 뜻은 아니다.

검증 중 CCS로 확인한 포도는 [ENA FASTQ 전체](vpi_ena_full.tsv)를 따로 받아 등록 MD5와 압축 파일의 초기 262,144 bytes 해시를 확인했다. FASTQ 네 줄의 구조, 염기와 품질 문자열의 길이, 이름과 순서를 끝까지 검사했다. 1번부터 282,342번까지 이름은 예외 없이 `@SRR33464596.i i/1` 형태였다. 같은 순서대로 한 줄에 한 read의 염기만 쓰고 LF로 구분한 SHA-256이 NCBI SRA의 `vdb-dump -C NAME,READ -f tab`에서 확인한 658,147,300개 염기와 일치했다. 이름에서 장비가 부여한 개별 분자 번호를 복원할 수 없었다. 다른 검증 run은 정규화된 SRA 전체와 [ENA 앞부분](../../execution/ena_fastq_headers.tsv)을 먼저 확인했다. [여섯 파일 목록](ena_files.tsv)과 [이름 및 순서 검사](read_ids.py)는 두 형식의 전체 대조에 사용한다.

### 두 공개 형식을 대조하는 방법

[고정한 파일 목록](ena_files.tsv)은 예측용 4건을 제외한 6건이다. 검증 대상 5건과 중복 확인용 1건의 NCBI 및 ENA 서열 순서를 각각 검사한다. 등록별로 기기 ID를 담은 원본 BAM과 공개 FASTQ, 정규화된 SRA를 구분한다. 파일을 여섯 개 더 확인하더라도 새 생물학적 표본이 늘지는 않는다.

일부 전송에서 서버가 연결 중단을 알리는 XML을 압축 파일 안에 반환했다. *Cyperus*의 한 HTTPS 수신본은 바이트 수가 등록값과 같았지만 MD5와 gzip 내부 검사에 실패했다. 해당 위치의 독립 수신본과 비교해 198 bytes의 차이를 확인했다. *Periploca*와 *Zoysia*의 수신 중에도 같은 오류가 확인돼 해당 전송을 중지하고 격리했다. 새 파일에는 전체 크기와 MD5, 기존 앞부분의 SHA-256, gzip 형식과 모든 레코드, 염기 수, 순서별 서열 해시를 모두 확인한다. HTTPS 범위별 수신은 응답 상태 206과 바이트 범위, 길이와 오류 문자열도 확인한다.

자료를 새로 수신할 때 [공개 파일 목록](ena_files.tsv)에서 등록한 ENA 주소와 해시를 유지한다. [수신 코드](fetch_ena.py)는 구간별 응답을 검사한다. HTTPS에서는 `Content-Range`의 시작과 끝, 파일 크기까지 대조한다. ENA가 등록한 공개 FTP를 쓸 때는 같은 명령에 `--ftp`를 붙인다. 서버의 전체 파일 크기와 0 이외의 시작 위치에 대한 재개 확인 응답을 검증한다. 어느 경우든 바이트 범위에 오류 메시지가 들어 있으면 그 구간은 버리고 다시 요청한다. 전체 MD5가 확인된 뒤에만 파일 이름을 확정한다.

아래 예시는 *Vitis*의 검사를 새 폴더에서 재현한다. 처음 검사한 *Vitis*는 전체 파일을 한 번에 받았다. 아래 명령에서는 범위별 수신을 사용한다. [프로그램](read_ids.py)에서 예상된 순번 형식이 아닌 이름이 발견되면 멈추고 그 이름이 개별 분자 ID인지 조사한다. FASTQ의 경우 파일을 전부 읽으므로 압축 오류와 불완전한 레코드도 확인한다. NCBI SRA Toolkit의 `vdb-dump`를 사용한다. 코드와 명세, 검사가 끝난 같은 등록번호의 SRA 파일을 작업 폴더에 준비한다.

```bash
set -euo pipefail
id=SRR33464596
python3 -B fetch_ena.py "$id" ena_files.tsv
awk -F '\t' -v id="$id" '$1==id {print $7"  "id".fastq.gz"; print $9"  "id".sra"}' ena_files.tsv > hashes.txt
sed -n '1p' hashes.txt | md5sum -c -
sed -n '2p' hashes.txt | sha256sum -c -
python3 -B read_ids.py "$id" "$id.fastq.gz" ena_files.tsv > ena_order.tsv
vdb-dump "$id.sra" -C NAME,READ -f tab | python3 -B read_ids.py "$id" - ena_files.tsv > sra_order.tsv
cmp ena_order.tsv sra_order.tsv
```

## 종별 판정

**Vitis piasezkii.** [SRR33464596](https://www.ncbi.nlm.nih.gov/sra/SRR33464596)의 읽기 유형은 CCS(한 분자의 반복 판독을 합친 기록)였다. 헤더에 `ccs 4.0.0`과 `lima 1.10.0`이 남았다. DVIT2027 잎에서 얻은 282,342개를 별도 조립본의 주석에 사용한 연구다. [DVIT2027 출판본](https://pmc.ncbi.nlm.nih.gov/articles/PMC12693563/)과 [데이터 기탁](https://doi.org/10.5281/zenodo.15361017)을 대조했다.

타깃은 [Baishui-40](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_050230495.1/)이다. [이 조립본의 출판본](https://pmc.ncbi.nlm.nih.gov/articles/PMC12313342/)에는 RNA-seq으로 유전자 모델을 만든 과정과 PRJNA1105926이 기재돼 있다. 이 연구의 15개 추가 short RNA는 참조와 관련된 보조 관측으로 표시했다. 모든 라이브러리를 주석에 사용했는지는 개별적으로 명시돼 있지 않다. DVIT2027 장독과는 프로젝트와 품종이 다르다. [기존 채점 24개 조건과 참조의 read 대조](../evidence/leaf_all.tsv)는 동일한 exon 연결이 관측된 수다. 분자 ID 검증을 대신하지 않는다.

**Periploca sepium.** [SRR38033593](https://www.ncbi.nlm.nih.gov/sra/SRR38033593)은 SUBREAD(같은 분자를 반복해서 읽을 수 있는 기록)다. [장독 프로젝트](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1451429/)와 [타깃 조립 및 주석 프로젝트](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1519087/)는 모두 Ningxia University에서 제출했다. 프로젝트 번호의 차이만으로 제작 자료의 독립성을 확정하지 않았다. 검증 후보를 대표 분자 서열로 변환해 세지 않았다.

**Zoysia japonica.** [참조의 출판본](https://pmc.ncbi.nlm.nih.gov/articles/PMC4833424/)은 2016년 Nagirizaki의 잎·뿌리 RNA와 Zjn_r1.1을 기록했다. [두 검증 자료의 첫 번째 연구](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA774118/)와 [두 번째 연구](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1132803/)에서 복구한 장비 실행명은 각각 `m64087_210109_061940`, `m64168_210208_081246`이었다. 원래 참조보다 뒤의 실행이다. SRR16979014와 SRR16991519는 순서와 서열에 이어 헤더 해시, movie 및 read group 전부 일치했다. 같은 자료로 한 번만 집계한다. 두 연구 모두 SUBREAD다. 예측에 사용한 PRJNA1314844 네 건은 검증에 쓰지 않는다.

**Cyperus rotundus.** [SRR21821661](https://www.ncbi.nlm.nih.gov/sra/SRR21821661)의 원래 BAM은 SUBREAD다. [연구](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA884884/)는 *C. esculentus*와 *C. rotundus*를 함께 다루고 [다른 종의 조립본](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_042257205.1/)도 포함한다. 같은 run에 올린 `Cyperus_esculentus.fasta`를 검증용으로 사용하지 않았다. 타깃은 [Hainan_2024_03](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_052426515.1/)이고 [참조 주석](https://doi.org/10.6084/m9.figshare.29435915.v3)의 원본은 재배포하지 않았다. 위 파일명으로 혼입 여부를 판정하지 않는다.

## 원문 확인

[출처 목록](paper_access.tsv)에 원문 이용 범위와 철회 표시를 기록했다. 읽은 세 논문은 PMC 공개 출판본이다. PMC Article Datasets의 XML·TXT·PDF를 MD5로 확인했다. *Cyperus* 연구의 [연결 논문](https://pubmed.ncbi.nlm.nih.gov/39154894/)은 PMC에 수록되지 않았고 Semantic Scholar에서도 내려받을 수 있는 PDF를 찾지 못했다. OpenAlex 키가 없고 Unpaywall에 사용할 이메일을 별도 제공하지 않았다. 이 논문의 본문과 이용 허가 및 철회 상태에 근거한 판단은 하지 않았다.
