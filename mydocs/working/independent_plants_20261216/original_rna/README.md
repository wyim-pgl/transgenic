# 원본 PacBio 파일과 클라우드 비용

2026-12-16 PST · [고정한 실험](../PROTOCOL.md) · [공개 SRA 51건](sra_public.tsv) · [NCBI 원본 파일 목록](ncbi_originals.tsv) · [비용 표](transfer_budget.tsv) · [계산 코드](transfer_budget.py)

**4종에서 BAM 한 개씩 받으면 176.07 GB다. 미국 연구실로 1회 다운로드하고 7일 보관할 때 AWS 예산은 20달러, Google Cloud 예산은 25달러를 권한다.** 예산은 견적용이다. 이 문서는 유료 전송이나 보존 기간 변경을 승인하지 않는다.

## 어느 파일을 받을지

1. [*Vitis piasezkii* SRR33464596](https://www.ncbi.nlm.nih.gov/sra/SRR33464596) 0.23 GB. DVIT2027 잎의 전장 cDNA다. 원본 BAM에서 분자 ID와 처리 이력을 확인한다.
2. [*Periploca sepium* SRR38033593](https://www.ncbi.nlm.nih.gov/sra/SRR38033593) 127.87 GB. 제출한 subreads(같은 분자를 반복해서 읽은 자료)에서 ZMW(단일 분자를 읽은 관측 장치의 식별 단위)별로 CCS(반복 관측을 합친 대표 서열)를 만들 수 있는지 확인한다.
3. [*Zoysia japonica* SRR16991519](https://www.ncbi.nlm.nih.gov/sra/SRR16991519) 35.73 GB. 공개 변환본의 서열 8,187,356개와 순서가 SRR16979014와 같다. 후자에는 별도 Original 레코드가 없었다. 분자 정보를 얻으려면 전자의 BAM을 사용하고 하나의 표본으로만 센다. [SRR29758218](https://www.ncbi.nlm.nih.gov/sra/SRR29758218)은 별도 연구의 subreads 129.80 GB로 추가 선택이다. 예측 입력용 PRJNA1314844와 분리한다.
4. [*Cyperus rotundus* SRR21821661](https://www.ncbi.nlm.nih.gov/sra/SRR21821661) 12.24 GB. `m54216_181116_090922.subreads.bam`만 선택한다. 등록 메타데이터는 *C. rotundus*로 표기하지만 같은 등록에 `Cyperus_esculentus.fasta`가 딸려 있다. 이 FASTA를 제외하고 표본과 분자 출처를 재확인한다. 이 파일명만으로 시료 오염 여부를 판정할 수 없다.

[NCBI SRA 메타데이터](https://www.ncbi.nlm.nih.gov/sra/)에서 등록 51건을 대조해 Original 레코드가 있는 50건의 파일 68개를 기록했다. 위 용량은 파일명 끝이 `.bam`인 것만 합산했다. 공개 변환본 51건은 총 122,150,958,254 bytes로 별도 보관했다. 원본 전달 전에 같은 분자를 추적할 수 없는 subread를 독립 검증 분자로 세지 않는다. 표적 주석 제작 이력, 동일 연구·시료·분자 중복, 정렬 기준을 확인해야 한다. 입력 및 검증용 파일은 서로 다른 폴더를 유지한다.

## Vitis의 검증 범위

- [NCBI 검색](https://www.ncbi.nlm.nih.gov/sra/?term=txid228411%5BOrganism%3Aexp%5D)에서 종과 품종명으로 검색한 400개 후보 중 Taxonomy ID 228411에 해당하는 73건을 확인했다. [전사체 20건](vpi_transcriptomic.tsv)은 PacBio FL-cDNA 1건과 Illumina 19건이다. WGS(유전체 서열)용 PacBio 5건은 전사체로 사용할 수 없다.
- 전장 cDNA 282,342개, 658,147,300 bp는 DVIT2027의 잎 자료다. 조립본 [GCA_050230495.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_050230495.1/)은 Baishui-40이다. 파일 용량만으로 평가력을 판단하지 않고 정렬된 분자 수, 중복 제거 후 경계 및 전체 intron chain(연속한 인트론의 정확한 좌표) 수를 함께 확인한다.
- [PRJNA1105926](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1105926)은 같은 Baishui-40의 잎에서 얻은 Illumina RNA 15건, 총 344,547,840 spots다. 기등록 입력 PRJNA1178252와 분리해 개별 splice junction(엑손이 이어지는 경계)의 보조 검증 후보로 둔다. 원본 주석 제작과의 중복을 확인하기 전에는 독립성을 주장하지 않는다. 짧은 read만으로 전장 구조의 일치를 판정하지 않는다.

## 예상 비용

[NCBI 요금 안내](https://www.ncbi.nlm.nih.gov/sra/docs/sra-cloud-access-costs/)에 따라 사용자 버킷 보관과 연구실 서버로의 인터넷 전송을 계산했다. 표의 낮은 금액은 월 100 GiB의 무료 전송량을 전부 쓸 수 있다고 가정한 값이고, 높은 금액은 모두 소진한 값이다. 1 GB는 10억 bytes, 과금 추정의 1 GiB는 2의 30승 bytes다. 한 달을 30일로 잡았다.

- AWS S3 Standard의 [미국 동부 가격표](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json)는 월 GiB당 0.023달러다. [인터넷 전송](https://aws.amazon.com/ec2/pricing/on-demand/)은 첫 과금 구간 GiB당 0.09달러로 계산했다. 4종은 6.64~15.64달러, *Zoysia* 한 연구를 더하면 총 305.87 GB에 18.17~27.17달러다.
- [Google Cloud Storage Standard](https://cloud.google.com/storage/pricing/)는 월 GiB당 약 0.02달러, 인터넷 전송은 GiB당 0.12달러로 계산했다. 4종은 8.44~20.44달러, 5개는 23.51~35.51달러다. [Soft delete](https://docs.cloud.google.com/storage/docs/soft-delete)가 기본 7일이면 삭제 후 보관까지 14일을 합산한 예상액은 각각 9.21~21.21달러와 24.84~36.84달러다.
- 세금, 요청 건별 소액, 연산, 타 지역 복사, 재다운로드, 별도 할인, 버전 보존 비용을 제외했다. 실제 잔여 무료량은 결제 계정에서 확인한다. 재계산은 이 폴더에서 `python3 transfer_budget.py`로 한다.

## 전달 방법

1. AWS는 북부 버지니아 `us-east-1`, Google Cloud는 사우스캐롤라이나 `us-east1`의 비공개 Standard 버킷을 사용한다. 사전 확인할 것은 결제 프로젝트 또는 프로필, 버킷 경로와 예산이다. 비밀 키·토큰은 저장소나 채팅으로 전달하지 않는다.
2. MyNCBI 로그인 후 [SRA Run Selector](https://www.ncbi.nlm.nih.gov/Traces/study/)에 `SRR33464596,SRR38033593,SRR16991519,SRR21821661`을 붙여 넣고 Deliver Data를 선택한다. [NCBI 안내](https://www.ncbi.nlm.nih.gov/sra/docs/data-delivery/)에 맞춰 버킷과 전달 권한을 등록하고 끝에 슬래시가 없는 목적지, 원본 파일 종류·이름·용량을 대조한다. 화면이 다른 확장자도 함께 제시하면 최종 표시 용량을 확인한다. 전달에 최대 48시간 걸릴 수 있다.
3. 다운로드용 계정은 필요한 경로만 읽도록 설정한다. [AWS](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html)는 목록과 객체 읽기, [Google Cloud](https://cloud.google.com/storage/docs/access-control/iam-roles)는 Storage Object Viewer를 쓴다. 받은 파일은 [원본 목록](ncbi_originals.tsv)의 bytes와 MD5를 모두 대조한다. 이후 분자 ID와 CCS 생성 가능 여부를 점검한다.
