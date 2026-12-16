# TransGenic 식물 유전자 예측 benchmark 계획

2026-12-16 · **실행 전 제안** · [종별 개발 이력](../tech/helixer_training_species_overlap_20261215.md) · [4종 × 5조건 실행표](../working/benchmark_independent_species_20261216/run_matrix.tsv)

**서열만 쓸 때는 Helixer와 Tiberius를 각각 비교하고, RNA와 단백질까지 쓸 때는 BRAKER3를 비교한다.** 종마다 TransGenic을 두 번 실행해 외부 자료를 더한 효과도 측정한다. 모든 도구를 한 순위표에 넣으면 입력 자료의 효과와 모델 차이를 분리하기 어렵다.

추천 규모는 4종의 핵 염색체 전체에 각 5조건을 적용하는 총 20건이다. 현재 완료 범위는 공개 목록·과거 단백질 입력·조립본·RNA 등록정보 대조와 실험 설계다. 입력 파일 및 실행 환경, 판정 기준의 최종 승인은 남아 있다. 새 종의 예측이나 채점은 시작하지 않았다.

## 1. 어떤 비교가 가능한가

| 비교 | 공통 원자료 | 고정할 조건 | 질문 |
|---|---|---|---|
| TG_DN 대 HEL | DNA | Ep4 `de_novo` 대 Helixer `land_plant_v0.3_a_0080` | 서열만으로 Helixer에 얼마나 근접하는가? |
| TG_DN 대 TIB | DNA | 같은 Ep4 대 Tiberius v2.1.0 `angiosperms` | 별도 식물 모델 대비 격차는 얼마인가? |
| TG_EV 대 BR3 | DNA, short-read RNA-seq(짧은 전사체 서열), 외부 단백질 | Ep4 `evidence_on` 대 BRAKER3 v3.0.8 ETP | 같은 원자료에서 어느 분석 절차가 구조를 더 정확히 복원하는가? |
| TG_EV 대 TG_DN | 같은 DNA와 가중치 | 각 모드의 고정 decoder(점수에서 유전자 구조를 고르는 절차) | 외부 자료를 쓰는 설정으로 바꾸면 얼마나 달라지는가? |

마지막 비교에는 모드별 decoder 차이도 들어간다. TG_EV와 DNA 전용 도구의 차이는 실용적 참고치로만 제시한다. ANNEVO는 식물 가중치와 개발 종을 같은 기준으로 검증한 뒤 별도 확장할 수 있다. 다른 종의 주석을 전이하는 GeMoMa와 여러 도구의 결과를 결합하는 Sylvan은 별도 질문으로 둔다.

## 2. 모델을 고정하는 방법

- **TransGenic**은 현재 채택한 Ep4 체크포인트 SHA-256 `2b73712a5ed6a6ccb8d6d1076689ae32112554394cb65050923088958bd98fa8`와 Step 2 DAG를 쓴다. 두 방향(FWD+RC)을 합치고 EV에만 CandC를 쓴다. 가중치, 창 길이, 겹침, 병합, 정밀도 설정을 기록한다. 실험용 K=5와 보정층을 결과에 따라 교체하지 않는다. 독립 종에서는 재학습·조정하지 않는다.
- **Helixer**는 [공식 설정](https://github.com/weberlab-hhu/Helixer/blob/b540ff2d3adf3473bb54ed80cf8d269311b61829/docs/model_overview.md#land_plant)의 64,152/32,076/48,114 bp(길이/이동/중심 구간)와 [대조한 가중치](https://zenodo.org/records/10836346)를 지정한다. 실행 시에도 H5, 컨테이너, Helixer와 후처리 프로그램 버전을 확인한다.
- **Tiberius**는 [v2.1.0의 angiosperms 설정](https://github.com/Gaius-Augustus/Tiberius/blob/58f0e287181c7652b9b77ab62dc4ee8d7a2ff9bf/model_cfg/angiosperms.yaml)을 지정한다. 대상은 Mesangiospermae이며 길이 200,070, softmasking(반복서열의 소문자 표시)과 ClaMSA(여러 종 정렬 점수)는 꺼 둔다. 설정에 적힌 가중치 생성 버전 1.1.6과 실행 버전을 구분한다. 설치 및 실제 가중치 해시는 아직 확인 전이다.
- **BRAKER3**는 [v3.0.8 ETP](https://github.com/Gaius-Augustus/BRAKER/blob/f58479fe5bb13a9e51c3ca09cb9e137cab3b8471/README.md#braker-with-rna-seq-and-protein-data)를 쓴다. Pronghorn의 `braker.pl --version`을 확인했다. RNA 정렬과 단백질을 이용해 대상 유전체에서 자체 학습하므로 종마다 빈 작업 폴더와 쓰기 가능한 별도 AUGUSTUS 설정을 준비한다. 다른 종의 학습 산출물이나 표적 주석을 넘기지 않는다. 실제 GeneMark-ETP, AUGUSTUS, TSEBRA 실행과 최종 통합 결과를 확인한다.

## 3. 어떤 종을 쓸 것인가

TransGenic 9종, Helixer 개발 77종과 기존 평가 13종, Tiberius 연구 학습 45종·검증 2종·평가 7종을 [120종 대조표](../working/benchmark_independent_species_20261216/species_exposure.tsv)로 합쳤다. `not_listed`는 해당 목록에 기재되지 않았다는 뜻이다. Tiberius 공개 설정의 학습 ID 44개도 검토했다. 서로 다른 품종, 이명, 종 이하 분류도 최종 선정 전에 taxon ID(분류군 번호)로 다시 확인한다. 기반 모델의 사전학습 자료나 비공개 목록을 확인할 수 없는 경우에는 독립성 주장을 공개된 개발·평가 자료 범위로 한정한다.

**과거에 사용한 단백질의 출처도 제외했다.** [초기 후보 4종](https://github.com/wyim-pgl/transgenic/blob/8df87e58bb49644a9b2e4007ebec5191353ecd17/mydocs/plans/benchmark_independent_species_plan_20261216.md) 중 *Thlaspi arvense*, *Juglans regia*, *Paspalum vaginatum*의 단백질 정렬이 TransGenic 학습용 자료에 들어 있었다. [단백질 출처 확인 기록](../working/benchmark_independent_species_20261216/README.md)에 따라 세 종을 교체했다. 아래 네 종은 종과 하위 분류 번호 기준으로 기존 OrthoDB와 Swiss-Prot의 일치 수가 0개이고, [학습 자료에 저장된 해당 종의 단백질 정렬](../working/benchmark_independent_species_20261216/prior_protein_exposure.tsv)도 0건이었다. 게놈과 단백질 자료의 범위를 넘어 모든 사전학습 자료가 미접촉이라고 단정하지 않는다.

가까움은 TransGenic 9종에 같은 과가 있는지로 정의한다. *V. piasezkii*는 개발에 쓰인 *V. vinifera*와 같은 속이다. 네 종의 주분석에 더해 *Vitis*를 뺀 세 종의 차이를 따로 제시한다. 네 칸은 표본 배치 수단이다. 칸마다 한 종이므로 계통 차이 자체를 통계적으로 검증하지 않는다.

| 배치 | 1순위 후보와 과 | 조립본 | 핵 염색체 예정 길이 | short / long 등록 건수 | 먼저 확인할 점 |
|---|---|---|---:|---:|---|
| 진정쌍떡잎, 같은 과 | *Vitis piasezkii*, Vitaceae | [ASM5023049v1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_050230495.1/) | 524.8 Mb | 8 / 1 | DVIT2027 품종 대조, PRJNA1258375 입력 제외 |
| 진정쌍떡잎, 다른 과 | *Periploca sepium*, Apocynaceae | [ASM62009544v1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_062009544.1/) | 381.5 Mb | 41 / 1 | 주석 제작에 PRJNA1451429 사용 여부 |
| 외떡잎, 같은 과 | *Zoysia japonica*, Poaceae | [Nagirizaki Zjn_r1.1](https://plantgarden.jp/en/download/t309978/t309978.G001/) | 273.7 Mb | 131 / 7 | 같은 버전 염색체와 GFF 좌표, 품종과 이용 조건 |
| 외떡잎, 다른 과 | *Cyperus rotundus*, Cyperaceae | [ASM5242651v1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_052426515.1/) | 275.5 Mb | 45 / 1 | [별도 GFF3](https://doi.org/10.6084/m9.figshare.29435915.v3)의 사용 조건과 좌표, PRJNA884884 입력 제외 |

[검토한 조립본 11개](../working/benchmark_independent_species_20261216/assembly_candidates.tsv) · [핵 염색체 파일과 공개 MD5](../working/benchmark_independent_species_20261216/nuclear_inputs.tsv) · [종별 입력·검증용 RNA 등록번호 예시 8건](../working/benchmark_independent_species_20261216/rna_candidates.tsv). 위 숫자는 공개 run(시퀀싱 기록) 수다. 서로 독립인 시료 수나 통과한 파일 수를 뜻하지 않는다. 예시 한 건만 골라 성능을 내지 않는다.

- [NCBI Datasets](https://www.ncbi.nlm.nih.gov/datasets/genome/)의 accession(버전이 붙은 등록번호), 핵 염색체 수준 이상 조립본, 공개 CDS 주석, 총 길이 700 Mb 이하를 요구한다. *C. rotundus* 주석 파일의 등록 MD5는 `5de583e8a84413c8074337f7b9836571`이다. [조립본과 주석의 연결 근거](https://doi.org/10.1038/s41597-025-06126-x)는 PMC12630632의 CC BY-NC-ND 자료이며 철회 표시는 없었다. Figshare API에는 별도 파일 라이선스가 명시되지 않았다.
- [ENA 검색](https://ena-docs.readthedocs.io/en/latest/retrieval/programmatic-access/advanced-search.html)은 2026-12-16까지 공개된 `read_run`에서 `tax_tree(tax_id)`, `TRANSCRIPTOMIC`을 사용했다. short는 `ILLUMINA`, `RNA-Seq`, `PAIRED`, FASTQ 링크 보유를 모두 요구했다. long은 `PACBIO_SMRT` 또는 `OXFORD_NANOPORE` 플랫폼으로 넓게 찾았다. 실제 전장 전사체인지와 독립 분자 수는 별도 확인한다.
- [초안](https://github.com/wyim-pgl/transgenic/blob/0768be546222f784b98ca583339fce3f1f2c5961/mydocs/plans/benchmark_independent_species_plan_20261216.md)의 *Aquilegia coerulea*와 *Miscanthus sinensis*는 [Tiberius 연구 보충표 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142403/#associated-data)에 학습 종으로 나온다. [*Eleusine coracana*](https://www.ncbi.nlm.nih.gov/datasets/genome/GCA_032690845.1/)와 [*Elaeis guineensis*](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000442705.2/)의 검토 조립본은 각각 1,112 Mb, 1,842 Mb다.
- 품질 검증에서 탈락하면 점수를 보기 전에 같은 칸의 대체 종을 찾는다. 이전 후보를 자동으로 복귀시키지 않는다. 4칸을 채우지 못하면 2종 예비 비교만 별도 표시하고 4종 판정을 보류한다. 점수 공개 후에는 종을 교체하지 않는다.

## 4. 입력 자료를 맞추고 정답을 분리하는 방법

1. **유전체.** 종마다 하나의 assembly와 그 버전의 주석을 짝지어 염색체 이름·길이·가닥·경계를 검사한다. 핵 염색체 전체를 쓰되 소기관, 대체 haplotype(한쪽 염색체의 별도 조립본), 미배치 조각의 포함 규칙을 파일 목록에 고정한다. 기본안은 이 세 부류 제외다. 단백질 코딩 유전자가 없다고 구간을 빼지 않는다. DNA 입력은 대문자, BRAKER3만 같은 염기에서 반복서열을 소문자로 표시한다. 대문자로 바꿨을 때 서열 해시가 같아야 한다.
2. **입력 RNA.** 종별로 시료·조직·품종·연구를 기록하고 입력 short read를 동일한 방식으로 정제한다. 시작안은 종당 2천만 쌍을 라이브러리별 균형 추출하는 것이다. 짝을 유지하고 seed(난수 초기값) `20261216`을 기록한다. 부족하면 점수 공개 전에 모든 종에 적용할 깊이를 다시 고정한다. 주석을 주지 않고 정렬하고, 두 도구가 공동으로 쓰는 BAM(정렬 파일)의 좌표 정렬, reference 사전, splice junction(이어 붙인 엑손의 경계), XS 가닥 정보와 해시를 검사한다.
3. **외부 단백질.** 같은 OrthoDB 배포본에서 표적 종과 같은 속의 단백질을 빼는 안을 권장한다. 분류가 불명확한 레코드와 표적 주석 유래 단백질도 제외한다. 남긴 생물종 ID와 FASTA를 공유하되 도구별 단백질 정렬 방법을 남긴다. 어떤 입력도 표적 정답 GFF3에서 만들지 않는다.
4. **TransGenic 입력 변환이 선결 조건이다.** [B6 입력 규격](../../src/transgenic/evidence/b6_track_spec.py#L25-L33)은 EST(발현 서열 조각), ONT, PacBio와 단백질을 구분한다. Illumina BAM을 그대로 EST로 표시하면 안 된다. 먼저 기존 *A. thaliana*에서 동일 BAM으로 주석 없이 조립한 전사체를 별도로 표시해 [기존 입력 변환](../../notes/b6_wp5_prep_20261022/step4_unified_20261202/extract_c0_eval_ev.py#L120-L276)에 연결할 수 있는지 확인한다. 독립 예제로 가닥·경계·분자 중복·결측 표시·단백질 종 수와 참조 주석 미사용을 검증한다. 지원되는 경로와 의미가 확인될 때만 변환 방법을 고정한다. BRAKER3는 같은 BAM과 단백질을 직접 받는다. **이 검증이 실패하면 TG_EV 대 BR3의 동일 원자료 판정을 보류하고 DNA 비교만 진행한다.** 각 도구 고유의 자료로 돌린 결과는 별도 탐색 결과로 둔다.
5. **독립 검증.** long read(긴 전사체 서열)는 전부 평가용으로 격리한다. 검사할 단위는 BioProject, 표본, 라이브러리, 분자 ID, 파일 해시다. 등록번호만 바뀐 중복 자료와 정답 주석 제작에 쓰인 자료를 제외하고 그 이력을 확인할 수 없으면 독립 검증으로 세지 않는다. 품종 차이와 발현 조직 범위를 보고한다. PacBio subread(같은 분자를 여러 번 읽은 기록)는 독립 분자로 중복 계산하지 않는다.

## 5. 채점표와 판정 기준

### 공동 1차 지표

- **CDS transcript F1**은 같은 염색체·가닥에서 모든 CDS 구간의 좌표가 일치하는 구조의 F1이다. GFF3와 GTF 좌표를 0부터 세고 끝을 제외하는 형식으로 바꾼다. 분리된 종결 코돈은 같은 전사체의 주석으로 연결하고, 정상 종결 코돈의 세 염기를 포함하도록 정규화한다. 종결 코돈이 없는 예측과 부분 예측도 유지한다. 중복 구조는 한 번 센다. 모든 고유 단백질 코딩 isoform(같은 유전자의 다른 전사체)을 포함한다. `F1 = 2 × 일치 수 / (참조 수 + 예측 수)`로 계산하고 precision(정밀도), recall(재현율), 분자·분모를 함께 공개한다. 예측이 없는 구간과 정답에 없는 예측도 남긴다.
- **Held-out chain support**는 예측한 다중 엑손 CDS 구조 중 검증용 long read가 전체 코딩 구간의 intron chain(엑손 사이 구간의 순서와 양끝)을 지지하는 비율이다. 같은 가닥에서 양 끝 CDS까지 덮고 코딩 구간 내부의 모든 경계가 일치해야 한다. 코딩 구간 밖 UTR(번역되지 않는 부분)의 추가 경계는 허용한다. 제안 필터는 유일한 1차 정렬, MAPQ(정렬 신뢰도) ≥30, 염기 일치율 ≥95%, read의 ≥90% 정렬, 독립 분자 ≥2개다. 한 분자에서 여러 번 읽은 기록은 한 표다. 미지지는 발현량·조직 차이로도 생기므로 오예측으로 단정하지 않는다.

전사체를 거의 내지 않는 방법이 유리해지지 않도록 검증용 고신뢰 intron의 회수율, 예측 수와 평가 가능한 분자 수도 함께 낸다. 검증용 분자 수와 고신뢰 chain 수의 최소 요건은 기존 종 pilot(소규모 시험)에서 산정해 새 종을 열기 전에 고정한다. 자료 불충분이나 분모 0은 결측으로 표시하고 승리로 세지 않는다.

### 보조 지표

- 유전자별로 한 구조라도 정확히 맞춘 유전자 수, 최장 CDS 하나만 남긴 민감도 분석, CDS base·exon·intron·intron-chain F1, 단일 엑손과 다중 엑손, 긴 유전자와 짧은 유전자, 누락·융합·분할·내부 종결코돈을 분리한다. [기존 평가](https://github.com/wyim-pgl/transgenic/blob/bc2bc14a4fed65ff702eacc5f659f78fc4292ac4/mydocs/working/ath_step3_overlap_20261215/README.md) 및 gffcompare와 차이가 있으면 집계 단위별로 확인한다.
- 대표 단백질로 BUSCO(보존 유전자 완전성)와 OMArk(단백질 집합의 완전성·일관성)를 계산한다. 같은 종에서는 계통 DB와 버전을 고정한다. 주석과의 구조 일치도 및 검증용 RNA 결과와 별개로 해석한다.

### 사전 등록안

각 종에서 같은 1 Mb 블록을 두 방법에 함께 다시 뽑는 paired bootstrap을 염색체별로 10,000회 수행한다. 마지막 짧은 블록을 포함한다. 구조를 자르지 않고 가장 왼쪽 CDS 좌표로 한 블록에 배정한다. 각 반복에서 일치·예측·참조 수를 더한 뒤 지표를 재계산하고 차이의 2.5%, 97.5% 분위수를 쓴다. 같은 추출표를 모든 방법에 적용한다. 종별 결과와 4종 동일 가중 평균을 함께 제시한다.

| 질문 | 차이 방향 | 제안한 판정 |
|---|---|---|
| Helixer에 비열등한가? | TG_DN − HEL | 동일한 3종 이상에서 두 1차 지표 모두 95% 구간 하한 > −0.03 |
| Tiberius에 비열등한가? | TG_DN − TIB | 같은 기준을 독립 적용 |
| BRAKER3보다 높은가? | TG_EV − BR3 | 동일한 3종 이상에서 두 1차 지표 모두 95% 구간 하한 > 0 |
| RNA·단백질 사용 설정의 효과는? | TG_EV − TG_DN | 종별 차이와 구간을 제시 |

비열등은 사전에 허용한 차이인 3%p보다 덜 낮다는 뜻이다. 동등 또는 우월을 뜻하지 않는다. 한 DNA 도구에만 통과하면 그 도구에 한정한다. 4종에서 모두 자료가 완전할 때만 3/4 규칙을 쓴다. 블록 구간은 종 안의 변동을 나타낸다. 4종의 판정은 연구 의사결정용으로 한정하고 다중 비교 보정 없는 전체 식물 대상 통계적 결론은 내리지 않는다. 이 수치와 허용 폭은 저자 확정 전 제안이다.

## 6. 실행 순서와 자원

| 순서 | 작업과 완료 조건 | 장소 |
|---|---|---|
| 1 | 사용 조건과 표적 주석 출처, 품종, 입력과 검증의 분리, 변환 가능성 확인. 실행별 원자료 목록 확정 | 로컬·Pronghorn |
| 2 | 기존 *A. thaliana*에서 다섯 조건을 시험한다. 파일 형식, 양 가닥, 종결 코돈, 중복, 빈 구간, 경계 교차를 검사하고 시간·CPU·RAM·VRAM·디스크를 측정한다 | Pronghorn CPU, pgl-gpu |
| 3 | 4종, 주석과 입력 해시, 변환, 도구·가중치, 난수, 지표·결측·판정 기준을 한 커밋으로 고정한다. 예측 단계에서 정답과 검증용 RNA 접근을 차단한다 | 저장소 |
| 4 | 종별 RNA·단백질 입력을 준비하고 두 비교를 병행한다. 실행별 명령·로그·종료 상태·처리한 염색체·출력 해시와 비용을 검증한다 | Pronghorn CPU, pgl-gpu |
| 5 | 모든 출력 고정 후 한 번에 채점한다. 기술 오류는 같은 설정으로 복구하고 이력을 남긴다. 일부 실행이 빠지면 해당 종의 비교가 완료될 때까지 판정을 보류한다 | CPU |
| 6 | 종별 원시 집계, 방법별 차이와 구간, 오류 유형, 자원 표를 각각 TSV로 만들고 요약한다. 결과에 맞춰 도구·기준을 바꾸지 않는다 | 프로젝트 기록 |

변경한 4개 조립본의 예정 핵 염색체 104개는 합계 1,455,646,106 bp다. 기존 RTX 4090의 Chr4·Chr5 DNA 추론은 45,560,558 bp에 약 1,556초였다. 단순 비례하면 TransGenic DNA 한 번에 **약 14 GPU시간**이다. 입력 변환, EV, 두 외부 DNA 모델, BRAKER3와 채점 비용은 포함하지 않았다. pilot에서 각각의 처리율을 재고 남은 디스크와 함께 다시 계산한다. DeltaAI 재학습은 계획에 없다.

## 7. 실행 전에 확정할 결정

권장안은 4종과 5조건, 단백질에서 같은 속까지 제외, long read 전량 검증용, 위의 3%p와 3/4 규칙이다. 최종 종과 입력 적합성, 점수 공개 전 기준, 실행 자원을 저자가 확정한 뒤에 본 실험을 시작한다. 기존 *A. thaliana* 자료는 절차 검증용으로 둔다. 원고 반영 여부는 별도로 결정한다.
