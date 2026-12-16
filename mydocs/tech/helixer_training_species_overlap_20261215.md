# Helixer와 TransGenic이 개발에 사용한 식물 종

2026-12-15 작성, 2026-12-16 검증 갱신 · [독립 종 비교 계획](../plans/benchmark_independent_species_plan_20261216.md) · [비교 도구별 종 목록](../working/benchmark_independent_species_20261216/species_exposure.tsv)

**TransGenic의 9종 모두 Helixer `land_plant_v0.3_a_0080`의 개발에 쓰였다.** 5종은 training(가중치 학습), 4종은 validation(모델 선택)이다. 종이 겹친다는 사실만으로 특정 염색체나 평가 구간이 Helixer 학습에 들어갔는지, 그 영향이 얼마인지는 알 수 없다.

## 우리 9종의 버전과 역할

[9종 파일 대조표](../working/benchmark_independent_species_20261216/corpus_9.tsv)에 파일명, MD5와 SHA-256(파일 내용의 지문)을 넣었다. Helixer 열은 공식 Phytozome 표기다. 마지막 열은 별도 도구 Tiberius의 Mesangiospermae 모델 연구에서 사용한 종 구분이다.

| 종 | 우리 assembly(조립본) | 우리 annotation(주석) | Helixer 역할 | Helixer 버전 | Tiberius 연구 |
|---|---|---|---|---|---|
| *Arabidopsis thaliana* | TAIR10 | TAIR10 | training | TAIR10 | test |
| *Brachypodium distachyon* | v3.0 | v3.1 | training | v3.1 | test |
| *Glycine max* | v6.0 | Wm82.a6.v1 | training | Wm82.a4.v1 | training |
| *Oryza sativa* | MSU v7.0 | v7.0 | training | v7.0 | training, Kitaake |
| *Sorghum bicolor* | v5.0 | v5.1 | training | v3.1.1 | training |
| *Physcomitrium patens* | v3 | v3.3 | validation | v3.3 | 이끼, 모델 적용 범위 밖 |
| *Populus trichocarpa* | v4.0 | v4.1 | validation | v4.1 | validation |
| *Setaria italica* | v2 | v2.2 | validation | v2.2 | 목록에 없음, 같은 속 *S. viridis* 학습 |
| *Vitis vinifera* | PN_T2T | PN40024 5.1을 T2T에 옮김 | validation | v2.1 | training |

- B6에 기록된 원본 SHA-256과 현재 FASTA(염기서열)·GFF3(주석) 18개의 SHA-256이 모두 일치했다. 파일명과 MD5도 [기존 파일 목록](../../data/manifests/b5_species_v1.tsv)과 일치했다. 우리 주석의 버전 표기가 Helixer와 같은 종은 6종이다. 콩, 수수, 포도는 버전이 다르다. 같은 표기도 두 프로젝트의 파일 내용이나 좌표가 같다는 증거로 쓰지 않는다.
- Helixer의 *Physcomitrella patens*는 우리 목록의 *Physcomitrium patens*와 같은 종으로 셌다. validation 종마다 무작위로 뽑은 subsequence(연속된 서열 조각) 800개가 모델 선택에 쓰였다. 이 종들은 해당 모델의 가중치 학습에 들어가지 않았다.
- Tiberius의 test는 논문에서 평가한 종이다. [공개 설정](https://github.com/Gaius-Augustus/Tiberius/blob/58f0e287181c7652b9b77ab62dc4ee8d7a2ff9bf/model_cfg/angiosperms.yaml)에 적힌 학습 ID 44개와 [연구 보충표 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142403/#associated-data)의 학습 45종은 수가 다르다. *Aquilegia coerulea*는 보충표에만 확인된다. 후보를 고를 때는 양쪽 목록을 모두 제외한다.

## Arabidopsis의 학습 구간과 성능

**Chr4의 Step 3 학습 창은 73.05%, Chr5는 76.17%를 덮었다.** 같은 위치를 한 번만 센 [좌표별 재집계](https://github.com/wyim-pgl/transgenic/blob/bc2bc14a4fed65ff702eacc5f659f78fc4292ac4/mydocs/working/ath_step3_overlap_20261215/README.md)를 사용한다. Chr4 약 76%라는 초기 추정치를 이 값으로 갱신한다. N으로 가린 부분을 빼고 실제 A/C/G/T가 노출된 비율은 각각 52.30%, 54.99%였다.

| Chr4·Chr5 위치 구분 | 합산 길이 | Ep4 DNA | K=5 DNA | Helixer |
|---|---:|---:|---:|---:|
| Step 3 학습 창 안 | 34,123,730 bp | 0.5431 | 0.5543 | 0.6365 |
| Step 3 학습 창 밖 | 11,436,828 bp | 0.5798 | 0.5926 | 0.6662 |
| 그중 지정 test 블록 5개 | 5,160,960 bp | 0.5809 | 0.5931 | 0.6667 |

점수는 같은 가닥에서 모든 CDS(단백질을 암호화하는 구간)의 시작·끝이 맞는 고유 구조의 transcript F1이다. 두 염색체의 수를 더한 뒤 계산했다. K=5는 별도 실험이다. 모든 행의 위치 구분은 TransGenic 기준이다. [일치 수와 분모](https://github.com/wyim-pgl/transgenic/blob/bc2bc14a4fed65ff702eacc5f659f78fc4292ac4/mydocs/working/ath_step3_overlap_20261215/pooled_scores.tsv)

- Chr4의 `[12386304, 13418496)` 한 블록과 Chr5의 네 블록은 각각 1,032,192 bp와 합계 4,128,768 bp다. 좌표는 0부터 세고 끝을 제외한다. B6 전체 train 및 Step 3 학습 창과 겹친 염기는 0개였다. 이미 성능을 본 구간이므로 진단에 쓴다.
- 종 전체 유전자 배정은 train/valid/test 순서로 13,660/1,896/11,860개다. 저장 창의 라벨에 한 번 이상 등장한 수는 B5에서 12,649/484/1,551개, B6에서 12,584/485/1,556개였다. Step 3 학습 행에 실제 연결된 유전자는 8,870개다.
- 기존 9종의 dev(설정 선택용), valid(검증용), holdout(분리해 둔 평가용) 결과는 같은 종 안에서의 비교다. 이미 점수를 확인한 자료는 새 종에 대한 일반화의 증거로 세지 않는다. Helixer의 TAIR10 전체 학습 여부, 해당 블록별 노출, 상대적 이득은 공개 목록에서 판정할 수 없다.

## 사용 모델과 문헌 대조

1. [실행 코드](../../notes/b6_wp5_prep_20261022/step4_unified_20261202/step4_pipeline.py#L666-L702)와 과거 실행 로그의 모델 경로는 `/usr/local/src/Helixer/models/land_plant.h5`다. [연구실 보관본](https://github.com/wyim-pgl/wiki/blob/7b908e028ff75d1bbe105adaabb7e4291c68131e/guide/installs/genome.md#L174) `Sylvan_20260930_helixer.sif`의 빌드 기록은 Zenodo의 `land_plant_v0.3_a_0080.h5`를 이 이름으로 저장한다.
2. 보관본에서 읽은 파일은 26,098,184 bytes다. MD5 `f0e00efcbea83c66b69258d11119a691`가 [공개 배포본](https://zenodo.org/records/10836346)과 일치했다. SHA-256은 `a15906dbd8d60ec8dd01eb1b905d4886c2554fbf04851adfd2242a5ceac41fdb`다. 과거 GPU 임시 사본은 사라져 그 파일만 따로 대조하지 못했다.
3. bioRxiv 초고 `10.1101/2023.02.06.527280`는 PMC 공개 자료에 없었다. [출판판](https://doi.org/10.1038/s41592-025-02939-1)의 [보충자료](https://pmc.ncbi.nlm.nih.gov/articles/PMC13076211/#associated-data)에서 S15와 S18의 개발 77종 및 별도 시험 13종을 구분했다. S29에서 0080의 학습 세트 `seed_009_017`을 확인하고 S23의 32개 ID를 S18에 연결했다. 아래 77종의 이름, 버전, 역할이 [공식 모델 설명](https://github.com/weberlab-hhu/Helixer/blob/b540ff2d3adf3473bb54ed80cf8d269311b61829/docs/model_overview.md#land_plant)과 전부 일치했다. [모델 목록](https://github.com/weberlab-hhu/Helixer/blob/b540ff2d3adf3473bb54ed80cf8d269311b61829/resources/model_list.csv)
4. Helixer 출판판과 Tiberius 공개 초고는 PMC의 CC BY 자료다. 조회한 두 레코드에 철회 표시는 없었다. Tiberius의 [출판판](https://doi.org/10.1038/s41598-026-79789-0)은 CC BY 4.0이다. 종별 구분에는 확인한 공개 초고 보충표를 썼다. 출판판의 PMC 철회 표시는 확인하지 못했다.

## Helixer land_plant training 종 (32종)

| # | 종 | Phytozome 버전 |
|---:|---|---|
| 1 | *Ananas comosus* | v3 |
| 2 | *Arabidopsis thaliana* | TAIR10 |
| 3 | *Brachypodium distachyon* | v3.1 |
| 4 | *Cicer arietinum* | v1.0 |
| 5 | *Capsella grandiflora* | v1.1 |
| 6 | *Chlamydomonas reinhardtii* | v5.6 |
| 7 | *Capsella rubella* | v1.1 |
| 8 | *Eutrema salsugineum* | v1.0 |
| 9 | *Fragaria vesca* | v4.0.a2 |
| 10 | *Glycine max* | Wm82.a4.v1 |
| 11 | *Lotus japonicus* | Lj1.0v1 |
| 12 | *Linum usitatissimum* | v1.0 |
| 13 | *Musa acuminata* | v1 |
| 14 | *Manihot esculenta* | v8.1 |
| 15 | *Mimulus guttatus* | v2.0 |
| 16 | *Marchantia polymorpha* | v3.1 |
| 17 | *Micromonas pusilla* | v3.0 |
| 18 | *Medicago truncatula* | Mt4.0v1 |
| 19 | *Nymphaea colorata* | v1.2 |
| 20 | *Ostreococcus lucimarinus* | v2.0 |
| 21 | *Oryza sativa* | v7.0 |
| 22 | *Oropetium thomaeum* | v1.0 |
| 23 | *Phaseolus acutifolius* | v1.0 |
| 24 | *Prunus persica* | v2.1 |
| 25 | *Porphyra umbilicalis* | v1.5 |
| 26 | *Sorghum bicolor* | v3.1.1 |
| 27 | *Solanum lycopersicum* | ITAG3.2 |
| 28 | *Schrenkiella parvula* | v2.2 |
| 29 | *Triticum aestivum* | v2.2 |
| 30 | *Trifolium pratense* | v2 |
| 31 | *Volvox carteri* | v2.1 |
| 32 | *Zea mays* | RefGen_V4 |

## Helixer land_plant validation 종 (45종)

| # | 종 | Phytozome 버전 |
|---:|---|---|
| 1 | *Amaranthus hypochondriacus* | v2.1 |
| 2 | *Arabidopsis lyrata* | v2.1 |
| 3 | *Asparagus officinalis* | V1.1 |
| 4 | *Amborella trichopoda* | v1.0 |
| 5 | *Brachypodium hybridum* | v1.1 |
| 6 | *Brassica oleracea* | v1.0 |
| 7 | *Brassica rapa* | v1.3 |
| 8 | *Beta vulgaris* | EL10_1.0 |
| 9 | *Citrus clementina* | v1.0 |
| 10 | *Cinnamomum kanehirae* | v3 |
| 11 | *Carica papaya* | ASGPBv0.4 |
| 12 | *Chenopodium quinoa* | v1.0 |
| 13 | *Cucumis sativus* | v1.0 |
| 14 | *Citrus sinensis* | v1.1 |
| 15 | *Coccomyxa subellipsoidea C-169* | v2.0 |
| 16 | *Chromochloris zofingiensis* | v5.2.3.2 |
| 17 | *Dioscorea alata* | v2.1 |
| 18 | *Daucus carota* | v2.0 |
| 19 | *Dunaliella salina* | v1.0 |
| 20 | *Eucalyptus grandis* | v2.0 |
| 21 | *Gossypium raimondii* | v2.1 |
| 22 | *Glycine soja* | v1.1 |
| 23 | *Helianthus annuus* | r1.2 |
| 24 | *Hordeum vulgare* | r1 |
| 25 | *Kalanchoe fedtschenkoi* | v1.1 |
| 26 | *Lupinus albus* | v1 |
| 27 | *Lactuca sativa* | v5 |
| 28 | *Malus domestica* | v1.1 |
| 29 | *Micromonas sp. RCC299* | v3.0 |
| 30 | *Olea europaea* | v1.0 |
| 31 | *Panicum hallii* | v3.2 |
| 32 | *Physcomitrella patens* | v3.3 |
| 33 | *Populus trichocarpa* | v4.1 |
| 34 | *Poncirus trifoliata* | v1.3.1 |
| 35 | *Panicum virgatum* | v5.1 |
| 36 | *Ricinus communis* | v0.1 |
| 37 | *Setaria italica* | v2.2 |
| 38 | *Selaginella moellendorffii* | v1.0 |
| 39 | *Spirodela polyrhiza* | v2 |
| 40 | *Salix purpurea* | v1.0 |
| 41 | *Solanum tuberosum* | v4.03 |
| 42 | *Theobroma cacao* | v2.1 |
| 43 | *Vigna unguiculata* | v1.2 |
| 44 | *Vitis vinifera* | v2.1 |
| 45 | *Zostera marina* | v3.1 |
