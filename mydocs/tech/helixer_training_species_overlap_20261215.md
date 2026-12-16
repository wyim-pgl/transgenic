# Helixer land_plant 모델의 training·validation 종과 우리 평가 세트의 겹침

작성일: 2026-12-15. 작성 근거: Helixer GitHub 저장소 문서와 이 저장소의 기록. 새로 실행한 분석은 없다.

## 결론

- Helixer의 land_plant 모델(`land_plant_v0.3_a_0080.h5`)은 *Arabidopsis thaliana* TAIR10을 training(가중치 학습)에 사용했다.
- 우리 corpus(학습·평가용 데이터 모음)의 9종은 모두 Helixer가 이미 사용한 종이다. 5종은 training 종이고, 4종은 validation(가장 좋은 모델을 고르는 데 쓴 평가) 종이다.
- 우리 모델도 *A. thaliana*를 학습에 사용했다. Chr4의 약 76%가 `step3_train`에 들어 있다.
- 따라서 Helixer가 한 번도 보지 않은 종에서 두 모델을 비교한 결과는 아직 없다.

## 우리 9종과 Helixer 목록의 대조

| 우리 corpus 종 | Helixer에서의 역할 | Helixer가 쓴 Phytozome 버전 |
|---|---|---|
| *Arabidopsis thaliana* | training | TAIR10 |
| *Brachypodium distachyon* | training | v3.1 |
| *Glycine max* | training | Wm82.a4.v1 |
| *Oryza sativa* | training | v7.0 |
| *Sorghum bicolor* | training | v3.1.1 |
| *Physcomitrium patens* (Helixer 문서 표기: *Physcomitrella patens*) | validation | v3.3 |
| *Populus trichocarpa* | validation | v4.1 |
| *Setaria italica* | validation | v2.2 |
| *Vitis vinifera* | validation | v2.1 |

Helixer 문서에 따르면 land_plant 모델의 validation에는 종마다 무작위로 고른 800개 subsequence(모델에 한 번에 넣는 서열 조각)만 사용했다. validation 종은 가중치 학습에는 쓰이지 않았다.

## 우리 모델의 *A. thaliana* 사용

| 구간 | 우리 모델에서의 상태 | 출처 |
|---|---|---|
| Chr4 전체 18,585,056 bp | 약 76%가 `step3_train`에 포함 | `PROGRESS.md` (Chr4 분할 멤버십 항목) |
| Chr4 12,386,304–13,418,496 (1.03 Mb) | 학습에 쓰지 않은 test 블록 | `DEV_BOUNDARY_AND_DAG_DIAG_20261207.md` §3b |
| Chr5 test 블록 4개, 합계 4.13 Mb (Ref 유전자 1,027개) | 학습에 쓰지 않은 test 블록 | `DEV_BOUNDARY_AND_DAG_DIAG_20261207.md` §7 |
| 종 전체 유전자 배정 | train 13,660 / valid 1,896 / test 11,860 (라벨 있는 유전자 12,649 / 484 / 1,551) | `revision/supplemental_tables/formatted_tsvs/Table_S1.tsv` |

## 지금까지의 비교를 읽는 법

| 평가 세트 | 우리 모델 | Helixer | 해석 |
|---|---|---|---|
| *A. thaliana* Chr4 전장 | 약 76% 학습 | 전체 학습 | 두 모델 모두 학습 데이터 위의 비교 |
| Chr4 1.03 Mb, Chr5 4.13 Mb test 블록 | 미접촉 | 학습 | Helixer에 유리한 조건 |
| 9종 holdout (N=102)과 dev·valid 세트 | 미접촉 window | 5종 학습, 4종 validation | Helixer에 유리한 조건 |

두 모델에 똑같이 공정한 비교를 하려면 아래 77종에 없고 우리 corpus에도 없는 식물 종이 필요하다.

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

## 확인하지 못한 것

- 우리가 실행한 파일은 Sylvan container(실행 환경을 묶은 이미지) 안의 `land_plant.h5`다. 이 파일이 `land_plant_v0.3_a_0080.h5`와 같은지는 hash로 대조하지 않았다.
- 논문의 supplementary table은 열어 보지 못했다. bioRxiv 판(DOI 10.1101/2023.02.06.527280)은 PubMed Central open access에 없어서 GitHub 문서를 출처로 삼았다.
- 우리 corpus의 genome 버전이 위 Phytozome 버전과 같은지는 비교하지 않았다.
- 우리 모델의 분할 수치는 기록 문서에서 읽었고, 분할 DB를 다시 조회하지는 않았다.

## 출처

- Helixer 모델별 training·validation 종: https://github.com/weberlab-hhu/Helixer/blob/main/docs/model_overview.md (2026-12-15 확인)
- Helixer 모델 목록: https://github.com/weberlab-hhu/Helixer/blob/main/resources/model_list.csv
- Helixer 모델 파일: https://zenodo.org/records/10836346
- Helixer 논문 (bioRxiv): https://www.biorxiv.org/content/10.1101/2023.02.06.527280
