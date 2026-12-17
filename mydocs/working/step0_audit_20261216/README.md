# Step 0의 전사체 예측과 이소폼 보완 재검산

2026-12-16 · *Arabidopsis thaliana* 기존 자료 · [조립본 4종의 다음 실험](https://github.com/wyim-pgl/transgenic/blob/800f75fdb38f6b0712890594fc419c799dbfab43/mydocs/working/independent_plants_20261216/PROTOCOL.md)

**ANNEVO 입력을 보정한 두 염색체의 전사체 F1 상승은 재현됐다.** 입력 도구를 바꾼 7개 비교 중 3개에서만 해당 도구의 원래 F1보다 높았다. AtRTD3에서 2/2와 1/1로 일치한 추가 예측은 두 개의 고유한 대표 CDS(단백질 코딩 구조)를 복원한 사례다. TAIR10의 다른 CDS 구조를 추가한 경우는 두 조건 모두 0개다. 이 자료로 저널 합격 가능성이나 새로운 종에서의 성능을 정량화하지 않는다.

## 1. 주석 보정이 입력 도구에 미친 영향

[7개 짝 비교](hybrid_paired.tsv) · [5개 시험 블록별 비교](individual_blocks.tsv) · [전체 37개 염색체 조건](track1_blocks.tsv)

| 입력 도구 | Chr4 원본 → Hybrid | Chr5 원본 → Hybrid | Chr4·Chr5의 정확 유전자 순변화 |
|---|---:|---:|---:|
| ANNEVO | 0.6163 → 0.6906 | 0.6048 → 0.6469 | +24, +36 |
| Helixer | 0.6716 → 0.6925 | 0.6598 → 0.6470 | +3, −36 |
| Tiberius | 0.7139 → 0.6997 | 0.6877 → 0.6561 | −4, −28 |
| BRAKER3 | 0.7327 → 0.7006 | 비교 자료 없음 | −16, 해당 없음 |

- Hybrid는 외부 경계에 가중치를 적용하는 A1과 외부 예측을 합성 ONT 채널로 인코딩하는 B를 함께 쓴다. 관측 RNA는 넣지 않았다. 일곱 조건 모두 A1 및 B 각각보다 높았다. 차이는 A1 대비 1.89~2.79%p, B 대비 2.71~5.41%p였다. 입력 도구 자체와 비교한 결과는 위 표와 같다.
- ANNEVO는 지정 5개 블록 모두에서 F1이 상승했다. 참조 1,612개 전사체를 기준으로 입력은 869/1,249개, 보정은 928/1,212개가 정확해 합산 F1이 0.6075에서 0.6572가 됐다. 유전자 단위로는 174개를 회복하고 114개를 잃었다. 새로 회복한 174개 중 32개는 입력 도구와 TransGenic 단독 양쪽에서 모두 놓쳤던 유전자다.
- Chr4 단백질 단독은 F1 0.7096, 정확 유전자 237/309개다. 같은 블록에서 BRAKER3 0.7327, Tiberius 0.7139였다. Chr5의 단백질 단독·장독 단독과 BRAKER3 Hybrid는 실행 자료가 없다. Chr4의 장독 단독에는 개발 요약표에서 강조한 `cfg_dn`과 다른 `cfg_ev`가 쓰였다.
- Chr4에서 B와 Hybrid 등은 604개 중 37개 타일만, Chr5에서는 878개 중 179개만 계산했다. 이들의 점수는 지정 시험 블록과 별도 공백 진단에 적용한다. Chr4의 B·Hybrid 대상에는 빈 타일이 0개이므로 오검출률은 결측이다. Chr5의 Tiberius는 빈 타일 32개 중 19개에서 전사체 34개를, BRAKER3는 29개에서 106개를 냈다. 각 수를 구분해 기록했다.
- [Helixer 예측 대조](helixer_inputs.tsv)에서 참조 파일과 좌표는 같았다. Step 0의 기존 주석 보정용 Helixer와 앞선 단독 평가의 Helixer 간에 서로 다른 고유 CDS 구조는 Chr4에서 9개, Chr5에서 96개였다. 단독 평가의 정확 구조 230개, 745개가 이번 입력에서는 229개, 737개였다. 파일을 바꿔 전후 점수를 비교하지 않는다.

## 2. 개발 자료와 실행 상태

[재계산한 개발 16개 조건](track1_dev.tsv) · [원본 파일 영수증](source_receipts.tsv)

- 개발 102개 창 안에 빈 창 12개가 포함돼 있다. 기존 출력값에서 33개 조합을 CPU로 다시 해독하고 기록된 지표 366개를 대조했다. 불일치는 0건이었다. Helixer 개발 채점도 다시 확인했다. 원표의 개발용 `exact_ref_genes` 열은 실제로는 코딩 염기가 하나라도 겹친 참조 유전자 수였다. 단백질 단독은 검출 137/163개와 정확 88/163개로 구분한다.
- B 단독은 빈 창 2/12개, Hybrid는 3/12개에서 예측을 냈다. 개발 기준 2개 이하를 전체 조합에 적용하면 Hybrid는 초과한다. 가중치 없는 A0와 기본 모델의 F1은 같았다. 별도 계측에서 기존 후보 제한으로 빠졌던 외부 경계가 39개 창에서 375개 추가됐고 예측 구조가 2개 창에서 바뀌었다. F1이 같다는 사실로 경계가 하나도 빠지지 않았다고 결론내릴 수 없다.
- 초기 Track 1A 실행 로그 10개는 모두 `score_test_block_cds` 부재로 채점에서 중단됐다. 이후 생성한 집계 파일이 존재했고, 저장된 GFF3의 CDS 구간 전체를 독립적으로 파싱해 37개 조건의 전사체·intron chain·염기 F1과 공백 지표, 회복·손실 수를 재현했다. 원시 GPU 추론을 모두 다시 실행한 검증은 아니다.
- 원격에서 가져온 파일 490개와 로컬 요약 18개가 해당 원본의 SHA-256과 일치했다. 신규 프롬프트 추론 로그는 16개다. 로컬 원본 단위 테스트 47개 중 46개 통과, 1개 건너뜀이다. `5d9929e` 트리의 Python 파일 76개는 원격 사본과 일치했지만 실행에는 `prompt_mode_primary_locked.py` 및 `primary_lock.py` 두 추가 파일도 쓰였다.

## 3. 대안 이소폼 완성

[33행 재채점](track2_replay.tsv) · [입력별 추가 구조와 대표 전사체 좌표](p4b_matches.tsv)

- 원래 채점기의 33행 결과와 필터 전후 구조를 다시 계산했다. P4b A1에서 남은 두 구조는 `AT4G26070.3.TAIR10`과 `AT5G55530.2.TAIR10`의 CDS이고 P4b Hybrid의 한 구조는 뒤의 것과 동일하다. AtRTD3의 아무 전사체나 허용한 일치이며 TAIR10 대안 CDS의 재현으로 세지 않는다.
- P2는 1,132개 위치에서 추가 구조 2개 중 1개가 남고 TAIR10 대안 일치 0개였다. Chr4에서 P5·P6의 추가 구조는 0개다. 이때 정밀도 분모가 없어 0%로 채우지 않는다. 참조 입력 P7의 합산 결과는 6/10, 재현율은 6/266이다. 두 염색체의 P3 원표에 누락된 추가 수 62개는 원래 JSON에서 확인했다.
- 과거 P4a의 입력 1,304개 중 1,301개가 출력에 연결됐다. 새 9개 조건의 연결률과 기존 자료를 구분한다. P4a 1,241개와 P4b 13~15개의 차이에는 입력 구조와 대상 수의 차이도 들어 있다.

## 4. 해석과 적용 범위

기존 두 염색체와 9종 개발 자료는 이미 여러 번 확인했다. [Helixer의 개발 종](https://github.com/weberlab-hhu/Helixer/blob/main/docs/model_overview.md#land_plant)에 *A. thaliana*가 들어 있다. Tiberius 연구의 *A. thaliana*는 시험용이며 BRAKER3는 [대상 종의 RNA와 단백질로 자체 학습하는 ETP 방식](https://github.com/Gaius-Augustus/BRAKER/blob/v3.0.8/README.md#braker-with-rna-seq-and-protein-data)이다. 과거 예측의 실제 가중치까지 일치한다고 가정하지 않는다. [기존 Tiberius 1.1.7](https://github.com/Gaius-Augustus/Tiberius/tree/v1.1.7)은 계통별 구성이 [새 2.1.0의 angiosperms 설정](https://github.com/Gaius-Augustus/Tiberius/blob/v2.1.0/model_cfg/angiosperms.yaml)과 다르고 [ANNEVO 2.2](https://github.com/xjtu-omics/ANNEVO/tree/v2.2)와 [2.3.3](https://github.com/xjtu-omics/ANNEVO/tree/42c920f70f52f96c7c06c665a639ec47d9304fff)도 구분한다. RefSeq와 Ensembl Plants r59에 특정 조립본이 없다는 점만으로 ANNEVO의 모든 학습 자료에서 해당 종이 제외됐다고 증명되지는 않는다.

[Plant Communications](https://doi.org/10.1016/j.xplc.2021.100274)는 생물정보학 도구를 다룬 적이 있다. 통합 원고에서는 전장 구조 예측과 입력 주석 보정을 구분하고 대안 전사체 완성은 별도 검증으로 다룬다. [NAR 방법 논문의 기준](https://academic.oup.com/nar/pages/methods-guidelines)은 방법의 독창성과 비교 검증을 요구한다. 특정 종 수로 저널별 채택 확률을 예측할 근거는 확인되지 않았다.

[ANNEVO](https://doi.org/10.1038/s41592-026-03036-7)는 Unpaywall에 연결된 제출본, [Tiberius](https://doi.org/10.1038/s41598-026-79789-0)는 출판본을 확인했다. 두 자료는 CC BY 4.0이고 출판판 DOI의 PMC 철회 표시는 확인할 수 없었다. Tiberius 종 명단은 [PMC13142403](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142403/)의 보충표를 사용했다. Helixer와 Tiberius의 공개 PMC 자료는 CC BY, Plant Communications 편집글 PMC7747980과 PMC8760135는 각각 CC BY와 CC BY-NC-ND이며 해당 PMC 레코드에 철회 표시는 없었다.
