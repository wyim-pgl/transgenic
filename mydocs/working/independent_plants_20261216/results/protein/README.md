# 네 종의 단백질 완전성과 계통 일관성

2026-12-19. [조건별 요약](protein_means.tsv) · [종별 원래 분모와 수치](proteomes.tsv) · [모든 입력의 검증 결과](coverage.tsv) · [Helixer 비교 그림](helixer_quality.md)

**입력 12,959,534개 중 12,959,522개를 OMArk가 판정했고 12개는 판정 불가였다.** 예측 97개와 참조 4개를 모두 검사했다. 같은 서열이 여러 방법에 들어갈 수 있으므로 전체 수는 입력 레코드의 합이다. 101개 집합의 BUSCO 상세 판정 163,014개가 각 요약과 모두 일치했다. [검사한 101개 작업](verified_jobs.tsv)

## 단백질 집합의 차이

- DNA 단독 네 방법에서 보존 유전자군 검출 비율인 BUSCO 완전성은 Tiberius 90.63%, Helixer 90.54%, ANNEVO 89.13%, TransGenic 83.26%였다. OMArk의 계통 일관성 비율은 TransGenic 91.22%, ANNEVO 90.25%, Tiberius 88.50%, Helixer 84.08%였다. 비율은 종별 값을 계산해 같은 가중치로 평균했다.
- Helixer는 네 종을 합쳐 117,663개 중 99,275개, TransGenic DNA 단독은 95,697개 중 87,687개가 계통과 일치했다. Helixer가 더 검출한 완전한 BUSCO의 합은 470개다. 같은 유전자군이 여러 종에 나타날 수 있어 470종류가 새로 발견됐다는 의미는 아니다.
- 단백질 단독 TransGenic은 평균 BUSCO 완전성 89.92%, OMArk 일관성 91.26%였다. GALBA는 각각 89.08%, 74.42%였다. RNA와 단백질을 통합한 TransGenic은 89.36%, 91.86%, BRAKER3는 86.86%, 84.98%였다. [유전자 구조의 정확 일치](../README.md)에서는 BRAKER3의 평균 전사체 F1이 더 높았다.
- miniprot 입력 10,402,698개는 한 유전자 위치에서 여러 종의 단백질이 겹칠 수 있는 투영이다. 평균 BUSCO 완전성 93.60%는 전체 그룹 중 단일 사본 1.55%, 중복 92.05%로 구성된다. 이 수치를 최종 주석의 비중복 완전성으로 해석하지 않는다.
- [*Zoysia* 참조 대조](../zoysia/README.md)에서 20개 핵 염색체의 참조 단백질과 공식 단백질의 대응분은 BUSCO 1,614개 그룹의 판정이 같았다. 완전한 그룹은 574개였다.

## 반복서열 비율별 검출

[네 DNA 도구 및 보정 52개 집합](../../repeat/evidence/protein_support.md)의 각 CDS와 단백질 ID를 대조했다. Helixer와 TransGenic의 완전한 BUSCO 순차이 470개 중 한쪽에서만 완전하고 검출 단백질 전부의 CDS 반복 비율이 50% 이상인 집단의 순차이는 5개였다. [전체와 한 도구에서만 완전한 그룹의 구분](../../repeat/evidence/busco_sources.tsv) · [개별 후보에서 보정 뒤의 중첩과 원래 단백질 분류](../../repeat/evidence/candidate_retention.tsv)

## 입력 수와 분모

- [등록 단백질](registry.tsv)은 유전자별 최장 CDS(단백질 코딩 영역) 하나를 번역한 결과다. `n_proteins`는 전체 입력, `omark_assessed`는 OMArk가 실제로 분류한 분모, `omark_below_k`는 6 aa(아미노산) 미만으로 검색할 수 없는 수다. ANNEVO는 93,127개 입력과 93,124개 판정, BRAKER3는 94,930개 입력과 94,921개 판정이다. 나머지 조건은 두 수가 같다.
- [판정 불가 ID 12개](below_index_k.tsv)는 분류를 시도했으나 소속이 정해지지 않은 `unknown`과 분리한다. 계통 일관성은 `consistent / omark_assessed`다. `consistent`, `inconsistent`, `unknown`, `contamination`의 합은 각 입력의 판정 수와 같다. [길이별 집계 및 재실행](COVERAGE.md)
- BUSCO 6.1.0은 모든 입력에 `embryophyta_odb10` 1,614개 그룹을 동일하게 적용했다. OMArk 완전성은 해당 계통의 보존 HOG(계통별 상동 유전자군) 중 검출된 비율이다. 같은 종의 모든 방법은 같은 계통과 같은 HOG 분모를 썼다. *Vitis*는 10,386개, *Periploca*는 11,199개, *Zoysia*는 17,715개, *Cyperus*는 11,234개다.
- `proteomes.tsv`의 비율은 0~1이고 `protein_means.tsv`에서 `_pct`로 끝나는 열은 0~100이다. `TG_LR`은 *Zoysia* 한 종의 장독 단독 결과다.

## 실행과 검증

[기존 단백질 92개 집합과 길이 조건을 대조한 5개 집합](COVERAGE.md)에 [검증된 HMMER 검색](BUSCO_READER.md) 이후 전부 다시 계산한 miniprot 4개 집합을 합쳤다. `6344789`는 [ID 조회 방식](OMARK_LOOKUP.md)을 대조한 별도 계산이다. 이 네 작업은 BUSCO 후처리, OMAmer 검색, OMArk를 새 폴더에서 모두 실행했고 원래 HMMER 검색 파일 6,456개의 해시가 그대로였다. 기존 목록 조회를 사용한 대조군 `6344751` 및 `6344755` 4건은 18시간에 종료됐다. 12월 22일 [같은 입력으로 원래 OMArk를 끝까지 실행한 결과](../../followup_20261221/omark/README.md)에서 단백질과 유전자군의 최종 판정까지 모두 확인했다. [대조군과 최종 판정 기록](OMARK_LOOKUP.md)에서 각각 확인한 범위를 구분했다. [Slurm 단계 367행](slurm_steps.tsv)에는 시간 초과와 재실행도 포함했다.

`6344795`에서 모든 FASTA 해시와 ID, 길이, OMAmer의 검색 범위, BUSCO 상세 그룹 수와 요약의 일치를 다시 확인했다. 101개 작업과 전수 검증의 본체 및 batch는 모두 0으로 종료했다. 각각 extern 단계에서만 메모리 신호가 있었다. OMAmer 2.1.2와 DB 생성 버전 2.0.3 차이에 대한 경고도 확인했다. [검증 명령](check_coverage.sbatch)

[집계 코드](collect_reports.py)는 각 작업의 BUSCO와 OMArk 요약을 검사한 뒤 원래 TSV를 재생성한다. [평균 집계 코드](protein_means.py)는 결과 수와 분모를 다시 대조한다. 수집 환경은 [실행 기록](../../execution/RUNBOOK.md)의 pgl-gpu를 사용한다.

```bash
export PYTHONPATH="$W/src/b20f8c2098d8a4fbf1d4c9318cf36bb34b75346b:$PYTHONPATH"
"$P" collect_reports.py "$W/quality32" verified_jobs.tsv "$W/quality32/reproduced.tsv"
python3 protein_means.py
```
