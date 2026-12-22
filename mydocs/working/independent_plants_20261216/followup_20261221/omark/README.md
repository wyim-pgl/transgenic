# 원본 OMArk와 ID 인덱스를 추가한 결과의 대조

**네 종의 단백질 10,402,698개와 종별 보존 유전자군 50,534건에서 ID별 최종 판정 차이는 모두 0건이었다.** 원래 평가에 사용한 단백질 수와 점수는 유지했다. [실행별 집계](native_jobs.tsv) · [파일별 대조](native_comparison.tsv) · [분류별 건수](class_counts.tsv)

## 무엇을 비교했나

첫 대조에서 기존 목록 조회를 사용한 Pronghorn 작업 4건은 [18시간 상한](../../results/protein/OMARK_LOOKUP.md)에 걸렸다. 이때 만든 파일을 재개하거나 채점에 쓰지 않았다. 후속 대조에서는 정상 완료한 네 [단백질 평가](../../results/protein/verified_jobs.tsv)의 같은 FASTA와 OMAmer(단백질을 유전자군에 배정하는 도구) 검색 결과를 양쪽의 고정 입력으로 사용했다. 이 대조가 확인하는 범위는 검색 이후의 **OMArk 최종 분류**다.

1. [공통 입력과 데이터베이스](check_inputs.sh), [파일별 SHA-256](omark_verified_20261221.sha256) 및 원래 OMArk의 두 모듈을 확인했다. `6346085`에서 [기존 결과의 FASTA 16개](accepted_fasta.tsv)를 추가 확인했다. 원본 모듈에는 ID 인덱스나 다른 패치를 연결하지 않았다.
2. 서버 pgl-gpu에서 [기존 OMArk 0.5.0](native_omark.sh)을 빈 폴더 네 개에 각각 실행했다. 시간 상한이 없었고, 소요 시간은 26시간 2분 52초에서 30시간 32분 51초이었다. DB 제작 버전 2.0.3과 OMAmer 2.1.2의 차이 경고가 두 조건에 공통으로 있었다. 원래 평가에 쓴 이미지와 데이터베이스의 해시를 다시 확인했다.
3. 네 작업의 종료 코드와 완료 표시, 예상 출력, 입력 단백질 수, 분류별 합계 및 개별 ID의 판정을 모두 확인했다. 원본과 ID 인덱스를 사용한 두 방식의 집계표, 상세 보고서, 분류군 파일, 유전자군 목록, FASTA 16개는 파일 내용까지 같았다. 36쌍 중 32쌍이다. 그래프 이미지의 바이트는 이 비교에 포함하지 않았다.

## 네 파일에서 달랐던 항목

네 종의 `query.ump`는 단백질 목록의 순서가 달랐다. [ID 대조](compare_omark.py)는 각 단백질의 번호를 정해진 위치에 놓고 배정된 분류가 같은지 비교한다. 한 번호라도 빠지거나 중복되면 중단한다. 같은 개수의 두 단백질을 서로 다른 분류로 맞바꿔도 통과하지 않는다. `query.omq`의 HOG(계층적 상동 유전자군)는 그룹 ID별로 판정을 대조했다. 50,534건은 종별 비교량을 합한 값이다. 종 사이에 같은 그룹 ID가 있어도 종별로 센다.

[별도 검사](verify_sorted_ids.sh)에서는 두 종류의 목록을 모두 ID와 분류명의 쌍으로 만들고 바이트 순서로 정렬했다. 중복 행은 유지했다. 각 종에서 원본 및 인덱스 방식의 정렬 결과 SHA-256이 모두 일치했다. [여덟 쌍의 정렬 해시](assignment_order.tsv)와 [분류별 재집계](compare_classes.py)로 확인할 수 있다.

네 종을 합쳐 계통 일치 9,906,408개, 불일치 474,256개, 미분류 22,034개, 오염 분류 0개였다. 원래 자료의 [miniprot 집계](../../results/protein/proteomes.tsv)와 각 종에서 일치했다. 여기서 오염 분류 0은 이 도구의 분류 결과다.

## 실행할 때

- [원래 평가의 재현 절차](../../results/protein/README.md)에서 검증된 네 가지 miniprot 단백질 투영이 필요하다. `B`와 `W`는 [입력 확인](check_inputs.sh)에 쓰인 같은 원본 위치다. 새 대조에는 기존 결과가 있는 폴더를 쓰지 않는다.
- `native_jobs.tsv`의 `start`와 `finish`는 실행 스크립트에서 읽은 시각이다. `elapsed`와 `maxrss_kib`는 OMArk를 실행한 컨테이너의 경과 시간과 최대 상주 메모리다. 두 기록 사이에는 파일 확인 시간의 차이가 있다.
- 결과 확인에는 종료된 네 출력과 고정 입력이 모두 필요하다. 아래 명령은 이 폴더의 검증 스크립트로 새 파일을 만들고 기존 검증표와 대조한다.

```bash
set -euo pipefail
mkdir recheck
python3 -B compare_omark.py "$B/review_20261221" accepted_fasta.tsv recheck/native_comparison.tsv
python3 -B compare_classes.py "$B/review_20261221" recheck/native_comparison.tsv recheck/class_counts.tsv
cmp recheck/native_comparison.tsv native_comparison.tsv
cmp recheck/class_counts.tsv class_counts.tsv
bash verify_sorted_ids.sh
```
