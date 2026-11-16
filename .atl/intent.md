# Intent — C2를 우선 복구하고 검증 후 본학습 재개

## 목적

실제 생물학 데이터의 B6/WP5 C2 파일럿을4GPU·seed123·고정4099optimizer updates로완료하고, 동결된B6대조/평가계획으로이어간다. 재개가학습결과를바꾸지않아야한다. 현재정본은[handoff](../notes/RESTART_HANDOFF_20261012.md)와[resume](resume.md).

## 확정된 사용자 지시 (2026-10-12)

- C2를우선한다. 문제를수정하고필요한시험을계속진행한다.
- **문제해결및검증통과시추가승인없이C2본학습을바로시작한다.** 새승인질문으로멈추지않는다.
- 전체작업을원격에푸시하고재시작문서4종을갱신한다.
- 체크포인트자동이관(HDD/pronghorn)은이미승인됨. 완료된B5epoch01–08이관은반복하지않는다.

## 재개 전 참이어야 할 조건

- [x] 입력DB·corpus·cache·binding검증체계와고정레시피유지.
- [x] 저장공간위험완화: B5과거8checkpoint99.06GiB검증이관완료.
- [x] 기존compile한도실패GPU재현및후보d7b1a37검증.
- [x] 완료검증/DONE/최종publication오류수정3f81fb6검증.
- [x] 재개결과차이의컴파일이력의존성통제실험3364480확인.
- [x] 운영컴파일이력복구구현·legacycheckpoint200bootstrap검증(198ce14/3369694).
- [x] 실제4GPU연속/재개모델·optimizer·scheduler·RNG정확일치및평가/미적용gradient복구.
- [x] 원본200검증사본으로실제280이상/400저장및다음재개검증(3370048 PASS).
- [x] live큐/소스/여유공간/원본보존확인후C2본학습4099자동연결(3379630 완료).

규약rule13의resume결정성실패중단조건은유지한다. 사용자승인은기준을완화한승인이아니다. 예산·과학적조건을우회하지않고, 이미승인된범위의실행에추가승인을요구하지않는다. main에구현브랜치를임의병합하지않는다.

역사적B5목적/이전승인문구: [intent_history_20261012.md](intent_history_20261012.md). 이전의GPU제출직전승인요청문구는현재C2복구범위에서위명시승인으로대체된다.

현재 실행: [C2_REPLAY_PROGRESS_20261012](../notes/C2_REPLAY_PROGRESS_20261012.md). **10-20 실측: C2 4099/4099 완료**, 본학습3379630은10-16 06:18:31PDT 정상 종료. 컴파일복구198ce14의 전체 재개 동일성3369694와400/410검증3370048을 통과했고 최종 publication/epoch평가/완료 표식을 확인했다. 원본200·진단256 보존. B5는 별도 preflight 실패 원인인 호스트 시험용 symlink를 정리했으나 전체 재개 게이트는 미검증이며, B6는 검증된 소스/런처/입력 교체 검토 전까지 held다.

## 2026-10-20 후속 범위

C2는4099완료했으며 기존WP5승인 범위의 **B6 evidence-on 파일럿**을source198ce14로 증명하고 자동연결한다. EST/ONT/PacBio/protein evidence를 포함하며 C2만evidence-off다. B6 최종GPU검증을 생략하지 않는다. CPU전용작업용 Delta1,000core-hours 신청은 아직 association/크레딧 대기이며 공유스토리지/로그인만 실측 확인했다. 사용자가 `/graphify`의 대규모 경고 후 **전체**를 선택했으므로 전체 감지코퍼스를 분석한다. 현재 정본은 [B6 진행 기록](../notes/b6_pilot_resume_20261020/PROGRESS.md)이다.

Graphify 전체 범위 작업은 완료했다. 생성 시점의 main 작업 폴더2,696파일을 처리했고 결과는 [보고서](../graphify-out/GRAPH_REPORT.md)에 있다. **10-21 11:33PDT 실측:** B6 증명3425703 PASS/COMPLETED0:0 후 검증된410에서 이어갈 본학습3429921이 자동 제출됐다. 현재 Priority 대기이며 단일 감시1501642는 waiting_production/error없음이다. 구held3345918/17 퇴역 완료. CPU 자원은 마지막 확인인10-20 19:52PDT에 Slurm association이 없어 활성화 대기 상태였다.

## 2026-10-21 현재 모델 우선

DeltaCPU 승인 통지 후 bilv-delta-cpu/1,000core-hours와 실제0GPU preflight23104942 PASS를 확인했다. 사용자는 ccloop의 장기 목표로 rice/Arabidopsis/soybean/sorghum에서 Helixer보다 좋은 de novo 모델을 제시했고, 비교항목으로 BUSCO·BLAST mapping·OMArk·CDS/mRNA/exon/UTR을 지정했다. 이후 그 목표를 일시중지하고 **"ccloop 지금은 현재에 모델을 완성시키는데 최선을 다한다"**고 우선순위를 변경했다. 현재 작업은 기존 B6/C2 모델의 학습·검증 완성이며 새로운 구조 설계·네 종 비교 확장은 보류한다. 기존4099파일럿·WP5판정·WP6진입조건·자원예산을 완화하지 않는다. 현재모델진행과 별개로 중지한장기목표를 완료로 표시하지 않는다.

## 2026-11-16 B6 연장과 경계 보정

- 저자 결정: B6 를 48 h 구간씩 계속 학습한다(에포크 17–20 = DeltaAI 3613806 승인, ≤192 GPU-h; 계획 총 ≤672). 각 구간은 이전 구간 검증 뒤, GPU-h 를 밝힌 명시 승인으로만 제출한다.
- 저자 결정: 경계 정확도 문제는 (1) 원인 진단, (2) 사후 보정 v2 + v2s(스플라이스 점수, Opus 하위 에이전트), (3) 만들기 전 Codex 설계 검토 순으로 진행한다. 에포크 20 에서도 마지막 자리가 무작위면 학습 방식을 재검토한다.
- 변하지 않는 원칙: 결과를 보기 전에 채점 규칙을 등록한다. P 가 primary 이고 A2 endpoint 는 고정. 어떤 디코더·보정 규칙도 저자 결정 없이 채택하지 않는다. 같은 60개 창의 재사용은 독립 검증이 아니다.
- 미결정(저자): production 디코더(P / R′ / R2), 보정 규칙 채택, 에포크 21–22 구간. [ISSUE](../ISSUE.md), [PROGRESS](../notes/b6_wp5_prep_20261022/PROGRESS.md).
