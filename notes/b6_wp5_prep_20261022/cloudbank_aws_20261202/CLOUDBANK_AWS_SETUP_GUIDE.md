# CloudBank AWS 설치 및 Step 3 학습·평가 이관 가이드 (2026-12-02)

본 문서는 CloudBank Research (AWS) 크레딧 승인 직후, 대기 큐 없이 **`DeltaAI` Step 3 (`Step25BiPtrModelV2`, `190,808` multi-tier 창)** 학습과 **`STEP1_COHORT_180` + 미학습 식물 종 벤치마크**를 AWS EC2 GPU 인스턴스로 옮겨 실행하기 위한 전체 설치·이관 절차서입니다.

---

## 0. 관련 스크립트 목록

- [install_awscli_user.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/install_awscli_user.sh): 비루트(no-`sudo`) AWS CLI v2 설치 (`x86_64` / `aarch64` 자동 판별)
- [setup_cloudbank_aws.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/setup_cloudbank_aws.sh): EC2 GPU VM 환경 설치 (`micromamba`, `PyTorch + transformers 4.57.6 + duckdb 1.5.5 + safetensors 0.8.0 + gffcompare 0.12.6`), S3 데이터 동기화, `train_v1.cloudbank.json` 생성, `--dry-run` 검증
- [run_ddp_with_opts.py](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/run_ddp_with_opts.py): `train_step3_ddp.py` 실행 래퍼 (`--freeze-hyena-to-2` 옵션 지원)
- [run_step3_cloudbank.sh](file:///mnt/f/scratch/develop/Transgenic/transgenic_local/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/run_step3_cloudbank.sh): Multi-GPU DDP 학습 + 15분 간격 S3 체크포인트 백업 + 종료 시 자동 EC2 전원 차단(`AUTO_SHUTDOWN=1`)

---

## 1. AWS CLI v2 설치 방법 (`x86_64` 로컬/EC2/`pronghorn` & `aarch64` `DeltaAI`)

*(참고: 현재 로컬 WSL 워크스테이션에는 `/home/wyim/.local/bin/aws` (`aws-cli/2.43.2`) 설치 완료. `DeltaAI` 로그인 노드나 EC2에서도 동일한 사용자 영역 설치 스크립트로 관리자 권한 없이 설치 가능합니다.)*

### 방법 A — 스크립트 한 줄 실행 (추천)
```bash
bash notes/b6_wp5_prep_20261022/cloudbank_aws_20261202/install_awscli_user.sh
```

### 방법 B — 수동 설치 명령 (`x86_64` / `aarch64`)
- **로컬 WSL / AWS EC2 / `pronghorn` (`x86_64`):**
  ```bash
  TMP=$(mktemp -d)
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "$TMP/awscliv2.zip"
  unzip -q "$TMP/awscliv2.zip" -d "$TMP"
  "$TMP/aws/install" -i "$HOME/.local/aws-cli" -b "$HOME/.local/bin" --update
  rm -rf "$TMP"
  export PATH="$HOME/.local/bin:$PATH"
  aws --version
  ```
- **`DeltaAI` (`aarch64`, `/work/nvme/...`에서 S3 직접 업로드용):**
  - **주의:** `DeltaAI`는 ARM64(`aarch64`)이므로 반드시 **`aarch64`** 바이너리를 받아야 하며, 홈 디렉터리 용량 제한을 피하려면 `-i /work/nvme/bilv/wcyim/tools/aws-cli`로 설치합니다.
  ```bash
  TMP=$(mktemp -d)
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip" -o "$TMP/awscliv2.zip"
  unzip -q "$TMP/awscliv2.zip" -d "$TMP"
  "$TMP/aws/install" -i /work/nvme/bilv/wcyim/tools/aws-cli -b "$HOME/.local/bin" --update
  rm -rf "$TMP"
  export PATH="$HOME/.local/bin:$PATH"
  aws --version
  ```

### AWS 자격 증명 등록 (`aws configure`)
CloudBank 계정 콘솔 → **IAM → Security credentials → Access keys**에서 발급받은 키로 설정:
```bash
aws configure
# AWS Access Key ID: <ACCESS_KEY>
# AWS Secret Access Key: <SECRET_KEY>
# Default region name: us-west-2    (또는 us-east-2)
# Default output format: json
```

---

## 2. `DeltaAI` → AWS S3 데이터 이관 (`~38.5 GB`, `732 GiB` 원본 DB 불필요)

사전 빌드된 증거 캐시(`obs_cache/train_v1`) 덕분에 **`evidence_c0.db` (`732 GiB`) 없이** 총 `~38.5 GB`만 올리면 됩니다.

### 전송 항목 및 실측 크기 (`DeltaAI` 확인)
| 항목 | 용량 | `DeltaAI` 경로 (`/work/nvme/bilv/wcyim/transgenic/...`) |
|---|---:|---|
| 코퍼스 DB + 메타 (`freeze.json`) | `23.0 GB` | `b6_prep_20260925/corpus/` |
| 사전 빌드 증거 캐시 | `7.9 GB` | `b6_prep_20260925/obs_cache/train_v1/` |
| 9종 유전체 FASTA + 역할 매니페스트 | `4.1 GB` | `genomes/`, `b6_prep_20260925/intervals/`, `b6_prep_20260925/source_v18/data/manifests/DATASET_ROLES.b6_v1.tsv` |
| B6 `epoch_22` 기본 가중치 | `2.1 GB` | `runs/b6_a2_bridge/B6/epoch_22/model.safetensors` |
| 코드/HF 캐시 (`HFmodels`) & Step 2.5r/3 체크포인트·매니페스트 | `~1.4 GB` | `repo_b6_a2_a4b37ca/`, `ops/step3_biptr_v2_20261202/` |

### S3 버킷 생성 & 업로드 명령
```bash
BUCKET="s3://transgenic-cloudbank-$(date +%Y%m%d)"
aws s3 mb "$BUCKET" --region us-west-2

# DeltaAI 로그인 노드에서 실행 (백그라운드/tmux 권장)
W=/work/nvme/bilv/wcyim/transgenic
aws s3 sync "$W/b6_prep_20260925/corpus" "$BUCKET/transgenic-step3/b6_prep_20260925/corpus" --only-show-errors
aws s3 sync "$W/b6_prep_20260925/obs_cache/train_v1" "$BUCKET/transgenic-step3/b6_prep_20260925/obs_cache/train_v1" --only-show-errors
aws s3 sync "$W/b6_prep_20260925/intervals" "$BUCKET/transgenic-step3/b6_prep_20260925/intervals" --only-show-errors
aws s3 cp   "$W/b6_prep_20260925/source_v18/data/manifests/DATASET_ROLES.b6_v1.tsv" "$BUCKET/transgenic-step3/b6_prep_20260925/source_v18/data/manifests/DATASET_ROLES.b6_v1.tsv"
aws s3 sync "$W/genomes" "$BUCKET/transgenic-step3/genomes" --only-show-errors
aws s3 cp   "$W/runs/b6_a2_bridge/B6/epoch_22/model.safetensors" "$BUCKET/transgenic-step3/runs/b6_a2_bridge/B6/epoch_22/model.safetensors"
aws s3 sync "$W/repo_b6_a2_a4b37ca" "$BUCKET/transgenic-step3/repo_b6_a2_a4b37ca" --only-show-errors
aws s3 sync "$W/ops/step3_biptr_v2_20261202" "$BUCKET/transgenic-step3/ops/step3_biptr_v2_20261202" --exclude "__pycache__/*" --only-show-errors
```

*(만약 `DeltaAI 3714718`에서 이미 `epoch_01.pt` / `epoch_02.pt` / `latest_state.pt`가 생성되었다면 추가로 함께 복사하면 AWS에서 **에포크 3부터 바로 이어서** 학습할 수 있습니다.)*
```bash
aws s3 sync "$W/runs/step3_biptr_v2_20261202" "$BUCKET/transgenic-step3/runs/step3_biptr_v2_cloudbank" --exclude "*.pt.tmp"
```

---

## 3. CloudBank AWS EC2 인스턴스 생성 기준

1. **AWS Region:** `us-west-2` (Oregon) 또는 `us-east-2` (Ohio) — **절대 `Local Zone` 선택 금지**, `Tenancy = Shared Instances`.
2. **인스턴스 타입 선택 (`pgl-gpu` VRAM 실측 근거):**
   - **최적 가성비/무수정 실행 (`>= 80 GB` VRAM):** **`p4de.24xlarge`** (`8× A100 80GB`, `$27.45/hr`, 에포크당 ~5–6h) 또는 **`p5.48xlarge`** (`8× H100 80GB`, `$55.04/hr`, 에포크당 ~3–3.5h)
   - **`48 GB` GPU (`g6e.12xlarge` `4× L40S` / `g6e.48xlarge` `8× L40S`) 사용 시:** `pgl-gpu` 실측 상 `L = 129,024` bp에서 `Hyena 4개 층(8..11)` 동시 학습 시 `~43–48+ GiB`로 OOM 위험이 있으므로 반드시 `FREEZE_HYENA_TO_2=1` (`Hyena 10..11` 2개 층만 학습, 실측 `21.70 GiB` + 디코더/옵티 `~28–33 GiB`) 옵션을 켜고 실행해야 합니다.
3. **AMI & 스토리지:**
   - **AMI:** `Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)`
   - **Root EBS:** `gp3` **`300 ~ 500 GB`** (`p4de`/`g6e`는 NVMe 로컬 스크래치 `/opt/dlami/nvme` 도 기본 제공됨; 영구 보관용 체크포인트는 반드시 S3로 자동 백업)
4. **쿼터(Quota) 미리 확인:** CloudBank 계정에서 **EC2 → Service Quotas → Running On-Demand P instances** (`p4de.24xlarge`는 `96` vCPU, `g6e.48xlarge`는 **Running On-Demand G and VT instances** `192` vCPU) 요청 필요 시 `help@cloudbank.org` 지원 요청 가능.

---

## 4. EC2 접속 후 1회 설치 & 무중단 학습 실행

EC2 SSH 접속 후:
```bash
git clone https://github.com/wyim-pgl/transgenic.git
cd transgenic/notes/b6_wp5_prep_20261022/cloudbank_aws_20261202

# 1) 환경 설치 + S3 데이터 다운로드 + train_v1.cloudbank.json 생성 + --dry-run 검증
S3_URI="s3://YOUR_BUCKET/transgenic-step3" bash setup_cloudbank_aws.sh

# 2) Step 3 학습 실행 (예: 8x A100 80GB, 5 에포크, 15분마다 S3 백업, 완료 후 자동 종료!)
S3_CKPT_URI="s3://YOUR_BUCKET/transgenic-step3/runs_out" \
EPOCHS=5 GRAD_ACCUM=12 P_DENOVO=0.65 AUTO_SHUTDOWN=1 \
bash run_step3_cloudbank.sh

# 2-alt) 본학습 + Stage 4 일괄 자동 완주 (추론 튜닝 2a 스윕 + 30k/61k/129k 다중 티어 + 전장 평가 → S3 동기화 → 자동 종료):
#   (사전 조건: DeltaAI의 /work/nvme/bilv/wcyim/transgenic/ops/step4_eval_bundles [~39 MB]를
#    $BUCKET/transgenic-step3/eval_bundles 로 sync 해 두면 valid_clean_240 + test_t1_clean_multitier 자동 포함)
# S3_CKPT_URI="s3://YOUR_BUCKET/transgenic-step3/runs_out" \
# EPOCHS=5 GRAD_ACCUM=12 P_DENOVO=0.65 AUTO_SHUTDOWN=1 \
# bash ../step4_unified_20261202/run_unified_cloudbank.sh

# 만약 48 GB L40S (g6e.48xlarge) 사용 시 FREEZE_HYENA_TO_2=1 추가:
# FREEZE_HYENA_TO_2=1 S3_CKPT_URI="..." EPOCHS=5 GRAD_ACCUM=12 AUTO_SHUTDOWN=1 bash run_step3_cloudbank.sh
```

> **`AUTO_SHUTDOWN=1` 안전장치:** 학습 프로세스가 종료(성공 또는 오류)되자마자 마지막 `aws s3 sync`를 실행한 뒤 15초 후 인스턴스를 자동 `shutdown`하므로, 밤새 학습이 끝난 뒤 유휴 EC2 시간 요금이 새는 것을 원천 차단합니다.

---

## 5. 학습 완료 후 로컬 / `pgl-gpu` 회수 및 통합 Stage 4 (`2a` 튜닝 + 다중 티어 + 전장) 평가

```bash
# pgl-gpu에서 DeltaAI(3714718) 또는 CloudBank best_valid.pt 회수 후 통합 일괄 실행:
aws s3 cp s3://YOUR_BUCKET/transgenic-step3/runs_out/best_valid.pt ./best_valid_cloudbank.pt
CKPT_PATH=./best_valid_cloudbank.pt \
MULTITIER_JSONL=/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/valid_clean_240.jsonl \
MULTITIER_EV=/home/pgl/scratch1/wyim/wp5_decode/a2/step4_eval_bundles/valid_clean_240_ev.npz \
bash /home/pgl/scratch1/wyim/wp5_decode/a2/step4_unified_20261202/run_unified_pglgpu.sh
```
