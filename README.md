# Drug Effect Analysis — 효능/독성 예측 AI 서베이·재현

**Goal.** 소바젠(대전, AI 기반 RNA/ASO 신약개발) 채용 공고의 실제 직무인 **"후보 분자의 cell/animal 독성·효능 실험 데이터를 바탕으로, 분자의 서열·조성·구조 정보로부터 효능과 독성을 예측하는 DL 모델 개발"** 을 재현하기 위한 연구 정리 + PoC 작업 공간.

조사 무게는 **modality-agnostic 방법론** (Tox21 / TDC ADMET / LINCS L1000 / GDSC / DILI) 에 먼저 두고, ASO·siRNA 도메인 응용은 적용 예시로 둔다.

Screening(상호작용 기반 후보 발굴) 쪽 조사는 **2nd 프로젝트** [`D:/Code/RNA_interaction_screening/`](../RNA_interaction_screening/) 로 분리 보관.

---

## 공고 해석

| 공고 문구 | 번역 (AI 관점) |
|---|---|
| "ASO 후보의 cell/animal 독성·효능 실험 데이터 기반" | Labeled dataset: (ASO 서열 + 수식) → (knockdown %, toxicity score) |
| "서열·조성 정보로부터 DL 모델 개발" | sequence + modification → predictor (supervised learning) |
| "Transformer, GNN 기반 경험 우대" | MolFormer, ChemProp(D-MPNN) 같은 아키텍처를 ASO에 적용 |
| "Bioinformatics, Omics data 분석 경험" | LINCS L1000, GDSC, TG-GATEs 등 공개 오믹스 분석 능력 |
| "RNA 서열 분석·구조 예측 경험" | RNA-FM, Nucleotide Transformer, ViennaRNA 등 |

---

## 효능/독성 예측의 3가지 접근 (Modality-agnostic)

### A. Structure-based
- 입력: 화학 구조 (SMILES, molecular graph, 3D conformer)
- 대표: **ChemProp (D-MPNN)**, **MolFormer**, Attentive FP, Uni-Mol
- 타깃 task: Tox21, TDC ADMET 전 task, hERG, DILI binary
- 파일: [`survey/tox_smallmol_benchmarks.md`](survey/tox_smallmol_benchmarks.md), [`survey/tox_dili_hepatotox.md`](survey/tox_dili_hepatotox.md)

### B. Omics-based (Transcriptomic)
- 입력: 약물 투여 후 세포 전사체 변화 (L1000 978 landmark)
- 대표: **DeepCE**, **MultiDCP**, **MiTCP**, **DeepCCDS (GDSC)**
- 타깃 task: IC50, cell viability, pathway activity, DILI signature
- 파일: [`survey/efficacy_transcriptomic.md`](survey/efficacy_transcriptomic.md)

### C. Hybrid / Multi-task Multimodal
- 입력: 구조 + 오믹스 + 임상/phenotype 동시
- 대표: multi-task DNN, contrastive explanations, Foundation model + task heads
- 타깃 task: 효능 + 독성 + 부작용 **공동 예측** (trade-off 학습)
- 파일: [`survey/tox_efficacy_multitask.md`](survey/tox_efficacy_multitask.md)

### (응용) ASO/siRNA 도메인
- ASOptimizer, siRNADiscovery, siDPT, Burel hepatotox, RNase H efficacy 모델
- 파일: [`survey/aso_applied.md`](survey/aso_applied.md)

---

## 추천 재현 순서

| 단계 | 작업 | 목표 | 예상 소요 |
|---|---|---|---|
| **1** | TDC ADMET baseline (ChemProp) | Tox21/DILI/hERG 3 task에서 leaderboard 근접 | 1-2일 |
| **2** | MolFormer fine-tune | Transformer 계열 성능 비교, 공고 "Transformer 경험" 체득 | 2-3일 |
| **3** | GDSC cell-line response (DIPK or DeepCCDS) | "오믹스 → 반응" 전이 학습 경험 | 1주 |
| **4** | L1000 Δexpression 예측 (MiTCP 재현) | "화합물 → 전사체 변화" 공고 핵심 축 | 1-2주 |
| **5** | 공고 직접 대응: ASOptimizer 재현 + Burel hepatotox | ASO 서열/수식 → 효능/독성 PoC | 1-2주 |
| **6** | Multi-task multimodal 통합 | Sovargen 스타일 최종 아키텍처 PoC | 2-3주 |

각 단계는 `experiments/NN_<name>/` 디렉토리에 노트북 + metrics 저장. `results/` 에 학습 로그.

---

## 로컬 환경

- Windows 11 / RTX 5060 Ti 16GB (Blackwell, SM_120) / Python 3.11.9 / torch 2.11.0+cu128 / CUDA 13.1 드라이버.
- **venv 구성 완료**: `D:/Code/Drug_effect_analysis/.venv/` — torch + rdkit + biopython + PyTDC + ChemProp + pytorch-lightning
- 설치/활성화·재구성 절차: [`ENV_SETUP.md`](ENV_SETUP.md) · pinned: [`requirements.txt`](requirements.txt)
- 호환성 매트릭스: [`survey/local_feasibility.md`](survey/local_feasibility.md)
- GPU 검증 완료 (Blackwell SM 12.0 커널 matmul 정상).

---

## 터미널 작업 (매일 시작하는 법)

### 1. 터미널 열기 → 프로젝트 디렉터리로 이동

**어느 쉘이든 공통**:
```
cd D:/Code/Drug_effect_analysis
```

### 2. venv 활성화

쉘별로 명령이 다릅니다. **한 쉘만 골라서 쓰면 됩니다.**

**Git Bash (권장)**
```bash
source .venv/Scripts/activate
```

**PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```
- 최초 1회 실행 정책 에러가 나면:
  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
  ```

**cmd**
```cmd
.venv\Scripts\activate.bat
```

**VS Code 통합 터미널**: 위 중 기본 쉘에 맞춰 동일하게. VS Code는 자동으로 venv를 잡을 때가 많음 (좌하단 Python 버전 표시).

활성화되면 프롬프트 앞에 `(.venv)` 가 붙습니다.

### 3. 환경 정상인지 5초 체크

```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
# 기대 출력: 2.11.0+cu128 NVIDIA GeForce RTX 5060 Ti
```

### 4. Stage 실행

**한글 깨짐 방지를 위해 `PYTHONIOENCODING=utf-8` 붙이기 권장** (Windows cp949 기본 인코딩 때문).

**Git Bash**
```bash
PYTHONIOENCODING=utf-8 python experiments/01_tdc_admet_chemprop/train_dili.py
```

**PowerShell**
```powershell
$env:PYTHONIOENCODING="utf-8"
python experiments/01_tdc_admet_chemprop/train_dili.py
```

**cmd**
```cmd
set PYTHONIOENCODING=utf-8
python experiments\01_tdc_admet_chemprop\train_dili.py
```

결과는 `experiments/01_tdc_admet_chemprop/metrics.csv` 에 저장.

### 5. Jupyter 열기 (노트북으로 탐색하고 싶을 때)

```bash
jupyter lab
# 또는
jupyter notebook
```
브라우저가 자동으로 열립니다. 커널은 기본 `Python 3 (ipykernel)` 로 선택 — venv 파이썬이 그대로 잡힙니다.

### 6. 작업 끝났을 때

```bash
deactivate
```

### 자주 쓰는 환경 변수

`.env` 나 쉘 rc 에 넣어두면 편함:
```bash
export TDC_CACHE=D:/Code/Drug_effect_analysis/data/tdc_cache   # bash
$env:TDC_CACHE="D:/Code/Drug_effect_analysis/data/tdc_cache"   # PowerShell
```
TDC 데이터를 프로젝트 내부에만 저장하게 하는 용도. 미설정이면 홈 디렉터리 기본값.

### 흔한 에러 & 대처

| 에러 | 원인 | 대처 |
|---|---|---|
| `UnicodeEncodeError: 'cp949'` | Windows 기본 인코딩 | `PYTHONIOENCODING=utf-8` 붙여 실행 |
| `torch.cuda.is_available() == False` | venv가 제대로 활성화 안됨 / 잘못된 torch | `which python` 이 `.venv/Scripts/python.exe` 를 가리키는지 확인 |
| `ModuleNotFoundError: fuzzywuzzy` | PyTDC deps 일부 누락 | `pip install fuzzywuzzy python-Levenshtein huggingface_hub` |
| Powershell `Activate.ps1 cannot be loaded` | 실행 정책 | 위 `Set-ExecutionPolicy RemoteSigned` |
| `no kernel image is available for execution` | torch가 Blackwell 미지원 버전 | `pip install torch --index-url https://download.pytorch.org/whl/cu128` 로 재설치 |

---

## 파일 구조

```
Drug_effect_analysis/
├── README.md                          ← 이 파일
├── 소바젠 공고.png                     ← 채용 공고 원본 (참조)
├── survey/                            ← 조사 리포트 (완료)
│   ├── tox_smallmol_benchmarks.md
│   ├── tox_dili_hepatotox.md
│   ├── efficacy_transcriptomic.md
│   ├── tox_efficacy_multitask.md
│   ├── aso_applied.md
│   ├── benchmarks_datasets.md
│   └── local_feasibility.md
├── experiments/                       ← 향후 PoC (미작성)
├── data/                              ← 대용량 데이터 (gitignore 대상)
└── results/                           ← 학습 로그 (미작성)
```

---

## 다음 액션

사용자 요청 있을 시:
1. 환경 구성 (torch 2.11 + cu128 유지 + rdkit/PyTDC/chemprop/pyg 설치)
2. TDC ADMET DILI baseline 스크립트 작성
3. 결과 csv + metrics 기록
