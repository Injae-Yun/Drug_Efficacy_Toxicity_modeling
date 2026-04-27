# Local Feasibility Matrix

**환경:** Windows 11 / RTX 5060 Ti 16GB (Blackwell, SM_120) / Py 3.11.9 / torch 2.11.0 / CUDA 13.1 드라이버.

## 1. Blackwell 공통 주의

- Blackwell(SM_120) 커널은 **torch 2.5+ / CUDA 12.8+** 가 필요. 레포 `environment.yml` 이 torch 2.1 이하로 pin 되어 있으면 그대로 설치 금지.
- 현재 설치된 torch 2.11 / transformers 5.5 는 Blackwell 대응. **이걸 건드리지 않는 방향** 으로 deps 추가.
- `pip install torch-geometric` 는 torch 빌드와 ABI 호환 필요 — torch 2.11 에 맞는 wheel index 사용.

## 2. 우선도별 재현 매트릭스

### ⭐⭐⭐⭐⭐ 즉시 시도 (당일 내 성공 기대)

| 도구 | VRAM | 설치 | 검증 |
|---|---|---|---|
| **PyTDC (ADMET group)** | 0-2 GB | `pip install PyTDC` | `from tdc.benchmark_group import admet_group; g = admet_group(path='data/'); g.get('DILI')` |
| **ChemProp v2** | 2-4 GB | `pip install chemprop` | `chemprop train --data-path ... --task-type classification` |
| **DeepPurpose** | 2-4 GB | `pip install DeepPurpose rdkit biopython` | 내장 ADMET 9 model 불러오기 |
| **DeepTox re-impl** | 1 GB | `pip install deepchem` (부가적) | Tox21 12 task DNN 돌리기 |

설치 한 줄 공통: `pip install PyTDC chemprop rdkit biopython` → **torch 2.11 유지된 채 성공** 할 것으로 예상.

### ⭐⭐⭐⭐ Week 1 재현 가능

| 도구 | VRAM | 설치 포인트 |
|---|---|---|
| **MolFormer (IBM)** | 6-10 GB | HF에서 pretrained 로드, linear attention 구현 포함 레포 clone |
| **DeepCCDS / DIPK (GDSC)** | 2-4 GB | PyG 필요 (`pip install torch_geometric --index-url ...`) |
| **ASOptimizer 재현** | 4-8 GB | EGT 구현 복잡, 원 레포 그대로 안 돌 수 있음 → 수동 포팅 필요 |
| **siRNADiscovery** | 2-4 GB | PyG, 학습 데이터 (Huesken) 확보 |

### ⭐⭐⭐ Week 2-4 (데이터·연산 부담)

| 도구 | 부담 | 비고 |
|---|---|---|
| **L1000 full signatures** | 30 GB 다운 + 사전학습 수일 | level-5만으로도 충분 |
| **DeepCE / MultiDCP** | 구현 복잡, 공식 코드 노후 | MiTCP (최신) 권장 |
| **ASOG (generative ASO)** | 생성 모델 튜닝 난이도 | PoC 수준까지만 |
| **Uni-Mol** | 3D conformer + 대형 pretrained | 필요할 때만 |

### ⭐⭐ 참고만

| 도구 | 이유 |
|---|---|
| **TG-GATEs 전체** | 100 GB, 유닉스/R 중심 툴체인 |
| **eSkip-Finder** | 웹서버, 재현 가치 낮음 |
| **catRAPID** | 웹서버 전용 |

## 3. 실제 최소 환경 구성 (권장 레시피)

```bash
# 현재 Python 3.11.9 + torch 2.11 유지하는 방향
python -m pip install --upgrade pip

# 필수 라이브러리
pip install rdkit biopython PyTDC chemprop DeepPurpose pytorch-lightning

# PyG (torch 2.11 wheels)
pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster \
  -f https://data.pyg.org/whl/torch-2.11.0+cu128.html

# 추가
pip install cmapPy  # L1000
pip install fair-esm  # (protein, 옵션)
pip install rna-fm   # RNA 측
```

검증 스크립트 (설치 후 즉시):
```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
# 2.11.0  True  NVIDIA GeForce RTX 5060 Ti
x = torch.randn(1024, 1024, device='cuda')
print((x @ x).sum().item())  # Blackwell 커널 작동 확인
```

## 4. 추천 First-24h 루트

1. `pip install PyTDC chemprop` (5분)
2. `tdc.BenchmarkGroup('admet_group')` → DILI task 다운 + ChemProp baseline (30분)
3. 결과 csv 기록, leaderboard 제출 형식 확인
4. MolFormer HF 로드 + DILI fine-tune (2시간)
5. 두 baseline 성능 비교 → **`results/` 폴더에 기록 시작**

이 루틴을 성공하면 **공고 지원 시 "즉시 투입 가능" 을 보여줄 포트폴리오** 의 최소 버전이 완성됨.

## 5. 계획된 디렉토리 구조

```
D:/Code/Drug_effect_analysis/
├── README.md
├── survey/
│   ├── tox_smallmol_benchmarks.md
│   ├── tox_dili_hepatotox.md
│   ├── efficacy_transcriptomic.md
│   ├── tox_efficacy_multitask.md
│   ├── aso_applied.md
│   ├── benchmarks_datasets.md
│   └── local_feasibility.md
├── experiments/                 # 향후 PoC 코드
│   ├── 01_tdc_admet_chemprop/
│   ├── 02_dili_molformer/
│   ├── 03_gdsc_response/
│   └── 04_aso_replication/
├── data/                        # gitignore, 대용량 raw
└── results/                     # 학습 로그·metrics
```
