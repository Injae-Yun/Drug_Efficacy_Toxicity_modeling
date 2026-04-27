# Environment Setup — Drug_effect_analysis

격리된 Python venv 기반. `D:/Code/Drug_effect_analysis/.venv/` 에 독립 구성.

## 재구성 (다른 머신 / 새 PC)

```bash
cd D:/Code/Drug_effect_analysis
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip setuptools wheel

# 1. PyTorch (Blackwell GPU, CUDA 12.8)
.venv/Scripts/python.exe -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128

# 2. 과학 스택
.venv/Scripts/python.exe -m pip install rdkit biopython pandas scikit-learn \
  matplotlib seaborn jupyter ipykernel pytorch-lightning

# 3. PyTDC (--no-deps로 버전 충돌 회피, 수동 deps 추가)
.venv/Scripts/python.exe -m pip install PyTDC --no-deps
.venv/Scripts/python.exe -m pip install fuzzywuzzy python-Levenshtein huggingface_hub dataclasses-json

# 4. ChemProp v2
.venv/Scripts/python.exe -m pip install chemprop
```

## 활성화

**bash**:
```bash
source D:/Code/Drug_effect_analysis/.venv/Scripts/activate
```

**PowerShell**:
```powershell
D:\Code\Drug_effect_analysis\.venv\Scripts\Activate.ps1
```

**cmd**:
```cmd
D:\Code\Drug_effect_analysis\.venv\Scripts\activate.bat
```

## 검증

```python
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))  # NVIDIA GeForce RTX 5060 Ti
print(torch.cuda.get_device_capability(0))  # (12, 0) — Blackwell

from tdc.single_pred import Tox
df = Tox(name='DILI').get_data()
print(len(df), 'DILI compounds')  # 475
```

## Jupyter kernel 등록 (선택)

```bash
.venv/Scripts/python.exe -m ipykernel install --user --name drug-effect \
  --display-name "Python (drug-effect)"
```

## 환경 변수 (권장)

TDC 데이터 캐시를 프로젝트 내부에 두기:
```bash
export TDC_CACHE=D:/Code/Drug_effect_analysis/data/tdc_cache
```

## 이슈 & 대응

| 이슈 | 원인 | 대응 |
|---|---|---|
| `tiledbsoma` wheel 빌드 실패 | Windows + multi-omics extras | PyTDC `--no-deps` 설치 후 수동 deps |
| pytdc 1.1.15가 numpy<2.0 요구 | 오래된 버전 pin | 경고 무시 (import·기본 기능 정상 동작) |
| `environment.yml` (논문 레포) | Blackwell 미지원 torch | 이 venv 그대로 쓰고, 해당 레포 코드만 복사 |

## 설치된 핵심 버전 (2026-04-24 기준)

- torch 2.11.0+cu128
- chemprop 2.2.3
- PyTDC 1.1.15
- rdkit 2026.3.1
- biopython 1.87
- pytorch-lightning 2.6.1

정확한 pin 목록은 [requirements.txt](requirements.txt) 참조.
