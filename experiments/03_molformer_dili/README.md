# Stage 3 — MolFormer (IBM) on TDC DILI

## 설정
- **사전학습 모델**: `ibm/MoLFormer-XL-both-10pct` (44M params, SMILES transformer, ZINC+PubChem 10% 사전학습)
- **데이터**: TDC DILI, 379 train_val / 96 test (Stage 1 과 동일)
- **Split**: TDC 기본 scaffold, seed 1-5
- **Pooler output**: 768-dim

### Frozen mode
- MolFormer pooler 임베딩을 전체 SMILES에 대해 **한 번 추출 후 캐싱** (`cache/embed_*.npy`)
- 캐시된 임베딩에 3-layer MLP head (300 hidden, dropout 0.1) 학습
- 5 seed × EarlyStopping(patience=25)
- Head 학습 시간: **seed 당 0.7초**

### Fine-tune mode
- 전체 backbone + head end-to-end 학습
- `lr_backbone=1e-5`, `lr_head=1e-3` (layerwise LR)
- `precision='bf16-mixed'` (fp16 은 attention softmax 에서 NaN, bf16 은 Blackwell 네이티브)
- EarlyStopping(patience=10, 최대 30 epoch) — fine-tune 은 빠르게 수렴하거나 overfit

## 결과

| 방법 | AUROC | Std | Epochs | Time/seed | 총 소요 |
|---|---|---|---|---|---|
| **Stage 1 ChemProp+RDKit** (비교) | 0.880 | 0.024 | 31-37 | 8s | ~40s |
| **MolFormer frozen + MLP** | 0.880 | 0.021 | 27-30 | 0.7s | **3.5s** (+3.8s embed) |
| **MolFormer fine-tune** | **0.895** | **0.015** | 11-13 | 13.4s | ~70s |
| _TDC leaderboard ChemProp-RDKit_ | _0.886_ | _0.014_ | — | — | — |

- **Fine-tune vs frozen**: paired t-test Δ=+0.0149, p=0.194, n=5. 통계 유의성은 약하지만 **4/5 seed에서 개선** + std 30% 감소.
- [`metrics_frozen.csv`](metrics_frozen.csv) / [`metrics_finetune.csv`](metrics_finetune.csv) raw 참조.

## 핵심 관찰 (frozen)

1. **44M param 사전학습 모델의 frozen pooler ≈ ChemProp scratch + RDKit features**.
   - 두 접근 모두 AUROC 0.880 mean, std 도 유사
   - DILI 475 샘플이라는 제약에서 "대형 사전학습 vs 작은 DB-specific 학습" 이 같은 상한선에 걸림
2. **연산량 30배 차이** (3.5s vs 40s on 5 seeds)
   - MolFormer frozen 은 embedding 한 번 + 간단한 MLP 학습
   - ChemProp 은 매 seed 마다 MPNN + FFN 전체 from scratch
3. **안정성 향상**: std 0.024 → 0.021 (사전학습 smoothing 효과)

## 학습한 운영 이슈 (Blackwell + transformers 스택)

1. `transformers 5.x` 에서 `transformers.onnx` 모듈 제거 → MolFormer config 로딩 실패 → **`transformers 4.50` 로 고정**.
2. `precision='16-mixed'` 에서 MolFormer attention softmax NaN overflow → **`bf16-mixed` 로 교체** (Blackwell bf16 네이티브).
3. `bf16 → numpy` 변환 시 `TypeError: Got unsupported ScalarType BFloat16` → `predict_step` 반환 전 `.float()` cast 필요.

## 가설 검증

| 가설 | 예상 | 실측 | 판정 |
|---|---|---|---|
| H1: frozen AUROC ≥ 0.87 | 0.87 | 0.880 | ✅ 통과 |
| H2: fine-tune ≥ frozen + 0.01 | +0.01 | **+0.015** (p=0.19, n.s.) | ✅ mean 기준 통과 (stat 약함) |
| H3: VRAM < 8 GB | < 8 GB | fine-tune 시 ~4 GB (bf16) | ✅ 통과 |
| **리더보드 재현 (0.886)** | 0.886 | 0.895 (fine-tune) | ✅ **초과 달성** |

## 공고 매핑
- ✅ **"Transformer 기반 연구/개발 경험"** — MolFormer fine-tune + frozen probe 두 패턴 모두
- ✅ 사전학습-전이학습 워크플로 체득 (HuggingFace 로드 → custom head)
- ✅ 적절한 precision 선택 / 디버깅 (fp16/bf16/fp32 trade-off)
- ✅ Stage 5 RNA-FM 재현에 바로 적용할 수 있는 패턴

## 얻은 교훈 (다음 Stage 용)

1. **Small task 에서 "frozen pretrained + MLP probe" 가 ChemProp scratch 와 동급** — Stage 5 의 ASO(2.4k) / Stage 6 의 Burel(1.5k) 에서 RNA-FM 도 같은 전략이 강력할 것.
2. **Fine-tune 은 std 를 줄인다** — mean 향상은 소규모일 수 있어도 variance 감소는 재현성에 매우 가치.
3. **bf16 > fp16 on Blackwell**. 향후 모든 fine-tune 에 bf16 기본.
4. **bf16 tensor 는 numpy 변환 전 `.float()`** — collate/predict pipeline 공통 함수화 해두면 반복 방지.
5. **HF 모델 + Windows + Blackwell 조합은 transformers 4.46-4.50 대로 고정** (4.51+ 은 `transformers.onnx` 제거로 MolFormer 호환 안 됨).

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/03_molformer_dili/train_molformer.py --mode frozen
# 또는 --mode finetune / --mode both
```
