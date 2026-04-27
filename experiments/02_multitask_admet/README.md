# Stage 2 — Multi-task ADMET (DILI + hERG + AMES)

## 설정
- **Tasks**: 3 binary toxicity (TDC admet_group)
  - DILI (379 train_val / 96 test) — hepatotoxicity
  - hERG (523 / 132) — cardiotoxicity (potassium channel)
  - AMES (5821 / 1457) — mutagenicity
- **Split**: 각 task 의 TDC 기본 scaffold, seed 1-5.
- **Multi-task 데이터 구성**: 3 task의 train+valid union (SMILES 단위 중복 제거). 누락 task label 은 NaN (ChemProp v2 `targets.isfinite()` 자동 마스킹).
- **모델 (양 모드 동일)**:
  - BondMessagePassing(depth=4) → MeanAgg
  - BinaryClassificationFFN(n_tasks=1 or 3, 3 layers × 300 hidden, dropout=0.1)
  - + RDKit2DNormalized 200 descriptor (concat, no extra scaling)
- **학습**: max_epochs=200, EarlyStopping(val_loss patience=25), best checkpoint 복원.

## 결과 (5 seeds)

| Task | N_train | Single AUROC | Multi AUROC | Δ | paired-t p | std change |
|---|---|---|---|---|---|---|
| **DILI** | 379 | 0.880 ± 0.024 | 0.892 ± 0.021 | +0.012 | 0.44 | 유지 |
| **hERG** | 523 | 0.801 ± 0.022 | 0.851 ± 0.008 | **+0.050** | **0.003** | **-63%** |
| **AMES** | 5821 | 0.835 ± 0.016 | 0.825 ± 0.022 | -0.009 | 0.45 | 소폭↑ |

[`metrics_both.csv`](metrics_both.csv) 에 30 row (3 task × 5 seed × 2 mode) raw.

## 핵심 관찰

### 1. hERG 에서 교과서적 positive transfer
- AUROC +0.050 (통계적 유의, p=0.003)
- std 0.022 → 0.008 로 63% 감소 — **AMES encoder 가 regularizer 역할**
- seed별 개별 gain: +0.066 / +0.052 / +0.065 / +0.025 / +0.042 (**5/5 seed 모두 gain**)

### 2. DILI 는 헤드룸 부족
- Stage 1 에서 이미 0.88 (리더보드급) → multi-task 추가 이득 여지 적음
- +0.012 gain 이지만 n=5 에서 유의하지 않음
- seed별 혼재: +/-/-/+/+ 3승 2패

### 3. AMES 는 no-regret donor
- -0.009 하락이지만 n.s.
- 5,821 샘플로 이미 generalization 충분 → 작은 task 도와줘도 본인 손해 미미

## 가설 검증

| 가설 | 예상 | 실측 | 판정 |
|---|---|---|---|
| H1a: DILI multi-task +0.02 | +0.02 | +0.012 | 부분 달성 (n.s.) |
| H1b: hERG multi-task +0.02 | +0.02 | **+0.050** | **✅ 대폭 초과** |
| H2: AMES single-task -0.01 이내 | ≥ -0.01 | -0.009 | ✅ 통과 |
| H3: uncertainty-weighted loss | 실험 생략 | — | 차후 |

## 학습 시간
- Single-task (3 task × 5 seed): 총 ~13분
- Multi-task (5 seed): 총 ~7분
- **Multi-task 쪽이 전체 더 빠름** (하나의 학습으로 3 task 예측)

## 공고 매핑
- ✅ "Multi-task learning" 경험
- ✅ Shared encoder + task-specific heads 아키텍처 설계
- ✅ Positive/negative transfer 현상 정량 분석
- ✅ Masked loss 로 heterogeneous-label 대응

## 얻은 교훈

1. **Small task 는 large task 붙이면 거의 확실히 이득** (hERG 패턴). Stage 5/6/7 의 ASO 소규모 데이터셋 설계에 직결.
2. **Dominant task 는 crowd-in 효과 미미** — AMES 가 multi-task 에서도 본인 성능 거의 유지. Dataset imbalance 가 극단이면 re-weighting 필요할 수 있음 (시도 안 함).
3. **std 감소가 mean 향상만큼 중요** — hERG std 가 1/3 로 줄어든 것이 실무적으로는 leaderboard submission 에 큰 가치 (재현성).
4. **ChemProp v2 의 `targets.isfinite()` NaN 마스킹이 깔끔히 작동** — 별도 weight 인자 없이 multi-task pooled training 구현 가능.

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe experiments/02_multitask_admet/train_multitask.py --mode both
# 단일 모드만: --mode single  or  --mode multi
```

## Stage 2 종료. 다음 Stage 후보:

- **Stage 3 (MolFormer fine-tune)** — 공고 "Transformer 기반 경험" 직결
- Stage 4 (GDSC omics-based response) — 공고 "세포별 발현량 기반 효능" 직결
- Stage 5 (ASO efficacy) — 공고 본 직무 직접 재현
