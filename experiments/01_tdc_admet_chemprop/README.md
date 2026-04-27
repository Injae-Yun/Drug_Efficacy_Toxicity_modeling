# Stage 1 — TDC DILI × ChemProp v2 D-MPNN (+ RDKit 2D normalized)

## 설정
- **데이터**: TDC `admet_group` DILI, train_val=379 / test=96
- **Split**: TDC 기본 scaffold-balanced, seed 1-5 × 5 fold
- **모델**: ChemProp v2
  - BondMessagePassing(depth=4) → MeanAgg
  - FFN: `input_dim=500 (300 graph + 200 RDKit)`, `3 layers × 300 hidden`, dropout=0.1
  - batch_norm=True, Adam with warmup/cosine schedule (ChemProp 기본)
- **피쳐**: RDKit2DNormalized 200차원 (descriptastorus). CDF 기반 이미 [0,1] 정규화되어 있으므로 StandardScaler 추가 적용 안 함.
- **학습**: max_epochs=200, EarlyStopping(val_loss, patience=25, min_delta=1e-4), ModelCheckpoint best 복원
- **GPU**: RTX 5060 Ti, 7-9초/seed (5 seed ≈ 40초)

## 결과 (RDKit + deeper FFN)

| Metric | Mean ± Std |
|---|---|
| AUROC | **0.8800 ± 0.0236** |
| AUPRC | 0.8854 ± 0.0234 |
| Accuracy | 0.7812 ± 0.0285 |

[`metrics_rdkit.csv`](metrics_rdkit.csv) 에 seed별 raw (epochs_run 포함).

## 변천사

| 구성 | AUROC | Std | 메모 |
|---|---|---|---|
| 50 epoch 고정 | 0.843 | 0.029 | 초기 베이스 |
| + EarlyStopping (shallow FFN) | 0.887 | 0.035 | 빠른 이득 |
| + RDKit + StandardScaler + shallow FFN | 0.802 | 0.068 | **잘못된 설정** (CDF 정규화된 값 위에 StandardScaler) |
| + RDKit, no scaler, shallow FFN | 0.857 | 0.073 | FFN 용량 부족으로 seed variance 폭증 |
| **+ RDKit + FFN 3×300 + patience 25** | **0.880** | **0.024** | **현 최종. 리더보드 근접 + 안정** |

## 가설 검증

| 가설 | 결과 | 판정 |
|---|---|---|
| H1: AUROC > 0.85 | 0.880 | ✅ 통과 |
| H2: Seed std < 0.04 | 0.024 | ✅ 통과 (40% 여유) |
| H3: 학습 < 10분 | 40초 | ✅ 통과 (10배↑) |
| TDC-ChemProp-RDKit 리더보드(0.886) 근접 | -0.006 (노이즈 내) | ✅ 재현 완료 |

## 얻은 교훈

1. **EarlyStopping 단독으로도 +0.04 AUROC 이득** (0.843→0.887). 고정 epoch 쓰지 말 것.
2. **RDKit2DNormalized 에는 StandardScaler 적용 금지** — CDF 기반 이미 정규화된 값에 2차 scaling을 걸면 feature별 std 차이로 분포 왜곡 → seed variance 폭발.
3. **FFN 용량 매칭이 중요** — 그래프 임베딩 300차 + RDKit 200차 = 500차원 입력을 1 hidden layer로 압축하면 seed 2/3에서 학습 실패. `n_layers=3, dropout=0.1`이 필수.
4. **Patience 25** 가 patience 15보다 안정 — 초기 convergence 이후 RDKit 피쳐 integration 에 추가 epoch 필요.

## 공고 매핑
- ✅ **GNN 기반 모델 개발** (D-MPNN)
- ✅ **Python 딥러닝 파이프라인**
- ✅ **Bioinformatics 독성 데이터 처리** (TDC DILI)
- ✅ **Molecular descriptor + learned representation 하이브리드**

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe experiments/01_tdc_admet_chemprop/train_dili.py
```
설정 토글:
- `USE_RDKIT_FEATURES = True/False`
- `RDKIT_APPLY_STANDARD_SCALER = False` (권장 유지)
- `EARLY_STOP_PATIENCE = 25`
- FFN: `FFN_N_LAYERS`, `FFN_HIDDEN_DIM`, `FFN_DROPOUT`

## Stage 1 종료. 다음은 Stage 2 (Multi-task ADMET: Tox21, hERG, AMES, DILI, Carcinogens)
