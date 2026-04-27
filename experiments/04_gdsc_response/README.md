# Stage 4 — GDSC2 Drug Response (IC50 regression)

## 설정
- **데이터**: TDC `DrugRes(name='GDSC2')`
  - 92,703 drug-cell pairs × 137 drugs × 805 cells
  - Cell feature: 17,737-dim transcriptome (이미 embedded 된 벡터)
  - Y: log(IC50), range [-8.6, 10.0], mean 2.64
- **Drug encoder**: MolFormer frozen pooler (Stage 3 패턴 재사용), 137 drug 1회 캐싱
- **Cell encoder**: 17,737 → StandardScaler → PCA(128) (train 에서 fit)
- **Head**: concat(768+128=896) → FFN(512→256→1), dropout 0.1, MSE loss
- **Split 전략 3종**:
  - `random`: pair 단위 80/10/10 (모든 drug/cell 이 train 에 등장)
  - `unseen_drug`: drug 단위 80/10/10 (14 drug 는 test 전용)
  - `unseen_cell`: cell 단위 80/10/10 (80 cell 은 test 전용)
- **학습**: batch 1024, EarlyStopping(val_loss patience=10), 3 seed.

## 결과

| Split | Pearson r | RMSE | MAE | Epochs~ | Time/seed |
|---|---|---|---|---|---|
| **Random** | **0.932 ± 0.002** | 0.995 ± 0.005 | 0.746 ± 0.003 | ~50 | ~45s |
| **Unseen drug** | **0.338 ± 0.349** | 2.601 ± 0.141 | 1.977 ± 0.141 | ~14 | ~12s |
| **Unseen cell** | **0.872 ± 0.010** | 1.392 ± 0.021 | 1.064 ± 0.022 | ~20 | ~17s |

[`metrics_all.csv`](metrics_all.csv) 참조.

### Generalization gap

| 전이 | Δ Pearson r | Δ RMSE | 해석 |
|---|---|---|---|
| random → unseen_drug | **-0.594** | +1.606 | **catastrophic**. 새 drug 는 사실상 예측 불가. |
| random → unseen_cell | -0.060 | +0.397 | 관리 가능. Cell 은 오믹스로 interpolate 가능. |

### Unseen drug variance 폭발
3 seed 결과: `0.399 / 0.654 / -0.040`. 14개 held-out drug 중 학습 분포 밖 mechanism 이 1-2개 있으면 **전체 test 성능이 음의 상관으로 붕괴**. 실무에선 leave-one-drug-out (LODO) 풀로 돌려서 drug 별 generalizability 맵을 만들어야 함.

## 핵심 교훈

1. **"GDSC Pearson r 0.93" 같은 보고는 random split** — 실무 배포 성능(새 drug, 새 cell)과 무관. 논문/리더보드 수치 해석 시 **반드시 split 전략 확인**.
2. **Drug generalization is the hardest**. Cell 은 expression embedding 으로 interpolate 되지만, drug 는 SMILES 공간이 이산적이고 mechanism 이 다양해 extrapolation 어려움. ASO/RNA 쪽 Stage 5/6 에서도 동일 함정 예상.
3. **Unseen_cell split 에서 오믹스 embedding 의 위력 확인** — 17k → 128 PCA 로도 0.87 r 달성. 공고가 요구하는 "cell별 발현량 기반 효능 예측" 의 핵심 증거.
4. **Stage 3 의 MolFormer frozen 패턴이 완벽히 재활용됨** — drug 137개만 1초 내 임베딩, 이후 실험에서 재연산 불필요. 파운데이션 모델 frozen + cache 전략의 압승.

## 가설 검증

| 가설 | 예상 | 실측 | 판정 |
|---|---|---|---|
| H1 random r ≥ 0.80 | 0.80 | 0.932 | ✅ 대폭 초과 |
| H2 unseen_drug r 하락 ≥ 0.15 | -0.15 | **-0.59** | ✅ 대폭 초과 (generalization gap 증명) |
| H3 unseen_cell r 하락 ~0.10 | -0.10 | -0.06 | ✅ 부합 |

## 공고 매핑
- ✅ **"세포별 DNA/RNA 발현량 기반 효능 예측"** — 정확히 이 task (Cell transcriptome → IC50)
- ✅ **Omics data 분석** — PCA, scaling, 17k-gene 전사체 처리
- ✅ **멀티모달 (화합물 SMILES + 세포 오믹스)** — drug + cell concat 아키텍처
- ✅ **Generalization split 개념** (unseen_drug vs unseen_cell) — 실무 평가 방법론 이해

## 얻은 기술/운영 이슈

- TDC `multi_pred/__init__.py` 가 Windows-hostile 한 `tiledbsoma`/`cellxgene_census` 을 import 체인 → `sys.modules` 에 stub 삽입 후 `tdc.multi_pred.drugres` 직접 import 로 우회.
- PCA 는 train 전용 fit (leakage 방지), test 에 transform only — `unseen_cell` split 의 공정성 핵심.
- 92k pair × batch 1024 로 seed 당 학습 ~45초. PyTorch Lightning + `deterministic=True` 로 재현 가능.

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/04_gdsc_response/train_gdsc.py --split all
# 또는 --split random / unseen_drug / unseen_cell
```

## Stage 4 종료. 다음은 Stage 5 (ASO/siRNA efficacy) — 공고 본 직무 직접 재현.
