# Stage 5 — siRNA Knockdown Efficacy Regression (Huesken / OligoFormer `Hu.csv`)

## 설정
- **데이터**: `data/sirna/Hu.csv` (OligoFormer 재공개 Huesken-based), 2,361 siRNA × 19nt, knockdown 효율 (label ∈ [0,1])
  - target mRNA 57nt 컬럼도 있으나 본 Stage 에선 siRNA 서열만 사용
- **Task**: regression (`label`) — 연속 knockdown 효율
- **Split**: random 80/10/10, 5 seed
- **4개 encoder 비교**:
  - `onehot`: 19×4 → flat 76d → MLP(3×256, dropout 0.2)
  - `onehot_cnn`: (19,4) → 1D CNN(128→64) → global avg pool → Linear
  - `rnafm`: RNA-FM pretrained pooler (mean over 19 residues) → 640d → MLP
  - `rnafm_seq`: RNA-FM per-position (19, 640) → 1D CNN → global pool → Linear
- **학습**: EarlyStopping(val_loss, patience=20), batch 128, Adam 1e-3.

## 결과 (5 seed, `metrics_all.csv`)

| Encoder | Pearson r | Spearman | RMSE | Epochs~ | Time/seed |
|---|---|---|---|---|---|
| onehot (flat MLP) | 0.543 ± 0.042 | 0.554 | 0.121 | ~27 | ~1.7s |
| **onehot_cnn** | **0.609 ± 0.050** | 0.620 | 0.113 | ~120 | ~7.1s |
| rnafm (mean pool) | 0.510 ± 0.084 | 0.520 | 0.123 | ~67 | ~4.0s |
| rnafm_seq (CNN) | 0.586 ± 0.061 | 0.598 | 0.116 | ~63 | ~4.6s |

### Paired t-tests (Pearson r)
| 비교 | Δ | p |
|---|---|---|
| onehot_cnn − onehot | **+0.066** | **0.001** |
| rnafm_seq − onehot | +0.042 | 0.028 |
| rnafm − onehot | -0.034 | 0.178 (n.s.) |
| rnafm_seq − rnafm | **+0.076** | **0.002** |
| rnafm_seq − onehot_cnn | -0.024 | 0.105 |

## 핵심 관찰 (교훈)

### 1. Stage 3 패턴이 자동 이식되지 않음
- Stage 3 DILI: **frozen MolFormer pooler = ChemProp scratch** (둘 다 AUROC 0.880). 사전학습이 "무료 베이스라인".
- Stage 5 siRNA: **frozen RNA-FM pooler < onehot flat MLP**. 사전학습이 오히려 손해.
- 차이: **태스크의 inductive bias**. 소분자 QSAR 는 global composition 중심 → pooling OK. siRNA efficacy 는 **positional** (seed region, 3′ overhang 위치, nt 선호) → pooling 이 정보 파괴.

### 2. Mean pool 이 RNA-FM 파괴
- rnafm(pool) 0.510 → rnafm_seq(CNN) 0.586. **+0.076, p=0.002**.
- 19 residue 임베딩을 평균 냄으로써 pretraining 이 담은 positional encoding 까지 소실.
- 다음 도메인(ASO 15-25nt, siRNA) 에서 RNA-FM 쓸 때는 **per-position + CNN/transformer** 를 default 로.

### 3. Pretraining 이 이 task 엔 큰 도움 안 됨
- onehot_cnn (0.609) ≥ rnafm_seq (0.586), 차이 p=0.10 (n.s.).
- 가설: RNA-FM 은 **mRNA/ncRNA context 중심** 사전학습 → 짧은 siRNA antisense 에 크게 기여 X. 
- 19nt 정보만으로 이미 1-hot이 충분한 설계 공간을 포함.
- ASO 30-50nt 길이 또는 target mRNA context 포함 입력에서는 RNA-FM 의 이득이 더 클 가능성 (후속 Stage 에서 확인 가능).

### 4. 문헌 대비 위치
- Huesken baseline (RF/XGBoost + 수제 피쳐): r ~0.55-0.60
- Deep (CNN/LSTM + thermodynamic + mRNA context): r ~0.65-0.72 (siRNADiscovery, siDPT, OligoFormer)
- 본 결과: onehot_cnn r=0.609 — **단순 1-hot CNN 만으로 평균적 deep 베이스라인 달성**. 추가 피쳐(td 컬럼 27d, target mRNA context) 얹으면 문헌 SOTA 에 근접 가능.

## 가설 검증

| 가설 | 예상 | 실측 | 판정 |
|---|---|---|---|
| H1 (개정): rnafm pool < onehot flat (mean pool 이 위치 정보 파괴) | — | -0.034 (n.s. but -방향) | ✅ 방향 일치 |
| H2 (개정): rnafm_seq > onehot_cnn | +0.02 | **-0.024** | ❌ 반례 — pretraining 이 이 task 에서 이득 없음 |
| H3 (개정): onehot_cnn > onehot (위치 정보 반영) | +0.02 | **+0.066 (p=0.001)** | ✅ 대폭 통과 |

H2 의 반례가 특히 값진 **negative result**. 공고가 요구하는 "ASO 서열·조성 기반 효능 예측" 도메인에서 **맹목적인 foundation model 적용은 실패 가능** 이 라는 경고.

## 공고 매핑
- ✅ **"RNA 서열 분석·구조 예측"** — 19nt 서열 직접 처리 파이프라인
- ✅ **"서열·조성 기반 DL 모델"** — 공고 본 직무 proxy 실험
- ✅ **Transformer + 1D CNN** 두 아키텍처 체득
- ✅ **사전학습 모델의 한계 진단** — inductive bias mismatch 경험

## 얻은 Operational issues
- RNA-FM 99M params, 1.1 GB 가중치 CUHK 서버 다운 12분. 한 번 캐시되면 재사용.
- `fm` 패키지의 `rna_fm_t12()` 로드 → `batch_converter` → `repr_layers=[12]` 패턴.
- per-position 임베딩 추출 시 BOS/EOS 제거: `rep[:, 1:1+L, :]`.

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna.py --encoder all
# 또는 개별: --encoder onehot / onehot_cnn / rnafm / rnafm_seq
```

## Stage 5 종료. 다음 후보:
- Stage 5.5 (확장): target mRNA 57nt context 까지 입력에 넣어 siDPT 스타일 cross-attention 실험
- Stage 6 (ASO hepatotoxicity, Burel 2013 재현)
- Stage 7 (통합 multi-task: efficacy + toxicity)
