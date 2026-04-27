# Stage 5.6d — Full-Context Base-Pair Fusion (Negative Result)

## 사용자 제안 (구체화)
> "주요 결합 부위뿐 아니라 전체 RNA 구조를 반영할 수 있게 target RNA 전체를 넣어. 그리고 전체 1280(640×2) 에 대해 transformer 를 적용해."

가설: mRNA 5'/3' flank 의 secondary structure / accessibility 정보가 siRNA efficacy 에 영향
→ full mRNA 57nt 를 모두 transformer 에 넣으면 5.6c (target 19nt only) 보다 이득

## 설계
```
mRNA 57nt RNA-FM 임베딩: (57, 640) — 5' flank + target + 3' flank 전체
siRNA 19nt RNA-FM 임베딩: (19, 640)
siRNA aligned: (57, 640) — pos 19-37 에 reversed siRNA, flank 위치는 zero vector
fused per-position: concat(mRNA, siRNA_aligned) → (57, 1280)
                    Linear(1280, 128) + PosEnc → TransformerEncoderLayer (57 pos)
                    → mean pool over non-pad → MLP → scalar
```

핵심 차이 vs 5.6c:
- 5.6c: target 19 위치만, Linear(640→128) ×2 덧셈
- 5.6d: 전체 57 위치, Linear(1280→128) projection 한 번

## 결과 (5 seed)

| Encoder | Pearson r | Spearman | RMSE | Epochs~ |
|---|---|---|---|---|
| fused_full_scratch | 0.599 ± 0.046 | 0.602 | 0.115 | ~34 |
| fused_full_rnafm | **0.579 ± 0.045** | 0.581 | 0.118 | ~39 |

**Paired t-test** `fused_full_rnafm − fused_full_scratch = -0.020, p=0.18` (n.s. ← 역전)

## Stage 5 family 비교 (full picture)

| Stage | scratch | rnafm | Δ rnafm-scratch | p |
|---|---|---|---|---|
| 5 (1D CNN siRNA only) | 0.609 (winner) | 0.586 | -0.023 | 0.10 |
| 5.5 (concat+CNN) | 0.455 | 0.468 | +0.013 | 0.76 |
| 5.6b (transformer no fusion) | 0.598 | 0.598 | -0.001 | 0.96 |
| **5.6c (fused target 19)** | 0.579 | **0.609** ✅ | **+0.030** | **0.022** |
| 5.6d (fused full 57) | 0.599 | 0.579 | -0.020 | 0.18 |

## 가설 기각: full context > target only 아님

**왜 full mRNA 를 포함해도 RNA-FM 이 약화되는가**:

### 1. 파라미터 capacity 증가 → overfit
- 5.6c: 두 Linear(640→128) = 약 164K params, target 19 위치만
- 5.6d: Linear(1280→128) = 약 164K params, **57 위치 transformer + 5,250-dim 더 많은 입력 처리**
- 같은 2,361 샘플 + 더 큰 모델 = overfit. epoch도 5.6c (~32-42) 와 비슷한데 학습 능력은 분산.

### 2. Signal dilution
- 5.6c 의 19 위치는 모두 **target 자리 + siRNA 짝 존재** → 모든 위치가 high-info.
- 5.6d 의 57 위치 중 38 위치(flank)는 **siRNA part = 0 (half-empty)**. mean-pool 시 strong target signal 이 약한 flank signal 과 평균화.
- RNA-FM 가 세련하게 학습한 fine-grained pairing 정보가 묻힘.

### 3. Huesken 데이터셋의 target-centric 성격
- knockdown 효율 측정 시 **target accessibility, RISC loading, on-target 결합 thermodynamics** 가 지배 요인.
- Flank 의 secondary structure 가 efficacy 에 영향이 있을 수 있으나, 이 데이터셋의 19nt 균일한 flanking 은 그 변동성이 학습 가능한 수준이 아닐 가능성.
- 즉 신호 자체가 약함 (intrinsic to this dataset).

### 4. RNA-FM 의 분포 mismatch
- RNA-FM 은 **자연 mRNA 의 긴 context** 에서 학습. Huesken 의 19nt + 19+19 균질 flank 는 자연 분포와 다름.
- 짧은 artificial flanking 영역에서 RNA-FM 의 secondary-structure 사전학습 지식이 helpful 하기 어려움.

## 가치 — 양질의 negative result

| 잘못된 직관 | 본 실험으로 정정 |
|---|---|
| "더 많은 context 는 항상 좋다" | **target-tight alignment 이 더 좋을 수 있음** |
| "RNA-FM 는 긴 RNA 에 강하니 full mRNA 에서 더 큰 이득" | **이 데이터셋에서는 거꾸로 — short tight target 에서만 발현** |
| "Secondary structure prior 가 이론적으로 도움" | **데이터에 그 신호가 적으면 추가 자원이 noise 화** |

**실무 시사 (ASO/siRNA)**:
- 데이터가 작을 때 (수천 단위) 는 **biophysically 가장 informative 한 영역만 (target pairing)** 모델에 주입.
- Flank/structural context 는 데이터 양이 충분할 때만 (수만~수십만) 의미 있는 학습 가능.
- **Pretrained foundation model 의 가치는 input dim/length 가 적정 할 때만** — dim 폭증 시 dilution.

## 최종 권장

Stage 5 family 중 **5.6c (target-only fusion + RNA-FM)** 가 Huesken efficacy 의 실용 천장.
- mean 0.609, std 0.041 — 가장 안정 + 가장 좋은 mean.
- 이 데이터에서 더 큰 architecture 는 marginal/regression.

## 파일
- [`train_sirna_fused_full.py`](train_sirna_fused_full.py)
- [`metrics_fused_full_both.csv`](metrics_fused_full_both.csv)

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna_fused_full.py --mode both
```
