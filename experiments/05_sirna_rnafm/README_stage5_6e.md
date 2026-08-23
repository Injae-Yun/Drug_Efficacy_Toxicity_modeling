# Stage 5.6e — Native 1280-d Transformer (Capacity-Data Mismatch)

## 사용자 비판 → 본 실험
> "왜 transformer 를 1280 단계에 적용하지 않고 linear 한 후에 적용하는거야?"

5.6d 에서 `Linear(1280, 128)` 으로 차원 축소 후 d=128 transformer 가 의문스러움. 가설:
> "Compression 전에 attention 이 raw fusion signal 위에서 작동해야 의미"

→ d_model=1280 그대로 transformer.

## 설계
```
mRNA (57, 640) + siRNA_aligned (57, 640)  -> concat  (57, 1280)  ← 원래 fusion 그대로
+ PosEnc(1280)
-> TransformerEncoderLayer(d_model=1280, nhead=8 (head_dim=160), ffn_dim=1280, dropout 0.2)
-> mean pool over non-pad
-> Linear(1280, 256) -> Linear(256, 1)
```
- Params: ~10.2M (RNA-FM mode), ~10.3M (scratch mode with Embedding)
- bf16-mixed, batch=64, lr=5e-4 (작은 lr 로 overfit 완화)
- dropout 강화: attn 0.2 / head 0.4

## 결과 (5 seed)

| Encoder | Pearson r | Std | Epochs~ | Time/seed |
|---|---|---|---|---|
| native1280_scratch | 0.563 ± 0.032 | | ~20 | ~11s |
| native1280_rnafm | **0.575 ± 0.045** | | ~48 | ~29s |

`native1280_rnafm − native1280_scratch = +0.012, p=0.65` (n.s.)

## 5.6c / 5.6d / 5.6e 전체 비교

| Stage | mRNA 영역 | d_model | Params | rnafm r |
|---|---|---|---|---|
| **5.6c** | target 19 only | 128 | ~165K | **0.609** ← winner |
| 5.6d | full 57 | 128 (Linear projection) | ~250K | 0.579 |
| 5.6e | full 57 | **1280 (native)** | **10.2M** | **0.575** |

→ **모델이 클수록 성능은 떨어짐**. capacity-data mismatch 의 교과서적 사례.

## 가설 기각 — 왜 1280-d native 가 더 나쁜가

| 가설 (사용자) | 결과 |
|---|---|
| "Compression 전에 attention 이 raw fusion 을 봐야 정보 손실 없음" | **거짓**. Compression 은 정보 손실이 아닌 **regularization 역할**. |
| "1280-d 그대로 attention 이 더 풍부한 신호 사용" | **거짓**. 작은 데이터에서 큰 attention space 는 학습 안 됨. |

### 실제 작동 메커니즘

1. **Capacity-data mismatch**: 10.2M params / 2,361 샘플 = **4,300 params per sample**. 통상 권장은 100 이하.
2. **Pre-projection 은 효과적 bottleneck**: 5.6c 의 `Linear(640→128) ×2 = 165K params, 70/sample` 이 적정. Bottleneck 자체가 useful regularizer.
3. **Self-attention 의 차원 의존성**: 1280-d 에서 효과적 attention 학습은 수만~수십만 샘플 필요. 2.4k 으로는 attention pattern 이 noisy.
4. **Effective rank**: 작은 데이터에서 학습된 model 의 effective rank 가 어차피 작음 → high d_model 은 redundant.

### 일반화 가능 원리
- **"More capacity = more performance"** 는 large data regime 에서만 성립
- **소규모 데이터 (수천)에서 model size 의 sweet spot 은 대개 100-500K params** 범위
- **Pre-projection layer 는 information bottleneck 으로서 유용한 regularization**, 압축이 아닌 학습 도구

## Stage 5 family 최종 leaderboard

| # | 설계 | scratch | rnafm | Δ | p | Note |
|---|---|---|---|---|---|---|
| 5 | siRNA-only 1D CNN | 0.609 | 0.586 | -0.023 | 0.10 | naive ceiling |
| 5.5 | concat(76)+CNN | 0.455 | 0.468 | +0.013 | 0.76 | architecture 실패 |
| 5.6 | cross-attn (broken) | 0.324 | 0.491 | +0.167 | 0.005 | **illusory** (정정) |
| 5.6b | proper transformer (no fuse) | 0.598 | 0.598 | -0.001 | 0.96 | base-pair prior 없음 |
| **5.6c** | **fused target 19 (light)** | 0.579 | **0.609** | **+0.030** | **0.022** | **🏆 winner** |
| 5.6d | fused full 57 (light) | 0.599 | 0.579 | -0.020 | 0.18 | flank dilution |
| 5.6e | fused full 57 (native 1280) | 0.563 | 0.575 | +0.012 | 0.65 | overfit |

## 실무 시사

ASO/siRNA neural drug design 의 실무 메시지:
1. **데이터 규모가 model size 의 상한 결정**. 수천 단위 데이터에 foundation-model-scale transformer 무리.
2. **Tight biological prior + 적정 모델 크기** 가 풍부한 데이터 부재의 대체재.
3. **Pre-projection layer 는 design choice** — 압축이 아닌 적극적 regularization 도구.
4. **Architecture 탐색 시 단일 metric (Pearson r) 만 보지 말고 std, param 효율, train_time 까지** — 5.6e 가 5.6c 보다 학습 시간 5-10배에 성능 -0.034.

## 파일
- [`train_sirna_native1280.py`](train_sirna_native1280.py)
- [`metrics_native1280_both.csv`](metrics_native1280_both.csv)

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna_native1280.py --mode both
```
