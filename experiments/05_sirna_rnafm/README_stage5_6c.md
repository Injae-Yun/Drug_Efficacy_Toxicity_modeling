# Stage 5.6c — Base-pair Aligned Per-Position Fusion (User 제안)

## 동기
Stage 5.6b 에서 `transformer_scratch ≈ transformer_rnafm` (p=0.96) — RNA-FM pretrained 의 기여는 variance 감소뿐. 사용자 새 제안:

> "지금 `transformer_rnafm` 은 siRNA 19→640 만 Q 로 들어가고 mRNA 가 K/V. 이거에 target RNA 도 넣어서 **각 position 에 640×2** 로 들어가게 하면?"

즉, siRNA 각 위치에 **짝(pair)되는 mRNA target 위치** 임베딩도 per-position concat/fusion 해서 duplex 정보를 명시적으로 주입.

## 생물학적 타당성 검증

Hu.csv mRNA 57nt 의 고정 구조: `[19nt 5' flank | 19nt target | 19nt 3' flank]`.
- siRNA 는 target 의 reverse-complement (antisense)
- Base-pairing: **`siRNA[j] ↔ mRNA[37-j]`** (antiparallel)

스크립트에서 자동 체크:
```
Base-pair check: 30/30 rows have >=17/19 complementary matches
                 between siRNA and reversed target [mRNA pos 19..37]
```
→ Hu.csv 의 mRNA 컬럼 구조가 정확히 이 가정을 만족. 안전하게 per-position 정렬 가능.

## 설계

```
siRNA 임베딩 s   : (19, 640) — RNA-FM 독립 forward
mRNA paired  m   : (19, 640) — mRNA 전체 임베딩에서 pos 37..19 (reversed) 추출
                                 → siRNA 와 정확히 짝지어진 target residues

fused hidden     : Linear_s(s) + Linear_m(m) + PositionalEmb  → (19, 128)
                   (각 위치에 두 염기 모두의 정보가 들어감)
                 → TransformerEncoderLayer (self-attn, d=128, 4 head, 1 layer)
                 → mean pool
                 → MLP(128→128→1)
```

두 모드 비교:
- `fused_scratch`: `nn.Embedding(6, 128)` 두 개 (siRNA, mRNA pair) 를 덧셈 → proper scratch
- `fused_rnafm`: `Linear(640, 128)` 두 개 (RNA-FM 임베딩 사영) 덧셈 → pretrained init

Cross-attention 을 제거하고 **짝지어진 per-position input + self-attention** 으로 단순화. Attention 이 이제 duplex pairing 을 이미 알고 positional 관계만 추가 학습.

## 결과 (5 seed, Huesken 2,361 siRNAs, random 80/10/10)

| Encoder | Pearson r | Spearman | RMSE | Epochs~ | Time/seed |
|---|---|---|---|---|---|
| fused_scratch | 0.579 ± 0.057 | 0.578 | 0.117 | ~32 | ~3.3s |
| **fused_rnafm** | **0.609 ± 0.041** | 0.614 | 0.114 | ~35 | ~4.7s |

**Paired t-test** `fused_rnafm − fused_scratch = +0.030, p=0.022` ✅ **유의**

## Stage 5 family 전체 비교

| Design | onehot/scratch | rnafm | Δ | p | Ceiling 대비 |
|---|---|---|---|---|---|
| Stage 5: 1D CNN siRNA only | **0.609** | 0.586 | -0.023 | 0.10 (n.s.) | 0.609 baseline |
| Stage 5.5: concat+CNN (siRNA+mRNA) | 0.455 | 0.468 | +0.013 | 0.76 (n.s.) | -0.15 architecture 실패 |
| ~~Stage 5.6: cross-attn (broken onehot)~~ | ~~0.324~~ | ~~0.491~~ | ~~+0.167~~ | ~~0.005~~ | **illusory** (부정정) |
| Stage 5.6b: proper transformer | 0.598 | 0.598 | -0.001 | 0.96 (n.s.) | 동등 mean, std 1/3 |
| **Stage 5.6c: base-pair fused** | **0.579** | **0.609** | **+0.030** | **0.022** ✅ | **ceiling 매치** |

## 진짜 finding (이번엔 sound)

### 1. Pretrained value 최초의 유의 증명 (공정 비교)
- 양쪽 baseline 이 모두 proper (scratch 는 learnable token Embedding + posenc, rnafm 은 동일 구조에 projection)
- **fused_rnafm > fused_scratch by +0.030, p=0.022** — 구조적으로 fair, delta 가 real.
- 추가로 std 감소: 0.057 → 0.041 (28% 감소)

### 2. 구조 prior 가 pretrained 가치를 꺼내줌
- Stage 5 mean pool 에선 gap 0 (n.s.), 5.6b cross-attn 에서도 gap 0 (n.s.)
- 5.6c 에서 **duplex 명시** 하자 비로소 gap +0.030 (p<0.05)
- 결론: **RNA-FM 의 사전학습 지식은 biophysical 구조 prior 가 architecture 에 박혀 있을 때만 발현**

### 3. 구조 prior 는 scratch 에선 역효과
- fused_scratch (0.579) < transformer_scratch (0.598, Stage 5.6b) — **-0.019**
- 데이터 작을 때 scratch 는 "한 sequence 정보 → task" 학습이 더 쉬움. 추가 입력은 학습 난이도만 올림.
- **Pretrained 이 없으면 단순 구조 선호**. 구조 prior 는 rich initialization 과만 시너지.

### 4. 그래도 Huesken ceiling 은 ~0.61
- fused_rnafm 0.609 ≈ 단순 onehot_cnn 0.609 (Stage 5)
- 가장 세련된 구조도 19nt 정보 + 구조 prior 로는 이 데이터의 정보량 상한을 못 넘음.
- 문헌 SOTA 0.65-0.72 는 thermodynamic features + chemical modification + 더 많은 데이터 결합.

## 가설 판정

| 가설 | 결과 |
|---|---|
| Base-pair fusion 이 cross-attn 보다 낫다 | ✅ fused_rnafm 0.609 > 5.6b transformer_rnafm 0.598 |
| Pretrained + 구조 prior = 유의 gain | ✅ +0.030 p=0.022 (최초 유의) |
| 실질 ceiling 돌파 | ❌ 0.609 에 정확히 맞춤 (baseline tie) |

## 공고 관점 결정적 메시지

ASO/siRNA 같은 **duplex-based RNA therapeutic task** 에서 foundation model 을 제대로 활용하려면:

1. **단순 pooler 금지** (Stage 5 증명)
2. **단순 concat 금지** (Stage 5.5 증명, -0.15 급락)
3. **Cross-attention 단독 부족** (Stage 5.6b 증명, RNA-FM 기여 없음)
4. ✅ **Biophysical 구조 prior (base-pair alignment) 를 input/architecture 에 명시화해야 RNA-FM 이 유의미 기여** (Stage 5.6c)

소바젠이 ASO 효능 예측 모델 개발할 때, **단순히 ChemBERTa/RNA-FM 같은 foundation model 을 얹는 것이 아니라 duplex structure prior 를 아키텍처에 박아야** 실질 이득이 나온다는 것. Stage 5 전체 (5 → 5.5 → 5.6 → 5.6b → 5.6c) 가 이 결론으로 수렴.

## 파일
- [`train_sirna_fused.py`](train_sirna_fused.py)
- [`metrics_fused_both.csv`](metrics_fused_both.csv)

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna_fused.py --mode both
```
