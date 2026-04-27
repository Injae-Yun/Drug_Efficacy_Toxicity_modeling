# Stage 5.6 / 5.6b — Cross-attention Transformer on siRNA ↔ mRNA

## 배경: Stage 5.6 오해석 (삭제 아닌 정정 기록)

첫 시도(`train_sirna_crossattn.py`) 에서 다음 결과:

| Encoder | r |
|---|---|
| crossattn_onehot | 0.324 |
| crossattn_rnafm | 0.491 |
| delta | **+0.167 (p=0.005)** |

→ 잘못 해석: "RNA-FM 사전학습 가치가 드러남"

**사용자 지적 (올바름)**:
> "one-hot 결과를 transformer 돌리면 뭐하니. 성능 엄청 저하되서 반대로 rnafm 이 이득본 것처럼 보이는 것. Transformer 는 초기 sequence 에 적용해야 함."

분석 결과 그대로:
1. 4-dim one-hot 을 고정 입력 삼아 MultiheadAttention 붙인 건 **broken baseline** — attention 이 추출할 내용이 없고 positional encoding 도 없음
2. 그래서 분모(onehot)가 0.324 로 폭락한 것. 분자(rnafm 0.491)는 평소 수준
3. "+0.167 p=0.005" 는 illusory. RNA-FM 이 **향상시킨 게 아니라** onehot 설정이 **붕괴한 것**.

## Stage 5.6b — 올바른 설계 (`train_sirna_transformer.py`)

### Architecture (양 모드 동일)
```
siRNA(19) / mRNA(57) 입력
  scratch: nn.Embedding(6-vocab, 128) + nn.Embedding(L, 128) [learnable posenc]
  rnafm  : Linear(640, 128) + nn.Embedding(L, 128)  [pretrained init + posenc]
  ↓
MultiheadAttention(d=128, 4 head, dropout 0.1)
  Q: siRNA(19)
  K,V: mRNA(57), key_padding_mask for X
  ↓
Residual + LayerNorm
  ↓
Mean pool over siRNA positions
  ↓
MLP(128 → 128 → 1)
```

**두 모드의 유일한 차이**: 초기 embedding 방법 (learnable token Embedding vs Linear projection of RNA-FM frozen output). 이외 모든 레이어 identical.

### 결과 (5 seed, Huesken 2,361 siRNAs, random 80/10/10)

| Encoder | Pearson r | Spearman | RMSE | Std ratio |
|---|---|---|---|---|
| transformer_scratch | 0.5984 ± **0.0495** | 0.598 | 0.116 | 1.0 |
| transformer_rnafm | **0.5976 ± 0.0171** | 0.604 | 0.116 | **0.35** |

**Paired t-test** `rnafm − scratch = -0.0008, p=0.96` — 평균 완전 동일

**Reference** (Stage 5):
- onehot_cnn (siRNA only): 0.6092 ± 0.050
- rnafm_seq (siRNA only): 0.5857 ± 0.061

## 진짜 발견 (sound interpretation)

### Finding A: RNA-FM 의 기여는 mean 이 아닌 variance
- scratch 도 0.598 으로 onehot_cnn(0.609) 에 근접. cross-attn + posenc 가 학습 가능한 수준.
- RNA-FM 을 init 으로 쓰면 **std 0.050 → 0.017 (67% 감소)**. Seed across 재현성 개선.
- 실무 관점: 리더보드 기재 (mean±std) 는 std 가 작은 쪽이 유리.

### Finding B: 이 task 의 실질 ceiling
- 단순 onehot_cnn 0.609 ≈ proper transformer 0.598 ≈ context 추가 X.
- Huesken siRNA efficacy 는 19nt 정보 + position 정보만으로 상한 근처에 도달.
- mRNA 57nt context 도, RNA-FM pretrained 도, cross-attn 구조도 유의미 개선 X.

### Finding C: 19nt siRNA 는 정보 포화 상태
- 어떤 architecture 도 0.61 을 못 뚫음.
- 문헌 deep learning SOTA (siDPT/OligoFormer) 이 0.65-0.72 를 찍는 이유는 **thermodynamic features / chemical modification / 더 많은 데이터** 결합이지, 단순 서열만으로는 어렵다.

## 최종 종합 (Stage 5 series)

| 설계 | onehot r | rnafm r | delta | 설명 |
|---|---|---|---|---|
| siRNA-only flat MLP | 0.543 | 0.510 | -0.034 (n.s.) | 단순 baseline |
| siRNA-only 1D CNN | **0.609** | 0.586 | -0.023 (n.s.) | position 보존 |
| concat(76nt) + CNN | 0.455 | 0.468 | +0.013 (n.s.) | architecture 실패 |
| ~~cross-attn (broken)~~ | ~~0.324~~ | ~~0.491~~ | ~~+0.167~~ | **illusory** (onehot broken) |
| **transformer (proper)** | 0.598 | 0.598 | **-0.001 (p=0.96)** | **true comparison** — mean 동등, std 1/3 |

## 공고 매핑 (정정)

- ✅ **"Transformer 기반 경험"** — proper cross-attn transformer (token embedding + posenc + MHA) 구현. Stage 3 의 MolFormer 와 결합하면 "SMILES + RNA 모두 transformer" 포트폴리오.
- ✅ **Pretraining 가치의 정량 평가** — mean vs std 분해해서 분석.
- ⚠️ **negative lesson**: foundation model 적용 시 **broken baseline 피하기** + **architecture 실험의 비교 타당성 검증**. 이번 사례에서 직접 겪은 함정.

## 얻은 methodological lesson

사용자 코치(정정) 로 확정:
1. **Transformer 는 raw token (or per-position) + positional encoding 이 기본**. 고정 저차원 입력(one-hot)에 attention 붙이는 건 broken.
2. **비교 당사자 중 하나라도 broken 이면 delta 는 noise**. paired t-test p 작아도 illusory 가능.
3. **std 가 mean 만큼 중요** — 실무 재현성 관점.

## 파일
- [`metrics_crossattn_both.csv`](metrics_crossattn_both.csv) — Stage 5.6 (이전, illusory) raw
- [`metrics_transformer_both.csv`](metrics_transformer_both.csv) — Stage 5.6b (proper) raw
- [`train_sirna_crossattn.py`](train_sirna_crossattn.py) — 이전 broken
- [`train_sirna_transformer.py`](train_sirna_transformer.py) — **정정된 proper 구현**

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna_transformer.py --mode both
```
