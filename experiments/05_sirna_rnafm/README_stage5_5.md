# Stage 5.5 — siRNA + mRNA Context (Negative Result)

## 목적
Stage 5 결과에서 **RNA-FM pretrained 이 1-hot CNN 을 못 이긴 원인** 을 판정:
- (A) 짧은 19nt antisense 가 RNA-FM 사전학습 분포 밖이라서?
- (B) 단순히 context 가 부족해서?

→ mRNA 57nt context 를 siRNA 뒤에 concat (76 position) 한 뒤 1D CNN 으로 비교.

## 설정
- 입력: siRNA(19nt) || mRNA(57nt, X padding 포함) = 76 position
- 인코더:
  - `catseq_onehot`: (76, 4) → 1D CNN (Stage 5 onehot_cnn 동일 아키텍처, 길이만 연장)
  - `catseq_rnafm`: (76, 640) → 1D CNN
- X (mRNA padding) 처리: onehot은 zero vector, RNA-FM 은 `N` (generic nucleotide) 로 교체
- 5 seed, batch 128, EarlyStopping(patience=20)

## 결과 (5 seed)

| Encoder | Pearson r | Spearman | RMSE | vs Stage 5 best |
|---|---|---|---|---|
| Stage 5 `onehot_cnn` (baseline) | 0.609 ± 0.050 | 0.620 | 0.113 | — |
| Stage 5 `rnafm_seq` | 0.586 ± 0.061 | 0.598 | 0.116 | -0.023 |
| **Stage 5.5 `catseq_onehot`** | **0.455 ± 0.082** | 0.456 | 0.126 | **-0.154** |
| **Stage 5.5 `catseq_rnafm`** | **0.468 ± 0.082** | 0.472 | 0.128 | **-0.141** |

Paired t-test (Stage 5.5 내): `catseq_rnafm − catseq_onehot` = **+0.013, p=0.76** (n.s.)

## 핵심 발견 — 가설 (B) 기각

**mRNA context 추가 시 두 인코더 모두 성능이 ~0.15 하락**. "context 부족이 원인" 가설 부정.

실제 원인 추정:
1. **Concat + 1D CNN 은 잘못된 inductive bias**.
   - siRNA 는 mRNA 의 **antisense (reverse complement)**. 두 서열은 같은 dimension 을 공유하지 않음.
   - kernel=3 CNN 이 시퀀스를 잇달아 처리하면 antisense-sense 경계에서 의미 왜곡.
2. **X padding 노이즈**. mRNA 57nt 중 최대 19nt 가 X (3'/5' edge). 약 ~20% 가 정보 없는 토큰.
3. **Overfit**. 76 × 640 = 48,640 input dim vs 2,361 샘플. RNA-FM 도 seed 3에서 0.35 로 폭락 (std 0.08).
4. **siRNA 19nt 자체에 정보 포화**. 필요한 seed region / overhang / GC content 등이 19nt 안에 모두 담김.

## 해석: 진짜 원인은 두 축의 결합

| 가설 | 판정 |
|---|---|
| (A) RNA-FM 사전학습 분포와 짧은 antisense mismatch | **지지** — Stage 5에서 pool/seq 모두 onehot 계열 대비 열세 |
| (B) Context 부족 | **기각** — 단순 concat 은 오히려 악화 |
| (C) 올바른 cross-modal 구조 (cross-attention, duplex 모델링) 부재 | **가능성 남음** — 후속 실험 필요 |

즉 **Stage 5 의 negative result 는 근본적**: siRNA efficacy task 에서 RNA-FM 을 쓰려면 단순 전이로는 안 되고 **(a) antisense-sense duplex 구조 모델링** 이나 **(b) ASO 특화 사전학습** 이 필요.

## 실무 관점 시사

- **"Foundation model + 단순 head" 전략의 실패 사례** 확보 — 제너릭 approach 가 언제 안 통하는지 증명.
- ASO 신약개발 실무에서는 **(i) 서열-구조 관계 (duplex, secondary structure) 를 명시적으로 모델링** 해야 pretraining 의 이득이 나옴.
- ASO 신약개발 현장의 in-house 데이터는 ASO(gapmer) + chemical modification + cell-specific efficacy 조합이므로, **도메인 특화 사전학습 또는 multi-modal architecture** 의 필요성이 입증됨.

## 다음 시도 후보 (선택)

- Cross-attention: siRNA as query, mRNA context as key/value (siDPT 스타일)
- Duplex alignment: siRNA 를 mRNA target 영역에 명시적 align 후 mismatch feature 추출
- Thermodynamic features (Hu.csv 의 `td` 컬럼 27d) 추가
- OligoFormer / siDPT 의 공식 코드 비교

## Stage 5.5 결론
- **simple concat 으로 context 추가 = 역효과**.
- Stage 5 의 negative result 가 "구조적으로 필요한" 결과임이 확인됨.
- **현 Stage 5 최고 (onehot_cnn = 0.609) 가 이 설정에서의 실질적 천장**.

## 데이터
- [`metrics_context_both.csv`](metrics_context_both.csv): 5.5 raw results.

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/05_sirna_rnafm/train_sirna_context.py --encoder both
```
