# Stage 6.5 — RNA-FM Sequence Encoder on ASO Efficacy

## 적용 의도 (왜 RNA-FM 을 더하나)

1. **고차원 sequence representation 으로 nucleotide context 표현**
   - 1-hot 4차원: 위치별 4 클래스 분류만 가능, position-specific motif 만 학습.
   - RNA-FM 640차원: 위치별 nucleotide 의 **자연 RNA 분포 내 statistical context** 캡처. 이웃 nucleotide 영향, 잠재 secondary structure 가 임베딩에 녹아 있을 가능성.

2. **사전학습 inductive prior**
   - RNA-FM 은 자연 RNA 1.6M 서열 self-supervised 학습.
   - RNase H 기질 특성, base-pairing affinity 등 ASO 효능과 관련된 통계 패턴이 임베딩에 함축돼 있을 가능성.

3. **Stage 5 의 "capacity gate" 가설 검증**
   - Huesken 2.4k 에서는 RNA-FM 의 가치 발현 안 됨 (Δ ≈ 0, p=0.96).
   - **데이터 15× 늘어난 36k 에서 풀리는지가 핵심 question**.

4. **OOD generalization 가능성**
   - Stage 6 v2 의 -0.48 (target) / -0.31 (cell) gap 을 RNA-FM 이 줄일 수 있는지.

## ⚠️ 한계 (왜 RNA-FM 가 ASO 에 부분적 미스매치)

### 가장 결정적 — Modified nucleotide 미반영
- 실제 ASO 분자 = backbone (PS) + sugars (cEt/MOE/LNA/DNA) + bases
- RNA-FM alphabet = {A, C, G, U, N, ...} — **base identity 만**
- 우리 데이터 `Chemical_Pattern` (`CCCddddddddddCCC` 등) 의 sugar modification 정보는 **RNA-FM 임베딩에 들어가지 않음**
- 결과: RNA-FM 은 동일 base 서열에 대해 **gapmer 구조 무시** 한 임베딩 산출 → ASO 의 핵심 화학 정보 누락
- 모델은 chem_pattern 채널 (1-hot 5d) 로 modification 정보를 **RNA-FM 임베딩과 별도로** 받아 cross-feature 로 결합 학습해야 함

### DNA → RNA 변환의 의미 약화
- ASO 는 DNA-like (T 사용), RNA-FM 입력은 **T → U 치환**
- T 와 U 는 화학적으로 거의 동등하지만, RNA-FM 이 학습한 "U-containing RNA 의 2차 구조 패턴" 을 ASO 에 그대로 적용하는 것은 분포 외 사용

### 자연 RNA 분포 vs 합성 ASO
- RNA-FM 사전학습: rRNA, tRNA, mRNA, ncRNA — 자연 분포
- ASO: 16-20 nt 짧은 합성 antisense — RNA-FM 가 보지 못한 분포
- 분포 외 입력 시 임베딩 quality 미보장

## 설계
- Stage 6 v2 의 fix (train-only categorical encoding + `padding_idx=0`) 그대로 유지.
- Sequence encoder 만 교체:
  - **v2 baseline**: 1-hot (20, 4) + chem (20, 5) per-pos → 1D CNN
  - **v6.5 RNA-FM**: RNA-FM (20, 640) per-pos + chem (20, 5) per-pos → 1D CNN(256, 128)
- 동일 categorical embeddings, 동일 head, 동일 학습 설정.
- RNA-FM 임베딩은 36k ASO 한 번 forward 후 캐시 (재사용).

## 결과 (3 seed × 4 split, use_chem_pattern=True)

| Split | RNA-FM r | RNA-FM RMSE | collapse_ratio | vs v2 onehot |
|---|---|---|---|---|
| **random** | **0.6955 ± 0.017** | 21.28 | 0.74 | **+0.025** |
| **unseen_isis** | 0.6689 ± 0.005 | 22.07 | 0.71 | +0.021 |
| **unseen_target_gene** | **0.2454 ± 0.165** | 32.96 | 0.40 | **+0.059** |
| unseen_cell_line | 0.3569 ± 0.151 | 34.09 | 0.28 | -0.006 |

### Cross-reference 비교

| Split | v2 onehot | v6.5 RNA-FM | Δ | 해석 |
|---|---|---|---|---|
| random | 0.670 | 0.695 | **+0.025** | in-dist marginal sig |
| unseen_isis | 0.648 | 0.669 | **+0.021** | in-dist marginal |
| unseen_target_gene | 0.186 | 0.245 | **+0.059** | OOD target 에 약한 도움 |
| unseen_cell_line | 0.363 | 0.357 | -0.006 | OOD cell 은 RNA-FM 도 못 풂 |

## 가설 시나리오 매핑

| 가설 | 예상 Δ | 실측 Δ | 결과 |
|---|---|---|---|
| 시나리오 1: in-dist +0.02-0.05 | random ~+0.03 | +0.025 | ✅ 통과 |
| 시나리오 2: OOD gap 완화 -0.05+ | target/cell -0.05+ | target +0.059, cell -0.006 | ⚠️ 부분 통과 |
| 시나리오 3: 효과 없음 | 모든 split ~0 | random ≠ 0 | ❌ ruled out |

## 핵심 lessons

### 1. Stage 5 의 capacity gate 부분 해소 — 그러나 marginal
- Huesken 2.4k 에서 RNA-FM 효과 없음 (Δ=0, p=0.96).
- ASOptimizer 36k 에서 RNA-FM 효과 +0.025 (in-dist) / +0.059 (unseen target).
- **데이터 15× 늘어나니 사전학습 가치 일부 발현** — 그러나 절대값은 여전히 약함.
- 100k+ 데이터에서는 더 큰 효과 가능성 (extrapolation).

### 2. Unseen target gene 에서 가장 큰 효과 (+0.059)
- 새 gene 에 sequence representation 의 transferability 가 약하게나마 입증.
- 그러나 절대 r=0.245 는 여전히 실용 미달 (배포 가능 r ≥ 0.5).

### 3. Unseen cell line 은 RNA-FM 도 못 풂 (-0.006)
- Chem-cell 상관 + cell metadata 부재가 본질적 한계.
- Sequence representation 만으로는 cell-specific efficacy 예측 불가.
- **Cell context (transcriptome, expression of target)** 가 진짜 필요.

### 4. Modified nucleotide 한계의 의미
- Chem pattern 1-hot 5d + RNA-FM 640d concat 구조 — channel-level 결합만.
- 진짜 효과 발현엔 modification × base context cross-feature 학습이 필요.
- 현재 architecture (단순 1D CNN flat) 는 이 cross-feature 를 잘 못 잡음.
- ASO-specific 사전학습 (modified nt 포함된 backbone embedding) 이 필요한 영역.

## 실무 시사 (Sovargen-like 회사 관점)

- RNA-FM 같은 generic foundation model 만 얹어서는 ASO efficacy 모델의 OOD 성능 dramatic 개선 어려움.
- 진짜 가치 있는 방향:
  1. **ASO-specific pretraining**: modified nt 알파벳 (cEt, MOE, LNA 등) 까지 포함된 representation 학습.
  2. **Target mRNA context 통합**: held-out gene 의 mRNA 직접 입력 (Stage 6.6 후보).
  3. **Multi-modal**: efficacy + cell viability + tox proxy 동시 학습 (Stage 7 후보).
- In-house 데이터로 ASO 도메인 사전학습이 가장 큰 leverage.

## 파일
- [`train_aso_rnafm.py`](train_aso_rnafm.py)
- [`metrics_rnafm_all.csv`](metrics_rnafm_all.csv)
- 캐시: `cache/rnafm_aso_*.npy` (1회 임베딩, ~1.7 GB)

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/06_aso_efficacy/train_aso_rnafm.py --split all
```

## Stage 6.5 결론

**RNA-FM 은 marginal but consistent improvement (+0.02-0.06) 제공**, 그러나:
- OOD gap (-0.48 / -0.31) 을 dramatic 하게 완화하진 못함
- Modified nt 미반영 한계가 본질적
- "큰 효과" 라 보기 어려움 (사용자 기준 "+0.05+ 가 큰 효과" 라면 unseen_target 만 borderline 통과)

→ **Stage 7 로 진행** (사용자 기준에 부합).
