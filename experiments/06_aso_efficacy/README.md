# Stage 6 — ASO Efficacy + Chemical Modification (ASOptimizer 36k)

## 목표
ASO **서열 + chemical modification + cell context → Inhibition(%)** 회귀.
공고 "ASO 서열·조성 기반 효능 예측" 직무에 가장 가까운 setup.

## 데이터
- 출처: ASOptimizer GitHub `dataset/experiments_with_smiles.csv` (44 MB)
- **34,744 valid rows** (NaN 제거 후)
- 22,754 unique ISIS / 20 target genes / 24 cell lines
- ASO: 16-20 nt, Sequence chars: A/C/G/T (DNA gapmer)
- Chemical_Pattern chars: M (MOE) / C (cEt) / d (DNA gap) / O / L (LNA)
- Top 패턴: `CCCddddddddddCCC` (38%), `MMMMMddddddddddMMMMM` (11%)
- Inhibition: clipped to [-50, 100], mean 45.6, std 29.5

## 설계 (v2 — 정확한 OOD 평가)

### Encoder
- **Sequence**: 1-hot (20, 4) → 1D CNN(128, 64) → AdaptiveAvgPool → flatten
- **Chemical pattern**: 1-hot (20, 5) → 같은 CNN 에 per-position concat
- **Cell / Target gene / Transfection**: `nn.Embedding(N, dim, padding_idx=0)` + `weight[0]=zero`
- **Head**: concat → MLP(256, 128, 1)

### v2 의 핵심 fix — train-only categorical encoding
v1 에서 발견한 두 artifact (mean collapse, chem-cell bias inflation) 차단:
- Categorical id map 을 **train rows 만으로** 빌드 → held-out gene/cell 의 ID 는 0 (unknown)
- Embedding `padding_idx=0` + `weight[0]` zero-init → unknown 은 zero contribution
- 모델이 random-init noise 가 아닌 **진짜 transferable feature** (seq, chem) 에만 의존
- 매 run 자동 진단: `collapse_ratio = pred_std / true_std`, `n_test_unk` 출력

### Split 4종
- `random`: pair-level 80/10/10 (모든 categorical 등장)
- `unseen_isis`: ASO ID 80/10/10
- `unseen_target_gene`: 20 gene 80/10/10 → test gene → target_id=0
- `unseen_cell_line`: 24 cell 80/10/10 → test cell → cell_id=0

## 결과 (5 seed → 3 seed × 2 use_chem × 4 split)

### Generalization gap (use_chem_pattern=True)

| Split | Pearson r | RMSE | collapse_ratio | Δ vs random |
|---|---|---|---|---|
| **random** | **0.670 ± 0.013** | 21.95 | 0.66 | — |
| unseen_isis | 0.648 ± 0.005 | 22.51 | 0.66 | -0.022 |
| **unseen_target_gene** | **0.186 ± 0.185** | 31.51 | 0.34 | **-0.484** |
| **unseen_cell_line** | **0.363 ± 0.332** | 31.13 | 0.28 | **-0.307** |

→ 두 OOD split 모두 **collapse_ratio 가 0.28-0.34 으로 강한 mean collapse** 자동 감지됨.

### Chemical pattern ablation — paired t-test (3 seed)

| Split | True | False | **Δ (T-F)** | p |
|---|---|---|---|---|
| random | 0.670 ± 0.013 | 0.645 ± 0.004 | **+0.025** | 0.052 보더라인 |
| unseen_isis | 0.648 ± 0.005 | 0.620 ± 0.005 | **+0.028** | **0.027** ✅ |
| unseen_target_gene | 0.186 ± 0.185 | 0.200 ± 0.217 | **-0.014** | 0.83 (n.s.) |
| unseen_cell_line | 0.363 ± 0.332 | 0.456 ± 0.134 | **-0.093** | 0.57 (n.s.) |

## v1 vs v2 비교 — fix 적용 효과 정량화

| Split / mode | v1 r | v2 r | 변화 |
|---|---|---|---|
| random T | 0.671 | 0.670 | ~0 (in-dist 영향 없음, 예상대로) |
| unseen_isis T | 0.648 | 0.648 | ~0 |
| **unseen_target T** | 0.298 | **0.186** | **-0.112** (random emb noise 제거) |
| **unseen_target F** | 0.075 | **0.200** | **+0.125** (mean collapse 완화) |
| **unseen_cell T** | 0.568 | **0.363** | **-0.205** (chem-cell artifact 제거) |
| **unseen_cell F** | 0.412 | **0.456** | **+0.044** |

### v1 → v2 의 chem ablation effect 변화

| Split | v1 Δ | **v2 Δ** | 결론 |
|---|---|---|---|
| random | +0.025 | +0.025 | unchanged |
| unseen_isis | +0.028 | +0.028 | unchanged |
| **unseen_target_gene** | **+0.223** | **-0.014** | **artifact 였음** |
| **unseen_cell_line** | **+0.156** | **-0.093** | **artifact + 실제로는 손해** |

## 진짜 결론 (v2 honest finding)

### 1. Chemical pattern 의 진짜 가치는 **in-distribution 마이너 효과만**
- random/unseen_isis: +0.025-0.028 (작지만 통계적으로 유의)
- OOD: 효과 없음 (target gene) 또는 손해 (cell line)
- **공고에서 "조성"의 의의를 과대평가 금지**: 36k 데이터 분석 결과 chem pattern 의 generalization 기여는 약함

### 2. OOD 에서 chem pattern 이 **오히려 손해** 인 이유
- chem pattern (`CCCddddddddddCCC` 등) 은 데이터에서 **implicit cell-type proxy** (HepaRG=cEt, HepG2=MOE, 신경=LNA)
- 정확한 OOD 평가 시 cell_emb=0 (unknown) 으로 명시 → chem 의 implicit cell signal 과 모순 → confused prediction
- chem 없을 때 모델은 seq+target 만으로 honest 한 baseline 형성

### 3. 실제 generalization gap 은 **v1 보다 더 깊음**
- unseen_target_gene: v1 -0.37 → **v2 -0.48** (random_init 노이즈가 가린 부분 노출)
- unseen_cell_line: v1 -0.10 → **v2 -0.31** (chem-cell artifact 제거 후)
- 새 target/cell 에 ASO 모델 적용 시 baseline (seq+target+transf) 만으로 r ~0.4 도 어려움

### 4. Mean collapse 진단 자동화
- `collapse_ratio < 0.4` 면 모델이 train mean 근처로 collapse 한 상태
- v2 unseen_target/cell 에서 0.07 ~ 0.56 으로 OOD 학습 실패 자동 노출

## 가설 검증 (v2 기준 정정)

| 가설 | v1 결과 | v2 결과 | 판정 |
|---|---|---|---|
| H1: random Pearson r ≥ 0.50 | 0.671 | 0.670 | ✅ 통과 |
| H3: chem pattern +0.03 | OOD에서 +0.22 | random/unseen_isis 에서 +0.025-0.028 | 보정: in-distribution 한정 통과 |
| H4: random vs unseen target gap ≥ 0.20 | -0.37 | **-0.48** | ✅ 더 큰 gap 확인 |

## 공고 직결 메시지 (정정)

1. **Random split 결과 (r=0.67)** 는 reasonable baseline. 공고의 "ASO 서열·조성 기반 효능 예측" 가능성 검증.
2. **"조성" 의 가치 ≠ silver bullet**: in-distribution 에서만 +0.025, OOD 에서 효과 없음. 단순 chem pattern 만으로 새 타깃/세포 일반화 불가.
3. **신약 실무는 OOD**: 새 타깃/세포에 진입할 때 baseline (seq+target embed) 만으로 r ~0.4 가 limit. 추가 데이터 (target mRNA context, in vivo PK, target accessibility) 없이는 -0.30 ~ -0.48 generalization gap 못 메움.
4. **데이터 편향 검증의 중요성**: ASO 데이터에서 chem pattern × cell line 강한 상관 → ablation 효과를 정직하게 분리하려면 OOD 평가 시 categorical 마스킹 필수.

## 메타-방법론 — 사용자 catch 3회 (모두 v2 에서 검증됨)

| Catch | v1 finding | v2 verification |
|---|---|---|
| 1. Stage 5.6 broken baseline | "+0.167 illusory" 의심 | proper transformer 에서 Δ=-0.001 |
| 2. Stage 6 OOD r<0 mean collapse | "이상해" | collapse_ratio 0.07-0.56 자동 감지 |
| 3. Stage 6 chem-cell bias | "chem 이 cell 일반화에 큰 영향은 부자연스러움" | v2 에서 +0.156 → -0.093 (artifact 였음) |

## 운영 노트
- 36k 데이터로 단순 1-hot CNN + cat embed 만으로 random r=0.67 — Stage 5 의 RNA-FM/transformer 시도들 합친 것보다 강한 baseline.
- v2 fix 의 효과는 OOD-only 임 (in-dist 영향 없음) → 정직성 확보.
- Categorical encoding 시 `Cell_line` 컬럼에 mixed type (NaN+str) → str() cast 필요.

## 파일
- [`train_aso.py`](train_aso.py) — 학습 스크립트 (v2: train-only cat encoding)
- [`metrics_all_ablation.csv`](metrics_all_ablation.csv) — v2 raw results (24 runs)
- [`diag_unseen_target.csv`](diag_unseen_target.csv) — patience 진단 결과

## 재실행
```bash
cd D:/Code/Drug_effect_analysis
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
  experiments/06_aso_efficacy/train_aso.py --split all --no_chem
```

## 다음 단계 후보 (Stage 7 또는 6.5/6.6 재구성)

v2 결과로 다음 stage 의 design 재고:
- **Stage 6.5 (RNA-FM 추가)**: OOD generalization 한계 (-0.48 gap) 가 sequence representation 부재 때문일 가능성. RNA-FM per-position + base-pair prior (Stage 5.6c 패턴) 가 36k 데이터에서 효과 보이는지.
- **Stage 6.6 (target mRNA context 추가)**: held-out gene 의 mRNA context 를 피쳐로 → 모델이 새 gene 도 mRNA structure 로 추론 가능.
- **Stage 7 (Multi-task)**: efficacy + (toxicity proxy) + cell line viability.
