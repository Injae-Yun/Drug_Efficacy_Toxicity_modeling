# Execution Plan — 효능/독성 예측 AI 재현 로드맵

재현 대상: "후보 분자의 cell/animal 독성·효능 실험 데이터로부터 서열·조성·구조 기반 DL 모델을 개발한다"는 핵산·소분자 신약개발 AI의 핵심 과제.

전략: **Modality-agnostic 방법론 먼저 체화 → ASO/omics 확장 → 멀티모달 통합.**

각 스테이지는 다음 구조로 수행한다:
1. **목표 / 학습 내용** — 무엇을 배우려고 하는가
2. **데이터** — 출처, 규모, split
3. **가설** — 검증하려는 가설 (H0/H1)
4. **예상 결과** — 구체 수치 (AUROC/MAE 등)
5. **성공 기준** — "이 정도 나오면 다음으로" 의 임계값
6. **산출물** — 노트북, metrics.csv, 짧은 reflection
7. **소요** — 시간 예측
8. **실무 연결** — 어느 키워드 체득으로 이어지는가

모든 실험은 `experiments/NN_<name>/` 아래에 두고, 노트북은 `run.ipynb`, 메트릭은 `metrics.csv`, 결론은 `README.md` 로 정리.

---

## Stage 0 — Sanity Baseline (이미 완료)

- **완료**: venv 구성, torch 2.11+cu128 Blackwell 검증, PyTDC DILI 로드 확인.

---

## Stage 1 — TDC ADMET · DILI · ChemProp baseline

### 목표
ChemProp(D-MPNN)을 DILI task에 학습시켜 TDC 리더보드 성능에 근접. **"GNN + 작은 데이터 + scaffold split"** 의 표준 루프를 익힌다.

### 데이터
- **TDC DILI**: 475 compound, binary (DILI concern yes/no), 거의 균형 (239/236).
- **Split**: TDC 공식 scaffold split × 5 seeds → 95개 test × 5 fold 평가.
- **입력 피쳐**: SMILES 문자열만 (ChemProp가 molecular graph로 내부 변환).

### 가설
- **H1**: 단순 ChemProp(D-MPNN, default hparams)는 475개 샘플만으로도 AUROC > 0.85 달성. Random Forest + ECFP4 baseline(~0.78) 을 유의하게 이긴다.
- **H2**: 5-seed 표준편차 < 0.04 (scaffold split이 stable).
- **H3**: 학습은 RTX 5060 Ti에서 5 epoch × 5 seed 합쳐 < 10분.

### 예상 결과 (리더보드 참고)
- ChemProp-RDKit reported: **AUROC 0.886 ± 0.014** (TDC leaderboard)
- 목표: **AUROC 0.85 ± 0.04** 이상.

### 성공 기준
- AUROC ≥ 0.83 (리더보드에 근접)
- 5 seed 평균 + std 기록
- GPU 작동, 에러 없이 5 seed 전부 학습 완료

### 산출물
- `experiments/01_tdc_admet_chemprop/run.ipynb` — 데이터 로드 + 학습 + 평가 전체
- `experiments/01_tdc_admet_chemprop/metrics.csv` — seed별 AUROC/AUPRC/Acc
- `experiments/01_tdc_admet_chemprop/README.md` — 결과 해석 3-5 줄

### 소요
약 **1-2시간** (코드 작성 + 5 seed 학습 + 노트 정리 포함).

### 실무 연결
✅ "GNN 기반 모델 개발" · ✅ "Python 딥러닝" · ✅ "Bioinformatics 관련 데이터"

---

## Stage 2 — TDC ADMET · 복수 task 멀티플렉스 (Tox21 · hERG · AMES · DILI · Carcinogens)

### 목표
Stage 1의 single-task → **multi-task 공동 학습** 확장. "독성 여러 엔드포인트를 하나의 encoder로 예측" 실현.

### 데이터
- Tox21 (12 assays, 7,831 cmp), hERG (~10k), AMES (7,255), DILI (475), Carcinogens (~280)
- 각 task 별도 scaffold split, 공통 ChemProp encoder + task별 head
- 결측 label 허용 (masked BCE loss)

### 가설
- **H1**: Multi-task 공동 학습이 소규모 task (DILI, Carcinogens) 성능을 **+0.02 AUROC 이상** 향상시킨다 (positive transfer).
- **H2**: 대규모 task(Tox21) 성능은 single-task 대비 -0.01 이내로 유지 (negative transfer 최소).
- **H3**: Uncertainty-weighted loss가 uniform weighting 보다 평균 AUROC +0.01 우수.

### 예상 결과
| Task | Single-task 기대 | Multi-task 기대 |
|---|---|---|
| DILI | 0.85 | 0.87+ |
| Tox21 (mean) | 0.84 | 0.83-0.85 |
| hERG | 0.82 | 0.82-0.84 |
| AMES | 0.85 | 0.85-0.86 |
| Carcinogens | 0.78 | 0.80+ |

### 성공 기준
- 5 task 모두에서 single-task 대비 no-regression (std 고려)
- 최소 2 task에서 statistically significant improvement

### 산출물
- `experiments/02_multitask_admet/`

### 소요
**반일~1일**.

### 실무 연결
✅ "Multi-task" · ✅ "Omics 스타일 통합" 개념 체득

---

## Stage 3 — MolFormer fine-tune vs ChemProp

### 목표
사전학습 대규모 SMILES transformer(IBM MolFormer, 1.1B 분자 pretrain) 를 **frozen encoder + linear probe** 및 **full fine-tune** 으로 DILI에 적용. Transformer 계열 성능 비교 + 직무 "Transformer 기반 경험" 키워드 직접 체득.

### 데이터
Stage 1 동일 (DILI 475, 5 seeds).

### 가설
- **H1**: MolFormer linear probe(frozen)가 475개 DILI 샘플에서 ChemProp(scratch)에 비슷하거나 더 좋음 (AUROC ≥ 0.87).
- **H2**: Full fine-tune는 오버피팅 위험으로 linear probe 대비 유의 개선 없음 (overfitting sign).
- **H3**: MolFormer VRAM 사용 < 10 GB (16GB 여유 안쪽).

### 예상 결과
- Linear probe: AUROC 0.87 ± 0.03
- Full fine-tune: AUROC 0.86 ± 0.05 (higher variance, possible overfitting)

### 성공 기준
- Frozen encoder만으로 ChemProp 수준 도달
- Transformer 추론 pipeline 작동 (HuggingFace에서 로드 → 임베딩)

### 산출물
- `experiments/03_molformer_dili/`

### 소요
**1일** (HF 모델 다운 + 튜닝).

### 실무 연결
✅ "Transformer 기반 연구/개발 경험" — 가장 직접 매핑

---

## Stage 4 — Omics 반응 예측 (GDSC · DIPK 스타일)

### 목표
**"세포주 오믹스 → 약물 IC50"** 예측 파이프라인 구축. 실무 과제의 "cell별 발현량 기반 효능 예측"에 대응. omics-based 접근 입문.

### 데이터
- **GDSC v2**: 1,000+ 암세포주 × 300+ 약물 × IC50 (LN).
- **cell features**: CCLE expression (landmark genes 또는 전사체 전체 PCA).
- **drug features**: SMILES → ChemProp encoder (Stage 1 재사용).
- **split**: (1) random pair, (2) unseen drug, (3) unseen cell — 셋 다.

### 가설
- **H1**: Random split에서 RMSE(log IC50) < 1.2, Pearson r > 0.80.
- **H2**: Unseen drug split에서 성능이 0.15 이상 하락 (일반화 어려움 보여주는 교과서적 결과).
- **H3**: Unseen cell split에서 오믹스 embedding이 지배적 역할 → 성능은 중간.

### 예상 결과 (DIPK 논문 참고)
| Split | Pearson r | RMSE |
|---|---|---|
| Random | 0.90+ | 1.0 |
| Unseen drug | 0.72 | 1.3 |
| Unseen cell | 0.83 | 1.1 |

### 성공 기준
- 3 split 모두 baseline(단일 공변량 회귀) 을 명확히 이김
- unseen drug/cell split 간 gap을 시각화

### 산출물
- `experiments/04_gdsc_response/`

### 소요
**2-3일**.

### 실무 연결
✅ "DNA/RNA 발현량 기반 효능 예측" · ✅ "Omics data 분석" · ✅ "세포별 독성·효능"

---

## Stage 5 — ASO Efficacy (Huesken siRNA 또는 ASOptimizer data)

### 목표
핵심 task 직접 접근 — **서열 기반 oligonucleotide knockdown % 예측**. siRNA 데이터(공개 중 가장 크고 정돈된 것)로 시작하고, 가능하면 ASOptimizer 데이터로 확장.

### 데이터
- **Huesken**: 2,431 siRNA, 21nt × knockdown % (회귀).
- **ASOptimizer training**: GitHub에서 확인 후 결정 (IDO1 기반이면 타깃 특이성 한계).
- **split**: random + target-wise (leave-one-target-out, 가능한 경우).

### 가설
- **H1**: 단순 1-hot + 1D CNN baseline이 Pearson r ≥ 0.65 달성 (문헌 Huesken baseline).
- **H2**: **RNA-FM** 또는 Nucleotide Transformer 사전학습 임베딩이 scratch CNN 대비 r +0.03 이상.
- **H3**: thermodynamic feature (ViennaRNA 추출 ΔG) + seq embedding concat가 seq-only 대비 추가 r +0.02.

### 예상 결과
| Model | Pearson r |
|---|---|
| 1-hot CNN | 0.65 |
| RNA-FM linear | 0.68 |
| RNA-FM + ΔG | 0.70 |
| siDPT-style cross-attn (mRNA 맥락 포함) | 0.72+ |

### 성공 기준
- Pearson r ≥ 0.65 최소 baseline
- 사전학습 임베딩 효과 정량화

### 산출물
- `experiments/05_sirna_efficacy/`

### 소요
**3-5일** (RNA-FM 설치 + 실험).

### 실무 연결
✅ **핵심 직무 그 자체** · ✅ "RNA 서열 분석" · ✅ "서열·조성 기반 DL"

---

## Stage 6 — ASO 효능 + 화학 modification 대규모 학습 (ASOptimizer 36k)

### 목표
**ASO 서열 + chemical modification pattern + cell-line context → 효능(Inhibition %) 예측.** 대상 직무에 가장 가까운 setup. Huesken siRNA(2.4k, 19nt only, no modification) 의 한계를 넘어 chemical 조성까지 다룬다.

### 데이터 — ASOptimizer dataset
- 출처: `Spidercores/ASOptimizer` GitHub `dataset/experiments_with_smiles.csv` (44 MB)
- 36,890 in vitro ASO 실험 entries
- 컬럼: `ISIS` (ASO ID), `Target_gene`, `Cell_line`, `Density`, `Transfection`, `ASO_volume(nM)`, `Treatment_Period(hours)`, `Sequence` (16-20nt), `Modification` (e.g. cEt/5-methylcytosines/deoxy), `Chemical_Pattern` (e.g. `CCCddddddddddCCC` = cEt-DNA-cEt gapmer), `Linkage` (phosphorothioate 등), `Smiles` (전체 화학 SMILES, modification 반영), `Inhibition(%)` ← **회귀 타깃**, `seq_length`
- 다양한 target gene × cell line 조합으로 generalization split 자연스럽게 가능

### 인코더 & split 전략
- **Sequence encoder**: 1-hot + 1D CNN (Stage 5 winner) / RNA-FM per-position projection (Stage 5.6c 패턴)
- **Modification pattern encoder**: `Chemical_Pattern` token sequence (C/d/e 알파벳) → Embedding + position align
- **Cell-line / target-gene encoder**: categorical Embedding
- **(옵션) SMILES encoder**: MolFormer (Stage 3 패턴) — chemical 정보 풀버전 비교용
- **Splits**: random / unseen ISIS / unseen target gene / unseen cell line (Stage 4 lessons 직접 적용)

### 가설
- **H1**: 단순 sequence 1-hot + modification onehot + cell embed concat → Pearson r ≥ 0.50 (random split).
- **H2**: RNA-FM per-position + base-pair-aware integration이 +0.05 이상 향상.
- **H3**: 36k 데이터에서 **5.6e-style 큰 모델(수백K params)** 도 overfit 안 하고 정상 동작 (Stage 5에서 막힌 capacity gate 가 데이터로 풀림 검증).
- **H4**: Random vs unseen-target-gene 의 r gap **≥ 0.20** (Stage 4 GDSC 의 -0.59 gap 패턴 반복).

### 예상 결과 (random split 기준)
| Model | Pearson r |
|---|---|
| Seq 1-hot + Cell embed (baseline) | 0.45-0.55 |
| Seq RNA-FM + modification-aware | 0.55-0.65 |
| Seq + modification + cell + SMILES (multi-modal) | 0.60-0.70 |

Unseen target gene split: 위 값에서 -0.15~0.25 하락 예상.

### 성공 기준
- Random split Pearson r ≥ 0.50
- Random vs unseen-target gap 정량 측정 (어떤 split 이 가장 어려운지)
- chemical modification pattern 추가 시 sequence-only 대비 개선 정량

### 산출물
- `experiments/06_aso_efficacy/`
- `data/aso/experiments_with_smiles.csv`

### 소요
**1-2일** (단순 baseline) — 3일+ (multi-modal + 4 split 비교)

### 실무 연결
- ✅ **"ASO 서열·조성 기반 효능 예측"** — 정확히 이 task
- ✅ Multi-modal (sequence + chemical modification + cell context)
- ✅ Generalization split 분석 (Stage 4 + 5 lessons 결합)
- ✅ Stage 5의 RNA-FM 한계가 더 큰 데이터에서 풀리는지 검증

---

## Stage 7 — 통합 PoC: ASO Multi-task Multimodal

### 목표
Stage 5(효능) + Stage 6(독성) + 가능하면 Stage 4(오믹스) 통합 한 모델에서 동시 예측. 실무에서 요구되는 최종 형태.

### 아키텍처 (가설)
```
[ASO sequence + modification pattern]
        ↓ RNA-FM + modification embedding
   [ASO representation]
        ↓ cross-attention with target mRNA context
   [contextualized ASO]
        ↓
   Multi-task heads:
     - knockdown % (regression, Huesken/ASOptimizer)
     - hepatotox (binary, Burel)
     - off-target count (aux regression, 옵션)
```

### 데이터
Stage 5 (Huesken siRNA) + Stage 6 (ASOptimizer ASO efficacy) 합본. 단일 효능 task 의 데이터 다양화 + 추후 toxicity 라벨 가능 시 추가.

### 가설
- **H1**: Joint training이 각 task single model 대비 모든 task에서 no-regression.
- **H2**: 최소 1 task에서 +0.02 이상 개선 (positive transfer).
- **H3**: Attention map에서 "서열 motif"가 효능/독성 두 쪽에 겹쳐 기여 → trade-off 증거.

### 예상 결과
- efficacy r: 0.70 (Stage 5 수준 유지)
- hepatotox AUROC: 0.88 (Stage 6 수준 유지 또는 개선)
- 해석: Pareto frontier 플롯 (efficacy ↑ vs tox ↓)

### 산출물
- `experiments/07_aso_joint_poc/`
- 최종 보고용 **노트북 1 + 슬라이드용 figure 3-4장**

### 소요
**1-2주**.

### 실무 연결
✅ **이상적 역량 프로파일 완성 형태**

---

## 전체 스케줄 (참고)

| Week | Stages | 누적 산출물 |
|---|---|---|
| 1 | Stage 1, 2 | TDC baseline (single + multi-task) |
| 2 | Stage 3, 4 | Transformer · Omics 반응 |
| 3 | Stage 5 | ASO 효능 PoC |
| 4 | Stage 6 | ASO 독성 재현 |
| 5-6 | Stage 7 | 통합 PoC + 포트폴리오 정리 |

Stage 1-4만 해도 포트폴리오에 "최신 약물 효능/독성 SOTA 벤치마크 재현, 리더보드 근접 수준" 으로 쓸 수 있는 수준.

---

## 공통 원칙

1. **모든 실험은 seed 고정 + 3-5 seed 반복** → 평균 ± std 로 보고.
2. **`metrics.csv` 형식 통일** — `stage,split,seed,metric,value` 4컬럼. `epochs_run` 도 함께 기록(수렴 모니터).
3. **각 스테이지 마무리 시 README.md 3-5줄 reflection** — "가설 검증됐나 / 놀랐던 점 / 다음 스테이지 영향".
4. **scaffold split (small molecule) / time split (omics) 등 데이터 특성에 맞는 split 고수** — random split 과대평가 함정 피함.
5. **리더보드 결과가 존재하면 반드시 그 수치와 비교** → "재현이 맞는지" 자체를 메타 가설로.
6. **Early stopping 필수** — 모든 학습 스크립트는 `EarlyStopping(monitor='val_loss', patience≈15, mode='min')` + `ModelCheckpoint` (best weight 복원) 구조 포함. 고정 epoch 스케줄 금지. `MAX_EPOCHS` 는 상한(200+) 으로만 둔다. 타 프레임워크 사용 시에도 "validation monitor + patience + best restore" 3요소 확보.
