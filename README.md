# Drug Efficacy & Toxicity Prediction — 공개 벤치마크 재현과 일반화 한계 분석

분자 구조 · 오믹스 · 핵산 서열의 **세 modality**에 걸쳐 효능/독성 예측 모델을 직접 구현·재현하고, **평가 분할 전략에 따라 성능이 어떻게 달라지는지**를 정량화한 개인 연구 프로젝트입니다.

Stage 1~7 전부 실행 완료했습니다. 모든 수치는 `experiments/NN_*/metrics*.csv`에 seed별 raw로 저장돼 있고, 각 Stage README에 설정·가설·검정·해석이 정리돼 있습니다.

---

## 핵심 결과 3가지

### 1. 리더보드 수치는 분할 전략을 확인하지 않으면 의미가 없다

| 벤치마크 | Random split | 미학습 대상 split | 낙폭 |
|---|---|---|---|
| GDSC2 IC50 (Stage 4) | Pearson **0.932** | unseen **drug** **0.338** | **-0.594** |
| GDSC2 IC50 (Stage 4) | Pearson 0.932 | unseen **cell** 0.872 | -0.060 |
| ASO Inhibition% (Stage 6) | Pearson **0.670** | unseen **target gene** **0.186** | **-0.484** |

같은 모델, 같은 데이터인데 무엇을 held-out 하느냐로 결론이 뒤집힙니다. **Cell은 오믹스로 보간되지만 drug와 gene은 외삽이 되지 않습니다.** unseen drug는 3 seed 결과가 `0.399 / 0.654 / -0.040`으로 분산까지 폭발해, 단일 수치로 보고하는 것 자체가 부적절합니다.

### 2. Frozen 사전학습 인코더의 이득은 태스크의 inductive bias가 결정한다

| 도메인 | 사전학습 frozen | 비교 대상 | 결과 |
|---|---|---|---|
| 소분자 QSAR (DILI) | MolFormer-XL pooler **0.880** | ChemProp scratch **0.880** | 동률, **연산량 1/30** |
| siRNA efficacy | RNA-FM mean-pool **0.510** | one-hot flat MLP **0.543** | **사전학습이 오히려 손해** |

소분자 QSAR는 global composition 문제라 pooling이 통하지만, siRNA efficacy는 seed region과 위치별 nt 선호가 지배하는 **positional** 문제입니다. mean-pool이 사전학습에 담겨 있던 positional 정보를 파괴합니다. per-position 임베딩 + 1D CNN으로 바꾸자 회복됐습니다: **0.510 → 0.586 (Δ+0.076, p=0.002)**.

"파운데이션 모델을 붙이면 좋아진다"가 아니라, **태스크 구조와 pooling 방식이 맞아야** 이득이 납니다.

### 3. Multi-task 전이는 데이터가 적은 task에서만 이득이 난다

| Task | N_train | Single AUROC | Multi AUROC | Δ | paired-t p |
|---|---|---|---|---|---|
| **hERG** | 523 | 0.801 ± 0.022 | **0.851 ± 0.008** | **+0.050** | **0.003** |
| DILI | 379 | 0.880 ± 0.024 | 0.892 ± 0.021 | +0.012 | 0.44 (n.s.) |
| AMES | 5,821 | 0.835 ± 0.016 | 0.825 ± 0.022 | -0.009 | 0.45 (n.s.) |

hERG는 5/5 seed 전부 개선되고 **std가 63% 감소**했습니다. 대규모 AMES 인코더가 regularizer로 작동한 것입니다. DILI는 이미 리더보드급이라 헤드룸이 없고, AMES는 5,821 샘플로 일반화가 충분해 donor가 되어도 손해가 미미합니다.

---

## Stage별 결과

| Stage | 대상 | Modality | 핵심 지표 |
|---|---|---|---|
| **1** | TDC DILI × ChemProp v2 (D-MPNN + RDKit 2D) | 분자 그래프 | AUROC **0.880 ± 0.024** |
| **2** | Multi-task ADMET (DILI / hERG / AMES) | 분자 그래프 | hERG **+0.050 (p=0.003)**, std -63% |
| **3** | MolFormer-XL frozen vs fine-tune | SMILES Transformer | fine-tune AUROC **0.895 ± 0.015** (TDC 리더보드 0.886) |
| **4** | GDSC2 IC50 회귀 (drug × cell) | 전사체 + 분자 | random r **0.932** / unseen drug **0.338** |
| **5** | siRNA knockdown 효율 (encoder 4종) | RNA 서열 | onehot-CNN r **0.609**, RNA-FM pooling 함정 규명 |
| **6** | ASO 효능 + chemical modification | 핵산 + 화학수식 | random r **0.670** / unseen gene **0.186** |
| **7** | ASO 효능·독성 multi-task | 핵산 + 화학수식 | unseen gene에서 efficacy +0.068 (n.s.) |

각 Stage 디렉토리의 `README.md`에 설정, 가설(H1/H2), paired t-test, 실패한 시도까지 기록돼 있습니다.

---

## 방법론 원칙

- **모든 비교는 seed를 맞춘 paired t-test로 검정합니다.** 평균 차이만으로 우열을 말하지 않고, n.s.면 n.s.로 적습니다.
- **음성 결과를 그대로 보고합니다.** Stage 5(사전학습이 손해)와 Stage 7(multi-task 이득 없음)이 대표적입니다.
- **분할 전략을 항상 명시하고**, random split과 미학습 대상 split을 함께 보고합니다.
- Stage 6에서는 categorical id map을 **train rows만으로** 구성하고 `padding_idx=0` + zero-init을 적용해, 미학습 gene/cell이 random-init noise에 기대는 것을 차단했습니다. 매 run마다 `collapse_ratio = pred_std / true_std`와 미지 카테고리 개수를 자동 진단합니다.
- Stage 1에서 RDKit 서술자에 StandardScaler를 중복 적용해 AUROC가 0.857에서 0.802로 떨어진 사례처럼, **잘못된 설정과 그 원인도 Stage README의 변천사 표에 남겨 두었습니다.**

---

## 데이터

| Stage | 출처 | 규모 |
|---|---|---|
| 1~3 | TDC `admet_group` (DILI / hERG / AMES) | 475 / 655 / 7,278 |
| 4 | TDC `DrugRes(GDSC2)` | 92,703 pair (137 drug × 805 cell, 17,737-dim 전사체) |
| 5 | Huesken 기반 siRNA (OligoFormer 재공개) | 2,361 × 19 nt |
| 6~7 | ASOptimizer 공개 데이터셋 | 34,744 row (22,754 ISIS / 20 gene / 24 cell line) |

---

## 저장소 구조

```
├── EXECUTION_PLAN.md            Stage별 로드맵 (가설·성공 기준·산출물)
├── survey/                      선행 연구 조사 7편
├── experiments/
│   ├── 01_tdc_admet_chemprop/   README + train_dili.py + metrics*.csv
│   ├── 02_multitask_admet/
│   ├── 03_molformer_dili/
│   ├── 04_gdsc_response/
│   ├── 05_sirna_rnafm/          encoder 7종 비교 (onehot / CNN / RNA-FM / fused / cross-attn)
│   ├── 06_aso_efficacy/
│   └── 07_aso_multitask/
├── ENV_SETUP.md                 환경 구성 절차
└── requirements.txt             pinned
```

`data/`와 `results/`는 용량 문제로 gitignore 대상입니다.

---

## 실행 환경

Windows 11 / RTX 5060 Ti 16GB (Blackwell SM_120) / Python 3.11 / PyTorch 2.11 + cu128.

**단일 GPU 16GB 안에서 전 Stage가 돌아가도록 구성했습니다.** Stage 3은 frozen 임베딩을 1회 추출·캐싱해 seed당 학습을 0.7초로 줄였고, fine-tune은 fp16이 attention softmax에서 NaN을 내 bf16으로 전환했습니다. Stage 4는 17,737차원 전사체를 train-fit PCA 128로 축소해 메모리를 맞췄습니다.

구성 절차는 [`ENV_SETUP.md`](ENV_SETUP.md), 고정 버전은 [`requirements.txt`](requirements.txt)를 참조하십시오.

```bash
source .venv/Scripts/activate
PYTHONIOENCODING=utf-8 python experiments/01_tdc_admet_chemprop/train_dili.py
# 결과: experiments/01_tdc_admet_chemprop/metrics.csv
```
