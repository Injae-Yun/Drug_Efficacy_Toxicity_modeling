# Multi-task / Multimodal — 효능 + 독성 동시 예측

실무적으로 중요한 통찰: **효능과 독성은 "trade-off" 관계** 인 경우가 많다 (on-target 강화 = off-target 여파). 따라서 개별 모델을 따로 학습하기보다 **multi-task 공동 학습** 이 더 합리적.

## 1. Multi-task Deep Learning 템플릿

### 1.1 고전 multi-task DNN

- [Accurate clinical toxicity prediction using multi-task DNN + contrastive molecular explanations (Sci Reports 2023)](https://www.nature.com/articles/s41598-023-31169-8)
  - 여러 tox endpoint + contrastive 설명 → **임상 독성** 예측 성능 + 해석성 동시 확보.
- DeepTox, ChemProp multi-task — 같은 SMILES encoder, task별 head.

### 1.2 Multimodal (구조 + 오믹스)

| 모델 | 입력 | 출력 |
|---|---|---|
| **Drug + Cell-line multimodal (GDSC)** | SMILES + cell gene expr | IC50 + Δexpr |
| **DeepCCDS + tox head** | cancer driver signal | response + 독성 |
| **MultiDCP** | compound + cell | L1000 Δexpr across cell lines |

### 1.3 Foundation model 전이

- **MolFormer frozen encoder + 여러 downstream head** — SOTA에 근접하면서 label-efficient.
- **LINCS L1000 사전학습** — 전사체 영역 foundation encoding. [Bioinformatics 2024](https://academic.oup.com/bioinformatics/article/40/Supplement_1/i130/7700850) 에서 일관된 transfer 이득 보고.

## 2. 손실 설계

- **Uncertainty-weighted loss** (Kendall & Gal 2018) — 각 task의 불확실성에 따라 가중치 자동 학습. Tox / efficacy가 scale이 다를 때 필수.
- **GradNorm** — 그래디언트 크기 균형.
- **Adversarial debiasing** — 특정 assay 편향 제거 (Tox21에서 중요).

## 3. 해석성 레이어

- **SHAP / IG on graph** — node/edge 기여도.
- **Attention map**: MolFormer, transformer 모델은 attention 자체가 해석 근거.
- **Contrastive explanations** — "만약 이 기능기가 없었다면?" counterfactual.
- **Concept Bottleneck Models** — 임상/생물학 concept (예: nuclear receptor activation) 을 중간층으로 강제.

## 4. Open-source 스택

| 도구 | 용도 |
|---|---|
| [PyTorch Lightning](https://lightning.ai/) | multi-task 학습 루프 |
| [PyTDC](https://github.com/mims-harvard/TDC) | 22 ADMET task 파이프라인 |
| [ChemProp multi-task](https://github.com/chemprop/chemprop) | 여러 label column → `--target_columns` |
| [DGL-LifeSci](https://github.com/awslabs/dgl-lifesci) | 분자 GNN 유틸 |

## 5. 공고 연결

공고의 "효능 + 독성 예측" 은 **정의상 multi-task** 문제:
- Head 1: on-target knockdown 효율
- Head 2: off-target (mismatched mRNA) 교차 반응
- Head 3: hepatotoxicity risk
- Head 4: 신경독성 등 CNS-specific (소바젠 특화)

→ **공유 ASO encoder (서열 + 화학수식) + task별 head** 가 가장 자연스러운 설계.

## Sources
- [Multi-task DNN + contrastive explanations (Sci Rep 2023)](https://www.nature.com/articles/s41598-023-31169-8)
- [ChemProp JCIM 2024](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250)
- [DGL-LifeSci GitHub](https://github.com/awslabs/dgl-lifesci)
