# Small Molecule Toxicity Benchmarks & SOTA

약효/독성 AI 모델의 "기초 체력"을 측정하는 표준 벤치마크. 소분자 기반이지만 **모델 아키텍처·학습 기법은 RNA/ASO로 전이 가능** 해 반드시 먼저 체득할 가치가 있음.

## 1. Tox21 Data Challenge

- **Scope.** 12개 독성 assay (nuclear receptor 7 + stress response 5), 7,831 화합물.
- **Label.** 각 assay별 binary (active / inactive).
- **입력.** SMILES → 분자 피쳐(ECFP, Mordred, graph).
- **밴치마크 의의.** 2014-2015 Tox21 Data Challenge는 **딥러닝이 cheminformatics 판을 뒤집은 결정적 사건**. DeepTox(Mayr et al.)가 그랜드챔피언.
- **현 상태.** Tox21 하나만으로 튜닝하는 시대는 지났고, **TDC ADMET 의 한 task로 포함됨** (→ 2).
- 재현 가능한 leaderboard (2025): [arxiv 2511.14744](https://arxiv.org/html/2511.14744v1)
- Data: [filipsPL/tox21_dataset](https://github.com/filipsPL/tox21_dataset), [DeepTox](https://www.bioinf.jku.at/research/DeepTox/)

## 2. Therapeutic Data Commons (TDC) — ADMET Benchmark Group

- **공식 사이트.** [tdcommons.ai](https://tdcommons.ai/) · [ADMET group](https://tdcommons.ai/benchmark/admet_group/overview/) · [GitHub mims-harvard/TDC](https://github.com/mims-harvard/TDC)
- **Scope.** 22개 ADMET task (Absorption/Distribution/Metabolism/Excretion/Toxicity).
  - Tox 계열: Tox21 (12 assays), ClinTox, hERG, AMES, DILI, LD50, Carcinogens.
  - 나머지: Caco-2, HIA, Pgp, BBB, Solubility, Clearance, Half-life 등.
- **Split.** 전 task 공통 **scaffold split**, 20% test hold-out → **벤치마크 비교 공정성 확보**.
- **왜 중요한가.** 논문 단일 모델의 성능 과장을 방지. 한 프레임워크로 22개 task 동시에 평가해야 누적 리더보드에 오름.

### TDC Leaderboard 상위 모델 계열

| 모델 | 대표 Repo | 특징 |
|---|---|---|
| **ChemProp (D-MPNN)** | [chemprop/chemprop](https://github.com/chemprop/chemprop) | Directed MPNN, **ADMET 다수 task SOTA 근접**. v2.0에서 PyG 기반으로 재작성. `pip install chemprop`. |
| **DeepPurpose** | [kexinhuang12345/DeepPurpose](https://github.com/kexinhuang12345/DeepPurpose) | DTI·ADMET 통합 프레임워크, 사전학습 모델 9종 제공 |
| **MolFormer** | [IBM/molformer](https://github.com/IBM/molformer) | SMILES language model (1.1B 분자 사전학습), ZINC+PubChem. Linear attention + rotary emb. |
| **Uni-Mol** | DP-Tech | 3D conformer 기반 transformer. 단 SMILES-only TDC 설정에선 ChemProp과 비슷. |
| **GROVER** | Tencent | 그래프 사전학습, self-supervised. |
| **Attentive FP** | — | attention-based GNN, 해석성 좋음. |

## 3. 모델 계열 선택 가이드

| 상황 | 추천 모델 |
|---|---|
| **처음 baseline 만들고 싶다** | ChemProp (D-MPNN) — pip 한 줄, 튜닝 쉬움 |
| **대규모 사전학습 모델 전이 학습** | MolFormer, Uni-Mol |
| **멀티 task + 해석성** | Attentive FP + TDC |
| **ADMET 다수 task 한 번에** | DeepPurpose, ChemProp (multi-task mode) |

## 4. 체크리스트 (재현 순서)

1. `pip install PyTDC chemprop` — 기본 스택.
2. TDC ADMET group으로 **DILI + hERG + Tox21** 3개 task → ChemProp baseline 런.
3. MolFormer pretrained → frozen encoder + linear probe 비교.
4. 지표: ROC-AUC (classification), MAE (regression), **leaderboard submission format** 준수.

## 5. ASO / CNS 도메인과의 연결

- 직무 키워드 "Transformer, GNN 기반 연구/개발 경험" → **MolFormer(Transformer) + ChemProp(GNN) 둘 다 체득 필요**.
- "서열/조성 정보 기반 DL 모델" → SMILES는 화학의 "서열", ECFP/graph는 "조성". 같은 방법론을 ASO(nucleotide sequence + 화학 modification)로 옮기면 자연스럽게 도메인 전이.

## Sources
- [ChemProp (JCIM 2024)](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01250)
- [TDC (arxiv 2102.09548)](https://arxiv.org/pdf/2102.09548)
- [MolFormer (Nature MI 2022)](https://www.nature.com/articles/s42256-022-00580-7)
- [TDC Leaderboard](https://tdcommons.ai/benchmark/overview/)
- [Tox21 Reproducible Leaderboard (arxiv 2025)](https://arxiv.org/html/2511.14744v1)
