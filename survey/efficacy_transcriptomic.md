# Transcriptomic-based Efficacy / Response Prediction

**핵심 아이디어.** 약물 투여 후 **세포의 유전자 발현 변화 프로파일** 이 그 약의 표현형·기전·효능을 요약한다. 이 프로파일을 AI로 예측하거나, 이 프로파일로부터 효능/반응/부작용을 역예측한다.

공고의 "DNA/RNA/Protein 발현량(세포/장기별)의 변화 기반 효능·독성 예측" 에 **가장 직접 대응** 하는 접근.

## 1. 공개 자원

### 1.1 LINCS L1000 / CMap

- **Scale.** 1M+ 프로파일, 30,000+ perturbation (화합물 + shRNA/ORF), 수십 세포주.
- **구조.** 978 **landmark genes** 만 직접 측정, 나머지 ~11,000 유전자는 상관 기반 inference.
- **접근.** [clue.io](https://clue.io) 포털, signatureSearch Bioconductor, Python `cmapPy`.
- **중요 전처리.** z-score 변환, level-5 signature (replicate-collapsed).

### 1.2 GDSC / CCLE / CTRPv2 — 암세포주 반응 DB

- **GDSC** (Sanger): 1,000+ 암세포주 × 수백 약물 × IC50/AUC. 세포주 genomics/transcriptomics 동봉.
- **CCLE** (Broad): 1,800 세포주 × multi-omics (DNA/RNA/protein/metabolomics).
- **CTRPv2**: 약물 sensitivity 스크리닝, 860 compound.

### 1.3 TG-GATEs / DrugMatrix

→ [tox_dili_hepatotox.md](tox_dili_hepatotox.md) 참조. 독성 쪽 강함.

## 2. 모델 계열

### 2.1 "분자 → 전사체 변화" 생성·예측

| 모델 | 접근 | 참고 |
|---|---|---|
| **DeepCE** | SMILES + 세포 line → L1000 Δexpression 예측 | Pham et al. 2021 |
| **MultiDCP** | multi-task, novel cell model generalization | Pham et al. 2022 |
| **MiTCP** | 분자 graph + 유전자 co-expression → 전사체 변화 | [BiB 2025](https://academic.oup.com/bib/article/26/1/bbaf006/7974855) |
| **chemCPA** | CPA(compositional perturbation autoencoder) 확장 | Hetzel et al. NeurIPS 2022 |

### 2.2 "전사체 → IC50/반응" 예측

| 모델 | 접근 | 참고 |
|---|---|---|
| **DeepCCDS** | cancer driver signal + 반응 | [Adv Sci 2025](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/advs.202416958) |
| **DIPK** | gene-gene relation integration, SOTA on GDSC/CCLE | [BiB 2024](https://academic.oup.com/bib/article/25/3/bbae153/7642699) |
| **Precily** | pathway activity feature, bulk + single-cell 모두 | Chakraborty et al. |
| **WRFEN-XGBoost** | feature selection + ensemble | [BMC Bioinfo 2020](https://link.springer.com/article/10.1186/s12859-020-03949-w) |

### 2.3 전이/도메인적응

- [Bioinformatics 2024 Supplement](https://academic.oup.com/bioinformatics/article/40/Supplement_1/i130/7700850) — LINCS L1000 사전학습 → 소형 데이터셋 fine-tuning. 일관된 성능 향상.
- L1000 → RNA-seq 변환 DL: [BMC Bioinfo 2022](https://link.springer.com/article/10.1186/s12859-022-04895-5) — 저해상도 L1000을 RNA-seq처럼 재구성.

### 2.4 Phenotype multiplex

- [PLoS Comp Biol "Dose-dependent multiplex phenotype"](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010367) — AD drug repurposing에 적용. 사용자가 관심있는 neuroscience와 연결 (소바젠 CNS pipeline).

## 3. 파이프라인 템플릿

```
[화합물 SMILES]
        ↓ ChemProp / MolFormer encoder
[분자 임베딩]
        ↓ + cell-line 오믹스 임베딩
[통합 피쳐]
        ↓ multi-task head
    ├── Δexpression 예측 (L1000)
    ├── IC50 / AUC (GDSC)
    └── toxicity binary (DILI, Tox21)
```

이 템플릿이 **공고 이상적 아키텍처** 에 가깝다. 공고는 "sequence/composition → efficacy + toxicity" 이지만 뼈대는 동일.

## 4. 로컬 구현 현실

- **L1000 전체** = 수백 GB. 현실적으로 **level-5 signature subset** (수십 GB) 으로 시작.
- **GDSC 다운로드** = ~수 GB, 파이썬에서 바로 파싱 가능.
- **연산량**: L1000 전체 사전학습은 단일 RTX 5060 Ti 로는 하루~며칠. Fine-tuning은 수 시간.

## 5. ASO 적용성

- ASO는 mRNA 억제를 목표로 하므로 **정의상 "transcriptomic-targeting drug"**. 효능 지표가 곧 타깃 유전자 knockdown % → L1000/RNA-seq 데이터와 완벽히 매치.
- 소바젠 파이프라인(SVG105는 mTOR pathway)도 "타깃 유전자 발현 억제 → downstream pathway 변화" 로 이해 가능.
- → **ASO efficacy 예측 = "ASO 서열 → 타깃 mRNA Δexpression + off-target Δexpression 프로파일 예측"** 으로 재정의 가능.

## Sources
- [MiTCP (BiB 2025)](https://academic.oup.com/bib/article/26/1/bbaf006/7974855)
- [DeepCCDS (Adv Sci 2025)](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/advs.202416958)
- [DIPK (BiB 2024)](https://academic.oup.com/bib/article/25/3/bbae153/7642699)
- [LINCS L1000 transfer (Bioinfo 2024)](https://academic.oup.com/bioinformatics/article/40/Supplement_1/i130/7700850)
- [L1000→RNA-seq (BMC Bioinfo 2022)](https://link.springer.com/article/10.1186/s12859-022-04895-5)
- [WRFEN-XGBoost (BMC Bioinfo 2020)](https://link.springer.com/article/10.1186/s12859-020-03949-w)
- [Gene expression based drug sensitivity (Nat Comm 2022)](https://www.nature.com/articles/s41467-022-33291-z)
