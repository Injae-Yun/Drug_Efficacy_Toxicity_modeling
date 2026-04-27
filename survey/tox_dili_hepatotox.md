# DILI / Hepatotoxicity Prediction

Drug-Induced Liver Injury(DILI)는 **임상 3상 이후 약물 철수의 최대 원인** 중 하나. 그래서 전처리 단계에서 가장 많이 조사되는 단일 독성 엔드포인트.

## 1. 데이터 레이어

### 1.1 구조 기반 (SMILES + label)

| 데이터셋 | 설명 | 출처 |
|---|---|---|
| **DILIrank** | FDA 승인 약물 ~1,000개에 대해 "Most/Less/No/Ambiguous DILI concern" 레이블 | FDA NCTR |
| **DILI (TDC)** | 475 compound binary DILI | [TDC Tox](https://tdcommons.ai/single_pred_tasks/tox/) |
| **LiverTox** | 임상 DILI 리포트 텍스트 DB | NIH NIDDK |

### 1.2 전사체/오믹스 기반

| 데이터셋 | 설명 |
|---|---|
| **Open TG-GATEs** | 170개 compound × rat/human hepatocyte × 다중 시점/용량의 마이크로어레이 프로파일 (20,123 arrays) |
| **DrugMatrix** | Iconix/NIEHS, 600+ compound × rat 조직 전사체 |
| **LINCS L1000 hepatocyte** | L1000 중 간세포 라인(HEPG2 등) 서브셋 |
| **CMap (Connectivity Map)** | 초기 전사체 시그니처 DB, 후속인 L1000에 흡수 |

## 2. 모델 접근

### 2.1 QSAR/QSTR (Quantitative Structure-Toxicity Relationship)

- **OvA-QSTR** (JCIM 2023) — One-vs-All multi-task binary classification.
- Ensemble ML+DL (Frontiers Pharmacol 2024) — Random Forest, XGBoost, CNN, GCN 스태킹.
- **DeepDILI** — ADME 피쳐 + graph, binary DILI.

### 2.2 구조 + 전사체 하이브리드

- [ScienceDirect 2024 "ML for hepatotoxicity using structure + targeted transcriptomics"](https://www.sciencedirect.com/science/article/abs/pii/S2468111324000033) — 소규모 타겟 transcriptomics(몇백 유전자)만으로도 구조 단독보다 성능 개선.
- **TG-GATEs 기반 62% sens / 92% spec** 의 blind validation 보고 (오래된 reference, 현재는 더 개선된 수치 많음).

### 2.3 최신 — 대규모 인간 toxicogenomics

- [Nature Communications 2025 "Large-scale human toxicogenomics resource for DILI prediction"](https://www.nature.com/articles/s41467-025-65690-3) — 새 공개 DB 발표. 인간 in vitro 전사체 + DL.

## 3. 핵심 피쳐 (문헌 합의)

- **Nuclear receptor activation** (PXR, CAR, AhR) — 대사 유도 경로
- **Mitochondrial dysfunction** 지표
- **Reactive metabolite formation** (구조 alert — 친전자성 그룹)
- **Bile acid transport inhibition** (BSEP, MRP 등)

## 4. ASO 적용성 — 왜 이 섹션이 공고와 직결되는가

- ASO 독성의 최대 걸림돌 역시 **hepatotoxicity** (gapmer ASO → 간세포에서 RNase H1 의존성 pre-mRNA 무차별 분해).
- [Burel et al., Nucleic Acid Ther 2013 (PMC3760025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3760025/) — ASO 서열 + 수식 패턴으로 hepatotox 예측 (dinucleotide feature + Random Forest, 80% accuracy).
- [bioRxiv 2025.10.29](https://www.biorxiv.org/content/10.1101/2025.10.29.685292v1) — RNase H 매개 ASO 효능 모델링. on-target efficacy ↔ off-target hepatotox이 서로 교환되는 axis.

→ **같은 "서열 + 화학수식 → 간독성" 프레임을 소분자 QSAR에서 ASO로 바로 옮길 수 있음.** 공고 핵심.

## 5. 체크리스트

- [ ] TDC DILI task로 ChemProp baseline
- [ ] Open TG-GATEs 샘플 다운로드 (1-2 compound × rat, 수 GB)
- [ ] Nature Comm 2025 논문의 in vitro 데이터 확보 가능성 확인
- [ ] Burel 2013 dinucleotide feature 방법론 재현 (ASO aso_applied.md 에서 연결)

## Sources
- [Open TG-GATEs (PubMed 25313160)](https://pubmed.ncbi.nlm.nih.gov/25313160/)
- [Open TG-GATEs download](https://dbarchive.biosciencedbc.jp/en/open-tggates/download.html)
- [Ensemble DILI prediction (Frontiers Pharmacol 2024)](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2024.1441587/full)
- [OvA-QSTR (JCIM 2023)](https://pubs.acs.org/doi/10.1021/acs.jcim.3c00687)
- [Burel et al., Oligonucleotide hepatotoxicity 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3760025/)
- [Human toxicogenomics DILI (Nat Comm 2025)](https://www.nature.com/articles/s41467-025-65690-3)
