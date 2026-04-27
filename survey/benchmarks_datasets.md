# Benchmarks & Datasets — Quick Reference

각 task별로 "일단 깔고 돌려보기 가능한" 공개 데이터 정리. 대부분 TDC / Zenodo / 논문 supplementary 로 확보 가능.

## 1. 소분자 ADMET / Tox

| 데이터셋 | 규모 | 접근 | Task |
|---|---|---|---|
| **Tox21** | 7,831 cmp × 12 assay | TDC, DeepChem | Binary classification |
| **ClinTox** | 1,478 cmp | TDC | FDA 승인/철수 |
| **hERG** | ~10k | TDC | 심장 독성 회귀 |
| **DILI (TDC)** | 475 | TDC | Binary |
| **DILIrank (FDA)** | ~1,000 | FDA 웹 | 4-class |
| **AMES** | 7,255 | TDC | 돌연변이성 |
| **LD50** | ~7,500 | TDC | 회귀 (쥐 경구 LD50) |
| **Carcinogens** | ~280 | TDC | Binary |
| **BBB-Martins** | 2,000 | TDC | 뇌혈관장벽 투과 (CNS용, 소바젠 관련) |

설치: `pip install PyTDC` → `from tdc.benchmark_group import admet_group` → 22 task 일괄 실행.

## 2. 전사체 / Perturbation

| 데이터셋 | 규모 | 접근 | 용도 |
|---|---|---|---|
| **LINCS L1000** | 1M+ 시그니처 | clue.io, `cmapPy` | Δexpression 예측 사전학습 |
| **LINCS level-5** | ~500k | signatureSearch Bioconductor | replicate-collapsed |
| **Open TG-GATEs** | 20k array × 170 cmp | dbarchive.biosciencedbc.jp | DILI 전사체 |
| **DrugMatrix** | 638 cmp × rat 조직 | NIH NIEHS | tox signature |
| **CMap (build 02)** | 7k signature | clue.io | legacy, L1000으로 흡수 |

## 3. 암세포주 반응

| 데이터셋 | 규모 | 접근 |
|---|---|---|
| **GDSC v2** | 1,000 cell × 300+ drug | [cancerrxgene.org](https://cancerrxgene.org) |
| **CCLE** | 1,800 cell multi-omics | depmap.org |
| **CTRPv2** | 860 cmp | Broad |
| **PRISM Repurposing** | 4k cmp × 500 cell | DepMap |

## 4. RNA 치료제 (ASO / siRNA)

| 데이터셋 | 내용 | 출처 |
|---|---|---|
| **Huesken siRNA** | 2,431 siRNA knockdown % | Huesken 2005 supp |
| **Reynolds siRNA** | 고전 설계 규칙 학습용 | Reynolds 2004 |
| **ASOptimizer training** | IDO1 기반 gapmer ASO | [github](https://github.com/Spidercores/ASOptimizer) data/ |
| **eSkip-Finder DB** | Exon-skipping ASO | eskip-finder.org |
| **Burel ASO hepatotox** | ~1,500 gapmer hepatotox | [PMC3760025](https://pmc.ncbi.nlm.nih.gov/articles/PMC3760025/) supp |

## 5. 단백질·RNA 서열 레퍼런스

| 데이터셋 | 내용 |
|---|---|
| **UniProt** | 단백질 서열 |
| **RefSeq / Ensembl** | mRNA 서열 |
| **GENCODE** | 사람/쥐 주석 |
| **Rfam** | RNA family + 2차 구조 |

## 6. ASO-specific 임상/전임상

| 자원 | 내용 |
|---|---|
| **ClinicalTrials.gov** | ASO 임상 메타데이터 |
| **FDA label** | nusinersen(Spinraza), inotersen, golodirsen 등 제품 라벨 |
| **LiverTox** | DILI 임상 케이스 |
| **SIDER** | 부작용 어휘 DB (소분자) |

## 7. 전체 다운로드 예상 볼륨

| 조합 | 크기 | 우선도 |
|---|---|---|
| TDC ADMET 전체 | ~1 GB | ⭐⭐⭐⭐⭐ (가장 먼저) |
| GDSC + CCLE expr | ~10 GB | ⭐⭐⭐⭐ |
| LINCS level-5 | ~30 GB | ⭐⭐⭐ |
| Open TG-GATEs 전체 | ~100 GB (너무 큼, 서브셋만) | ⭐⭐ |
| Huesken + Burel + ASOptimizer | <100 MB | ⭐⭐⭐⭐ |

→ **로컬 SSD 200 GB 여유 있으면 충분**.
