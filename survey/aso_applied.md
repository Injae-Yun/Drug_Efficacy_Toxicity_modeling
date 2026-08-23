# ASO / siRNA 도메인 — 실무 직접 응용

대상 문제는 ASO(Antisense Oligonucleotide) 후보의 효능·독성 예측이다. ASO·siRNA 특화 모델은 소분자 SOTA 대비 **데이터 빈약·벤치마크 미성숙** 이 특징. 따라서 소분자에서 검증된 방법론을 이식하는 접근이 지배적.

## 1. ASO Efficacy — 대표 모델

### 1.1 ASOptimizer

- **Repo.** [Spidercores/ASOptimizer](https://github.com/Spidercores/ASOptimizer) · Web: https://asoptimizer.s-core.ai/
- **아키텍처.** EGT (Edge-augmented Graph Transformer) — ASO의 **원자/결합 수준 분자 그래프** 에 transformer.
- **출력.** RNA knockdown 효율 점수 + chemical modification 최적화.
- **데이터.** IDO1 유전자 기반 large in-vitro screen (초기), 이후 chemical diversity 확장 ([NAR 2025](https://academic.oup.com/nar/article/53/W1/W39/8133625)).
- **한계.** 학습 데이터가 한두 타깃(IDO1, BCL2 등)에 치우쳐 있어 일반화 미검증.

### 1.2 eSkip-Finder

- **Web.** https://eskip-finder.org
- **용도.** Exon-skipping ASO (DMD 등 근이영양증 타깃). Splice-switching mechanism.
- **모델.** Gradient Boosting + 서열 피쳐.

### 1.3 ASOG (ASO Generator)

- **논문.** [CSBJ 2025](https://www.csbj.org/article/S2001-0370(25)00383-6/fulltext)
- **아키텍처.** Generative. 타깃 mRNA 영역 입력 → 후보 ASO 서열 생성.

### 1.4 Benchmarking LLMs for ASO efficacy

- [bioRxiv 2026.02.17](https://www.biorxiv.org/content/10.64898/2026.02.17.706455v1.abstract) — LLM으로 ASO 효능 예측 벤치마크. RNA-FM/Nucleotide Transformer 비교.

## 2. siRNA Efficacy — 참고 가치 높음

siRNA는 ASO와 메커니즘 다르지만 (RISC-mediated cleavage vs RNase H), **"서열 + 화학수식 → knockdown %"** 학습 프레임은 동일.

| 모델 | 아키텍처 | 참고 |
|---|---|---|
| **siRNADiscovery** | GNN, 서열 + 경험규칙 피쳐 | [BiB 2024](https://academic.oup.com/bib/article/25/6/bbae563/7877280) |
| **siDPT** | Transformer + cross-attention (siRNA ↔ mRNA), preference-pair debiasing | [arxiv 2509.15664](https://arxiv.org/pdf/2509.15664) |
| **DeepSipred** | 서열 + thermodynamic + 전문 피쳐 | ACM BIC 2024 |
| **RNAiSpline** | KAN + CNN + Transformer, self-supervised PT | bioRxiv 2026.02.14 |
| **DeepSilencer** | Transformer-CNN hybrid, multi-task | 2024 |

고전 시작점: Huesken dataset (2,431 siRNA, mammalian 37C, McGill 2005), Reynolds rules.

## 3. ASO Toxicity — 서열 기반

### 3.1 Burel et al. 2013 (landmark)

- [PMC3760025](https://pmc.ncbi.nlm.nih.gov/articles/PMC3760025/)
- **방법.** Dinucleotide composition (16 features) + Random Forest → hepatotoxic potential.
- **성능.** 80% accuracy, ~1,500 gapmer ASO 데이터.
- **핵심 발견.** 특정 dinucleotide 패턴(예: CpG 변형 포함) 이 간독성과 강한 상관.

### 3.2 현대적 재해석

- [bioRxiv 2025.10.29 "Accurately modelling RNase H-mediated ASO efficacy"](https://www.biorxiv.org/content/10.1101/2025.10.29.685292v1) — RNase H1 기질 특성 모델링. **on-target 효능의 서열 결정자 = off-target 간독성의 위험 인자** 와 강한 상관.
- → 효능↑ ↔ 독성↑ **trade-off axis** 가 모델 출력에 drawn out 되어야 함.

### 3.3 In vitro 3D 간 마이크로조직

- [InSphero 2023-24 블로그](https://insphero.com/antisense-oligonucleotides-dili/) — 3D liver spheroid 기반 ASO DILI 스크리닝. 실험 raw data로는 훌륭한 소스이지만 공개는 제한적.

### 3.4 Off-target prediction

- **Oligowalk / RNAplfold** — 열역학 off-target pairing score.
- **OligoHeatmap**, **QIAGEN GeneGlobe ASO Tool** — commercial/semi-public.
- **Bowtie/BLAST mismatch-based** 전사체 스캔.

## 4. 실무 파이프라인 (가설)

```
[ASO 서열 (DNA/RNA 알파벳) + 수식 패턴 (LNA/MOE/PS 위치)]
            ↓
   (A) Nucleotide Transformer / RNA-FM encoder  → 서열 임베딩
   (B) Modification pattern embedding            → 화학 수식 임베딩
            ↓
     Combined ASO 표현 (서열 + 조성)
            ↓
    [타깃 pre-mRNA 영역 서열] ← cross-attention (siDPT 스타일)
            ↓
         Multi-task heads
    ├── Knockdown efficacy (회귀)
    ├── Hepatotoxicity (분류/regression)
    ├── Off-target score
    └── (선택) L1000 Δexpression profile
```

## 5. 공개 ASO 데이터 현실

- 단일 공개 대규모 ASO-screening 데이터셋은 없음. 주로 각 논문 supplementary.
- ASOptimizer training set (IDO1 중심), Burel set (~1,500 gapmer), Stanley et al. 데이터 등을 **메타 수집** 해야 함.
- 기업 in-house 데이터가 있다면 그것이 가장 큰 자산이며, 실무의 핵심이 된다.

## Sources
- [ASOptimizer (Mol Ther NA 2024)](https://www.cell.com/molecular-therapy-family/nucleic-acids/fulltext/S2162-2531(24)00073-8)
- [ASOptimizer (NAR 2025)](https://academic.oup.com/nar/article/53/W1/W39/8133625)
- [ASOptimizer GitHub](https://github.com/Spidercores/ASOptimizer)
- [ASOG (CSBJ 2025)](https://www.csbj.org/article/S2001-0370(25)00383-6/fulltext)
- [Integrating ML into ASO design (MDPI Genes 2025)](https://www.mdpi.com/2073-4425/16/2/185)
- [AI-driven ASO for neuromuscular disorders (MDPI Genes 2025)](https://www.mdpi.com/2073-4425/16/12/1468)
- [siRNADiscovery (BiB 2024)](https://academic.oup.com/bib/article/25/6/bbae563/7877280)
- [siDPT (arxiv 2509.15664)](https://arxiv.org/pdf/2509.15664)
- [Burel et al. ASO hepatotox 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3760025/)
- [RNase H ASO modeling (bioRxiv 2025)](https://www.biorxiv.org/content/10.1101/2025.10.29.685292v1)
- [ASO preclinical safety review (Nucleic Acid Ther 2022)](https://www.liebertpub.com/doi/10.1089/nat.2022.0061)
