# Bloodlines vs. Alliances: Testing the Altaic Hypothesis Against Seven Confirmed World *Sprachbunds*

A reproducible computational historical linguistics benchmark evaluating the **Altaic** and **Transeurasian** macrofamily hypotheses as a **reticulate kinship (*Sprachbund*) network** versus **vertical genetic descent (*Stammbaum*)** across **96 languages** using open Cross-Linguistic Data Format (**CLDF**) gold standards: **Grambank v1.0**, **ASJP Core-40**, and **NorthEuraLex 0.9**.

---

## Key Empirical Findings

1. **The "Mari Calibration" Gauge (Known *Sprachbund* Benchmark):**
   - Hill Mari (`mrj`) is genetically Uralic, yet across 195 Grambank structural features it aligns slightly closer to its Volga-Kama Turkic *Sprachbund* neighbors Chuvash and Tatar ($\text{Sim}_{\text{gram}} = 0.874$, Partial Mantel $r = +0.8548$, $q_{\text{FDR}} = 0.030$) than to West Uralic (`fin`/`ekk`/`sme`, $0.860$), while retaining its Uralic core lexicon and showing positive peripheral cultural Loan Excess ($\text{LEI} = +0.020$).
2. **Balkan Proof of *Sprachbund* Dynamics:**
   - Across 84 languages, **Balkan Cross-Branch IE** gains a $+0.088$ grammatical boost over Non-Balkan Cross-Branch IE ($p = 0.0010$) with **zero** core lexical boost ($\Delta \text{Sim}_{\text{asjp40}} = -0.002$, $p = 0.8252$).
3. **Tightened 96-Language Symmetric Cohort ($6 \times 6 \times 6$ Micro-Altaic + 5 Japonic + 1 Korean):**
   - Using strict **7-Fold Disjoint-Node & Family-Block Cross-Validation (DFB-CV)** (zero shared languages and zero shared genetic families between train and test), **family-pair-balanced sample weights**, and **$B = 500$ node-cluster block bootstraps**:
     - **Within-Clade Sanity Checks (`Unseen Fold-1`):** Within-Turkic (`0.989`), Within-Mongolic (`1.000`), Within-Tungusic (`0.999`), and Within-Japonic (`1.000`) all classify overwhelmingly as `Genetic`.
     - **Korean ↔ Japonic ($n=5$) & Transeurasian ($n=108$):** Pure *Sprachbund* (`Korean <-> Japonic`: $\text{Sim}_{\text{gram}} = 0.867$, $\text{Sim}_{\text{asjp40}} = -0.022$, `P(Sprachbund) = 0.605 [0.357, 0.878]`; `Transeurasian`: $\text{Sim}_{\text{gram}} = 0.808$, $\text{Sim}_{\text{asjp40}} = -0.008$, `P(Sprachbund) = 0.590 [0.436, 0.774]` vs. `P(Genetic) = 0.176`).
     - **Turkic ↔ Tungusic ($n=36$):** Pure *Sprachbund* ($\text{Sim}_{\text{gram}} = 0.832$, $\text{Sim}_{\text{asjp40}} = +0.013$, `SCR = 0.77%` vs. `2.21%` Global Null; `P(Sprachbund) = 0.576 [0.416, 0.822]`).
     - **Mongolic ↔ Tungusic ($n=36$):** Elevated Steppe-Manchurian core lexical/cognate signal ($\text{Sim}_{\text{asjp40}} = +0.063$, `+0.070` for Steppe-Mongolic; `SCR = 5.86%` / `7.17%`), classifying at `P(Genetic) = 0.685 [0.352, 0.830]` vs. `P(Sprachbund) = 0.279`.
4. **42-Language NeighborNet Split Decomposition:**
   - **Eurasian Grammar (`D_gram`):** $L_2\text{ Fit} = 99.18\%$, **Non-Tree Box Reticulation $\rho_{\text{retic}} = 43.20\%$**.
   - **ASJP-40 PMI-LexStat Cognates (`D_lexstat`):** $L_2\text{ Fit} = 99.98\%$, **Box Reticulation $\rho_{\text{retic}} = 23.60\%$** (`15.83%` on NorthEuraLex Core-107 vs. `45.75%` Grammar), snapping Turkic, Mongolic, Tungusic, Japonic, Korean, Uralic, and Dravidian into distinct radial petals.

| Group (96-Lang Cohort) | Pairs | $\text{Sim}_{\text{gram}}$ | $\text{Sim}_{\text{asjp40}}$ | `SCR_asjp40` | $Z_{\text{corr}}$ | `P(SB)` [95% Node-CI] | `P(Gen)` [95% Node-CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Unrelated Null** | 2,885 | `0.663` | `+0.004` | `2.21%` | `+0.22` | — | — |
| **Confirmed Genetic (Pooled)** | 323 | `0.768` | `+0.144` | `15.59%` | `+0.97` | — | — |
| **Turkic ↔ Tungusic** | 36 | `0.832` | `+0.013` | `0.77%` | `+0.29` | **`0.576`** `[0.416, 0.822]` | `0.286` `[0.059, 0.434]` |
| **Turkic ↔ Steppe-Mongolic** | 24 | `0.857` | `+0.020` | `2.42%` | `+0.36` | `0.475` `[0.290, 0.785]` | `0.429` `[0.099, 0.660]` |
| **Mongolic ↔ Tungusic** | 36 | `0.825` | `+0.063` | `5.86%` | `+0.57` | `0.279` `[0.146, 0.575]` | **`0.685`** `[0.352, 0.830]` |
| **Transeurasian (Core ↔ KJ)** | 108 | `0.808` | `-0.008` | `2.62%` | `+0.14` | **`0.590`** `[0.436, 0.774]` | `0.176` `[0.035, 0.300]` |
| **Korean ↔ Japonic** | 5 | `0.867` | `-0.022` | `5.03%` | `+0.11` | **`0.605`** `[0.357, 0.878]` | `0.241` `[0.013, 0.507]` |

---

## Visual Overview

![Tightened 96-Language Benchmark Diagnostics](figures/tightened_benchmark_diagnostics.png)

![Global 7-Sprachbund Benchmark](figures/global_sprachbund_benchmark.png)

---

## Pipeline Architecture

```mermaid
flowchart TD
    CLDF["Open CLDF Datasets (Auto-Cached on Demand)<br/>Grambank v1.0 | ASJP Core-40 | NorthEuraLex 0.9"]
    S1["Stage 1: scripts/run_altaic_kinship.py<br/>34-Lang Eurasian Mari Calibration & Partial Mantel FDR"]
    S2["Stage 2: scripts/run_sprachbund_benchmark.py<br/>84-Lang 7-Sprachbund Atlas & LOGO-CV Classifier"]
    S3["Stage 3: scripts/run_reviewer_upgrades.py<br/>DFB-CV, PMI-LexStat Cognates, 34-Lang NeighborNet"]
    S4["Stage 4: scripts/run_tightened_benchmark.py<br/>96-Lang Symmetric Cohort, 4 Ablations, 42-Lang NeighborNet"]
    Ver["tests/test_reproducibility.py<br/>SHA-256 Attestation, NEXUS & NeighborNet Invariants"]
    CLDF --> S1 --> S2 --> S3 --> S4 --> Ver
```

---

## Quickstart & Reproduction

```bash
git clone https://github.com/VivienSweetbrier/altaic-kinship-benchmark.git
cd altaic-kinship-benchmark
pip install -r requirements.txt

# 1. Fast integrity & algorithmic check against committed results (< 5s, offline)
python run_all.py --verify-only

# 2. Reproduce the flagship 96-language tightened benchmark (~80s; auto-caches CLDF CSVs)
python run_all.py --stage 4

# 3. Reproduce all 4 stages end-to-end (~5 min)
python run_all.py --stage all
```

### Repository Layout

- [`run_all.py`](run_all.py) — Unified CLI runner (`--verify-only`, `--stage {1,2,3,4,all}`).
- [`scripts/`](scripts/) — Self-contained, deterministic Python pipelines for each empirical stage.
- [`results/`](results/) — SHA-256-attested JSON results ledgers and **SplitsTree4/6 `.nex` files** (`eurasian_grammar.nex`, `eurasian_lexstat.nex`, `eurasian42_grammar.nex`, `eurasian42_lexstat.nex`).
- [`figures/`](figures/) — 300 DPI publication-ready figures.
- [`docs/`](docs/) — Detailed stage-by-stage technical reports and statistical tables.
- [`tests/test_reproducibility.py`](tests/test_reproducibility.py) — Automated integrity, SHA-256, NEXUS, PNG, and algorithmic invariant test suite.

### Opening the Networks in SplitsTree

Any `.nex` file in [`results/`](results/) (such as [`results/eurasian42_grammar.nex`](results/eurasian42_grammar.nex) or [`results/eurasian42_lexstat.nex`](results/eurasian42_lexstat.nex)) contains complete `TAXA`, `DISTANCES`, and weighted `SPLITS` (`CYCLE`) blocks compatible with **SplitsTree4 / SplitsTree6**.

---

## Manuscript (ACL / SIGTYP LaTeX)

A submission-ready, double-blind **ACL / SIGTYP** 2-column LaTeX manuscript lives in [`docs/latex/`](docs/latex/):

- [`docs/latex/paper.tex`](docs/latex/paper.tex) — Complete manuscript (`[review]` anonymous mode by default; toggle to `[final]` for camera-ready) with Limitations, Ethics Statement, and Appendices A–C.
- [`docs/latex/references.bib`](docs/latex/references.bib) — Peer-reviewed BibTeX bibliography.
- [`docs/latex/acl.sty`](docs/latex/acl.sty) & [`docs/latex/acl_natbib.bst`](docs/latex/acl_natbib.bst) — Official `acl-org/acl-style-files` style files.
- [`docs/latex/README.md`](docs/latex/README.md) — **Overleaf** upload (`make overleaf-zip`) and local `make pdf` build instructions.
- [`docs/latex/verify_latex.py`](docs/latex/verify_latex.py) — Offline verifier checking syntax, citations, cross-references, figures, double-blind anonymity, and exact numeric agreement with `results/*.json`.

---

## Upstream Data & Methodological Citations

- **NorthEuraLex 0.9:** Dellert, J., Daneyko, T., Münch, A., et al. (2020). NorthEuraLex: A wide-coverage lexical database of Northern Eurasia. *Scientific Data*, 7, 297.
- **Grambank v1.0:** Skirgård, H., Haynie, H. J., Blasi, D. E., et al. (2023). Grambank reveals the importance of genealogical constraints on linguistic diversity and highlights the impact of language loss. *Science Advances*, 9(16), eadg6175.
- **ASJP:** Wichmann, S., Holman, E. W., & Brown, C. H. (eds.) (2022). *The ASJP Database* (CLDF via `lexibank/asjp`).
- **LexStat / PMI Cognate Detection:** List, J.-M. (2012). LexStat: Automatic detection of cognates in multilingual wordlists. *EACL 2012*; Jäger, G. (2013). Phylogenetic inference from word lists using weighted alignment with empirically determined weights. *Language Dynamics and Change*, 3(2), 245–291.
- **NeighborNet & Q-Residuals:** Bryant, D., & Moulton, V. (2004). Neighbor-Net: An agglomerative method for the construction of phylogenetic networks. *Molecular Biology and Evolution*, 21(2), 255–265; Dress, A. W. M., & Huson, D. H. (2004). Constructing splits graphs. *IEEE/ACM TCBB*, 1(3), 109–115; Gray, R. D., Bryant, D., & Greenhill, S. J. (2010). On the shape and fabric of human history. *Philosophical Transactions of the Royal Society B*, 365(1559), 3923–3933.

## Citation

If you use this benchmark, see [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@software{altaic_kinship_benchmark_2026,
  title   = {Bloodlines vs. Alliances: Testing the Altaic and Transeurasian Hypotheses Against Seven Confirmed World Sprachbunds},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/VivienSweetbrier/altaic-kinship-benchmark},
  license = {MIT}
}
```
