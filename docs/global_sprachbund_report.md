# Global Computational Benchmark: Altaic & Transeurasian vs. Seven Confirmed World *Sprachbunds*

> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\Box$)**  
> **SHA-256 Reproducibility Digest:** `c17b85dc2cdbfe692e3e18adeb117684fcb202a785568deb91b3b28599882061`  
> **Instruments:** Grambank v1.0 (195 structural features) + ASJP Core-40 (unbiased synonym-matched LDND) + NorthEuraLex 0.9 (1,016-concept Eurasian Zoom-In)

## 1. Pipeline Architecture (Sweetbrier Master DAG)

```mermaid
flowchart TD
    Data["Open CLDF Gold Standards<br/>Grambank (195 features) + ASJP Core-40 + NorthEuraLex (1,016 concepts)"]
    Cohort["84-Language Global Cohort<br/>7 Confirmed Sprachbunds + Genetic Families + Global Null<br/>Strictly Held Out: Micro-Altaic (10) & Transeurasian (2)"]
    N1["Node 1 Correct-Path Firewall<br/>Exact Glottocode Deduplication | Canonical ASJP-40 Doculects<br/>Zero Geographic Leakage in Classifier"]
    Bench["Four Comparative Analyses<br/>1. Global Kinship Atlas + Buneman delta<br/>2. Zero-Circularity LOGO-CV Classifier (Logistic + GaussianNB)<br/>3. 1,000-Perm Significance + BH-FDR<br/>4. NorthEuraLex Core-107 vs. Periph-909 LEI Zoom-In"]
    Out["Publication Artifacts (Node 2 Reversible)<br/>global_sprachbund_results.json | global_sprachbund_benchmark.png | global_sprachbund_report.md"]
    Data --> Cohort --> N1 --> Bench --> Out
```

## 2. Cohort Coverage & Sanity Verification

- **Languages:** `84` unique Glottocodes spanning 7 confirmed *Sprachbunds*, Micro-Altaic (`10`), Transeurasian (`2`), and Allopatric Genetic/SAE controls (`14`).
- **Grambank Coverage:** `99–195` attested features per language (minimum pairwise overlap: `70` features).
- **ASJP Core-40 Coverage:** `20–40` of 40 `*`-starred Swadesh core concepts per language (`0` form fallbacks).

- **Unbiased LDND Sanity Check:** Global Cross-Continental Unrelated Null achieves $\text{LDND}_{\text{asjp40}} = 0.9957$ ($\text{Sim}_{\text{asjp40}} = +0.0043 \pm 0.0221$), confirming zero synonym-multiplicity bias.

## 3. Analysis 1 — Unified Global Kinship Atlas

| Benchmark Group | Pairs | $\text{Sim}_{\text{gram}}$ (SD) | $\text{Sim}_{\text{asjp40}}$ (SD) | $\text{API}$ | Gram $Z$ vs Null | Mean Geo (km) | $\delta_{\text{gram}}$ | $\delta_{\text{asjp40}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Unrelated Null** | 2164 | 0.652 (0.060) | +0.004 (0.022) | +0.648 | +0.00 | 8450 | — | — |
| **All Confirmed Genetic Families** | 285 | 0.754 (0.072) | +0.120 (0.148) | +0.634 | +1.69 | 2325 | 0.405 | 0.361 |
| **Genetic: Turkic** | 15 | 0.878 (0.034) | +0.279 (0.158) | +0.600 | +3.76 | 2810 | — | — |
| **Genetic: Uralic** | 21 | 0.821 (0.046) | +0.155 (0.109) | +0.666 | +2.81 | 1489 | — | — |
| **Genetic: IE Within-Branch** | 21 | 0.786 (0.067) | +0.423 (0.158) | +0.363 | +2.24 | 1212 | — | — |
| **Genetic: IE Cross-Branch (Non-Balkan)** | 156 | 0.719 (0.044) | +0.056 (0.038) | +0.662 | +1.11 | 3246 | — | — |
| **Genetic: Dravidian** | 3 | 0.844 (0.001) | +0.496 (0.098) | +0.348 | +3.20 | 383 | — | — |
| **Genetic: Mayan** | 3 | 0.771 (0.029) | +0.180 (0.062) | +0.591 | +1.98 | 853 | — | — |
| **SB: Volga-Kama (Uralic <-> Turkic)** | 9 | 0.811 (0.048) | -0.005 (0.024) | +0.815 | +2.65 | 668 | 0.394 | 0.174 |
| **SB: Balkan (Turkish <-> Balkan IE)** | 6 | 0.651 (0.036) | +0.023 (0.029) | +0.628 | -0.01 | 1025 | 0.174 | 0.396 |
| **Balkan Cross-Branch IE** | 13 | 0.806 (0.038) | +0.054 (0.037) | +0.752 | +2.57 | 311 | — | — |
| **SB: South Asia (IA/Drav/Munda/Bsk)** | 36 | 0.716 (0.041) | +0.034 (0.028) | +0.682 | +1.07 | 1505 | 0.391 | 0.234 |
| **SB: MSEA (ST/AA/TK/HM)** | 53 | 0.808 (0.086) | +0.014 (0.032) | +0.794 | +2.60 | 1226 | 0.415 | 0.425 |
| **SB: Mesoamerica (5 Families)** | 38 | 0.692 (0.052) | +0.012 (0.030) | +0.681 | +0.68 | 632 | 0.424 | 0.410 |
| **SB: Ethiopia (AA/Omotic/Gumuz)** | 13 | 0.709 (0.059) | +0.029 (0.031) | +0.680 | +0.94 | 445 | 0.468 | 0.482 |
| **Ethiopia Cross-Branch (Sem <-> Cush)** | 8 | 0.729 (0.027) | +0.034 (0.022) | +0.695 | +1.28 | 321 | — | — |
| **SB: Caucasus (4 Families)** | 28 | 0.693 (0.041) | +0.001 (0.020) | +0.692 | +0.68 | 290 | 0.451 | 0.475 |
| **SB: SAE (hun/eus <-> Core SAE)** | 15 | 0.655 (0.042) | +0.009 (0.023) | +0.646 | +0.05 | 1221 | 0.285 | 0.319 |
| **Micro-Altaic Cross-Family (All)** | 28 | 0.839 (0.026) | +0.018 (0.030) | +0.821 | +3.12 | 3422 | 0.442 | 0.237 |
| **Micro-Altaic: Turkic <-> Mongolic** | 12 | 0.855 (0.020) | +0.005 (0.031) | +0.851 | +3.38 | 2851 | — | — |
| **Micro-Altaic: Mongolic <-> Tungusic** | 4 | 0.822 (0.028) | +0.059 (0.018) | +0.763 | +2.83 | 3402 | — | — |
| **Micro-Altaic: Turkic <-> Tungusic** | 12 | 0.829 (0.023) | +0.018 (0.021) | +0.811 | +2.95 | 4001 | — | — |
| **Transeurasian (Core <-> kor/jpn)** | 20 | 0.775 (0.025) | +0.003 (0.016) | +0.771 | +2.04 | 4956 | 0.419 | 0.286 |
| **Korean <-> Japanese** | 1 | 0.831 (0.000) | +0.019 (0.000) | +0.812 | +2.97 | 686 | — | — |

### Grambank 5-Subsystem Breakdown Across Benchmark Groups

| Benchmark Group | `Word_Order` | `Boundness` | `Flexivity` | `Gender_NounClass` | `Locus_of_Marking` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Unrelated Null** | 0.570 | 0.622 | 0.713 | 0.744 | 0.638 |
| **All Confirmed Genetic Families** | 0.718 | 0.766 | 0.748 | 0.770 | 0.775 |
| **Genetic: Turkic** | 0.908 | 0.905 | 0.958 | 0.976 | 0.964 |
| **Genetic: Uralic** | 0.721 | 0.859 | 0.928 | 1.000 | 0.881 |
| **Genetic: IE Within-Branch** | 0.857 | 0.810 | 0.775 | 0.848 | 0.849 |
| **Genetic: IE Cross-Branch (Non-Balkan)** | 0.649 | 0.733 | 0.664 | 0.682 | 0.725 |
| **Genetic: Dravidian** | 0.879 | 0.873 | 0.928 | 0.952 | 0.922 |
| **Genetic: Mayan** | 0.767 | 0.774 | 0.870 | 1.000 | 0.704 |
| **SB: Volga-Kama (Uralic <-> Turkic)** | 0.697 | 0.823 | 0.956 | 1.000 | 0.932 |
| **SB: Balkan (Turkish <-> Balkan IE)** | 0.413 | 0.689 | 0.559 | 0.500 | 0.642 |
| **Balkan Cross-Branch IE** | 0.812 | 0.800 | 0.771 | 0.830 | 0.826 |
| **SB: South Asia (IA/Drav/Munda/Bsk)** | 0.780 | 0.712 | 0.695 | 0.744 | 0.732 |
| **SB: MSEA (ST/AA/TK/HM)** | 0.815 | 0.858 | 0.922 | 0.930 | 0.932 |
| **SB: Mesoamerica (5 Families)** | 0.704 | 0.692 | 0.751 | 0.876 | 0.703 |
| **SB: Ethiopia (AA/Omotic/Gumuz)** | 0.732 | 0.682 | 0.718 | 0.714 | 0.702 |
| **Ethiopia Cross-Branch (Sem <-> Cush)** | 0.845 | 0.689 | 0.734 | 0.661 | 0.677 |
| **SB: Caucasus (4 Families)** | 0.662 | 0.679 | 0.689 | 0.767 | 0.661 |
| **SB: SAE (hun/eus <-> Core SAE)** | 0.469 | 0.635 | 0.624 | 0.596 | 0.572 |
| **Micro-Altaic Cross-Family (All)** | 0.928 | 0.839 | 0.929 | 0.990 | 0.897 |
| **Micro-Altaic: Turkic <-> Mongolic** | 0.953 | 0.850 | 0.930 | 0.988 | 0.908 |
| **Micro-Altaic: Mongolic <-> Tungusic** | 0.944 | 0.792 | 0.906 | 1.000 | 0.841 |
| **Micro-Altaic: Turkic <-> Tungusic** | 0.897 | 0.844 | 0.935 | 0.988 | 0.905 |
| **Transeurasian (Core <-> kor/jpn)** | 0.898 | 0.808 | 0.881 | 0.886 | 0.827 |
| **Korean <-> Japanese** | 1.000 | 0.836 | 0.958 | 0.786 | 0.844 |

## 4. Analysis 2 — Zero-Circularity Kinship Classifier (LOGO-CV $\to$ Held-Out Altaic)

Trained strictly on linguistic features (no geography!) using `Class 0` (Global Unrelated Null), `Class 1` (Strict Cross-Family Confirmed *Sprachbunds*), and `Class 2` (Confirmed Within-Family Genetic Clades). All **Micro-Altaic**, **Transeurasian**, **Balkan Cross-Branch IE**, and **Ethiopian Cross-Branch** pairs were strictly held out.

- **7-Fold Group-Stratified Cross-Validation (Logistic):** Macro-F1 = `0.557`, One-vs-Rest Macro-AUROC = `0.821`.
- **7-Fold Group-Stratified Cross-Validation (GaussianNB):** Macro-F1 = `0.515`, One-vs-Rest Macro-AUROC = `0.771`.

| Cohort (LOGO Held-Out or Strictly Unseen Target) | Pairs | Logistic `[P(Unr), P(SB), P(Gen)]` | GaussianNB `[P(Unr), P(SB), P(Gen)]` | Modal Class (Logistic) |
| :--- | :---: | :---: | :---: | :---: |
| **LOGO-HeldOut SB: VolgaKama** | 9 | `[0.192, 0.704, 0.104]` | `[0.003, 0.812, 0.185]` | **Sprachbund** (100%) |
| **LOGO-HeldOut SB: Balkan** | 6 | `[0.322, 0.203, 0.474]` | `[0.955, 0.033, 0.012]` | **Genetic** (67%) |
| **LOGO-HeldOut SB: SouthAsia** | 36 | `[0.205, 0.369, 0.427]` | `[0.293, 0.426, 0.280]` | **Genetic** (50%) |
| **LOGO-HeldOut SB: MSEA** | 53 | `[0.187, 0.397, 0.416]` | `[0.116, 0.091, 0.793]` | **Sprachbund** (42%) |
| **LOGO-HeldOut SB: Mesoamerica** | 38 | `[0.445, 0.404, 0.150]` | `[0.517, 0.363, 0.121]` | **Unrelated** (47%) |
| **LOGO-HeldOut SB: Ethiopia** | 13 | `[0.299, 0.356, 0.345]` | `[0.491, 0.357, 0.152]` | **Sprachbund** (38%) |
| **LOGO-HeldOut SB: Caucasus** | 28 | `[0.483, 0.399, 0.118]` | `[0.593, 0.333, 0.074]` | **Unrelated** (61%) |
| **LOGO-HeldOut SB: SAE** | 15 | `[0.587, 0.205, 0.207]` | `[0.879, 0.091, 0.031]` | **Unrelated** (67%) |
| **Target: Micro-Altaic (All)** | 28 | `[0.066, 0.722, 0.212]` | `[0.000, 0.846, 0.154]` | **Sprachbund** (86%) |
| **Target: Turkic <-> Mongolic** | 12 | `[0.072, 0.771, 0.157]` | `[0.000, 0.848, 0.152]` | **Sprachbund** (92%) |
| **Target: Mongolic <-> Tungusic** | 4 | `[0.032, 0.523, 0.445]` | `[0.000, 0.690, 0.310]` | **Sprachbund** (50%) |
| **Target: Turkic <-> Tungusic** | 12 | `[0.071, 0.740, 0.189]` | `[0.000, 0.895, 0.105]` | **Sprachbund** (92%) |
| **Target: Transeurasian (Core-KJ)** | 20 | `[0.156, 0.738, 0.106]` | `[0.006, 0.865, 0.129]` | **Sprachbund** (100%) |
| **Target: Korean <-> Japanese** | 1 | `[0.063, 0.667, 0.270]` | `[0.000, 0.889, 0.111]` | **Sprachbund** (100%) |
| **Cross-Branch: Balkan IE** | 13 | `[0.055, 0.378, 0.567]` | `[0.020, 0.587, 0.394]` | **Genetic** (62%) |
| **Cross-Branch: Non-Balkan IE** | 156 | `[0.124, 0.270, 0.607]` | `[0.250, 0.348, 0.402]` | **Genetic** (71%) |
| **Cross-Branch: Ethiopia Sem-Cush** | 8 | `[0.196, 0.404, 0.400]` | `[0.298, 0.544, 0.159]` | **Sprachbund** (50%) |

## 5. Analysis 3 — Permutation Tests Against Global Cross-Family Baseline (1,000 Permutations, BH-FDR)

| Benchmark Group vs. Global Unrelated Null | $\Delta \text{Sim}_{\text{gram}}$ | Gram $q_{\text{FDR}}$ | $\Delta \text{Sim}_{\text{asjp40}}$ | Lex $q_{\text{FDR}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **SB: Volga-Kama** | +0.159 | `0.0012` | -0.009 | `0.3197` |
| **SB: Balkan (Turkish <-> Balkan IE)** | -0.001 | `0.9690` | +0.019 | `0.0799` |
| **SB: South Asia** | +0.064 | `0.0012` | +0.030 | `0.0033` |
| **SB: MSEA** | +0.156 | `0.0012` | +0.010 | `0.0050` |
| **SB: Mesoamerica** | +0.041 | `0.0012` | +0.007 | `0.0779` |
| **SB: Ethiopia (Cross-Fam)** | +0.057 | `0.0012` | +0.024 | `0.0033` |
| **SB: Caucasus** | +0.041 | `0.0012` | -0.003 | `0.4562` |
| **SB: SAE** | +0.003 | `0.9158` | +0.005 | `0.4562` |
| **Micro-Altaic Cross-Family** | +0.187 | `0.0012` | +0.014 | `0.0033` |
| **Transeurasian (Core <-> kor/jpn)** | +0.123 | `0.0012` | -0.001 | `0.7962` |

**Balkan Cross-Branch IE vs. Non-Balkan Cross-Branch IE Boost:** Balkan IE pairs show $\Delta \text{Sim}_{\text{gram}} = +0.088$ ($p = 0.0010$) and $\Delta \text{Sim}_{\text{asjp40}} = -0.002$ ($p = 0.8252$) over non-Balkan IE cross-branch controls.

## 6. Analysis 4 — High-Resolution NorthEuraLex Eurasian Zoom-In (Loan Excess $\text{LEI}$)

| Eurasian Group (NorthEuraLex 1,016 Concepts) | Pairs | $\text{Sim}_{\text{core}}$ (107) | $\text{Sim}_{\text{periph}}$ (909) | Loan Excess $\text{LEI}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Genetic: Turkic (Within)** | 15 | +0.226 | +0.125 | -0.101 |
| **Genetic: Finnic (Within)** | 1 | +0.407 | +0.188 | -0.219 |
| **Genetic: Dravidian (Within)** | 6 | +0.159 | +0.104 | -0.055 |
| **Sprachbund: Volga-Kama (Cross-Fam)** | 9 | +0.012 | +0.029 | +0.016 |
| **Sprachbund: South Asia (Cross-Fam)** | 14 | +0.028 | +0.025 | -0.003 |
| **Sprachbund: Caucasus (Cross-Fam)** | 15 | +0.004 | +0.008 | +0.004 |
| **Sprachbund: Balkan (tur <-> Balkan IE)** | 5 | +0.012 | +0.022 | +0.009 |
| **Sprachbund: Balkan (Cross-Branch IE)** | 10 | +0.086 | +0.076 | -0.010 |
| **Sprachbund: SAE (hun/eus <-> Core SAE)** | 12 | +0.009 | +0.019 | +0.010 |
| **Contested: Micro-Altaic (Cross-Fam)** | 28 | +0.015 | +0.021 | +0.005 |
| **Contested: Transeurasian (Core <-> kor/jpn)** | 20 | +0.002 | +0.001 | -0.001 |

## 7. Visual Synthesis

![Global Sprachbund Benchmark](../figures/global_sprachbund_benchmark.png)

## 8. Publication Roadmap for Computational Linguistics (`probabilistic_structural`)

1. **Target Venues:**
   - **SIGTYP Workshop (@ ACL / EACL / EMNLP):** Ideal first peer-reviewed short/long paper (*Typology-Lexicon Discrepancy & Zero-Circularity Sprachbund Classification*).
   - ***Journal of Language Evolution* (OUP)** or ***Language Dynamics and Change* (Brill):** Full journal article framing *Sprachbund* vs. *Stammbaum* as a testable two-stratum classification problem.
   - ***Diachronica*:** Bridging computational typology with classic Altaic/Transeurasian philology.
2. **Three Reviewer-Proofing Upgrades Before Submission:**
   - **Phylogenetic Non-Independence Control:** Pairwise observations $(i,j)$ share nodes. Upgrade pair-level logistic classification to mixed-effects / dyadic block-bootstrap CIs or graph-node cross-validation (holding out entire language *families*, not just regions).
   - **Automated Cognate Identification (LexStat / Infomap via `lingpy`):** Replace pure surface LDND with sound-correspondence-aware cognate clustering to distinguish deep inherited sound correspondences from early borrowings.
   - **Bayesian Split-Network / Admixture Modeling:** Pair Buneman $\delta$-scores with NeighborNet splits graphs (`SplitsTree` / `scikit-bio`) and Bayesian phylogenetic admixture models.
