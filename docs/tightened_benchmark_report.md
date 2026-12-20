# Tightened 96-Language Symmetric Benchmark Report

> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\Box$)**  
> **SHA-256 Reproducibility Digest:** `e5ab1e4cee0906ad98d35252460944bf95a81b47349929f982280a13d4a2daf2`

## 1. Pipeline Architecture (Sweetbrier Master DAG)

```mermaid
flowchart TD
    Data["96-Language Symmetric CLDF Cohort<br/>6 Turkic | 6 Mongolic | 6 Tungusic | 5 Japonic | 1 Korean + 7 World Sprachbunds"]
    Mat["Matrices & Calibrated PMI-LexStat<br/>Grambank (99-195/195) | ASJP-40 Unbiased LDND | List-Shrinkage PMI-LexStat (tau=1% Null)"]
    Abl["4 Feature-Ablation DFB-CV Regimes + Node-Cluster Bootstrap (B=500)<br/>Zero Node & Zero Family Overlap | Steppe-Mongolic & Ryukyuan Sensitivity"]
    NN["42-Language Eurasian NeighborNet<br/>Grammar (eurasian42_grammar.nex) vs. LexStat Cognates (eurasian42_lexstat.nex)"]
    Data --> Mat --> Abl
    Mat --> NN
```

## 2. Expanded Symmetric Cohort Coverage & Sanity Checks

- **Cohort Size:** `96` unique Glottocodes (`+4` Mongolic, `+4` Tungusic, `+4` Ryukyuan Japonic over the 84-language benchmark).
- **Grambank Coverage:** `99–195` attested features per language.
- **ASJP Core-40 Coverage:** `20–40` concepts per language.
- **Calibrated PMI-LexStat Null Ceiling ($\le 1\%$ quantile, `resolution=1.5`):** $\tau = 0.515$; Global Unrelated Null $\text{LDND}_{\text{asjp40}} = 0.9957$, $\text{SCR} = 2.21\%$.

## 3. Expanded Global Kinship Atlas (96 Languages)

| Benchmark Group | Pairs | $\text{Sim}_{\text{gram}}$ | $\text{Sim}_{\text{asjp40}}$ | $\text{API}$ | `SCR_asjp40` | $Z_{\text{corr}}$ | Mean Geo (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Unrelated Null** | 2885 | `0.663` | `+0.004` | `+0.659` | `2.21%` | `+0.22` | 8298 |
| **All Confirmed Genetic Families** | 323 | `0.768` | `+0.144` | `+0.624` | `15.59%` | `+0.97` | 2250 |
| **Genetic: Turkic** | 15 | `0.878` | `+0.278` | `+0.601` | `41.67%` | `+1.67` | 2810 |
| **Genetic: Mongolic (All 6)** | 15 | `0.865` | `+0.260` | `+0.605` | `31.01%` | `+1.74` | 2526 |
| **Genetic: Tungusic (All 6)** | 15 | `0.865` | `+0.337` | `+0.529` | `34.68%` | `+1.69` | 1716 |
| **Genetic: Japonic (All 5)** | 10 | `0.909` | `+0.401` | `+0.508` | `41.12%` | `+1.83` | 794 |
| **Genetic: Uralic** | 21 | `0.821` | `+0.155` | `+0.666` | `13.10%` | `+1.05` | 1489 |
| **Genetic: Dravidian** | 3 | `0.844` | `+0.499` | `+0.345` | `59.17%` | `+2.27` | 383 |
| **SB: Volga-Kama** | 9 | `0.811` | `-0.007` | `+0.818` | `4.72%` | `+0.31` | 668 |
| **SB: MSEA** | 53 | `0.808` | `+0.014` | `+0.794` | `5.55%` | `+0.30` | 1226 |
| **SB: South Asia** | 36 | `0.716` | `+0.035` | `+0.681` | `5.38%` | `+0.29` | 1505 |
| **SB: Ethiopia (Cross-Fam)** | 13 | `0.709` | `+0.030` | `+0.678` | `3.66%` | `+0.37` | 445 |
| **Micro-Altaic Cross-Family (All)** | 108 | `0.833` | `+0.034` | `+0.799` | `3.31%` | `+0.41` | 3787 |
| **Turkic <-> Mongolic (All 6x6)** | 36 | `0.842` | `+0.027` | `+0.815` | `3.31%` | `+0.38` | 3756 |
| **Turkic <-> Steppe-Mongolic** | 24 | `0.857` | `+0.020` | `+0.837` | `2.42%` | `+0.36` | 3464 |
| **Mongolic <-> Tungusic (All 6x6)** | 36 | `0.825` | `+0.063` | `+0.762` | `5.86%` | `+0.57` | 3043 |
| **Steppe-Mongolic <-> Tungusic** | 24 | `0.842` | `+0.070` | `+0.772` | `7.17%` | `+0.58` | 2905 |
| **Turkic <-> Tungusic (All 6x6)** | 36 | `0.832` | `+0.013` | `+0.820` | `0.77%` | `+0.29` | 4563 |
| **Transeurasian (Core <-> Kor/Jap)** | 108 | `0.808` | `-0.008` | `+0.816` | `2.62%` | `+0.14` | 4232 |
| **Korean <-> Japonic (All 5)** | 5 | `0.867` | `-0.022` | `+0.889` | `5.03%` | `+0.11` | 1224 |
| **Korean <-> Mainland Japanese** | 1 | `0.831` | `+0.005` | `+0.826` | `7.50%` | `+0.48` | 686 |
| **Korean <-> Ryukyuan (4)** | 4 | `0.876` | `-0.028` | `+0.904` | `4.41%` | `+0.01` | 1358 |

## 4. Feature-Ablation DFB-CV & Standardized Logistic Coefficients

| Ablation Regime (Strict 7-Fold Disjoint-Node & Family-Block CV) | Macro-F1 | Macro-AUROC | Sprachbund Recall | Genetic Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Ablation A: Grammar-Only (6)** | `0.460` | `0.651` | `0.398` | `0.633` |
| **Ablation B: Lexicon-Only (3)** | `0.595` | `0.781` | `0.409` | `0.742` |
| **Ablation C: Core 8-Feat** | `0.520` | `0.743` | `0.479` | `0.723` |
| **Ablation D: Full 10-Feat (+LexStat)** | `0.514` | `0.741` | `0.471` | `0.730` |

### Standardized Feature Weights (Ablation D: Full 10-Feature Model)

| Feature | $\beta_{\text{Unrelated}}$ | $\beta_{\text{Sprachbund}}$ | $\beta_{\text{Genetic}}$ |
| :--- | :---: | :---: | :---: |
| `Sim_gram` | `-0.693` | `+0.044` | `+0.649` |
| `Sim_asjp40` | `-1.060` | `-0.036` | `+1.096` |
| `API` | `+0.242` | `+0.073` | `-0.315` |
| `Sub_WO` | `-0.186` | `-0.083` | `+0.269` |
| `Sub_Bound` | `+0.097` | `+0.569` | `-0.666` |
| `Sub_Flex` | `-0.287` | `-0.540` | `+0.828` |
| `Sub_Gen` | `+0.379` | `+0.441` | `-0.820` |
| `Sub_Locus` | `-0.194` | `-0.286` | `+0.481` |
| `SCR_asjp40` | `-0.157` | `-0.008` | `+0.165` |
| `Z_corr_asjp40` | `-0.131` | `-0.212` | `+0.343` |

## 5. Tightened Node-Cluster Bootstrap Posteriors ($B = 500$, 95% CIs)

| Held-Out Target (96-Language Cohort) | Pairs | 8-Feat `P(SB)` [95% CI] | 10-Feat `P(SB)` [95% CI] | 10-Feat `P(Genetic)` [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Target: Micro-Altaic (All, n=108)** | 108 | `0.408` [0.324, 0.663] | `0.419` [0.306, 0.675] | `0.494` [0.231, 0.604] |
| **Target: Turkic <-> Mongolic (n=36)** | 36 | `0.390` [0.271, 0.689] | `0.403` [0.278, 0.729] | `0.509` [0.158, 0.656] |
| **Target: Turkic <-> Steppe-Mongolic (n=24)** | 24 | `0.458` [0.286, 0.775] | `0.475` [0.290, 0.785] | `0.429` [0.099, 0.660] |
| **Target: Mongolic <-> Tungusic (n=36)** | 36 | `0.279` [0.159, 0.575] | `0.279` [0.146, 0.575] | `0.685` [0.352, 0.830] |
| **Target: Steppe-Mongolic <-> Tungusic (n=24)** | 24 | `0.297` [0.141, 0.577] | `0.302` [0.141, 0.599] | `0.674` [0.366, 0.846] |
| **Target: Turkic <-> Tungusic (n=36)** | 36 | `0.555` [0.442, 0.804] | `0.576` [0.416, 0.822] | `0.286` [0.059, 0.434] |
| **Target: Transeurasian (Core-KJ, n=108)** | 108 | `0.568` [0.423, 0.755] | `0.590` [0.436, 0.774] | `0.176` [0.035, 0.300] |
| **Target: Korean <-> Japonic (n=5)** | 5 | `0.588` [0.335, 0.868] | `0.605` [0.357, 0.878] | `0.241` [0.013, 0.507] |
| **Target: Korean <-> Mainland Japanese (n=1)** | 1 | `0.314` [0.132, 0.698] | `0.260` [0.095, 0.663] | `0.678` [0.239, 0.886] |
| **Target: Korean <-> Ryukyuan (n=4)** | 4 | `0.656` [0.426, 0.892] | `0.691` [0.467, 0.907] | `0.131` [0.005, 0.318] |
| **Cross-Branch: Balkan IE (n=13)** | 13 | `0.447` [0.115, 0.724] | `0.480` [0.145, 0.734] | `0.431` [0.140, 0.826] |
| **Cross-Branch: Non-Balkan IE (n=156)** | 156 | `0.457` [0.286, 0.526] | `0.433` [0.264, 0.501] | `0.405` [0.309, 0.633] |

### Internal Genetic Clade Sanity Checks (Full Model vs. Unseen Fold-1 DFB-CV)

| Confirmed Genetic Clade | Pairs | Full Model `P(Genetic)` | Unseen Fold-1 `P(Genetic)` | Full `P(SB)` | Unseen Fold-1 `P(SB)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Within-Turkic** | 15 | `0.977` | `0.989` | `0.022` | `0.011` |
| **Within-Mongolic** | 15 | `0.999` | `1.000` | `0.001` | `0.000` |
| **Within-Tungusic** | 15 | `0.999` | `0.999` | `0.001` | `0.001` |
| **Within-Japonic** | 10 | `1.000` | `1.000` | `0.000` | `0.000` |

## 6. Expanded 42-Language Eurasian NeighborNet

| 42-Language Matrix | $L_2$ Fit (%) | Non-Trivial Split Weight | Non-Tree Box Ratio ($\rho_{\text{retic}}$) | SplitsTree NEXUS |
| :--- | :---: | :---: | :---: | :--- |
| **42-Lang Eurasian Grammar (D_gram)** | `99.18%` | `0.603` | `43.20%` | [`eurasian42_grammar.nex`](../results/eurasian42_grammar.nex) |
| **42-Lang Eurasian ASJP-40 LexStat (D_lexstat)** | `99.98%` | `2.254` | `23.60%` | [`eurasian42_lexstat.nex`](../results/eurasian42_lexstat.nex) |

## 7. Visual Diagnostics

![Tightened Benchmark Diagnostics](../figures/tightened_benchmark_diagnostics.png)
