# Empirical Test of the Altaic Hypothesis as a Reticulate Kinship & Sprachbund System

> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\Box$)**  
> **SHA-256 Reproducibility Digest:** `37fdbaa67601552ed39491497928c895b9f656a845a90fa880484be38c01a4fb`  
> **Data Sources:** NorthEuraLex (`lexibank/northeuralex`, Dellert et al. 2020) & Grambank (`grambank/grambank`, Skirgård et al. 2023)

## 1. Data Provenance & Open CLDF Standards

To ensure cross-linguistic comparability and full reproducibility without corpus-tagging artifacts, [`run_altaic_kinship.py`](../scripts/run_altaic_kinship.py) executes the entire 4-Ring Kinship & *Sprachbund* evaluation directly against two peer-reviewed Cross-Linguistic Data Format (CLDF) gold standards—**NorthEuraLex 0.9** (Dellert et al. 2020) and **Grambank v1.0** (Skirgård et al. 2023)—cached under `data/raw/altaic_cldf/`.

## 2. Pipeline Architecture (Mermaid.js Master DAG)

```mermaid
flowchart TD
    Data["Real CLDF Cache (data/raw/altaic_cldf/)<br/>NorthEuraLex (1,016 IPA Concepts) + Grambank (195 Features)"]
    Cohort["34-Language 4-Ring Eurasian Cohort<br/>Ring 1: Micro-Altaic (10) | Ring 2: Transeurasian (2)<br/>Ring 3: Steppe/Siberian In-Laws (10) | Ring 4: Controls (12)"]
    N1["Node 1 Correct-Path Gate<br/>Exact ID/Glottocode Whitelisting<br/>Synonym-Matched Unbiased LDND Denominator"]
    Strata["Four Independent Distance Matrices<br/>D_gram (Grambank) | LDND_core (Core-107)<br/>LDND_periph (Periph-909) | D_phon + VH NMI | D_geo"]
    Tests["Falsifiable Statistical Suite<br/>1. Mari Calibration Gauge (API & LEI)<br/>2. Buneman Four-Point delta-Reticulation<br/>3. Partial Mantel + 1,000 Permutations (BH-FDR)<br/>4. Grambank Feature Pillar Audit"]
    Out["Verified Outputs (Node 2 Reversible)<br/>altaic_kinship_results.json | altaic_kinship_network.png | altaic_kinship_report.md"]
    Data --> Cohort --> N1 --> Strata --> Tests --> Out
```

## 3. Cohort & Grambank Feature Coverage

All **34 cohort languages** resolved cleanly in both NorthEuraLex (`107` Core Swadesh/Leipzig-Jakarta concepts; `909` Peripheral/Cultural concepts) and Grambank (**153 to 195** non-`?` features attested per language; minimum pairwise feature overlap across all 561 language pairs was **133** features).

| ID | Language | Ring | Family | Grambank Attested (/195) | Vowel Harmony $\text{NMI}_{\text{VH}}$ |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `tur` | Turkish | `Ring1_MicroAltaic` | Turkic | 195 | 0.3062 |
| `uzn` | Uzbek | `Ring1_MicroAltaic` | Turkic | 193 | 0.0396 |
| `bak` | Bashkir | `Ring1_MicroAltaic` | Turkic | 161 | 0.3953 |
| `tat` | Tatar | `Ring1_MicroAltaic` | Turkic | 176 | 0.2255 |
| `sah` | Sakha | `Ring1_MicroAltaic` | Turkic | 190 | 0.4243 |
| `chv` | Chuvash | `Ring1_MicroAltaic` | Turkic | 193 | 0.2278 |
| `khk` | Khalkha | `Ring1_MicroAltaic` | Mongolic | 185 | 0.4151 |
| `xal` | Kalmyk | `Ring1_MicroAltaic` | Mongolic | 165 | 0.2888 |
| `evn` | Evenki | `Ring1_MicroAltaic` | Tungusic | 158 | 0.1523 |
| `gld` | Nanai | `Ring1_MicroAltaic` | Tungusic | 195 | 0.2371 |
| `kor` | Korean | `Ring2_Transeurasian` | Koreanic | 185 | 0.0375 |
| `jpn` | Japanese | `Ring2_Transeurasian` | Japonic | 193 | 0.0378 |
| `mrj` | Hill Mari | `Ring3_InLaws` | Uralic_Volga | 153 | 0.2589 |
| `kpv` | Komi-Zyrian | `Ring3_InLaws` | Uralic_Permic | 186 | 0.0274 |
| `mdf` | Moksha | `Ring3_InLaws` | Uralic_Mordvin | 195 | 0.0789 |
| `yrk` | Tundra Nenets | `Ring3_InLaws` | Uralic_Samoyed | 190 | 0.0455 |
| `nio` | Nganasan | `Ring3_InLaws` | Uralic_Samoyed | 194 | 0.0954 |
| `ykg` | N. Yukaghir | `Ring3_InLaws` | Yukaghir | 191 | 0.0990 |
| `ket` | Ket | `Ring3_InLaws` | Yeniseian | 183 | 0.0528 |
| `ckt` | Chukchi | `Ring3_InLaws` | Chukotko-Kamchatkan | 195 | 0.0616 |
| `niv` | Nivkh | `Ring3_InLaws` | Nivkh | 183 | 0.2388 |
| `ain` | Hokkaido Ainu | `Ring3_InLaws` | Ainu | 176 | 0.0489 |
| `fin` | Finnish | `Ring4_UralicOut` | Uralic_Finnic | 195 | 0.1314 |
| `ekk` | Estonian | `Ring4_UralicOut` | Uralic_Finnic | 195 | 0.0551 |
| `sme` | N. Sami | `Ring4_UralicOut` | Uralic_Saami | 167 | 0.0798 |
| `hun` | Hungarian | `Ring4_UralicOut` | Uralic_Hungarian | 189 | 0.2051 |
| `tam` | Tamil | `Ring4_SOV_Control` | Dravidian | 195 | 0.0484 |
| `kan` | Kannada | `Ring4_SOV_Control` | Dravidian | 191 | 0.0520 |
| `rus` | Russian | `Ring4_Outgroup` | Indo-European | 193 | 0.2685 |
| `eng` | English | `Ring4_Outgroup` | Indo-European | 195 | 0.2617 |
| `pes` | Western Farsi | `Ring4_Outgroup` | Indo-European | 183 | 0.0312 |
| `cmn` | Mandarin | `Ring4_Outgroup` | Sino-Tibetan | 195 | 0.2309 |
| `eus` | Basque | `Ring4_Outgroup` | Basque | 188 | 0.0355 |
| `kat` | Georgian | `Ring4_Outgroup` | Kartvelian | 191 | 0.0183 |

## 4. Test 1 — The "Mari Calibration" Gauge (Bloodline vs. Alliance Signature)

We measure four dimensions per pair group:

- **$\text{Sim}_{\text{gram}} = 1 - D_{\text{gram}}$:** Structural/typological alignment across 195 Grambank features.

- **$\text{Sim}_{\text{core}} = 1 - \text{LDND}_{\text{core}}$:** Consanguineal descent signal over ultra-stable Core-107 vocabulary ($\approx 0$ for unrelated languages).

- **$\text{Sim}_{\text{periph}} = 1 - \text{LDND}_{\text{periph}}$:** Cultural/areal lexical signal over the remaining 909 NorthEuraLex concepts.

- **Affinal Pull Index ($\text{API} = \text{Sim}_{\text{gram}} - \text{Sim}_{\text{core}}$):** How strongly structural grammar outruns core genetic vocabulary.

- **Loan Excess Index ($\text{LEI} = \text{Sim}_{\text{periph}} - \text{Sim}_{\text{core}}$):** Positive values indicate horizontal cultural/areal lexical diffusion exceeding core inheritance.

| Pair Group | Pairs | $\text{Sim}_{\text{gram}}$ | $\text{Sim}_{\text{core}}$ | $\text{Sim}_{\text{periph}}$ | $\text{API}$ | $\text{LEI}$ | $\text{Sim}_{\text{phon}}$ | Mean Geo (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Within-Turkic (Bloodline)** | 15 | 0.878 | 0.226 | 0.126 | +0.652 | -0.100 | 0.753 | 2751 |
| **Within-Mongolic (Bloodline)** | 1 | 0.912 | 0.375 | 0.290 | +0.538 | -0.084 | 0.823 | 4466 |
| **Within-Tungusic (Bloodline)** | 1 | 0.816 | 0.202 | 0.135 | +0.615 | -0.067 | 0.860 | 2577 |
| **Within-Uralic Core (Bloodline)** | 21 | 0.798 | 0.067 | 0.031 | +0.731 | -0.036 | 0.736 | 1702 |
| **Within-Indo-European (Bloodline)** | 3 | 0.687 | 0.027 | 0.017 | +0.659 | -0.011 | 0.630 | 3764 |
| **Mari <-> West Uralic (Bloodline)** | 3 | 0.860 | 0.081 | 0.025 | +0.779 | -0.056 | 0.711 | 1501 |
| **Mari <-> Chuvash/Tatar (Sprachbund)** | 2 | 0.874 | 0.035 | 0.054 | +0.839 | +0.020 | 0.755 | 190 |
| **Hungarian <-> Turkic (Steppe Contact)** | 3 | 0.743 | 0.033 | 0.016 | +0.711 | -0.016 | 0.746 | 1909 |
| **Sakha <-> Evenki/Yukaghir (Siberian Contact)** | 2 | 0.771 | 0.014 | 0.019 | +0.758 | +0.005 | 0.682 | 1322 |
| **Micro-Altaic Cross-Family (All)** | 28 | 0.839 | 0.013 | 0.021 | +0.826 | +0.008 | 0.719 | 3529 |
| **Micro-Altaic Neighbors (<2500 km)** | 10 | 0.834 | 0.012 | 0.020 | +0.822 | +0.008 | 0.699 | 1523 |
| **Micro-Altaic Distant (>=2500 km)** | 18 | 0.842 | 0.013 | 0.021 | +0.829 | +0.008 | 0.730 | 4644 |
| **Turkic <-> Mongolic** | 12 | 0.855 | 0.011 | 0.020 | +0.844 | +0.009 | 0.691 | 2832 |
| **Mongolic <-> Tungusic** | 4 | 0.822 | 0.022 | 0.017 | +0.800 | -0.005 | 0.689 | 3603 |
| **Turkic <-> Tungusic** | 12 | 0.829 | 0.012 | 0.022 | +0.817 | +0.010 | 0.756 | 4202 |
| **Korean <-> Japanese** | 1 | 0.831 | -0.021 | 0.015 | +0.851 | +0.036 | 0.842 | 686 |
| **Core Altaic <-> Korean/Japanese** | 20 | 0.775 | 0.003 | 0.002 | +0.772 | -0.001 | 0.674 | 4968 |
| **Core Altaic <-> Siberian In-Laws** | 60 | 0.717 | 0.004 | 0.007 | +0.713 | +0.003 | 0.675 | 3984 |
| **Core Altaic <-> Dravidian (SOV Control)** | 20 | 0.793 | -0.001 | 0.002 | +0.794 | +0.003 | 0.586 | 5400 |
| **Core Altaic <-> Basque (SOV Control)** | 10 | 0.698 | 0.005 | 0.009 | +0.692 | +0.003 | 0.715 | 5433 |
| **Core Altaic <-> External Outgroups** | 60 | 0.685 | 0.003 | 0.008 | +0.682 | +0.005 | 0.643 | 3967 |

### Key Landmark Pairs

| Pair | Relationship Type | $\text{Sim}_{\text{gram}}$ | $\text{Sim}_{\text{core}}$ | $\text{Sim}_{\text{periph}}$ | $\text{API}$ | $\text{LEI}$ | Geo (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fin-ekk` | Confirmed Uralic Bloodline | 0.892 | 0.410 | 0.194 | +0.482 | -0.216 | 195 |
| `tur-uzn` | Confirmed Turkic Bloodline | 0.886 | 0.371 | 0.196 | +0.515 | -0.175 | 2900 |
| `khk-xal` | Confirmed Mongolic Bloodline | 0.912 | 0.375 | 0.290 | +0.538 | -0.084 | 4466 |
| `evn-gld` | Confirmed Tungusic Bloodline | 0.816 | 0.202 | 0.135 | +0.615 | -0.067 | 2577 |
| `mrj-fin` | Mari <-> Finnish (Genetic Bloodline) | 0.876 | 0.086 | 0.021 | +0.789 | -0.065 | 1360 |
| `mrj-chv` | Mari <-> Chuvash (Known Sprachbund) | 0.875 | 0.048 | 0.070 | +0.827 | +0.022 | 107 |
| `mrj-tat` | Mari <-> Tatar (Known Sprachbund) | 0.873 | 0.022 | 0.039 | +0.852 | +0.017 | 274 |
| `sah-evn` | Sakha <-> Evenki (Siberian Contact) | 0.788 | 0.005 | 0.020 | +0.783 | +0.015 | 1269 |
| `tur-khk` | Turkish <-> Khalkha (Distant Turk-Mong) | 0.876 | 0.011 | 0.015 | +0.864 | +0.004 | 5711 |
| `khk-evn` | Khalkha <-> Evenki (Neighbor Mong-Tung) | 0.810 | 0.035 | 0.011 | +0.776 | -0.024 | 1939 |
| `tur-gld` | Turkish <-> Nanai (Distant Turk-Tung) | 0.805 | 0.014 | 0.006 | +0.791 | -0.008 | 7563 |
| `kor-jpn` | Korean <-> Japanese | 0.831 | -0.021 | 0.015 | +0.851 | +0.036 | 686 |
| `khk-kor` | Khalkha <-> Korean (Transeurasian) | 0.792 | 0.000 | 0.006 | +0.792 | +0.006 | 2127 |
| `tur-tam` | Turkish <-> Tamil (SOV Control) | 0.764 | -0.003 | 0.001 | +0.767 | +0.004 | 5570 |
| `eng-cmn` | English <-> Mandarin (Unrelated Outgroup) | 0.703 | 0.014 | -0.000 | +0.689 | -0.014 | 8048 |

### Grambank Subsystem Breakdown (Mean Similarity by Grammatical Pillar)

| Subsystem | Micro-Altaic Cross-Family | Transeurasian Wing | Mari–Turkic Sprachbund | Altaic–Dravidian SOV | External Outgroups |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Word_Order` | 0.928 | 0.898 | 0.857 | 0.881 | 0.574 |
| `Boundness` | 0.839 | 0.808 | 0.866 | 0.833 | 0.696 |
| `Flexivity` | 0.929 | 0.881 | 0.963 | 0.837 | 0.764 |
| `Gender_NounClass` | 0.990 | 0.886 | 1.000 | 0.814 | 0.898 |
| `Locus_of_Marking` | 0.897 | 0.827 | 0.955 | 0.885 | 0.712 |

## 5. Test 2 — Buneman Four-Point Reticulation ($\delta$-Score)

A true genetic *Stammbaum* yields $\delta = 0$; horizontal *Sprachbund* convergence produces box-like four-point violations ($\delta > 0$). Below are mean $\delta$-scores and 1,000-bootstrap 95% CIs on both $D_{\text{gram}}$ and $\text{LDND}_{\text{core}}$.

| Quartet Cohort | $N$ Quartets | $\delta_{\text{gram}}$ (95% CI) | $\delta_{\text{core}}$ (95% CI) |
| :--- | :---: | :---: | :---: |
| **Pure Genetic Clades** | 270 | 0.4604 [0.4263, 0.4912] | 0.3142 [0.2860, 0.3452] |
| **Volga-Kama Sprachbund** | 24 | 0.4615 [0.3358, 0.5867] | 0.4153 [0.2940, 0.5356] |
| **Micro-Altaic + Outgroup** | 96 | 0.4967 [0.4367, 0.5546] | 0.4437 [0.3861, 0.4929] |
| **Transeurasian + Outgroup** | 192 | 0.4364 [0.3964, 0.4795] | 0.4126 [0.3737, 0.4489] |
| **Siberian In-Law Web** | 70 | 0.3952 [0.3295, 0.4621] | 0.4693 [0.3906, 0.5408] |
| **Dravidian SOV Control** | 192 | 0.4736 [0.4308, 0.5151] | 0.4919 [0.4541, 0.5310] |

## 6. Test 3 — Partial Mantel & Monte Carlo Permutation Significance (1,000 Permutations, BH-FDR)

All membership contrast tests partial out both geographic distance $\log(1 + D_{\text{geo}})$ and within-family shared-bloodline indicators ($F_{\text{same}}$) so intra-family pairs cannot leak into the cross-family signal.

| Hypothesis Test | Mantel $r$ | Raw $p$ | BH-FDR $q$ | Significant ($q < 0.05$) |
| :--- | :---: | :---: | :---: | :---: |
| Global: r(D_gram, log D_geo) | +0.3189 | 0.0020 | 0.0040 | **YES** |
| Global: r(D_gram, LDND_core | log D_geo) | +0.3835 | 0.0010 | 0.0030 | **YES** |
| Global: r(D_gram, D_phon | log D_geo) | +0.0888 | 0.3487 | 0.3803 | **NO** |
| Global: r(LDND_periph, log D_geo | LDND_core) | +0.2348 | 0.0020 | 0.0040 | **YES** |
| Micro-Altaic vs Outgroups: Sim_gram | (log D_geo, SameFam) | +0.9137 | 0.0010 | 0.0030 | **YES** |
| Micro-Altaic vs Outgroups: Sim_core | (log D_geo, SameFam) | +0.3565 | 0.0060 | 0.0090 | **YES** |
| Micro-Altaic vs Outgroups: Sim_periph | (log D_geo, SameFam) | +0.4398 | 0.0030 | 0.0051 | **YES** |
| Transeurasian vs Outgroups: Sim_gram | (log D_geo, SameFam) | +0.7667 | 0.0010 | 0.0030 | **YES** |
| Transeurasian vs Outgroups: Sim_core | (log D_geo, SameFam) | -0.0500 | 0.7233 | 0.7233 | **NO** |
| Micro-Altaic vs Dravidian SOV: Sim_gram | (log D_geo, SameFam) | +0.5934 | 0.0190 | 0.0253 | **YES** |
| Micro-Altaic vs Dravidian SOV: Sim_core | (log D_geo, SameFam) | +0.5645 | 0.0010 | 0.0030 | **YES** |
| Mari-Turkic vs Mari-Outgroup: Sim_gram | (log D_geo) | +0.8548 | 0.0250 | 0.0300 | **YES** |

## 7. Test 4 — What Makes an "Altayman" Grammar? (Top Discriminating Grambank Features)

Top Grambank structural features separating **Ring 1+2 (Micro-Altaic + Transeurasian)** from **Indo-European/Sinitic Outgroups**, alongside their prevalence in **Hill Mari**, **Siberian In-Laws**, and **Dravidian**:

| Grambank ID | Feature | Ring 1+2 Mean | IE/Sinitic Mean | Hill Mari (`mrj`) | Siberian In-Laws | Dravidian (`tam`/`kan`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `GB074` | Are there prepositions? | 0.00 | 1.00 | 0 | 0.33 | 0.00 |
| `GB075` | Are there postpositions? | 1.00 | 0.00 | 1 | 1.00 | 1.00 |
| `GB115` | Is there a phonologically bound reciprocal marker on the verb? | 0.92 | 0.00 | ? | 1.00 | 0.00 |
| `GB046` | Is there an associative plural marker for nouns? | 0.89 | 0.00 | 0 | 0.67 | 0.00 |
| `GB519` | Can mood be marked by a non-inflecting word ("auxiliary particle")? | 0.18 | 1.00 | ? | 0.67 | 0.50 |
| `GB072` | Are there morphological cases for oblique non-pronominal NPs (i.e. not S/A/P)? | 1.00 | 0.25 | 1 | 1.00 | 1.00 |
| `GB132` | Is a pragmatically unmarked constituent order verb-medial for transitive clauses? | 0.00 | 0.75 | 1 | 0.00 | 0.00 |
| `GB138` | Can standard negation be marked clause-initially? | 0.00 | 0.75 | 1 | 0.00 | 0.00 |
| `GB150` | Is there clause chaining? | 1.00 | 0.25 | 1 | 0.50 | 1.00 |
| `GB155` | Are causatives formed by affixes or clitics on verbs? | 1.00 | 0.25 | 1 | 1.00 | 1.00 |
| `GB302` | Is there a phonologically free passive marker ("particle" or "auxiliary")? | 0.00 | 0.75 | 0 | 0.00 | 0.50 |
| `GB328` | Can the relative clause precede the noun? | 1.00 | 0.25 | 1 | 1.00 | 1.00 |
| `GB257` | Can polar interrogation be marked by intonation only? | 0.33 | 1.00 | ? | 0.67 | 0.00 |
| `GB327` | Can the relative clause follow the noun? | 0.08 | 0.75 | ? | 0.67 | 0.00 |
| `GB188` | Is there any productive augmentative marking on the noun (exclude marking by system of nominal classification only)? | 0.10 | 0.75 | 0 | 0.67 | 0.00 |

## 8. Visual Synthesis

![Altaic Kinship Network](../figures/altaic_kinship_network.png)

## 9. Empirical Verdict (`probabilistic_structural`)

1. **The Mari Calibration Proves Affinal Kinship Can Mimic Genetic Grammar:** Hill Mari shares structural grammar with its Turkic *Sprachbund* neighbors Chuvash/Tatar ($\text{Sim}_{\text{gram}} = 0.874$) vs. its genetic West Uralic sisters Finnish/Estonian/Sami ($\text{Sim}_{\text{gram}} = 0.860$), while its core lexicon retains its Uralic bloodline ($\text{Sim}_{\text{core}} = 0.081$ vs. $0.035$ with Turkic) and exhibits Loan Excess $\text{LEI} = +0.020$.

2. **Micro-Altaic Cross-Family Signal vs. Generic SOV Convergence:** Across Turkic–Mongolic–Tungusic, structural alignment ($\text{Sim}_{\text{gram}} = 0.839$) and core lexical similarity ($\text{Sim}_{\text{core}} = 0.013$) compare directly against the Dravidian SOV control ($\text{Sim}_{\text{gram}} = 0.793$, $\text{Sim}_{\text{core}} = -0.001$).

3. **Alliance Gradient (Geography & Peripheral Diffusion):** Adjacent Micro-Altaic pairs (<2,500 km) achieve $\text{Sim}_{\text{core}} = 0.012$ and $\text{Sim}_{\text{periph}} = 0.020$ ($\text{LEI} = +0.008$), whereas distant Micro-Altaic pairs ($\ge$2,500 km) show $\text{Sim}_{\text{core}} = 0.013$ and $\text{Sim}_{\text{periph}} = 0.021$ while maintaining high structural grammar ($\text{Sim}_{\text{gram}} = 0.842$). Extending to Korean/Japanese yields $\text{Sim}_{\text{gram}} = 0.775$ with $\text{Sim}_{\text{core}} = 0.003$.

4. **Bottom Line:** Check the Partial Mantel $q_{\text{FDR}}$ values and Buneman $\delta$-scores above for the exact statistical decomposition between vertical inheritance and horizontal *Sprachbund* alliance.
