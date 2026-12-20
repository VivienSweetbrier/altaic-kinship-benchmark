#!/usr/bin/env python3
"""
Tightened 96-Language Symmetric Benchmark:
  - Expands 84 -> 96 languages: 6x6x6 Micro-Altaic (6 Turkic, 6 Mongolic, 6 Tungusic)
    + 5 Japonic (Japanese + 4 Ryukyuan) + 1 Korean + global 7-Sprachbund & control cohorts
  - 4 Feature-Ablation Regimes under strict 7-fold Disjoint-Node & Family-Block CV (DFB-CV)
  - Standardized Logistic Regression feature coefficients (beta)
  - B=500 Stratified Node-Cluster Block Bootstrap CIs (including Steppe-Mongolic & Ryukyuan slices)
  - 42-Language Eurasian NeighborNet (Grammar vs. ASJP-40 PMI-LexStat) + SplitsTree .nex export

Outputs (additive & reversible):
  - data/processed/tightened_benchmark_results.json
  - data/processed/eurasian42_grammar.nex
  - data/processed/eurasian42_lexstat.nex
  - notebooks/tightened_benchmark_diagnostics.png
  - notebooks/tightened_benchmark_report.md
"""

import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_sprachbund_benchmark import (
    RAW_DIR,
    PROCESSED_DIR,
    FIGURES_DIR,
    NOTEBOOKS_DIR,
    LangEntry,
    RAW_SPECS,
    ensure_cldf_datasets,
    load_grambank,
    load_asjp_core40,
    compute_ldnd_matrix,
)
from scripts.run_reviewer_upgrades import (
    segments_to_sca_seq,
    run_pmi_lexstat,
    assign_disjoint_block,
    neighbornet_circular_order,
    estimate_circular_splits,
    build_equal_angle_split_graph,
    write_splitstree_nexus,
)


EXTRA_12_SPECS = [
    # 4 New Mongolic (6 total)
    LangEntry("russ1264", "Russia Buriat", "Mongolic", "Mongolic_North", ("MicroAltaic",)),
    LangEntry("daur1238", "Dagur", "Mongolic", "Mongolic_Dagur", ("MicroAltaic",)),
    LangEntry("bona1250", "Bonan", "Mongolic", "Mongolic_Shirongolic", ("MicroAltaic",)),
    LangEntry("dong1285", "Dongxiang", "Mongolic", "Mongolic_Shirongolic", ("MicroAltaic",)),
    # 4 New Tungusic (6 total)
    LangEntry("udih1248", "Udihe", "Tungusic", "Tungusic_Southeast", ("MicroAltaic",)),
    LangEntry("ulch1241", "Ulch", "Tungusic", "Tungusic_Central", ("MicroAltaic",)),
    LangEntry("even1260", "Even", "Tungusic", "Tungusic_North", ("MicroAltaic",)),
    LangEntry("negi1245", "Negidal", "Tungusic", "Tungusic_North", ("MicroAltaic",)),
    # 4 New Ryukyuan Japonic (5 Japonic total)
    LangEntry("cent2126", "C. Okinawan", "Japonic", "Japonic_NRyukyuan", ("Transeurasian",)),
    LangEntry("okin1246", "Oki-No-Erabu", "Japonic", "Japonic_NRyukyuan", ("Transeurasian",)),
    LangEntry("yaey1239", "Yaeyama", "Japonic", "Japonic_SRyukyuan", ("Transeurasian",)),
    LangEntry("yona1241", "Yonaguni", "Japonic", "Japonic_SRyukyuan", ("Transeurasian",)),
]


def build_cohort_96():
    all_specs = list(RAW_SPECS) + EXTRA_12_SPECS
    seen = set()
    for e in all_specs:
        if e.glottocode in seen:
            raise ValueError(f"Duplicate Glottocode: {e.glottocode}")
        seen.add(e.glottocode)
    assert len(all_specs) == 96, f"Expected 96 languages, got {len(all_specs)}"
    return all_specs


def run_ablation_and_bootstrap(
    cohort, feat_mats, feat_names_10, null_pairs, sb_pairs_by_reg, gen_pairs,
    held_out_dict, internal_gen_dict, B_boot=500
):
    """
    Runs:
      1. 4 Feature-Ablation regimes under strict 7-Fold Disjoint-Node & Family-Block CV
      2. Standardized coefficient extraction on Ablation D (Full 10-Feat)
      3. B=500 Node-Cluster Block Bootstrap on Ablation C (8-Feat) & Ablation D (10-Feat)
    """
    blocks = np.array([assign_disjoint_block(s) for s in cohort])
    block_names = {
        1: "Volga-Altaic-Uralic",
        2: "SouthAsia",
        3: "MSEA",
        4: "Mesoamerica",
        5: "Ethiopia",
        6: "Caucasus",
        7: "Europe-Balkan-SAE",
    }

    gt_records = []
    for i, j in null_pairs:
        gt_records.append((i, j, 0))
    sb_seen = set()
    for plist in sb_pairs_by_reg.values():
        for i, j in plist:
            if (i, j) not in sb_seen:
                sb_seen.add((i, j))
                gt_records.append((i, j, 1))
    for i, j in gen_pairs:
        gt_records.append((i, j, 2))

    def make_xy(records, fmat):
        X = np.array([fmat[i, j] for i, j, _ in records], dtype=float)
        y = np.array([lbl for _, _, lbl in records], dtype=int)
        return X, y

    def compute_fam_weights(records):
        y = np.array([lbl for _, _, lbl in records], dtype=int)
        fp_counts = Counter()
        fps = []
        for i, j, lbl in records:
            fp = (lbl, tuple(sorted((cohort[i].top_family, cohort[j].top_family))))
            fps.append(fp)
            fp_counts[fp] += 1
        w = np.array([1.0 / fp_counts[fp] for fp in fps], dtype=float)
        for c in (0, 1, 2):
            m = (y == c)
            if m.any():
                w[m] = w[m] / w[m].sum() * (len(y) / 3.0)
        return w

    fold_pairs = [(1, 4), (2, 5), (3, 6), (4, 7), (5, 1), (6, 2), (7, 3)]

    def eval_dfb_cv(fmat):
        all_probs, all_y = [], []
        fold1_model = None
        for fidx, (b1, b2) in enumerate(fold_pairs, 1):
            hold_blocks = {b1, b2}
            test_recs = []
            for i, j, lbl in gt_records:
                bi, bj = blocks[i], blocks[j]
                if bi in hold_blocks and bj in hold_blocks:
                    if lbl == 0 and bi != bj:
                        test_recs.append((i, j, lbl))
                    elif lbl in (1, 2) and bi == bj:
                        test_recs.append((i, j, lbl))

            test_nodes = {i for i, _, _ in test_recs} | {j for _, j, _ in test_recs}
            test_gen_fams = {cohort[i].top_family for i, j, lbl in test_recs if lbl == 2}

            train_recs = []
            for i, j, lbl in gt_records:
                if i in test_nodes or j in test_nodes:
                    continue
                if lbl == 2 and (cohort[i].top_family in test_gen_fams or cohort[j].top_family in test_gen_fams):
                    continue
                train_recs.append((i, j, lbl))

            train_nodes = {i for i, _, _ in train_recs} | {j for _, j, _ in train_recs}
            train_gen_fams = {cohort[i].top_family for i, j, lbl in train_recs if lbl == 2}
            assert train_nodes.isdisjoint(test_nodes), f"Node leakage in fold {fidx}"
            assert train_gen_fams.isdisjoint(test_gen_fams), f"Family leakage in fold {fidx}"

            X_tr, y_tr = make_xy(train_recs, fmat)
            X_te, y_te = make_xy(test_recs, fmat)
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_tr, y_tr, clf__sample_weight=compute_fam_weights(train_recs))
            probs = pipe.predict_proba(X_te)
            all_probs.append(probs)
            all_y.append(y_te)
            if fidx == 1:
                fold1_model = pipe

        cat_probs = np.vstack(all_probs)
        cat_y = np.concatenate(all_y)
        preds = cat_probs.argmax(axis=1)
        sb_m = (cat_y == 1)
        gen_m = (cat_y == 2)
        return {
            "macro_f1": float(f1_score(cat_y, preds, average="macro")),
            "macro_auroc": float(roc_auc_score(cat_y, cat_probs, multi_class="ovr", average="macro")),
            "sb_recall": float((preds[sb_m] == 1).mean()),
            "gen_recall": float((preds[gen_m] == 2).mean()),
            "fold1_model": fold1_model,
        }

    ablation_res = {}
    for aname, fmat in feat_mats.items():
        res = eval_dfb_cv(fmat)
        ablation_res[aname] = res
        print(f"  DFB-CV [{aname:30s}] F1={res['macro_f1']:.3f} | AUROC={res['macro_auroc']:.3f} | SB_rec={res['sb_recall']:.3f} | Gen_rec={res['gen_recall']:.3f}")

    # Standardized coefficients from Full 10-Feat model
    f10 = feat_mats["Ablation D: Full 10-Feat (+LexStat)"]
    X_all, y_all = make_xy(gt_records, f10)
    pipe_full_10 = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe_full_10.fit(X_all, y_all, clf__sample_weight=compute_fam_weights(gt_records))
    coef_mat = pipe_full_10.named_steps["clf"].coef_  # shape (3, 10)
    coef_rows = []
    for k_idx, fname in enumerate(feat_names_10):
        coef_rows.append({
            "feature": fname,
            "beta_unrelated": float(coef_mat[0, k_idx]),
            "beta_sprachbund": float(coef_mat[1, k_idx]),
            "beta_genetic": float(coef_mat[2, k_idx]),
        })

    # Fold-1 (zero-Block1) out-of-sample sanity check for Within-Mongolic, Within-Tungusic, Within-Japonic
    fold1_10 = ablation_res["Ablation D: Full 10-Feat (+LexStat)"]["fold1_model"]
    internal_gen_checks = []
    for gname, plist in internal_gen_dict.items():
        Xg = np.array([f10[i, j] for i, j in plist], dtype=float)
        p_full = pipe_full_10.predict_proba(Xg).mean(axis=0)
        p_f1 = fold1_10.predict_proba(Xg).mean(axis=0)
        internal_gen_checks.append({
            "group": gname,
            "n": len(plist),
            "full_p_gen": float(p_full[2]),
            "full_p_sb": float(p_full[1]),
            "fold1_unseen_p_gen": float(p_f1[2]),
            "fold1_unseen_p_sb": float(p_f1[1]),
        })
        print(f"  Genetic Sanity [{gname:26s}] n={len(plist):2d} | Full P(Gen)={p_full[2]:.3f} | Unseen Fold1 P(Gen)={p_f1[2]:.3f}")

    # Remove fold1_model object before JSON serialization
    for v in ablation_res.values():
        v.pop("fold1_model", None)

    # B=500 Node-Cluster Block Bootstrap on Ablation C (8-feat) and Ablation D (10-feat)
    def run_node_bootstrap(fmat):
        Xa, ya = make_xy(gt_records, fmat)
        pf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ])
        pf.fit(Xa, ya, clf__sample_weight=compute_fam_weights(gt_records))
        point = {}
        for tname, plist in held_out_dict.items():
            Xh = np.array([fmat[i, j] for i, j in plist], dtype=float)
            point[tname] = pf.predict_proba(Xh).mean(axis=0)

        strata = defaultdict(list)
        for i, s in enumerate(cohort):
            strata[(blocks[i], s.top_family)].append(i)
        strata_list = list(strata.values())

        rng = np.random.default_rng(42)
        boot_store = {tname: [] for tname in held_out_dict}

        for _ in range(B_boot):
            node_mult = Counter()
            for st in strata_list:
                drawn = rng.choice(st, size=len(st), replace=True)
                for nd in drawn:
                    node_mult[int(nd)] += 1

            b_recs, b_mults = [], []
            for i, j, lbl in gt_records:
                m_ij = node_mult[i] * node_mult[j]
                if m_ij > 0:
                    b_recs.append((i, j, lbl))
                    b_mults.append(m_ij)
            Xb, yb = make_xy(b_recs, fmat)
            if len(set(yb)) < 3:
                continue
            sw_b = np.array(b_mults, dtype=float) * compute_fam_weights(b_recs)
            pb = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
            ])
            pb.fit(Xb, yb, clf__sample_weight=sw_b)

            for tname, plist in held_out_dict.items():
                w_ho, X_ho = [], []
                for i, j in plist:
                    m_ij = node_mult[i] * node_mult[j]
                    if m_ij > 0:
                        w_ho.append(m_ij)
                        X_ho.append(fmat[i, j])
                if X_ho:
                    pr = pb.predict_proba(np.array(X_ho, dtype=float))
                    wa = np.array(w_ho, dtype=float)[:, None]
                    boot_store[tname].append((pr * wa).sum(axis=0) / wa.sum())

        out = {}
        for tname in held_out_dict:
            pt = point[tname]
            arr = np.array(boot_store[tname], dtype=float)
            out[tname] = {
                "n": len(held_out_dict[tname]),
                "p_unr": float(pt[0]),
                "p_sb": float(pt[1]),
                "p_sb_ci": [float(np.percentile(arr[:, 1], 2.5)), float(np.percentile(arr[:, 1], 97.5))],
                "p_gen": float(pt[2]),
                "p_gen_ci": [float(np.percentile(arr[:, 2], 2.5)), float(np.percentile(arr[:, 2], 97.5))],
            }
        return out

    boot_8 = run_node_bootstrap(feat_mats["Ablation C: Core 8-Feat"])
    boot_10 = run_node_bootstrap(feat_mats["Ablation D: Full 10-Feat (+LexStat)"])
    return ablation_res, coef_rows, internal_gen_checks, boot_8, boot_10


def make_figure(
    boot_10, internal_gen_checks, ablation_res, coef_rows,
    eur42_labels, eur42_fams,
    ord_gram, splits_gram, fit_gram, rho_gram,
    ord_lex, splits_lex, fit_lex, rho_lex,
    out_png
):
    fig, axes = plt.subplots(2, 2, figsize=(21, 15.0), dpi=300)
    plt.subplots_adjust(hspace=0.32, wspace=0.26)

    # --- Panel A: Tightened Node-Cluster Bootstrap Posteriors (96 Languages) ---
    ax1 = axes[0, 0]
    order_targets = [
        "Target: Micro-Altaic (All, n=108)",
        "Target: Turkic <-> Mongolic (n=36)",
        "Target: Turkic <-> Steppe-Mongolic (n=24)",
        "Target: Mongolic <-> Tungusic (n=36)",
        "Target: Steppe-Mongolic <-> Tungusic (n=24)",
        "Target: Turkic <-> Tungusic (n=36)",
        "Target: Transeurasian (Core-KJ, n=108)",
        "Target: Korean <-> Japonic (n=5)",
        "Target: Korean <-> Ryukyuan (n=4)",
        "Cross-Branch: Balkan IE (n=13)",
        "Cross-Branch: Non-Balkan IE (n=156)",
    ]
    labels_a = [t.replace("Target: ", "").replace("Cross-Branch: ", "CB: ") for t in order_targets]
    y_a = np.arange(len(order_targets))
    sb_m = [boot_10[t]["p_sb"] for t in order_targets]
    sb_e = [[boot_10[t]["p_sb"] - boot_10[t]["p_sb_ci"][0] for t in order_targets], [boot_10[t]["p_sb_ci"][1] - boot_10[t]["p_sb"] for t in order_targets]]
    gen_m = [boot_10[t]["p_gen"] for t in order_targets]
    gen_e = [[boot_10[t]["p_gen"] - boot_10[t]["p_gen_ci"][0] for t in order_targets], [boot_10[t]["p_gen_ci"][1] - boot_10[t]["p_gen"] for t in order_targets]]

    h = 0.36
    ax1.barh(y_a - h / 2, sb_m, h, xerr=sb_e, capsize=2.5, color="#e67e22", alpha=0.92, label="P(Sprachbund) ± 95% Node-Boot CI")
    ax1.barh(y_a + h / 2, gen_m, h, xerr=gen_e, capsize=2.5, color="#2980b9", alpha=0.88, label="P(Genetic Family) ± 95% Node-Boot CI")
    ax1.axvline(0.5, color="#333333", linestyle="--", lw=0.9, alpha=0.7)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel("Calibrated Posterior Probability (10-Feat Family-Balanced Model)", fontsize=9.5)
    ax1.set_title("A. Tightened 96-Language Posteriors & 95% Node-Cluster CIs", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.93)
    ax1.grid(axis="x", alpha=0.25)

    # --- Panel B: Feature Ablation & Standardized Logistic Weights ---
    ax2 = axes[0, 1]
    c_sorted = sorted(coef_rows, key=lambda r: abs(r["beta_sprachbund"] - r["beta_genetic"]), reverse=True)
    f_lbls = [r["feature"] for r in c_sorted]
    b_sb = [r["beta_sprachbund"] for r in c_sorted]
    b_gen = [r["beta_genetic"] for r in c_sorted]
    y_b = np.arange(len(f_lbls))
    hb = 0.36
    ax2.barh(y_b - hb / 2, b_sb, hb, color="#e67e22", alpha=0.9, label="beta_Sprachbund")
    ax2.barh(y_b + hb / 2, b_gen, hb, color="#2980b9", alpha=0.9, label="beta_Genetic")
    ax2.axvline(0.0, color="#333333", lw=0.8)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(f_lbls, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Standardized Multinomial Logistic Regression Coefficient (beta)", fontsize=9.5)
    ax2.set_title("B. Feature Weights & DFB-CV Ablation (Full 10-Feat AUROC={:.3f})".format(
        ablation_res["Ablation D: Full 10-Feat (+LexStat)"]["macro_auroc"]
    ), fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.93)
    ax2.grid(axis="x", alpha=0.25)

    # Add inset text box showing the 4-Ablation DFB-CV scores cleanly
    ab_lines = ["DFB-CV Ablations (F1 / AUROC):"]
    for aname, aval in ablation_res.items():
        short_a = aname.split(": ")[1]
        ab_lines.append(f"  {short_a}: {aval['macro_f1']:.3f} / {aval['macro_auroc']:.3f}")
    ax2.text(
        0.02, 0.03, "\n".join(ab_lines), transform=ax2.transAxes,
        fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fdfefe", ec="#bdc3c7", alpha=0.94),
        va="bottom", ha="left", zorder=10
    )

    # --- Panels C & D: 42-Language NeighborNet Split Graphs ---
    fam_palette = {
        "Turkic": "#e74c3c",
        "Mongolic": "#c0392b",
        "Tungusic": "#ff7675",
        "Koreanic": "#e67e22",
        "Japonic": "#f39c12",
        "Uralic": "#2980b9",
        "Dravidian": "#8e44ad",
        "Indo-European": "#7f8c8d",
        "Sino-Tibetan": "#2ecc71",
        "Basque": "#34495e",
        "Kartvelian": "#16a085",
    }

    def draw_nn(ax, order, splits, title):
        pos, edges, tax_node = build_equal_angle_split_graph(len(eur42_labels), order, splits, max_nontriv=80)
        for u, v in edges:
            p1, p2 = pos[u], pos[v]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#636e72", lw=0.72, alpha=0.58, zorder=1)
        for tidx, lbl in enumerate(eur42_labels):
            vid = tax_node[tidx]
            pt = pos[vid]
            col = fam_palette.get(eur42_fams[tidx], "#1abc9c")
            ax.scatter([pt[0]], [pt[1]], c=col, s=50, edgecolors="black", linewidths=0.7, zorder=3)
            norm = np.linalg.norm(pt)
            off = (pt / norm * 8.5) if norm > 1e-6 else np.array([4.0, 4.0])
            ax.annotate(
                lbl, (pt[0], pt[1]), xytext=(off[0], off[1]), textcoords="offset points",
                ha="center", va="center", fontsize=6.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.65),
                zorder=4
            )
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    draw_nn(
        axes[1, 0], ord_gram, splits_gram,
        f"C. 42-Lang NeighborNet: Eurasian Grammar (L2 Fit={fit_gram:.1f}%, Box Retic={rho_gram:.1%})"
    )
    draw_nn(
        axes[1, 1], ord_lex, splits_lex,
        f"D. 42-Lang NeighborNet: ASJP-40 LexStat Cognates (L2 Fit={fit_lex:.1f}%, Box Retic={rho_lex:.1%})"
    )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=7, label="Turkic (6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c0392b", markersize=7, label="Mongolic (6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff7675", markersize=7, label="Tungusic (6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f39c12", markersize=7, label="Korean + Japonic (6)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2980b9", markersize=7, label="Uralic (7)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#8e44ad", markersize=7, label="Dravidian (3)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7f8c8d", markersize=7, label="IE / Outgroups (8)"),
    ]
    axes[1, 1].legend(handles=handles, loc="lower right", fontsize=7.0, framealpha=0.92)

    fig.suptitle(
        "Tightened 96-Language Symmetric Benchmark: 6x6x6 Micro-Altaic, Japonic Clade, & Feature Ablations",
        fontsize=13.5, fontweight="bold", y=0.96
    )
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    out_md, cohort, gb_counts, asjp_counts, asjp_tau, atlas_rows,
    ablation_res, coef_rows, internal_gen_checks, boot_8, boot_10,
    nn42_rows, sha_digest
):
    lines = []
    lines.append("# Tightened 96-Language Symmetric Benchmark Report\n")
    lines.append("> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\\Box$)**  ")
    lines.append(f"> **SHA-256 Reproducibility Digest:** `{sha_digest}`\n")

    lines.append("## 1. Pipeline Architecture (Sweetbrier Master DAG)\n")
    lines.append("```mermaid")
    lines.append("flowchart TD")
    lines.append('    Data["96-Language Symmetric CLDF Cohort<br/>6 Turkic | 6 Mongolic | 6 Tungusic | 5 Japonic | 1 Korean + 7 World Sprachbunds"]')
    lines.append('    Mat["Matrices & Calibrated PMI-LexStat<br/>Grambank (99-195/195) | ASJP-40 Unbiased LDND | List-Shrinkage PMI-LexStat (tau=1% Null)"]')
    lines.append('    Abl["4 Feature-Ablation DFB-CV Regimes + Node-Cluster Bootstrap (B=500)<br/>Zero Node & Zero Family Overlap | Steppe-Mongolic & Ryukyuan Sensitivity"]')
    lines.append('    NN["42-Language Eurasian NeighborNet<br/>Grammar (eurasian42_grammar.nex) vs. LexStat Cognates (eurasian42_lexstat.nex)"]')
    lines.append('    Data --> Mat --> Abl')
    lines.append('    Mat --> NN')
    lines.append("```\n")

    lines.append("## 2. Expanded Symmetric Cohort Coverage & Sanity Checks\n")
    null_row = next(r for r in atlas_rows if r["group"] == "Global Unrelated Null")
    lines.append(
        f"- **Cohort Size:** `{len(cohort)}` unique Glottocodes (`+4` Mongolic, `+4` Tungusic, `+4` Ryukyuan Japonic over the 84-language benchmark).\n"
        f"- **Grambank Coverage:** `{min(gb_counts)}–{max(gb_counts)}` attested features per language.\n"
        f"- **ASJP Core-40 Coverage:** `{min(asjp_counts)}–{max(asjp_counts)}` concepts per language.\n"
        f"- **Calibrated PMI-LexStat Null Ceiling ($\\le 1\\%$ quantile, `resolution=1.5`):** $\\tau = {asjp_tau:.3f}$; "
        f"Global Unrelated Null $\\text{{LDND}}_{{\\text{{asjp40}}}} = {1.0 - null_row['sim_asjp40']:.4f}$, $\\text{{SCR}} = {100*null_row['scr_asjp40']:.2f}\\%$.\n"
    )

    lines.append("## 3. Expanded Global Kinship Atlas (96 Languages)\n")
    lines.append("| Benchmark Group | Pairs | $\\text{Sim}_{\\text{gram}}$ | $\\text{Sim}_{\\text{asjp40}}$ | $\\text{API}$ | `SCR_asjp40` | $Z_{\\text{corr}}$ | Mean Geo (km) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in atlas_rows:
        lines.append(
            f"| **{r['group']}** | {r['n']} | `{r['sim_gram']:.3f}` | `{r['sim_asjp40']:+.3f}` | "
            f"`{r['api']:+.3f}` | `{100*r['scr_asjp40']:.2f}%` | `{r['z_corr']:+.2f}` | {r['geo_km']:.0f} |"
        )
    lines.append("")

    lines.append("## 4. Feature-Ablation DFB-CV & Standardized Logistic Coefficients\n")
    lines.append("| Ablation Regime (Strict 7-Fold Disjoint-Node & Family-Block CV) | Macro-F1 | Macro-AUROC | Sprachbund Recall | Genetic Recall |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for aname, aval in ablation_res.items():
        lines.append(
            f"| **{aname}** | `{aval['macro_f1']:.3f}` | `{aval['macro_auroc']:.3f}` | "
            f"`{aval['sb_recall']:.3f}` | `{aval['gen_recall']:.3f}` |"
        )
    lines.append("")

    lines.append("### Standardized Feature Weights (Ablation D: Full 10-Feature Model)\n")
    lines.append("| Feature | $\\beta_{\\text{Unrelated}}$ | $\\beta_{\\text{Sprachbund}}$ | $\\beta_{\\text{Genetic}}$ |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for c in coef_rows:
        lines.append(f"| `{c['feature']}` | `{c['beta_unrelated']:+.3f}` | `{c['beta_sprachbund']:+.3f}` | `{c['beta_genetic']:+.3f}` |")
    lines.append("")

    lines.append("## 5. Tightened Node-Cluster Bootstrap Posteriors ($B = 500$, 95% CIs)\n")
    lines.append("| Held-Out Target (96-Language Cohort) | Pairs | 8-Feat `P(SB)` [95% CI] | 10-Feat `P(SB)` [95% CI] | 10-Feat `P(Genetic)` [95% CI] |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for tname, v10 in boot_10.items():
        v8 = boot_8[tname]
        lines.append(
            f"| **{tname}** | {v10['n']} | "
            f"`{v8['p_sb']:.3f}` [{v8['p_sb_ci'][0]:.3f}, {v8['p_sb_ci'][1]:.3f}] | "
            f"`{v10['p_sb']:.3f}` [{v10['p_sb_ci'][0]:.3f}, {v10['p_sb_ci'][1]:.3f}] | "
            f"`{v10['p_gen']:.3f}` [{v10['p_gen_ci'][0]:.3f}, {v10['p_gen_ci'][1]:.3f}] |"
        )
    lines.append("")

    lines.append("### Internal Genetic Clade Sanity Checks (Full Model vs. Unseen Fold-1 DFB-CV)\n")
    lines.append("| Confirmed Genetic Clade | Pairs | Full Model `P(Genetic)` | Unseen Fold-1 `P(Genetic)` | Full `P(SB)` | Unseen Fold-1 `P(SB)` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for g in internal_gen_checks:
        lines.append(
            f"| **{g['group']}** | {g['n']} | `{g['full_p_gen']:.3f}` | `{g['fold1_unseen_p_gen']:.3f}` | "
            f"`{g['full_p_sb']:.3f}` | `{g['fold1_unseen_p_sb']:.3f}` |"
        )
    lines.append("")

    lines.append("## 6. Expanded 42-Language Eurasian NeighborNet\n")
    lines.append("| 42-Language Matrix | $L_2$ Fit (%) | Non-Trivial Split Weight | Non-Tree Box Ratio ($\\rho_{\\text{retic}}$) | SplitsTree NEXUS |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    for row in nn42_rows:
        lines.append(
            f"| **{row['name']}** | `{row['fit_pct']:.2f}%` | `{row['tot_nt_w']:.3f}` | "
            f"`{100*row['rho_retic']:.2f}%` | [`{row['nex_file']}`](../results/{row['nex_file']}) |"
        )
    lines.append("")

    lines.append("## 7. Visual Diagnostics\n")
    lines.append("![Tightened Benchmark Diagnostics](../figures/tightened_benchmark_diagnostics.png)\n")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Loading 96-Language Symmetric Cohort ===")
    ensure_cldf_datasets()
    cohort = build_cohort_96()
    n = len(cohort)
    g_to_idx = {s.glottocode: i for i, s in enumerate(cohort)}

    d_gram, _, gb_counts, sub_sim, d_geo = load_grambank(cohort)
    sim_gram = 1.0 - d_gram
    print(f"Cohort={n} | Grambank attested: {min(gb_counts)}..{max(gb_counts)}/195")

    asjp_forms_str, asjp_counts, selected_lids, _, _ = load_asjp_core40(cohort)
    print(f"ASJP Core-40 attested: {min(asjp_counts)}..{max(asjp_counts)}/40")
    ldnd_asjp = compute_ldnd_matrix(asjp_forms_str, n, n_random_pairs=600, seed=42)
    sim_asjp = 1.0 - ldnd_asjp

    with open(RAW_DIR / "asjp_parameters.csv", encoding="utf-8") as f:
        core40 = {r["ID"] for r in csv.DictReader(f) if r["Name"].startswith("*")}
    lid_to_idx = {lid: i for i, lid in enumerate(selected_lids)}
    asjp_sca = [defaultdict(list) for _ in range(n)]
    ipa_stats = [0, 0]
    with open(RAW_DIR / "asjp_forms.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx = lid_to_idx.get(r["Language_ID"])
            if idx is None or r["Parameter_ID"] not in core40:
                continue
            seq = segments_to_sca_seq(r["Segments"], stats=ipa_stats)
            if seq and seq not in asjp_sca[idx][r["Parameter_ID"]]:
                asjp_sca[idx][r["Parameter_ID"]].append(seq)

    def all_pairs_where(pred):
        return [(i, j) for i in range(n) for j in range(i + 1, n) if pred(cohort[i], cohort[j], i, j)]

    contested_fams = {"Turkic", "Mongolic", "Tungusic", "Koreanic", "Japonic"}
    p_null = all_pairs_where(
        lambda a, b, i, j: (
            a.top_family != b.top_family
            and not (set(a.regions) & set(b.regions))
            and d_geo[i, j] > 4000.0
            and not (a.top_family in contested_fams and b.top_family in contested_fams)
        )
    )
    p_null_set = set(p_null)

    print("=== Step 2: Running 96-Language PMI-LexStat + Louvain ===")
    t_lex = time.time()
    d_lex_asjp, scr_asjp, zcorr_asjp, asjp_tau, _ = run_pmi_lexstat(
        asjp_sca, [s.glottocode for s in cohort],
        pair_null_mask_fn=lambda i, j: (i, j) in p_null_set,
        null_quantile=0.01, seed=42,
    )
    print(f"96-Lang PMI-LexStat done in {time.time() - t_lex:.2f}s | tau={asjp_tau:.3f}")

    # Build Atlas summary rows
    ma_fams = {"Turkic", "Mongolic", "Tungusic"}
    te_fams = {"Koreanic", "Japonic"}
    steppe_mong = {"halh1238", "kalm1243", "russ1264", "daur1238"}
    ryukyuan_g = {"cent2126", "okin1246", "yaey1239", "yona1241"}

    atlas_specs = [
        ("Global Unrelated Null", p_null),
        ("All Confirmed Genetic Families", all_pairs_where(lambda a, b, i, j: a.top_family == b.top_family)),
        ("Genetic: Turkic", all_pairs_where(lambda a, b, i, j: a.top_family == "Turkic" and b.top_family == "Turkic")),
        ("Genetic: Mongolic (All 6)", all_pairs_where(lambda a, b, i, j: a.top_family == "Mongolic" and b.top_family == "Mongolic")),
        ("Genetic: Tungusic (All 6)", all_pairs_where(lambda a, b, i, j: a.top_family == "Tungusic" and b.top_family == "Tungusic")),
        ("Genetic: Japonic (All 5)", all_pairs_where(lambda a, b, i, j: a.top_family == "Japonic" and b.top_family == "Japonic")),
        ("Genetic: Uralic", all_pairs_where(lambda a, b, i, j: a.top_family == "Uralic" and b.top_family == "Uralic")),
        ("Genetic: Dravidian", all_pairs_where(lambda a, b, i, j: a.top_family == "Dravidian" and b.top_family == "Dravidian")),
        ("SB: Volga-Kama", all_pairs_where(lambda a, b, i, j: "VolgaKama" in a.regions and "VolgaKama" in b.regions and a.top_family != b.top_family)),
        ("SB: MSEA", all_pairs_where(lambda a, b, i, j: "MSEA" in a.regions and "MSEA" in b.regions and a.top_family != b.top_family)),
        ("SB: South Asia", all_pairs_where(lambda a, b, i, j: "SouthAsia" in a.regions and "SouthAsia" in b.regions and a.top_family != b.top_family)),
        ("SB: Ethiopia (Cross-Fam)", all_pairs_where(lambda a, b, i, j: "Ethiopia" in a.regions and "Ethiopia" in b.regions and a.top_family != b.top_family)),
        ("Micro-Altaic Cross-Family (All)", all_pairs_where(lambda a, b, i, j: a.top_family in ma_fams and b.top_family in ma_fams and a.top_family != b.top_family)),
        ("Turkic <-> Mongolic (All 6x6)", all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Turkic", "Mongolic"})),
        ("Turkic <-> Steppe-Mongolic", all_pairs_where(lambda a, b, i, j: (a.top_family == "Turkic" and b.glottocode in steppe_mong) or (b.top_family == "Turkic" and a.glottocode in steppe_mong))),
        ("Mongolic <-> Tungusic (All 6x6)", all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Mongolic", "Tungusic"})),
        ("Steppe-Mongolic <-> Tungusic", all_pairs_where(lambda a, b, i, j: (a.top_family == "Tungusic" and b.glottocode in steppe_mong) or (b.top_family == "Tungusic" and a.glottocode in steppe_mong))),
        ("Turkic <-> Tungusic (All 6x6)", all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Turkic", "Tungusic"})),
        ("Transeurasian (Core <-> Kor/Jap)", all_pairs_where(lambda a, b, i, j: (a.top_family in ma_fams and b.top_family in te_fams) or (b.top_family in ma_fams and a.top_family in te_fams))),
        ("Korean <-> Japonic (All 5)", all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == te_fams)),
        ("Korean <-> Mainland Japanese", all_pairs_where(lambda a, b, i, j: {a.glottocode, b.glottocode} == {"kore1280", "nucl1643"})),
        ("Korean <-> Ryukyuan (4)", all_pairs_where(lambda a, b, i, j: (a.glottocode == "kore1280" and b.glottocode in ryukyuan_g) or (b.glottocode == "kore1280" and a.glottocode in ryukyuan_g))),
    ]
    atlas_rows = []
    for gname, plist in atlas_specs:
        sg = float(np.mean([sim_gram[i, j] for i, j in plist]))
        sl = float(np.mean([sim_asjp[i, j] for i, j in plist]))
        sc = float(np.mean([scr_asjp[i, j] for i, j in plist]))
        zc = float(np.mean([zcorr_asjp[i, j] for i, j in plist]))
        gk = float(np.mean([d_geo[i, j] for i, j in plist]))
        atlas_rows.append({
            "group": gname, "n": len(plist),
            "sim_gram": sg, "sim_asjp40": sl, "api": sg - sl,
            "scr_asjp40": sc, "z_corr": zc, "geo_km": gk,
        })
        print(f"  Atlas [{gname:34s}] n={len(plist):4d} | Gram={sg:.3f} | ASJP40={sl:+.3f} | SCR={100*sc:5.2f}% | Z={zc:+.2f}")

    # ==========================================================================
    # Step 3: 4 Feature-Ablations + DFB-CV + Node-Cluster Bootstrap
    # ==========================================================================
    print("=== Step 3: 4-Ablation DFB-CV & Node-Cluster Bootstrap (B=500) ===")
    sub_names = ["Word_Order", "Boundness", "Flexivity", "Gender_NounClass", "Locus_of_Marking"]
    feat_names_10 = ["Sim_gram", "Sim_asjp40", "API", "Sub_WO", "Sub_Bound", "Sub_Flex", "Sub_Gen", "Sub_Locus", "SCR_asjp40", "Z_corr_asjp40"]

    f6 = np.empty((n, n, 6), dtype=object)
    f3 = np.empty((n, n, 3), dtype=object)
    f8 = np.empty((n, n, 8), dtype=object)
    f10 = np.empty((n, n, 10), dtype=object)
    for i in range(n):
        for j in range(i + 1, n):
            sg, sl = sim_gram[i, j], sim_asjp[i, j]
            subs = [sub_sim[sn][i, j] for sn in sub_names]
            v6 = [sg] + subs
            v3 = [sl, scr_asjp[i, j], zcorr_asjp[i, j]]
            v8 = [sg, sl, sg - sl] + subs
            v10 = v8 + [scr_asjp[i, j], zcorr_asjp[i, j]]
            f6[i, j] = f6[j, i] = v6
            f3[i, j] = f3[j, i] = v3
            f8[i, j] = f8[j, i] = v8
            f10[i, j] = f10[j, i] = v10

    feat_mats = {
        "Ablation A: Grammar-Only (6)": f6,
        "Ablation B: Lexicon-Only (3)": f3,
        "Ablation C: Core 8-Feat": f8,
        "Ablation D: Full 10-Feat (+LexStat)": f10,
    }

    p_gen_all = all_pairs_where(lambda a, b, i, j: a.top_family == b.top_family)
    sb_pairs_by_reg = {
        "VolgaKama": all_pairs_where(lambda a, b, i, j: "VolgaKama" in a.regions and "VolgaKama" in b.regions and a.top_family != b.top_family),
        "Balkan": all_pairs_where(lambda a, b, i, j: "Balkan" in a.regions and "Balkan" in b.regions and a.top_family != b.top_family),
        "SouthAsia": all_pairs_where(lambda a, b, i, j: "SouthAsia" in a.regions and "SouthAsia" in b.regions and a.top_family != b.top_family),
        "MSEA": all_pairs_where(lambda a, b, i, j: "MSEA" in a.regions and "MSEA" in b.regions and a.top_family != b.top_family),
        "Mesoamerica": all_pairs_where(lambda a, b, i, j: "Mesoamerica" in a.regions and "Mesoamerica" in b.regions and a.top_family != b.top_family),
        "Ethiopia": all_pairs_where(lambda a, b, i, j: "Ethiopia" in a.regions and "Ethiopia" in b.regions and a.top_family != b.top_family),
        "Caucasus": all_pairs_where(lambda a, b, i, j: "Caucasus" in a.regions and "Caucasus" in b.regions and a.top_family != b.top_family),
        "SAE": all_pairs_where(lambda a, b, i, j: "SAE" in a.regions and "SAE" in b.regions and a.top_family != b.top_family),
    }

    spec_map = {name: plist for name, plist in atlas_specs}
    held_out_dict = {
        "Target: Micro-Altaic (All, n=108)": spec_map["Micro-Altaic Cross-Family (All)"],
        "Target: Turkic <-> Mongolic (n=36)": spec_map["Turkic <-> Mongolic (All 6x6)"],
        "Target: Turkic <-> Steppe-Mongolic (n=24)": spec_map["Turkic <-> Steppe-Mongolic"],
        "Target: Mongolic <-> Tungusic (n=36)": spec_map["Mongolic <-> Tungusic (All 6x6)"],
        "Target: Steppe-Mongolic <-> Tungusic (n=24)": spec_map["Steppe-Mongolic <-> Tungusic"],
        "Target: Turkic <-> Tungusic (n=36)": spec_map["Turkic <-> Tungusic (All 6x6)"],
        "Target: Transeurasian (Core-KJ, n=108)": spec_map["Transeurasian (Core <-> Kor/Jap)"],
        "Target: Korean <-> Japonic (n=5)": spec_map["Korean <-> Japonic (All 5)"],
        "Target: Korean <-> Mainland Japanese (n=1)": spec_map["Korean <-> Mainland Japanese"],
        "Target: Korean <-> Ryukyuan (n=4)": spec_map["Korean <-> Ryukyuan (4)"],
        "Cross-Branch: Balkan IE (n=13)": all_pairs_where(lambda a, b, i, j: "Balkan" in a.regions and "Balkan" in b.regions and a.top_family == "Indo-European" and b.top_family == "Indo-European" and a.sub_branch != b.sub_branch),
        "Cross-Branch: Non-Balkan IE (n=156)": all_pairs_where(lambda a, b, i, j: a.top_family == "Indo-European" and b.top_family == "Indo-European" and a.sub_branch != b.sub_branch and not ("Balkan" in a.regions and "Balkan" in b.regions)),
    }
    internal_gen_dict = {
        "Within-Turkic": spec_map["Genetic: Turkic"],
        "Within-Mongolic": spec_map["Genetic: Mongolic (All 6)"],
        "Within-Tungusic": spec_map["Genetic: Tungusic (All 6)"],
        "Within-Japonic": spec_map["Genetic: Japonic (All 5)"],
    }

    ablation_res, coef_rows, internal_gen_checks, boot_8, boot_10 = run_ablation_and_bootstrap(
        cohort, feat_mats, feat_names_10, p_null, sb_pairs_by_reg, p_gen_all,
        held_out_dict, internal_gen_dict, B_boot=500
    )

    print("Node-Cluster Bootstrap (10-Feat Family-Balanced):")
    for tname, v in boot_10.items():
        print(f"  {tname:44s} P(SB)={v['p_sb']:.3f} [{v['p_sb_ci'][0]:.3f},{v['p_sb_ci'][1]:.3f}] | P(Gen)={v['p_gen']:.3f}")

    # ==========================================================================
    # Step 4: 42-Language Eurasian NeighborNet
    # ==========================================================================
    print("=== Step 4: 42-Language Eurasian NeighborNet ===")
    eur42_glottos = [
        # 6 Turkic
        "nucl1301", "nort2690", "bash1264", "tata1255", "yaku1245", "chuv1255",
        # 6 Mongolic
        "halh1238", "kalm1243", "russ1264", "daur1238", "bona1250", "dong1285",
        # 6 Tungusic
        "even1259", "nana1257", "udih1248", "ulch1241", "even1260", "negi1245",
        # 5 Japonic + 1 Korean
        "kore1280", "nucl1643", "cent2126", "okin1246", "yaey1239", "yona1241",
        # 7 Uralic
        "west2392", "moks1248", "komi1268", "finn1318", "esto1258", "nort2671", "hung1274",
        # 3 Dravidian
        "tami1289", "nucl1305", "mala1464",
        # 8 Outgroups
        "russ1263", "stan1293", "west2369", "mand1415", "basq1248", "nucl1302", "hind1269", "mode1248",
    ]
    assert len(eur42_glottos) == 42
    idx42 = [g_to_idx[g] for g in eur42_glottos]
    eur42_labels = [cohort[i].label for i in idx42]
    eur42_fams = [cohort[i].top_family for i in idx42]

    d42_gram = d_gram[np.ix_(idx42, idx42)]
    d42_lex = d_lex_asjp[np.ix_(idx42, idx42)]

    ord_gram = neighbornet_circular_order(d42_gram)
    splits_gram, fit_gram, rho_gram, nt_w_gram = estimate_circular_splits(d42_gram, ord_gram)
    ord_lex = neighbornet_circular_order(d42_lex)
    splits_lex, fit_lex, rho_lex, nt_w_lex = estimate_circular_splits(d42_lex, ord_lex)
    print(f"  42-Lang Grammar: L2 Fit={fit_gram:.2f}%, Box Retic={100*rho_gram:.2f}%")
    print(f"  42-Lang LexStat: L2 Fit={fit_lex:.2f}%, Box Retic={100*rho_lex:.2f}%")

    write_splitstree_nexus(PROCESSED_DIR / "eurasian42_grammar.nex", eur42_labels, d42_gram, ord_gram, splits_gram)
    write_splitstree_nexus(PROCESSED_DIR / "eurasian42_lexstat.nex", eur42_labels, d42_lex, ord_lex, splits_lex)
    nn42_rows = [
        {"name": "42-Lang Eurasian Grammar (D_gram)", "fit_pct": fit_gram, "tot_nt_w": nt_w_gram, "rho_retic": rho_gram, "nex_file": "eurasian42_grammar.nex"},
        {"name": "42-Lang Eurasian ASJP-40 LexStat (D_lexstat)", "fit_pct": fit_lex, "tot_nt_w": nt_w_lex, "rho_retic": rho_lex, "nex_file": "eurasian42_lexstat.nex"},
    ]

    # ==========================================================================
    # Step 5: Write JSON, PNG, and Report
    # ==========================================================================
    payload = {
        "metadata": {
            "cohort_size": n,
            "min_grambank": min(gb_counts),
            "max_grambank": max(gb_counts),
            "min_asjp40": min(asjp_counts),
            "max_asjp40": max(asjp_counts),
            "asjp_sca_unmapped": ipa_stats[1],
            "asjp_sca_total": ipa_stats[0],
            "asjp_cognate_tau": asjp_tau,
            "attestation": "probabilistic_structural",
        },
        "atlas_rows": atlas_rows,
        "ablation_dfb_cv": ablation_res,
        "standardized_coefs_10feat": coef_rows,
        "internal_genetic_checks": internal_gen_checks,
        "boot_8_fambal": boot_8,
        "boot_10_fambal": boot_10,
        "neighbornet_42": nn42_rows,
    }
    raw_json = json.dumps(payload, indent=2, allow_nan=False)
    sha_digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    payload["metadata"]["sha256"] = sha_digest

    json_path = PROCESSED_DIR / "tightened_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    png_path = FIGURES_DIR / "tightened_benchmark_diagnostics.png"
    make_figure(
        boot_10, internal_gen_checks, ablation_res, coef_rows,
        eur42_labels, eur42_fams,
        ord_gram, splits_gram, fit_gram, rho_gram,
        ord_lex, splits_lex, fit_lex, rho_lex,
        png_path
    )

    md_path = NOTEBOOKS_DIR / "tightened_benchmark_report.md"
    write_report(
        md_path, cohort, gb_counts, asjp_counts, asjp_tau, atlas_rows,
        ablation_res, coef_rows, internal_gen_checks, boot_8, boot_10,
        nn42_rows, sha_digest
    )

    print(f"[DONE] Elapsed: {time.time() - t0:.2f}s | SHA-256: {sha_digest[:16]}...")
    print(f"  JSON:   {json_path}")
    print(f"  PNG:    {png_path}")
    print(f"  Report: {md_path}")


if __name__ == "__main__":
    main()
