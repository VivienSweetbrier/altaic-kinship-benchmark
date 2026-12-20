#!/usr/bin/env python3
"""
Reproducibility, integrity, and algorithmic invariant test suite.
Runnable directly (`python tests/test_reproducibility.py`) or via `pytest`.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_reviewer_upgrades import (
    build_equal_angle_split_graph,
    estimate_circular_splits,
    neighbornet_circular_order,
    token_to_sca_idx,
)


RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
DOCS_DIR = ROOT / "docs"
SCRIPTS_DIR = ROOT / "scripts"


def test_json_sha256_attestations() -> None:
    expected_files = [
        "altaic_kinship_results.json",
        "global_sprachbund_results.json",
        "reviewer_upgrades_results.json",
        "tightened_benchmark_results.json",
    ]
    for fname in expected_files:
        fpath = RESULTS_DIR / fname
        assert fpath.exists(), f"Missing JSON ledger: {fpath}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert "metadata" in data and "sha256" in data["metadata"], f"Missing sha256 metadata in {fname}"
        recorded_sha = data["metadata"].pop("sha256")
        raw_canonical = json.dumps(data, indent=2)
        computed_sha = hashlib.sha256(raw_canonical.encode("utf-8")).hexdigest()
        assert computed_sha == recorded_sha, (
            f"SHA-256 mismatch in {fname}: expected {recorded_sha}, got {computed_sha}"
        )


def test_nexus_files() -> None:
    expected_nex = [
        "eurasian_grammar.nex",
        "eurasian_lexstat.nex",
        "eurasian42_grammar.nex",
        "eurasian42_lexstat.nex",
    ]
    for fname in expected_nex:
        fpath = RESULTS_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 500, f"Missing or empty NEXUS: {fpath}"
        txt = fpath.read_text(encoding="utf-8")
        assert txt.startswith("#NEXUS"), f"Missing #NEXUS header in {fname}"
        for block in ("BEGIN TAXA;", "BEGIN DISTANCES;", "BEGIN SPLITS;"):
            assert block in txt, f"Missing {block} in {fname}"


def test_png_figures() -> None:
    expected_pngs = [
        "altaic_kinship_network.png",
        "global_sprachbund_benchmark.png",
        "reviewer_upgrades_diagnostics.png",
        "tightened_benchmark_diagnostics.png",
    ]
    for fname in expected_pngs:
        fpath = FIGURES_DIR / fname
        assert fpath.exists(), f"Missing PNG figure: {fpath}"
        size = fpath.stat().st_size
        assert size > 50_000, f"PNG {fname} unexpectedly small: {size} bytes"
        with open(fpath, "rb") as f:
            magic = f.read(8)
        assert magic == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic header in {fname}"


def test_algorithmic_invariants() -> None:
    # 1. NFD diacritic & affricate SCA mapping
    for tok in ("ã", "õː", "ç", "tʃ", "kʰ", "pʲ"):
        assert token_to_sca_idx(tok) is not None, f"Failed to map IPA token: {tok}"

    # 2. Exact additive tree recovery by NeighborNet
    rng = np.random.default_rng(42)
    T = nx.random_labeled_tree(10, seed=42)
    for u, v in T.edges():
        T[u][v]["w"] = float(rng.uniform(0.2, 1.4))
    sp = dict(nx.all_pairs_dijkstra_path_length(T, weight="w"))
    D_tree = np.array([[sp[i][j] for j in range(10)] for i in range(10)], dtype=float)
    order = neighbornet_circular_order(D_tree)
    splits, fit_pct, rho_retic, _ = estimate_circular_splits(D_tree, order)
    assert fit_pct > 99.99, f"NeighborNet additive tree fit too low: {fit_pct}"
    assert rho_retic < 1e-6, f"Additive tree had non-zero reticulation: {rho_retic}"

    # 3. Exact Equal-Angle planar splits-graph distances
    cross_splits = [(i, i, 0.2) for i in range(9)] + [(0, 8, 0.2)] + [
        (0, 3, 0.35), (1, 4, 0.35), (2, 5, 0.35), (4, 7, 0.30), (0, 5, 0.25)
    ]
    pos, edges, tax_node = build_equal_angle_split_graph(10, list(range(10)), cross_splits)
    G = nx.Graph()
    G.add_nodes_from(pos.keys())
    for u, v in edges:
        G.add_edge(u, v, weight=float(np.linalg.norm(pos[u] - pos[v])))
    g_sp = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    max_err = 0.0
    for i in range(10):
        for j in range(i + 1, 10):
            d_exp = sum(w for a, b, w in cross_splits if (a <= i <= b) != (a <= j <= b))
            max_err = max(max_err, abs(d_exp - g_sp[tax_node[i]][tax_node[j]]))
    assert max_err < 1e-12, f"Planar split graph distance mismatch: {max_err}"


def test_zero_host_path_leaks() -> None:
    patterns = [re.compile(r"c:[/\\]users", re.I), re.compile(r"vivian", re.I), re.compile(r"file:///", re.I)]
    exts = {".py", ".md", ".json", ".nex", ".toml", ".cff", ".txt"}
    leaks = []
    for fpath in ROOT.rglob("*"):
        if not fpath.is_file():
            continue
        if ".git" in fpath.parts or "data" in fpath.parts or "__pycache__" in fpath.parts:
            continue
        if fpath.suffix.lower() not in exts:
            continue
        # Do not trigger on test/verifier files' own regex literals
        if fpath.resolve() in {
            Path(__file__).resolve(),
            (ROOT / "docs" / "latex" / "verify_latex.py").resolve(),
        }:
            continue
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        for pat in patterns:
            if pat.search(txt):
                leaks.append((str(fpath.relative_to(ROOT)), pat.pattern))
    assert not leaks, f"Host-path leaks detected: {leaks}"


def test_latex_manuscript() -> None:
    from docs.latex.verify_latex import verify_all

    verify_all()


if __name__ == "__main__":
    tests = [
        ("JSON & SHA-256 attestations", test_json_sha256_attestations),
        ("SplitsTree NEXUS files", test_nexus_files),
        ("PNG figure headers & sizes", test_png_figures),
        ("Core algorithmic invariants", test_algorithmic_invariants),
        ("Zero host-path leaks", test_zero_host_path_leaks),
        ("ACL/SIGTYP LaTeX manuscript", test_latex_manuscript),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll reproducibility checks passed.")
