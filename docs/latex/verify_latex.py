#!/usr/bin/env python3
"""
Deterministic verifier for the double-blind ACL/SIGTYP LaTeX manuscript.
Runs offline with zero TeX installation required.
"""

import json
import re
import sys
from pathlib import Path

LATEX_DIR = Path(__file__).resolve().parent
REPO_ROOT = LATEX_DIR.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


def strip_tex_comments(text: str) -> str:
    """Remove unescaped % comments line-by-line."""
    out = []
    for line in text.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i : i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def check_required_files() -> None:
    for fname in ("paper.tex", "references.bib", "acl.sty", "acl_natbib.bst"):
        fpath = LATEX_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 1000, f"Missing or too small: {fpath}"


def check_tex_syntax(tex: str) -> None:
    # 1. Balanced { } braces (ignoring escaped \{ \})
    brace_depth = 0
    i = 0
    while i < len(tex):
        if tex[i] == "\\" and i + 1 < len(tex) and tex[i + 1] in "{}$%":
            i += 2
            continue
        if tex[i] == "{":
            brace_depth += 1
        elif tex[i] == "}":
            brace_depth -= 1
            assert brace_depth >= 0, f"Unmatched closing brace near char {i}: {tex[max(0,i-30):i+30]!r}"
        i += 1
    assert brace_depth == 0, f"Unclosed braces remaining: depth={brace_depth}"

    # 2. Balanced \begin{env} ... \end{env}
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, (
                f"Mismatched \\end{{{env}}} (stack top: {stack[-1] if stack else 'EMPTY'})"
            )
            stack.pop()
    assert not stack, f"Unclosed environments: {stack}"

    # 3. Balanced inline $ math delimiters (ignoring \$ and $$)
    cleaned = re.sub(r"\\\$", "", tex)
    cleaned = re.sub(r"\$\$", "", cleaned)
    n_dollar = cleaned.count("$")
    assert n_dollar % 2 == 0, f"Unbalanced '$' math delimiters: count={n_dollar}"


def check_bib_and_citations(tex: str, bib_raw: str) -> None:
    bib = strip_tex_comments(bib_raw)
    # Check balanced braces in references.bib
    depth = 0
    for ch in bib:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Unmatched '}' in references.bib"
    assert depth == 0, f"Unclosed braces in references.bib: depth={depth}"

    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    assert keys, "No BibTeX entries found in references.bib"
    assert len(keys) == len(set(keys)), f"Duplicate BibTeX keys: {sorted(k for k in keys if keys.count(k) > 1)}"
    key_set = set(keys)

    cited = set()
    for m in re.finditer(r"\\cite(?:p|t|alp|alt|author|year)?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cited.add(k)
    missing = sorted(cited - key_set)
    assert not missing, f"Citations missing from references.bib: {missing}"


def check_refs_and_figures(tex: str) -> None:
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = sorted(refs - labels)
    assert not missing_refs, f"Undefined cross-references: {missing_refs}"

    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert imgs, "Expected at least one \\includegraphics figure in paper.tex"
    for img in imgs:
        fpath = FIGURES_DIR / img
        assert fpath.exists() and fpath.stat().st_size > 10_000, f"Missing figure: {fpath}"


def check_double_blind(tex_raw: str, bib_raw: str) -> None:
    patterns = [
        re.compile(r"viviensweetbrier", re.I),
        re.compile(r"delmibler", re.I),
        re.compile(r"vivian", re.I),
        re.compile(r"c:[/\\]users", re.I),
        re.compile(r"file:///", re.I),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ]
    leaks = []
    for fname, content in (("paper.tex", tex_raw), ("references.bib", bib_raw)):
        for pat in patterns:
            m = pat.search(content)
            if m:
                leaks.append((fname, pat.pattern, m.group(0)))
    assert not leaks, f"Double-blind or host-path leaks found: {leaks}"


def check_json_numeric_fidelity(tex: str) -> None:
    def load(name: str) -> dict:
        return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))

    altaic = load("altaic_kinship_results.json")
    global84 = load("global_sprachbund_results.json")
    rev = load("reviewer_upgrades_results.json")
    tight = load("tightened_benchmark_results.json")

    def require(substr: str, label: str) -> None:
        assert substr in tex, f"Numeric fidelity mismatch for {label}: expected '{substr}' in paper.tex"

    # SHA-256 digests
    for fname, obj in (
        ("altaic_kinship_results.json", altaic),
        ("global_sprachbund_results.json", global84),
        ("reviewer_upgrades_results.json", rev),
        ("tightened_benchmark_results.json", tight),
    ):
        require(obj["metadata"]["sha256"], f"SHA-256 of {fname}")

    # Core tightened 96-lang metrics
    require(str(tight["metadata"]["cohort_size"]), "cohort_size=96")
    require(f"{tight['metadata']['asjp_cognate_tau']:.3f}", "asjp_cognate_tau (96)")
    require(f"{tight['metadata']['asjp_sca_total']:,}", "asjp_sca_total (96)")

    # Ablations
    for name, vals in tight["ablation_dfb_cv"].items():
        require(f"{vals['macro_f1']:.3f}", f"{name} macro_f1")
        require(f"{vals['macro_auroc']:.3f}", f"{name} macro_auroc")

    # Bootstrapped 10-feat key posteriors
    b10 = tight["boot_10_fambal"]
    for gname, key in (
        ("Target: Transeurasian (Core-KJ, n=108)", "p_sb"),
        ("Target: Korean <-> Japonic (n=5)", "p_sb"),
        ("Target: Korean <-> Ryukyuan (n=4)", "p_sb"),
        ("Target: Turkic <-> Tungusic (n=36)", "p_sb"),
        ("Target: Mongolic <-> Tungusic (n=36)", "p_gen"),
    ):
        mean_val = b10[gname][key]
        require(f"{mean_val:.3f}", f"{gname} {key}")
        lo, hi = b10[gname][f"{key}_ci"]
        require(f"{lo:.3f}", f"{gname} {key}_ci lo")
        require(f"{hi:.3f}", f"{gname} {key}_ci hi")

    # Unseen Fold-1 genetic clade sanity checks
    for row in tight["internal_genetic_checks"]:
        require(f"{row['fold1_unseen_p_gen']:.3f}", f"Fold-1 {row['group']}")

    # 42-lang and 34-lang NeighborNet box reticulation
    for obj in tight["neighbornet_42"]:
        require(f"{obj['fit_pct']:.2f}\\%", f"NN42 {obj['name']} L2 fit")
        require(f"{obj['rho_retic']*100:.2f}\\%", f"NN42 {obj['name']} rho_retic")

    for obj in rev["upgrade3_neighbornet"]:
        require(f"{obj['fit_pct']:.2f}\\%", f"NN34 {obj['name']} L2 fit")
        require(f"{obj['rho_retic']*100:.2f}\\%", f"NN34 {obj['name']} rho_retic")

    # Stage 1 & 2 anchors (Mari Partial Mantel + Balkan boost)
    mari = [m for m in altaic["mantel_results"] if "Mari-Turkic" in m["name"]][0]
    require(f"{mari['r']:.4f}", "Mari Partial Mantel r")
    require(f"{mari['q_fdr']:.4f}", "Mari Partial Mantel q_fdr")

    bb = global84["balkan_vs_nonbalkan"]
    require(f"{bb['d_gram']:.3f}", "Balkan d_gram")
    require(f"{bb['p_gram']:.4f}", "Balkan p_gram")


def verify_all() -> None:
    check_required_files()
    tex_raw = (LATEX_DIR / "paper.tex").read_text(encoding="utf-8")
    bib_raw = (LATEX_DIR / "references.bib").read_text(encoding="utf-8")
    tex = strip_tex_comments(tex_raw)

    checks = [
        ("Required ACL/LaTeX files", check_required_files),
        ("LaTeX braces, envs & math delimiters", lambda: check_tex_syntax(tex)),
        ("BibTeX syntax & citation resolution", lambda: check_bib_and_citations(tex, bib_raw)),
        ("Cross-references & figures", lambda: check_refs_and_figures(tex)),
        ("Double-blind anonymity audit", lambda: check_double_blind(tex_raw, bib_raw)),
        ("JSON numeric fidelity cross-check", lambda: check_json_numeric_fidelity(tex)),
    ]
    for name, fn in checks:
        fn()
        print(f"[PASS] {name}")
    print("\nAll LaTeX manuscript verification checks passed.")


if __name__ == "__main__":
    verify_all()
