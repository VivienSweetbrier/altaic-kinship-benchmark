# Double-Blind ACL / SIGTYP LaTeX Manuscript

This directory contains the submission-ready double-blind **ACL / SIGTYP** LaTeX manuscript for the *Altaic Kinship & Seven-Sprachbund Benchmark*, using official style files from `acl-org/acl-style-files`.

## Contents

- `paper.tex` — Complete 2-column ACL/SIGTYP manuscript (double-blind `[review]` mode by default), including Limitations, Ethics Statement, and Appendices A–C.
- `references.bib` — Curated peer-reviewed BibTeX bibliography.
- `acl.sty`, `acl_natbib.bst` — Official ACL style and bibliography style files.
- `Makefile` — Local build, Overleaf bundle export, verification, and cleanup targets.
- `verify_latex.py` — Deterministic structural, citation, cross-reference, figure, double-blind anonymity, and JSON numeric-fidelity verifier.

## Compiling on Overleaf (Recommended)

1. Generate a self-contained zip bundle (from this directory):
   ```bash
   make overleaf-zip
   ```
   (Or run the Python snippet inside `Makefile` directly on Windows.)
2. Upload `overleaf_bundle.zip` via **New Project → Upload Project** on Overleaf.
3. Set the compiler to `pdfLaTeX` and main document to `paper.tex`, then click **Recompile**.

## Compiling Locally

With a TeX distribution installed (`TeX Live` or `MiKTeX`):

```bash
make pdf
```

Or manually:

```bash
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## Camera-Ready Toggle

Line 4 of `paper.tex` uses `\usepackage[review]{acl}` for anonymous peer review (with line numbers). For camera-ready publication:

1. Change `\usepackage[review]{acl}` to `\usepackage[final]{acl}`.
2. Replace `\author{Anonymous Author(s)}` with the final author list and affiliations.
3. Uncomment or add the public repository link inside Appendix C (`\label{app:repro}`).

## Automated Verification (No TeX Required)

```bash
python verify_latex.py
```

This checks required files, balanced braces/environments/math delimiters, BibTeX syntax and citation resolution, label/reference and figure resolution, double-blind anonymity, and exact numeric agreement against all four JSON ledgers in `../../results/`.
