MAIN = paper
PYTHON = python

.PHONY: pdf overleaf-zip verify clean

pdf:
	pdflatex -interaction=nonstopmode $(MAIN).tex
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex

overleaf-zip:
	$(PYTHON) -c "import re, zipfile, pathlib; root=pathlib.Path('.').resolve(); figs=root.parent.parent/'figures'; tex=(root/'$(MAIN).tex').read_text(encoding='utf-8'); imgs=sorted(set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex))); zf=zipfile.ZipFile(root/'overleaf_bundle.zip','w',zipfile.ZIP_DEFLATED); [zf.write(root/f, f) for f in ('$(MAIN).tex','references.bib','acl.sty','acl_natbib.bst')]; [zf.write(figs/img, f'figures/{img}') for img in imgs]; zf.close(); print('Wrote overleaf_bundle.zip with figures:', imgs)"

verify:
	$(PYTHON) verify_latex.py

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz $(MAIN).pdf overleaf_bundle.zip
