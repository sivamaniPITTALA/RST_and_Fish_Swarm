# IEEE TKDE Research Paper Manuscript (`Diff-FRS-Landmark`)

This directory contains the publication-ready **IEEE Transactions on Knowledge and Data Engineering (`IEEEtran` Computer Society)** regular paper (`<= 14` double-column pages) for **Diff-FRS-Landmark**.

## Files
- [`diff_frs_manuscript.tex`](diff_frs_manuscript.tex) / [`diff_frs_manuscript.pdf`](diff_frs_manuscript.pdf) — Complete IEEE TKDE manuscript (Sections I–VI, Tables I–VIII, Bibliography).
- [`diff_frs_refs.bib`](diff_frs_refs.bib) — Complete BibTeX bibliography.
- [`diff_frs_rebuttal.md`](diff_frs_rebuttal.md) — Point-by-point response summary covering theoretical, algorithmic, and empirical revisions.
- `figures/` — Publication-grade vector figures (`fig1_architecture.{pdf,png}` through `fig5_stats_and_beta.{pdf,png}`).

## How to Compile to PDF
```bash
cd paper_manuscript
pdflatex -interaction=nonstopmode diff_frs_manuscript.tex
bibtex diff_frs_manuscript
pdflatex -interaction=nonstopmode diff_frs_manuscript.tex
pdflatex -interaction=nonstopmode diff_frs_manuscript.tex
```
