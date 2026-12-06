# IEEE Research Paper Manuscript

This directory contains the complete, Overleaf-ready **IEEE Conference (`IEEEtran`)** manuscript synthesizing the entire research progression from classical Rough Set Fish Swarm (`RFSA-RST`) through `DIPC-SR`, `NSB-FSA v1/v2`, and continuous `NRS/FRS-NSB-FSA`.

## Files
- [`ieee_manuscript.tex`](ieee_manuscript.tex) — Complete IEEE-formatted LaTeX manuscript (Sections I–VIII, 5 empirical tables, bibliography).
- `figures/` — Publication figures included by the manuscript:
  - `exclusive_fish_swarm_comparison_figure.png`
  - `remediation_and_dipc_sr_dashboard.png`
  - `worst_case_complexity.png`

## How to Compile to PDF
1. **Overleaf (Recommended):** Upload the `paper_manuscript/` folder (or `ieee_manuscript.tex` + `figures/`) to Overleaf and click **Recompile** (`pdfLaTeX`).
2. **Local TeX Live / MiKTeX:**
   ```bash
   pdflatex ieee_manuscript.tex
   pdflatex ieee_manuscript.tex
   ```
