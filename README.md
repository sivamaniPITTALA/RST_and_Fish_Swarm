# Rough Set Theory, Fish Swarm Optimization & Differentiable Fuzzy-Rough Feature Selection (`Diff-FRS-Landmark`)

**Author:** Sivamani Pittala  
**Affiliation:** School of Computer and Information Sciences, University of Hyderabad  

> **IEEE TKDE Manuscript & Benchmark Status:** Complete verified evaluation (`paper_manuscript/diff_frs_manuscript.pdf`, **13 pages**) and cached model/baseline checkpoints (`saved_models/`) are up to date. See **[docs/RESUME_TOMORROW_LAPTOP.md](docs/RESUME_TOMORROW_LAPTOP.md)** for the full session status and **[RESULT.md](RESULT.md)** for complete verified tables.

This repository spans discrete Rough Set Fish Swarm optimization (`RFSA-RST`, `DIPC-SR`, `NSB-FSA`) and the unified differentiable fuzzy-rough architecture **Diff-FRS-Landmark** (`paper_manuscript/diff_frs_manuscript.pdf`).

### Diff-FRS-Landmark Highlights (`algorithms/diff_frs_landmark.py`)
- **Unified Subspace & Sparse COO Engine:** Frozen QR-orthonormal randomized-SVD subspace $V \in \mathbb{R}^{D\times r}$ ($V^\top V = I_r$, orthogonality drift $2.53 \times 10^{-7}$), 2D sparse-dense $\mathrm{spmm}$ and $r\times r$ Gram contractions capping saved autograd intermediates at **`54.74 MB`** at $D = 100{,}000$ (`46.8x` below 3D broadcasting).
- **Theory Verified (`benchmarks/run_theory_verification.py`):** Non-vacuous empirical-norm Theorem 1 Rademacher bound (`0.7309 < 1` at $N=2{,}000$, `0.8171 < 1` at $N_{\mathrm{tr}}=1{,}600$), Theorem 2 frozen-$V$ subspace approximation, Theorem 3 detached-$\tilde{\Omega}_t$ XOR convergence, and Proposition 1 $\mathcal{O}(1/\sqrt{T})$ stationarity rate (`0.00598 -> 0.00219`).
- **Two-Tier Active-Gate Canonical Deduplication + A-Priori Metric Switch:** Ranks #1 of 13 selectors on both **`Madelon-UCI`** (`87.05%` `LGBM`, `88.25%` `RF`, $\hat{\Phi}=0.979$) and **`Arcene`** (`78.00%` `LGBM`, `81.00%` `RF`), and resolves 26-class **`ISOLET`** (`82.31%` `LGBM`, $\bar{\rho}=0.233$).
- **Fast Cached Re-runs (`benchmarks/run_tkde_overhaul_suite.py`):** Preserves cached 12-baseline results by default unless `--recompute-baselines` is passed, with parallelized Step 4 (`ProcessPoolExecutor`).

---

## Project Directory Structure

```text
RST_and_Fish_Swarm/
├── README.md                       # You are here — Master project navigation guide
├── RESULT.md                       # Master empirical benchmark results (Tables 1–6)
│
├── algorithms/                     # Core RST primitives & metaheuristic implementations
│   ├── rst_core.py                 # Exact RST dependency, Core discovery, FastRSTEvaluator
│   ├── fsa_rst.py                  # Base RFSA-RST (Artificial Fish Swarm)
│   ├── fsa_memory_rst.py           # RFSA-Memory & RFSA-MG (Memoized + Modified Greedy)
│   ├── nsb_fsa.py                  # NSB-FSA (Negative-State Boundary FSA + Hamming Hash + Majority Voting)
│   ├── ga_rst.py                   # Restrained Genetic Algorithm (RGA-RST)
│   ├── pso_rst.py                  # Binary Particle Swarm Optimization (PSO-RST)
│   ├── aso_rst.py                  # Ant/Swarm Optimization baseline
│   └── aco_rst.py                  # Ant Colony Optimization wrapper
│
├── DIPC_SR/                        # Dynamic Incremental Partitioning & Caching (DIPC-SR) package
│   ├── datasets.py                 # Unified dataset loaders (Zoo, Iris, Wine, SPECT, Madelon, Arcene)
│   ├── dipc_optimizer.py           # Full DIPC-SR Swarm Optimizer
│   ├── incremental_partition.py    # Phase 2 dynamic boundary-only & quotient-merge evaluator
│   ├── trie_cache.py               # Phase 3 Lexicographical Monotonicity Trie & Bounded LRU Cache
│   ├── baseline_rst.py             # Static U/R baseline evaluator
│   ├── crossover_analysis.py       # Phase 1 crossover point analysis
│   ├── profiler.py                 # Memory, row-scan, and timing profiler
│   ├── run_experiments.py          # Full DIPC-SR experiment suite
│   ├── data_cache/                 # Cached .npz datasets
│   ├── figures/                    # DIPC-SR generated plots
│   ├── results/                    # DIPC-SR raw CSV/JSON outputs
│   └── README.md                   # Detailed DIPC-SR architecture & benchmark guide
│
├── benchmarks/                     # Experiment runners & comparative evaluation scripts
│   ├── run_research_remediation_benchmarks.py  # Full 10-trial suite, Wilcoxon tests, 10-fold CV
│   ├── benchmark_fish_swarm_exclusive.py       # Head-to-head Fish Swarm models (RFSA vs DIPC-SR vs NSB-FSA)
│   ├── benchmark_high_dimensional_rfsa_dipc.py # High-D scaling (Madelon 500, Arcene 10,000)
│   ├── run_phase_ablation_study.py             # Modular DIPC-SR phase ablation benchmark
│   ├── run_ml_madelon_arcene.py                # Downstream ML validation (Madelon & Arcene)
│   ├── run_nsb_fsa_arcene_and_ml.py            # NSB-FSA Arcene & downstream ML validation
│   └── ...                                     # Additional comparison & report generators
│
├── notebooks/                      # Interactive Jupyter notebooks & builder scripts
│   ├── final_Rough_Set_Theory_and_Fish_Swarm.ipynb  # Complete remediated thesis notebook
│   ├── Rough_Set_Theory_and_Fish_Swarm.ipynb        # Original notebook (+ Section 8 NSB-FSA)
│   └── ...                                          # Notebook build & execution utilities
│
├── results/                        # Empirical CSV outputs from benchmarks
├── images/                         # Publication-quality comparison plots & dashboards
├── docs/                           # Technical reports, math derivations, & tracing guides
│   ├── DIPC_SR_and_All_Models_Explained.md
│   ├── DIPC_SR_PHASE_ABLATION_README.md
│   ├── step_by_step_fsa_tracing_toy_dataset.md
│   ├── fsa_equations_and_gamma_inspection.md
│   ├── computational_time_profiling_report.md
│   ├── high_dimensional_benchmark_report.md
│   ├── research_remediation_and_defense.md
│   ├── ruthless_peer_review_critique.md
│   └── PROJECT_JOURNEY.md
│
├── thesis_deliverables/            # LaTeX paper, PDF, and defense PowerPoint decks
│   ├── main.tex
│   ├── Rough_Set_Theory_and_Fish_Swarm.pdf
│   ├── Rough_Set_Theory_and_Fish_Swarm_Defense_Presentation.pptx
│   └── create_thesis_presentation_pptx.py
│
├── references/                     # Literature PDFs & foundational RST materials
│   ├── research papers/
│   └── basics/
│
└── archive/                        # Backups, autosaved files, & superseded duplicates
```

---

## Quick Start

Run any benchmark directly from the project root:

```bash
# Run Diff-FRS-Landmark unit tests, theory verification, & TKDE overhaul benchmarks
python -m unittest tests/test_diff_frs_enhancements.py -v
python benchmarks/run_theory_verification.py
python benchmarks/run_tkde_overhaul_suite.py

# Run exclusive Fish Swarm comparison (RFSA-RST, RFSA-Memory, RFSA-MG, DIPC-SR, NSB-FSA)
python benchmarks/benchmark_fish_swarm_exclusive.py

# Run full remediation benchmark suite
python benchmarks/run_research_remediation_benchmarks.py

# Run DIPC-SR phase ablation study
python benchmarks/run_phase_ablation_study.py
```

For full numerical tables and empirical findings, see **[RESULT.md](RESULT.md)**.
