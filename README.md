# Rough Set Theory & Fish Swarm Optimization — M.Tech Thesis Research

**Author:** Sivamani Pittala  
**Affiliation:** Department of Computer and Information Sciences, University of Hyderabad  

This repository is organized into clean, purpose-specific directories for algorithm development, benchmarking, notebooks, documentation, and thesis deliverables.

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
# Run exclusive Fish Swarm comparison (RFSA-RST, RFSA-Memory, RFSA-MG, DIPC-SR, NSB-FSA)
python benchmarks/benchmark_fish_swarm_exclusive.py

# Run full remediation benchmark suite
python benchmarks/run_research_remediation_benchmarks.py

# Run DIPC-SR phase ablation study
python benchmarks/run_phase_ablation_study.py
```

For full numerical tables and empirical findings, see **[RESULT.md](RESULT.md)**.
