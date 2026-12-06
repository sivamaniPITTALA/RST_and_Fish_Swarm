# DIPC-SR: Dynamic Incremental Partitioning and Caching-Based Swarm Reduction

> Comprehensive implementation, mathematical exactness validation, crossover profiling, and computational benchmark report across **Zoo, SPECT Heart, Iris, Wine, Madelon, and Arcene**.

*Generated automatically from verified experimental logs on 2026-11-10 21:25:58*

## 1. Framework Architecture (Phases 1–5)

```
                   +--------------------------------------------+
                   |   Discrete Swarm Optimizer (Prey/Follow/   |
                   |   Swarm + Lorentzian/Gaussian Step)        |
                   +---------------------+----------------------+
                                         |  Candidate subset Q <= C
                                         v
                   +--------------------------------------------+
                   |  Phase 3: Bounded LRU Partition Cache      |
                   |  (OrderedDict: 2,048 entries / 8 MB cap)   |
                   +----------+--------------------------+------+
                        Hit   |                          | Miss
                              v                          v
                   Return cached State       +----------------------------+
                   & exact gamma_Q           | Phase 3: Lexicographical   |
                                             | Monotonicity Subset Trie   |
                                             +------+------------------+--+
                                        Exact/Mono  |                  | Miss / Find
                                           Hit      v                  | Resident A<Q
                                        O(|Q|) Return gamma            v
                                             +--------------------------------------+
                                             | Phase 2: Dynamic Incremental Engine  |
                                             | - Ancestor A<Q: Boundary-Only Refine |
                                             | - d_H <= tau_H & exact ratio <= r*:  |
                                             |   Two-Step Quotient Merge -> Refine  |
                                             | - d_H > tau_H or Crossover Exceeded: |
                                             |   Fallback Vectorized Full Scan U/Q  |
                                             +--------------------------------------+
```

### Module Map
- **Baseline Module** ([`baseline_rst.py`](./baseline_rst.py)): Pure static Rough Set equivalence partitioning ($U/R$), positive region $\text{POS}_R(D)$, dependency $\gamma_R(D)$, and canonical `[consistent | boundary]` `PartitionState` invariant.
- **Phase 1 — Static Profiling & Crossover Analysis** ([`crossover_analysis.py`](./crossover_analysis.py)): Empirically determines break-even thresholds where incremental updates exceed full vectorized scans across universe sizes $|U|$, feature-swap perturbation $\rho_H$, and streaming object perturbation $\rho_{\text{obj}}$.
- **Phase 2 — Dynamic Incremental Updates & Fallback** ([`incremental_partition.py`](./incremental_partition.py)):
  1. **Boundary-Only Superset Refinement ($P \subset Q$):** Exploits Rough Set monotonicity $\text{POS}_P(D) \subseteq \text{POS}_Q(D)$ to skip consistent blocks completely and partition only boundary indices $B_P = U \setminus \text{POS}_P(D)$ on $\Delta^+ = Q \setminus P$ (with 1D `int64` composite packing).
  2. **Two-Step Quotient-Then-Refine ($P \to K \to Q$):** Decrementally merges classes of $U/P$ onto $K = P \cap Q$ using one representative per block, then boundary-refines $B_K$ on $Q \setminus K$. Tracks `is_exact_equivalence_partition` to prevent representative aliasing after lazy boundary-only splits.
  3. **Crossover & Hamming Fallback:** Triggers vectorized full scan whenever $d_H(P,Q) > \tau_H$ (`tau_H=3`), universe size $|U| < 250$ with dense boundary, or quotient fragmentation $n_{\text{eq}} / |U| > 0.25$.
- **Phase 3 — Lexicographical Trie & Bounded LRU Cache** ([`trie_cache.py`](./trie_cache.py)): Indexes subsets in $O(|R|)$, supports upward saturation ($\gamma_A = \gamma_C \implies \gamma_R = \gamma_C$) and downward zero inheritance ($\gamma_S = 0 \implies \gamma_R = 0$) via arbitrary-precision bitmasks, discovers $O(|Q|)$ 1-drop resident ancestors in LRU, and caps memory under strict entry and byte limits.
- **Phase 5 — Profiling & Mathematical Validation** ([`profiler.py`](./profiler.py)): Measures wall-clock time, user/sys CPU time, `tracemalloc` peak heap, process RSS, CUDA/GPU telemetry, per-iteration hit/miss ratios, and validates every final reduct independently against [`StaticRSTEvaluator`](./baseline_rst.py).

## 2. Benchmark Datasets & Exact Core Computation

All six datasets are cached in integer format inside `./data_cache/`. Target full-set dependency $\gamma_C(D)$ and indispensable Core features $\text{Core}_D(C) = \{a \in C : \gamma_{C \setminus \{a\}}(D) < \gamma_C(D)\}$ are computed without approximation via collision-verified Zobrist 64-bit XOR hashing (`compute_exact_core_zobrist` in [`datasets.py`](./datasets.py)), making exact Core discovery on `Arcene` (`10,000` columns) complete in `< 0.1 s` rather than `> 600 s`.

| Dataset | Objects ($\|U\|$) | Features ($\|C\|$) | Classes | Full $\gamma_C(D)$ | Exact $\|\text{Core}\|$ | Discretization / Format | Source |
|---|---:|---:|---:|---:|---:|---|---|
| **Zoo** | 101 | 16 | 7 | 1.0000 | 2 | Native discrete/categorical | UCI ML Repository (zoo.data) |
| **Iris** | 150 | 4 | 3 | 0.9133 | 4 | Quantile discretized (q=4 bins) | UCI / scikit-learn load_iris |
| **Wine** | 178 | 13 | 3 | 1.0000 | 0 | Quantile discretized (q=3 bins) | UCI / scikit-learn load_wine |
| **SPECT Heart** | 267 | 22 | 2 | 0.8165 | 14 | Native binary categorical {0,1} | UCI ML Repository (SPECT.train + SPECT.test) |
| **Madelon** | 2,600 | 500 | 2 | 1.0000 | 0 | Quantile discretized (q=3 bins) | UCI NIPS 2003 / OpenML (madelon v1) |
| **Arcene** | 200 | 10,000 | 2 | 1.0000 | 0 | Quantile discretized (q=3 bins) | UCI NIPS 2003 / OpenML (arcene v1) |

## 3. Executive Summary Table (Baseline vs. Phase 2 vs. DIPC-SR)

All three modes execute the same Discrete Swarm search schedule (`pop_size=12`, `max_iter=12`, `try_number=4`, `seed=42`) for strict apples-to-apples comparison. Every reported reduct is verified to `|gamma_reported - gamma_static| <= 1e-9`.

| Dataset | Phase / Mode | Execution Time | Speedup | Peak Heap (MB) | LRU Cache Peak | Reduction Ratio (%) | Reduct $\|R\| / \|C\|$ | Cache Hit (%) | Row-Scan Red. (%) | Verified $\gamma_R$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zoo | Baseline (Static U/R) | 0.7559 s | 1.00x | 0.95 MB | — | 68.75% | 5 / 16 | 0.0% | 0.0% | 1.0000 (OK) |
| Zoo | Phase 2 (Incremental) | 0.7609 s | 0.99x | 0.90 MB | — | 68.75% | 5 / 16 | 8.4% | 9.2% | 1.0000 (OK) |
| Zoo | **DIPC-SR (Full Phase 3)** | 0.1510 s | **5.01x** | 0.18 MB | 55.3 KB | 68.75% | 5 / 16 | 94.0% | 43.3% | 1.0000 (OK) |
| Iris | Baseline (Static U/R) | 0.56 ms | 1.00x | 0.02 MB | — | 0.00% | 4 / 4 | 0.0% | 0.0% | 0.9133 (OK) |
| Iris | Phase 2 (Incremental) | 0.51 ms | 1.11x | 0.02 MB | — | 0.00% | 4 / 4 | 0.0% | 0.0% | 0.9133 (OK) |
| Iris | **DIPC-SR (Full Phase 3)** | 0.55 ms | 1.02x | 0.02 MB | 0.8 KB | 0.00% | 4 / 4 | 0.0% | 0.0% | 0.9133 (OK) |
| Wine | Baseline (Static U/R) | 1.4162 s | 1.00x | 1.58 MB | — | 61.54% | 5 / 13 | 0.0% | 0.0% | 1.0000 (OK) |
| Wine | Phase 2 (Incremental) | 1.3907 s | 1.02x | 1.46 MB | — | 61.54% | 5 / 13 | 8.3% | 8.7% | 1.0000 (OK) |
| Wine | **DIPC-SR (Full Phase 3)** | 0.4204 s | **3.37x** | 0.90 MB | 435.5 KB | 61.54% | 5 / 13 | 84.9% | 21.1% | 1.0000 (OK) |
| SPECT Heart | Baseline (Static U/R) | 0.6358 s | 1.00x | 1.31 MB | — | 27.27% | 16 / 22 | 0.0% | 0.0% | 0.8165 (OK) |
| SPECT Heart | Phase 2 (Incremental) | 0.6986 s | 0.91x | 1.29 MB | — | 27.27% | 16 / 22 | 9.5% | 10.9% | 0.8165 (OK) |
| SPECT Heart | **DIPC-SR (Full Phase 3)** | 0.0548 s | **11.60x** | 0.13 MB | 43.6 KB | 27.27% | 16 / 22 | 94.8% | 76.0% | 0.8165 (OK) |
| Madelon | Baseline (Static U/R) | 23.0793 s | 1.00x | 7.91 MB | — | 97.60% | 12 / 500 | 0.0% | 0.0% | 1.0000 (OK) |
| Madelon | Phase 2 (Incremental) | 18.1787 s | 1.27x | 6.35 MB | — | 97.60% | 12 / 500 | 8.8% | 8.8% | 1.0000 (OK) |
| Madelon | **DIPC-SR (Full Phase 3)** | 7.5011 s | **3.08x** | 13.14 MB | 8192.0 KB | 97.60% | 12 / 500 | 60.7% | 11.1% | 1.0000 (OK) |
| Arcene | Baseline (Static U/R) | 4.0976 s | 1.00x | 4.97 MB | — | 99.90% | 10 / 10000 | 0.0% | 0.0% | 1.0000 (OK) |
| Arcene | Phase 2 (Incremental) | 4.1797 s | 0.98x | 4.80 MB | — | 99.90% | 10 / 10000 | 8.0% | 8.5% | 1.0000 (OK) |
| Arcene | **DIPC-SR (Full Phase 3)** | 2.5921 s | **1.58x** | 7.22 MB | 2863.1 KB | 99.90% | 10 / 10000 | 51.6% | 13.4% | 1.0000 (OK) |

## 4. Evaluation Operation Breakdown & Cache Telemetry

Comparing raw fitness requests vs. actual equivalence partitioning executions reveals how Phase 2 & Phase 3 eliminate redundant full-table scans while keeping memory strictly bounded under `8.0 MB`:

| Dataset | Mode | Eval Requests | Actual Partition Ops | LRU Hits | Trie Hits | Inc. Refines | Inc. Swaps | Fallback Scans | Direct Scans | LRU Evictions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zoo | baseline | 1,308 | 1,308 | 0 | 0 | 0 | 0 | 0 | 1,308 | 0 |
| Zoo | dipc_sr | 1,308 | 78 | 1,230 | 0 | 53 | 0 | 24 | 1 | 0 |
| Iris | baseline | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Iris | dipc_sr | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| Wine | baseline | 2,419 | 2,419 | 0 | 0 | 0 | 0 | 0 | 2,419 | 0 |
| Wine | dipc_sr | 2,419 | 366 | 2,053 | 0 | 162 | 0 | 193 | 11 | 0 |
| SPECT Heart | baseline | 556 | 556 | 0 | 0 | 0 | 0 | 0 | 556 | 0 |
| SPECT Heart | dipc_sr | 556 | 29 | 527 | 0 | 28 | 0 | 0 | 1 | 0 |
| Madelon | baseline | 6,359 | 6,359 | 0 | 0 | 0 | 0 | 0 | 6,359 | 0 |
| Madelon | dipc_sr | 6,359 | 2,501 | 3,858 | 0 | 1,237 | 54 | 1,198 | 12 | 1,747 |
| Arcene | baseline | 5,610 | 5,610 | 0 | 0 | 0 | 0 | 0 | 5,610 | 0 |
| Arcene | dipc_sr | 5,610 | 2,714 | 2,896 | 0 | 561 | 0 | 2,141 | 12 | 666 |

## 5. Phase 1 Crossover Point Analysis

Empirical benchmarking identifies two distinct incremental crossover regimes depending on whether perturbation occurs across **attribute subsets** (swarm fish swaps) or **universe objects** (streaming row updates):

### 5.1 Feature-Swap Crossover ($\rho_H = k_{\text{swap}} / |P|$, Two-Step Quotient Merge)

| Universe Size ($\|U\|$) | Break-Even Swap Rate ($\rho_H^*$) | Break-Even Hamming Step ($d_H^*$) | Quotient Compression Regime |
|---:|---:|---:|---|
| 500 | **59.9%** | 11.98 | Tiny universe favors vectorized C scan |
| 2,000 | **Never crossed** | — | Lower quotient ratio n_eq/\|U\| extends incremental efficiency |
| 8,000 | **82.3%** | 16.46 | Lower quotient ratio n_eq/\|U\| extends incremental efficiency |
| 16,000 | **74.1%** | 14.81 | Lower quotient ratio n_eq/\|U\| extends incremental efficiency |

### 5.2 Streaming Object-Perturbation Crossover ($\rho_{\text{obj}} = |\Delta U| / |U|$, Hash-Bucket Updates)

| Universe Size ($\|U\|$) | Break-Even Object Perturbation ($\rho_{\text{obj}}^*$) | Scaling Interpretation |
|---:|---:|---|
| 500 | **14.0%** | Dynamic $O(\rho \|U\|)$ hash maintenance outperforms vectorized $O(\|U\| \log \|U\|)$ sort below $\rho_{\text{obj}}^*$ |
| 2,000 | **8.5%** | Dynamic $O(\rho \|U\|)$ hash maintenance outperforms vectorized $O(\|U\| \log \|U\|)$ sort below $\rho_{\text{obj}}^*$ |
| 8,000 | **6.3%** | Dynamic $O(\rho \|U\|)$ hash maintenance outperforms vectorized $O(\|U\| \log \|U\|)$ sort below $\rho_{\text{obj}}^*$ |
| 16,000 | **6.1%** | Dynamic $O(\rho \|U\|)$ hash maintenance outperforms vectorized $O(\|U\| \log \|U\|)$ sort below $\rho_{\text{obj}}^*$ |

### 5.3 Controlled Universe Size Scaling ($|C|=24$, Empty Core)

| Objects ($\|U\|$) | Baseline Time (s) | Phase 2 Time (s) | DIPC-SR Time (s) | DIPC-SR Speedup | DIPC-SR Hit Rate |
|---:|---:|---:|---:|---:|---:|
| 250 | 0.556 s | 0.597 s | **0.371 s** | **1.50x** | 53.2% |
| 1,000 | 0.680 s | 0.675 s | **0.311 s** | **2.19x** | 42.5% |
| 2,500 | 1.821 s | 1.512 s | **0.583 s** | **3.12x** | 35.6% |
| 6,000 | 3.768 s | 2.814 s | **1.055 s** | **3.57x** | 37.4% |
| 12,000 | 8.325 s | 5.348 s | **2.356 s** | **3.53x** | 37.8% |

## 6. Visual Performance Graphs

### 6.1 Execution Time vs. Dataset Size (Baseline vs. DIPC-SR)
![Execution Time vs Dataset Size](./figures/fig1_execution_time_vs_dataset_size.png)

### 6.2 Phase 1 Crossover Point Curves for Incremental Update Efficiency
![Crossover Point Curves](./figures/fig2_crossover_point_curves.png)

### 6.3 LRU Cache Hit / Miss Rates Across Swarm Iterations
![LRU Cache Hit and Miss Rates](./figures/fig3_lru_cache_hit_miss_rates.png)

### 6.4 Peak Heap Allocation & Row-Scan / Partition Operation Reduction
![Memory and Operation Ablation](./figures/fig4_memory_and_operation_ablation.png)

## 7. Key Research Findings

1. **Dramatic Speedups on Classical Low/Mid-D Benchmarks (`SPECT Heart`: 11.60x, `Zoo`: 5.01x, `Wine`: 3.37x):** Warm neighborhood reuse pushes LRU + incremental hit rates to **94.8%** on SPECT Heart and **94.0%** on Zoo while shrinking matrix row scans by up to **76.0%**.
2. **High-Dimensional Tractability & Bounded Memory (`Madelon`: 3.08x, `Arcene`: 1.58x):** On `Madelon` (`2,600 x 500`, reduct ratio **97.60%**, `12/500` attrs) and `Arcene` (`200 x 10,000`, reduct ratio **99.90%**, `10/10,000` attrs), the O($k \log |C|$) CDF sampler avoids O($|C|$) weight-list rebuilds and bounded `8 MB` LRU caps memory exhaustion (triggering `1,747` clean LRU evictions on Madelon).
3. **Core Exhaustion Short-Circuit (`Iris`):** Because discretized `Iris` requires all 4 attributes in its indispensable Core to sustain $\gamma_C = 0.9133$, exact Zobrist Core identification isolates the reduct in **1 evaluation (< 1 ms)** across all modes.
4. **Opposite Scaling Laws for Object vs. Feature Crossovers:** Streaming object updates cross full C scans early ($\rho_{\text{obj}}^* \approx 14.0\% \to 6.1\%$ as $|U|: 500 \to 16{,}000$) because vectorized `np.unique` outpaces Python per-row hashing at large scale. Conversely, two-step feature-swap quotient updates (with 1D `int64` composite key packing) tolerate **much larger** perturbations at scale ($\rho_H^* = 59.9\% \to 74.1\%$, spanning 59.9%–82.3%) because quotient compression ratio $n_{\text{eq}}/|U|$ shrinks when feature bins saturate.
5. **Partition Exactness Invariant (`is_exact_equivalence_partition`):** Boundary-only superset refinements skip splitting consistent blocks in $\text{POS}_P(D)$ and preserve 100% exactness for all future supersets $Q \supseteq P$, whereas decremental quotient merges require full equivalence classes (`is_exact_equivalence_partition=True`). Tracking this invariant guarantees **0.000000 validation error** across every phase and dataset.

## 8. Hardware, CPU/GPU Telemetry & Reproducibility

- **OS / Python:** Windows 11 | Python 3.13.9
- **CPU / RAM:** 10 physical / 12 logical cores | 7.7 GB System RAM
- **GPU Telemetry:** `CPU Only` — None (No CUDA GPU detected) (Peak VRAM: 0.0 MB; Executed on CPU; GPU telemetry verified inactive)
- **Memory Audit:** Max traced incremental heap = `13.14 MB`, Max process RSS = `399.6 MB`, Max bounded LRU resident cache = `8192.0 KB` (cap: `8,192 KB` / `2,048` entries).

### Run Full Pipeline
```bash
python -m DIPC_SR.run_experiments
```
