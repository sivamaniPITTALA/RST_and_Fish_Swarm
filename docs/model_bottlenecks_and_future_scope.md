# Model-by-Model Bottlenecks & Future Scope

**Project:** Rough Set Theory-Based Attribute Reduction & Fish Swarm Optimization  
**Datasets Covered:** Iris ($150 \times 4$), Zoo ($101 \times 16$), Wine ($178 \times 13$), SPECT Heart ($267 \times 22$), Madelon ($2,600 \times 500$), Arcene ($200 \times 10,000$)

---

## 1. `RFSA-RST` (Base Literature Artificial Fish Swarm Algorithm)

### Key Bottlenecks
1. **Combinatorial Layer Explosion & 64-Bit Overflow (`DetoCo`):**
   - Level-by-level search ($m = 1, 2, \dots, |C|$) combined with combinatorial unranking (`DetoCo`) overflows 64-bit integer registers when $|C| > 64$ and times out (`> 120 s`) on high-dimensional spaces like Madelon ($|C| = 500$).
2. **Zero Evaluation Memoization:**
   - Re-computes full-table equivalence partitions $U / \text{IND}(R)$ from scratch on every fish evaluation, even when multiple fish visit identical feature subsets.
3. **Crowding Factor Choking (Literature Eq. 5 & 6):**
   - Original formulation $\sigma Y_i < Y_c / n_f$ halts cooperative swarming whenever $n_f \ge 2$ (fixed in this project via density normalization $\sigma \cdot \frac{n_f}{N} \cdot Y_i < Y_{\text{target}}$).

### Future Scope
- Replace fixed level-by-level cardinality sweeps with adaptive multi-scale jumps guided by Core and discernibility heuristics.
- Hybridize with GPU-accelerated parallel equivalence-class hashing for large $|U|$.

---

## 2. `RFSA-Memory` (Memoized Fish Swarm Algorithm)

### Key Bottlenecks
1. **Full-Universe Scans on Cache Misses:**
   - While exact-subset hashing eliminates duplicate evaluations (cutting ~33%–36% of evaluations on Madelon/Arcene), every **uncached** candidate still runs a full `np.unique` over all $|U|$ objects (5.10 s on Madelon, 10.00 s on Arcene).
2. **Unbounded Hash Dictionary Growth:**
   - Without an eviction policy, storing every visited tuple across long runs increases heap footprint on large feature spaces.
3. **No Structural/Monotonicity Reuse:**
   - Does not exploit subset-superset relationships ($P \subset Q \implies \text{POS}_P(D) \subseteq \text{POS}_Q(D)$) to avoid re-scanning already-consistent objects.

### Future Scope
- Replace unbounded `dict` memoization with a byte-budgeted LRU or Bloom-filter-assisted cache.
- Incorporate partial-match / superset inheritance so uncached supersets of saturated subsets skip evaluation completely.

---

## 3. `RFSA-MG` (Proposed Hybrid: RFSA-Memory + Modified Greedy Pruning)

### Key Bottlenecks
1. **Upstream Search Cost Dominates Runtime:**
   - `RFSA-MG` inherits the exact same cache-miss scan bottleneck as `RFSA-Memory` (5.19 s on Madelon, 10.78 s on Arcene) before post-processing backward pruning even begins.
2. **Attribution Sensitivity (Ablation Finding):**
   - As shown in `RESULT.md` Table 2, pairing `PSO` (`PSO-MG`) or `RGA` (`RGA-MG`) with backward pruning yields nearly identical minimal reduct sizes (`5` on Zoo, `16` on SPECT, `4` on Iris), meaning the minimality gain comes largely from the deterministic greedy pruning pass rather than the swarm alone.
3. **Sequential Backward Pruning Overhead:**
   - Dropping attributes one by one in `prune_reduct_greedy` requires $O(|R|^2)$ sequential dependency checks when the initial swarm subset is oversized.

### Future Scope
- Parallelize the candidate-removal checks inside backward greedy pruning across CPU threads.
- Use feature-importance scores (e.g., mutual information or 1D conditional purity) to order backward pruning candidates so redundant features are dropped first.

---

## 4. `RGA-RST` & `RGA-MG` (Restrained Genetic Algorithm)

### Key Bottlenecks
1. **Population Diversity Loss & Premature Convergence:**
   - Crossover and mutation over fixed-cardinality subsets frequently revisit identical chromosomes, leading to higher variance on multi-modal datasets like Wine (`5.30 ± 0.48` for `RGA-RST`).
2. **Full-Scan Fitness Evaluation:**
   - Each chromosome evaluation performs a full $U / \text{IND}(R)$ scan without boundary pruning or incremental quotient updates.

### Future Scope
- Integrate incremental boundary caching into GA fitness evaluation.
- Replace uniform crossover with discernibility-aware crossover that preserves Core and high-significance blocks.

---

## 5. `PSO-RST` & `PSO-MG` (Binary Particle Swarm Optimization)

### Key Bottlenecks
1. **Sub-Optimal Cardinality Without Pruning:**
   - Continuous sigmoid velocity updates oscillate around redundant features (`5.60 ± 0.52` on Wine, `16.10 ± 0.32` on SPECT Heart) because binary PSO lacks an explicit cardinality-reduction pressure.
2. **Dense $N \times D$ Velocity Matrix:**
   - Maintaining continuous float velocity vectors of size $|C|$ per particle scales poorly when $|C| = 10,000$ (Arcene).

### Future Scope
- Adopt sparse binary PSO representations (index sets instead of dense float arrays) for ultra-high-dimensional datasets.
- Add adaptive L1-style cardinality penalty directly into the fitness objective.

---

## 6. `QuickReduct` & `BE-C` (Deterministic Greedy Baselines)

### Key Bottlenecks
1. **Single-Path Local Traps:**
   - `QuickReduct` (forward) and `BE-C` (backward) follow a single deterministic path; on datasets with strong feature interactions (e.g., Zoo, Wine), they get trapped in slightly larger local optima (`6.00` instead of `5.00`).
2. **No Multi-Modal Diversity:**
   - Always produce one fixed reduct, offering no alternative minimal subsets tailored to different downstream classifiers (SVM vs. Random Forest vs. KNN).

### Future Scope
- Use beam search (top-$k$ greedy paths) or randomized greedy restarts (GRASP) to escape local traps while preserving sub-10 ms speed.

---

## 7. `DIPC-SR` (Dynamic Incremental Partitioning & Caching-Based Swarm Reduction)

### Key Bottlenecks
1. **Tree & Quotient Bookkeeping Overhead on Small/Medium Datasets:**
   - Building and traversing `LexicographicalSubsetTrie` nodes, `BoundedLRUPartitionCache` byte accounting, and 2-step quotient merges makes `DIPC-SR` slower than flat evaluators on small datasets (Iris: `0.289 s`, Wine: `0.325 s`, Zoo: `0.120 s` vs. `0.012–0.024 s` for `RFSA-Memory` / `NSB-FSA`).
2. **Fallback Full Scans on Large Hamming Jumps ($d_H > 3$):**
   - When exploratory swarm jumps exceed `hamming_threshold = 3`, Phase 1 crossover logic falls back to full `np.unique` scans (`crossover_quotient_ratio = 0.25`, `crossover_boundary_ratio = 0.85`).
3. **Memory Footprint of `PartitionState` Arrays:**
   - Storing full `block_ids` and `boundary_indices` arrays in the LRU cache requires strict byte-cap management (`8 MB`) and triggers cache evictions on large-$|U|$ runs.

### Future Scope
- **Adaptive Mode Bypass:** Automatically disable Trie/quotient-merge machinery when $|U| \cdot |C| < 10^4$ and route directly to a flat hash evaluator.
- **Compressed Bitset / Roaring Bitmap Partitions:** Replace `int32` `block_ids` arrays with compressed bitmaps to fit 10x more states inside the 8 MB LRU budget.
- **Parallel Batch Swarm Evaluation:** Evaluate all $N$ fish in a generation concurrently using vectorized or multiprocessing workers sharing a read-only Trie.

---

## 8. `NSB-FSA` (Negative-State Boundary Fish Swarm Optimization)

### Empirical Bottleneck Timing Breakdown (Measured via Section 13 Checkpoints)

| Dataset | Total (ms) | Hamming Distance | Hash Lookups | Boundary Updates | Initial/Scratch | Swarm/Voting Loop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Iris** ($150 \times 4$) | `0.327` | `0.00%` | `0.67%` | `0.00%` | `86.17%` | `13.16%` |
| **Zoo** ($101 \times 16$) | `11.293` | `3.83%` | `1.23%` | `40.00%` | `4.25%` | `50.69%` |
| **Wine** ($178 \times 13$) | `13.312` | `4.17%` | `1.20%` | `56.55%` | `3.18%` | `34.90%` |
| **SPECT Heart** ($267 \times 22$) | `12.644` | `4.63%` | `1.44%` | `31.16%` | `7.55%` | `55.23%` |
| **Madelon** ($2,600 \times 500$) | `341.296` | `0.36%` | `0.09%` | **`76.06%`** | `19.65%` | `3.83%` |
| **Arcene** ($200 \times 10,000$) | `620.595` | `1.28%` | `0.10%` | `32.24%` | `22.71%` | **`43.66%`** |

### Key Bottlenecks Identified
1. **Boundary Partition Updates (`np.unique` on `ancestor.boundary`) — Dominant on Large-$|U|$ (Madelon: `76.06%`):**
   - `Hamming distance` (`0.36%–4.63%`) and `Hash table lookups` (`0.09%–1.44%`) are practically free. The real compute cost on datasets with many objects like Madelon ($|U|=2,600$) is `np.unique(..., axis=0)` inside `_partition_scratch` during boundary refinement (`259.58 ms` out of `341.30 ms`).
2. **Dense Feature Loops in Swarming & Voting — Dominant on Ultra-High-$|C|$ (Arcene: `43.66%`):**
   - On Arcene ($|C|=10,000$), `270.98 ms` (`43.66%`) is spent in Python loops iterating `for feat in non_core` (10,000 iterations per neighbor-center build) and scanning `range(self.n_features)` during majority voting.
3. **Low Exact Cache Hit Rate on High-D Exploration:**
   - On Madelon (`2.33` hits / `136.67` misses) and Arcene (`2.00` hits / `152.00` misses), high dimensionality causes fish to explore distinct subsets, making exact hash hits rare (though boundary refinement still fires on `~83%–93%` of misses).
4. **Slightly Larger Reducts on Multi-Modal Small Datasets:**
   - Majority voting across diverse elites occasionally retains 1 extra attribute compared to `RFSA-MG` / `DIPC-SR` (Wine: `6.20` vs `5.00`; Zoo: `5.30` vs `5.00`).

### Future Scope
1. **Vectorized / Sparse Bitwise Swarming & Voting (Fixes Arcene `43.66%` Overhead):**
   - Replace `for feat in non_core` loops with `mask_to_indices()` (iterating only over set bits $O(|R|)$ instead of $O(|C|)$) during center-mask construction and majority voting—cutting Arcene's `271 ms` loop overhead down to `< 5 ms`.
2. **1D Hash-Bucket Equivalence Partitioning Instead of `np.unique(..., axis=0)` (Fixes Madelon `76.06%` Overhead):**
   - Replace `np.unique` row sorting ($O(|B_P| \log |B_P|)$) with vectorized Zobrist/polynomial rolling hashes + `np.bincount` / radix grouping ($O(|B_P|)$) for boundary updates.
3. **Weighted / Cardinality-Penalized Majority Voting:**
   - Weight each elite fish's vote by $1 / |X_k|$ so smaller minimal reducts dominate the consensus vote, tightening Wine/Zoo cardinality to match `5.00`.
4. **Neighborhood & Fuzzy Rough Set Extensions:**
   - Extend `NSB-FSA` from discrete Pawlak RST to continuous Neighborhood Rough Sets ($\delta$-neighborhoods) and Fuzzy Rough Sets without requiring pre-discretization.


---

## 9. Debugging Details: High-Computation & High-Repetition Function Hotspots (`cProfile`)

To pinpoint exact function-level repetition and CPU hotspots, `cProfile` was executed on representative runs (seed `42`). Below are the exact functions with the highest call repetitions (`ncalls`) and cumulative execution time (`cumtime`).

### 9.1 `NSB-FSA` (`algorithms/nsb_fsa.py`) — Function-Level Hotspots

| Dataset | Total Calls | Total Time | Hotspot Function (`file:line(func)`) | `ncalls` | `tottime` (s) | `cumtime` (s) | Root Cause of Repetition / Cost |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **Zoo** ($101 \times 16$) | 13,030 | 0.012 s | `nsb_fsa.py:144(_partition_scratch)` | **50** | 0.001 | **0.007** | Repeated `np.unique(sub_mat, axis=0)` on cache misses |
| | | | `numpy.lib._arraysetops_impl.py:350(_unique1d)` | **50** | 0.001 | 0.003 | Row-sorting equivalence class builder inside `_partition_scratch` |
| | | | `nsb_fsa.py:313(<genexpr>)` | **1,813** | 0.001 | 0.001 | Repeated bit-voting generator `sum(1 for j in nbr_indices ...)` per feature |
| **Madelon** ($2,600 \times 500$) | 25,285 | 0.342 s | `nsb_fsa.py:144(_partition_scratch)` | **136** | 0.129 | **0.323** | **94.4% of runtime**: 129 boundary refinements + 7 scratch scans |
| | | | `{method 'argsort' of 'numpy.ndarray'}` | **136** | **0.140** | 0.140 | $O(\|B_P\| \log \|B_P\|)$ lexicographical sort inside `np.unique(..., axis=0)` |
| | | | `numpy.lib._arraysetops_impl.py:350(_unique1d)` | **136** | 0.025 | 0.175 | Contiguous row packing + unique inverse reconstruction |
| **Arcene** ($200 \times 10,000$) | 38,231 | 0.534 s | `nsb_fsa.py:244(run)` (self-time) | 1 | **0.245** | 0.534 | **45.9% self-time**: `for feat in non_core` loops iterating 10,000 features |
| | | | `nsb_fsa.py:144(_partition_scratch)` | **160** | **0.233** | **0.270** | **50.6% cumtime**: `self.X[subset_objects][:, col_indices]` slicing on 10,000-col matrix |
| | | | `nsb_fsa.py:81(find_nearest_ancestor)` | **160** | 0.008 | 0.008 | Reverse scan over `OrderedDict` bitmasks (fast: 50 µs/call) |

**Debugging Takeaway for `NSB-FSA`:**
- **On Madelon (large $\|U\|$):** `argsort` inside `_partition_scratch` (`136` calls) is the #1 hotspot (`0.140 s` self-time, `0.323 s` cumtime).
- **On Arcene (ultra-large $\|C\|$):** `argsort` drops to just `0.008 s` because $\|U\|=200$ is small, and instead **Python `for feat in non_core` loops** inside `run()` (`0.245 s`) + **2D fancy indexing** `self.X[subset_objects][:, col_indices]` inside `_partition_scratch` (`0.233 s` self-time across `160` calls) dominate `89.5%` of total runtime.

---

### 9.2 `DIPC-SR` (`DIPC_SR/dipc_optimizer.py` & `incremental_partition.py`) — Function-Level Hotspots

| Dataset | Total Calls | Total Time | Hotspot Function (`file:line(func)`) | `ncalls` | `tottime` (s) | `cumtime` (s) | Root Cause of Repetition / Cost |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **Madelon** ($2,600 \times 500$) | 1,585,681 | 6.799 s | `incremental_partition.py:66(full_scan)` | **1,019** | 0.139 | **3.140** | Triggered whenever Hamming step $d_H > 3$ or quotient fragmentation exceeds crossover |
| | | | `{method 'argsort' of 'numpy.ndarray'}` | **1,729** | **2.120** | 2.120 | Repeated `np.unique(..., axis=0)` sorts across `full_scan` + `incremental_refine` |
| | | | `numpy.lib._arraysetops_impl.py:350(_unique1d)` | **1,729** | 0.344 | 2.693 | Equivalence partitioning overhead across 1,729 uncached evaluations |
| | | | `incremental_partition.py:109(incremental_refine)` | **695** | 0.214 | 0.411 | Boundary-only partition refinement (only ~0.59 ms/call vs ~3.08 ms/call for `full_scan`) |
| | | | `torch` DLL/custom-ops init (`profiler.py`) | 1 / 114 | 0.541 | 0.545 | One-time `import torch` inside `probe_gpu_telemetry` during first run |

**Debugging Takeaway for `DIPC-SR`:**
- Notice the huge difference in call volume on Madelon: `DIPC-SR` makes **1,729** calls to `argsort` (`1,019` `full_scan` + `695` `incremental_refine` + initial calls), whereas `NSB-FSA` makes only **136** calls to `_partition_scratch` (`12.7x` fewer `argsort` calls).
- Also, `incremental_refine` (`0.411 s` across `695` calls = `0.59 ms/call`) is **5.2x faster per call** than `full_scan` (`3.140 s` across `1,019` calls = `3.08 ms/call`), proving that the Phase 1 fallback threshold (`hamming_threshold = 3`) is the main reason `full_scan` still accounts for `46%` of `DIPC-SR`'s runtime on Madelon.

---

### 9.3 Classical Models (`RFSA-RST`, `RFSA-Memory`, `RFSA-MG`, `PSO-RST`, `RGA-RST`) — High-Repetition Functions

| Model | Repeated Hotspot Function | Typical Call Count (Madelon / Zoo) | Why It Repeats |
| :--- | :--- | :---: | :--- |
| **`RFSA-RST`** | `FastRSTEvaluator.positive_region` (`algorithms/rst_core.py:103`) | `> 100,000` (Madelon timeout) / `~350` (Zoo) | No cache; every fish in every iteration re-runs `np.unique(self.data_matrix[:, col_indices], axis=0)` on all $\|U\|$ rows |
| **`RFSA-Memory`** | `FastRSTEvaluator.positive_region` (`algorithms/rst_core.py:103`) | `6,458` uncached / `9,630` total (Madelon) | Cache misses still scan all `2,600` rows from scratch with zero boundary pruning |
| **`RFSA-MG`** | `FastRSTEvaluator.positive_region` + `prune_reduct_greedy` | `6,470` uncached (Madelon) + $O(\|R\|^2)$ pruning checks | Inherits all `RFSA-Memory` misses, then runs sequential leave-one-out checks on every non-core attribute |
| **`PSO-RST` / `RGA-RST`** | `FastRSTEvaluator.positive_region` | `pop_size * max_iter` ($\approx 300\text{–}600$ per run) | Every particle/chromosome bit-flip triggers a full-universe `np.unique` scan |

---

### 9.4 Reproducing `cProfile` Debugging Locally

To inspect function-level call counts and self-times on any dataset from the project root:

```powershell
python -c "import sys, cProfile, pstats; sys.path.insert(0, 'algorithms'); from DIPC_SR.datasets import load_madelon; from nsb_fsa import NegativeStateBoundaryFSA; ds = load_madelon(); opt = NegativeStateBoundaryFSA(ds.X, ds.y, ds.core_indices, pop_size=10, max_iter=10, seed=42); pr = cProfile.Profile(); pr.enable(); opt.run(); pr.disable(); pstats.Stats(pr).sort_stats('tottime').print_stats(15)"
```
