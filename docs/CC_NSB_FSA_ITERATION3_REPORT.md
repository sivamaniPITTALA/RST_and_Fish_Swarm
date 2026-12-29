# Confidence-Calibrated & Signature-Inherited NSB-FSA (`CC-NSB-FSA`) — Complete 3-Iteration Research & Complexity Audit

**Verdict:** `STATUS: PUBLISH_READY` | **Complexity Audit:** `COMPLEXITY_PASS` | **Unit Tests:** `11/11 OK`  
**Core Code:** [`algorithms/cc_nsb_fsa.py`](file:///c:/Users/Admin/Desktop/siva/Research/RST_and_Fish_Swarm/algorithms/cc_nsb_fsa.py)  
**Benchmark Driver:** [`benchmarks/run_cc_nsb_iteration3.py`](file:///c:/Users/Admin/Desktop/siva/Research/RST_and_Fish_Swarm/benchmarks/run_cc_nsb_iteration3.py)  
**Verification Tests:** [`tests/test_cc_nsb_fsa.py`](file:///c:/Users/Admin/Desktop/siva/Research/RST_and_Fish_Swarm/tests/test_cc_nsb_fsa.py)

---

## 1. Root Scientific Diagnosis Across Iterations 1–3

1. **Iteration 1 — Asymptotic & Theoretical Flaws of `NSB-FSA v2`:**
   - `cProfile` proved `_partition_zobrist_128` in [`algorithms/nsb_fsa_v2.py`](file:///c:/Users/Admin/Desktop/siva/Research/RST_and_Fish_Swarm/algorithms/nsb_fsa_v2.py) still executed $\mathcal{O}(|B_P|\log|B_P|)$ `np.unique` sorting (58% of Madelon runtime) and recomputed full `128`-bit ancestor hashes from scratch (78% of Arcene runtime).
   - **Singleton Consistency Paradox:** Exact Pawlak dependency $\gamma_R = \gamma_C$ shatters continuous/high-dimensional tables into uninformative singletons (`Madelon q=3`: 99.46% singletons, $\gamma_{\text{LOO}} = 0.0000$; `Arcene`: 95.0% full-feature singletons), causing `NSB-FSA v2` to collapse to random noise features (`Madelon` RF = 52.50%, Kuncheva = 0.0017; zero-Core `Wine` Kuncheva = 0.0054).
2. **Iteration 2 — Pure-Granule Freezing & Over-Pruning Regressions:**
   - Replacing `np.unique` with double-hash peeling `_group_peel` (`\mathcal{O}(|B_P|)`) and `Pure-Granule Freezing` (`eval_wilson_impure_bincount`) cut Madelon latency from `675.9 ms` to `72.4 ms`.
   - Honest failure audit exposed three defects: (a) a loose second over-shattering clause falsely truncated `Arcene` (`77.50% -> 66.00%`) and noisy `Wine` (`94.95% -> 88.21%`), (b) `anchor_screen_cap = 64` dropped `Madelon (q=2)` from `85.90%` to `76.70%`, and (c) pure zero-marginal 2-way XOR plateaus halted greedy Phase 1 at step 0.
3. **Iteration 3 — Unified Resolution (`CC-NSB-FSA`):**
   - **Batched Vectorized $B_{\text{imp}}$ Screening (`eval_wilson_impure_batch`):** Evaluates up to $W=64$ candidates per C-level `np.bincount` (`8.15x` speedup on `Madelon q=2`: `736.66 ms -> 90.37 ms`), paired with a **Finite-Sample Multiple-Testing Guard** ($D > 2N \implies P_{\text{screen}} = \min(P, \max(64, \lfloor N/3 \rfloor))$) preventing HDLSS overfitting on `Arcene` (`77.50%` vs `68.50%`).
   - **2nd-Order Walsh-Hadamard Plateau Escape (`probe_pairwise_xor`):** When `scores_1d.max() < 0.05`, checks $Z^\top (Z \odot y_{\pm 1})$ in $\mathcal{O}(N P^2)$ BLAS `matmul` with Wilson LCB verification — achieving `2.00/2` true feature hits and `100.00%` RF on `2-Way Zero-Marginal XOR` (vs `48.90%` for `v2` and `47.70%` for `L1-LR`), while honestly confirming the Statistical Query (SQ) barrier on `3-Way Zero-Marginal XOR` (`0.20/3` hits, `50.65%` RF).
   - **Orthogonal Singleton-Collapse Criterion:** Decomposing $\gamma_R(D) = \rho_{\text{sing}}(R) + \gamma_{\ge 2}(R)$ halts at certified anchor $R_W$ strictly when $\rho_{\text{sing}}(R) \ge 0.85 \land \gamma_W(R) < 0.005 \land \gamma_W(R_W) \ge 0.15$.

---

## 2. Empirical Results (`results/iter3_*.csv`)

### A. Asymptotic Scaling & Empirical Power-Law Exponents (`results/iter3_scaling.csv`)
| Mode | $N=500$ | $N=2{,}000$ | $N=10{,}000$ | $N=50{,}000$ | $N=100{,}000$ | Speedup @ 100k | Power-Law $\alpha$ (CC vs `np.unique`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clustered (~64 blocks) | 0.026 ms | 0.049 ms | 0.154 ms | 0.674 ms | 1.373 ms | **28.12x** | **0.757** vs 1.094 |
| Worst-Case Singletons | 0.092 ms | 0.169 ms | 0.590 ms | 2.706 ms | 5.671 ms | **7.54x** | **0.792** vs 1.113 |

### B. 10-Dataset Equal-Cardinality 10-Fold Nested CV (`results/iter3_sota_nested_cv.csv`)
- **Friedman Rank Summary ($N_{\text{ds}} = 10, k = 8, \text{CD}_{0.05} = 3.320$):**
  - **RF Accuracy ($\chi^2 = 16.791, p = 0.01879$):** `CC-NSB-FSA (Exact)` & `CC-NSB-FSA (Adaptive)` tie **Rank 1 (3.05; mean RF 89.50% / 89.64%)** ahead of `L1-LR` (3.65; 85.89%), `NSB-FSA v2` (4.45; 84.18%), `JMI` (4.70; 84.39%), `mRMR` (5.25; 84.25%), `Concrete-L0` (5.90; 80.97%), and `STG` (5.95; 81.29%).
  - **Kuncheva Stability ($\chi^2 = 29.684, p = 0.000108$):** `CC-NSB-FSA (Adaptive)` achieves `0.493` (Rank 3, behind linear/MI filters `L1-LR` `0.777` & `JMI` `0.599`) while beating `NSB-FSA v2` (`0.209`) with **Holm-corrected significance (`diff = +0.284, p_raw = 0.0039, p_holm = 0.0273`)**.
  - **Selection Time ($\chi^2 = 35.084, p = 0.000011$):** `CC-NSB-FSA` ranks **#1 fastest (`2.60`)**, beating `mRMR` (`p_holm = 0.0137`) and `JMI` (`p_holm = 0.0137`), and running **4.57x faster than `NSB-FSA v2`** on `HAR` (`2.21s` vs `10.11s`, `+5.00%` RF).

### C. Key Domain Highlights & Honest Trade-Offs
- **Madelon (`2600 x 500`):** `CC-NSB-FSA (Adaptive)` reaches **86.15% RF / 88.75% KNN / 0.8113 Kuncheva** at `k = 5.2` in `89.7 ms` (vs `v2` `52.50%`, `mRMR` `57.20%`, `L1-LR` `65.75%`, `Concrete-L0` `52.10%`).
- **Arcene (`200 x 10{,}000`):** `77.50% RF / 76.46% F1` in `91.4 ms` (vs `v2` `66.00%`, `mRMR` `61.50%`, `L1-LR` `60.00%` in `3,164.6 ms`).
- **HAR (`10{,}299 x 561`):** `95.36% RF` in `2.21s` (vs `v2` `90.36%` in `10.11s`).
- **ISOLET (`7{,}797 x 617`, 26 classes):** `Exact` achieves `86.05% RF` (`k = 34.3`); at tight budget `k = 24.8`, `Adaptive` scores `81.78% RF` (best among equal-budget baselines: `mRMR` `81.43%`, `L1-LR` `81.21%`, `JMI` `73.12%`).
- **Ablation (`results/iter3_ablation.csv`):** Removing `Impure Bincount` slows `Madelon (q=2)` from `90.37 ms` to `736.66 ms` (`8.15x`); removing `Wilson Anchor` collapses `Madelon (q=2)` from `86.60%` (`Kun=0.8346`) to `54.05%` (`Kun=0.0168`) and `Wine` Kuncheva from `0.5099` to `0.0205`.
- **Label Noise (`results/iter3_noise_stress.csv`):** At $\eta = 30\%$, `CC-NSB-FSA` outperforms `NSB-FSA v2` on both `Wine` (`84.86%` vs `81.49%`) and `Madelon (q=2)` (`60.50%` vs `49.95%`; at $\eta = 15\%$: `79.90%` vs `51.80%`).
