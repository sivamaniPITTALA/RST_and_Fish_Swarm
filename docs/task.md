# IEEE Publication Remediation: 13-Task Master Checklist

### Task 1: Strict Leakage-Free Nested Cross-Validation Pipeline
- [x] Nested 10-fold CV for discrete `NSB-FSA v2` and `BE-C` (Wine, Breast Cancer, SPECT Heart, Madelon).
- [x] Add continuous `NRS-NSB-FSA` ($\delta$-neighborhood matrix built strictly inside inner training folds) + Macro F1 reporting.

### Task 2: Ultra-High-Dimensional Benchmark Expansion ($D \ge 50,000$)
- [x] Demote toy datasets (Iris, Zoo, Wine) from primary scaling claims; benchmarked `Arcene` ($10,000$) & `20Newsgroups` ($20,000$).
- [x] Add $D \ge 50,000$ benchmark (e.g., `20Newsgroups` $D=50,000$ + genomic micro-array dataset) with runtime, memory, and $\gamma_R$ preservation.

### Task 3: Comprehensive SOTA Baselines Integration
- [x] Benchmarked `mRMR` and `L1-Logistic` (Embedded).
- [x] Add **JMI** (Joint Mutual Information), **MOEA/NSGA-II** (Pareto $|R|$ vs $\gamma_R$), and **$L_0$/Gated Neural** (or `LassoNet`-style / Concrete-gate) baseline.

### Task 4: Rigorous Non-Parametric Statistical Testing & Reduct Stability
- [x] 30-seed `NSB-FSA v2`, omnibus Friedman test, Nemenyi CD, and Kuncheva Stability Index.
- [x] Run 30 independent seeds across **all** stochastic methods, add **Pairwise Jaccard** consistency, and plot Nemenyi CD diagrams for both $|R|$ and Accuracy.

### Task 5: 128-Bit Zobrist Double-Hashing & Probabilistic Collision Proofs
- [x] Upgraded `NSB-FSA v2` to 128-bit double hashing (`Z1, Z2`) in `algorithms/nsb_fsa_v2.py` and derived Theorem 2 ($\mathbb{P}_{\text{error}} \le 1.99 \times 10^{-29}$).

### Task 6: Formal Big-$O$ Asymptotic Complexity Derivations
- [x] Removed unproven hand-drawn complexity sketch; derived Theorem 1 ($\mathcal{O}(k \cdot N_B) + \mathcal{O}(1)$ time, $\mathcal{O}(D V_{\max} + M_{\text{cache}} + N_B)$ space) and replaced with `fig1_empirical_scaling.png`.

### Task 7: Architectural Narrative Condensation & Structural Refactoring
- [x] Condensed `DIPC-SR` and `NSB-FSA v1` into concise ablation rows, retitled manuscript, and centered paper on `NSB-FSA v2` & `NRS/FRS`.

### Task 8: Resolving the Attribution Fallacy via Multi-Modal Diversity
- [x] Quantified elite archive Hamming diversity (`19.07` on Madelon, `14.50` on Arcene vs. `0.0` for `BE-C`).

### Task 9: Multi-Objective Pareto-Optimality Formulation
- [x] Formulate bi-objective Pareto optimization ($\min \sum_{a \in R} c(a)$ vs. $\max \gamma_R(D)$) with non-uniform feature acquisition costs and compare Pareto front against single-path `BE-C`.

### Task 10: Implementation-Agnostic Complexity Metrics
- [x] Tracked `eq_comparisons`, `xor_ops`, `row_inspections`, and per-generation convergence/scan curves (`fig3_friedman_cd_and_ops.png`).

### Task 11: Neighborhood ($\delta$) and Fuzzy ($\sigma$) Sensitivity Surface Analysis
- [x] 1D $\delta$-sweep + adaptive $\delta_a = 0.5\,\text{std}(a)$ on Wine & Breast Cancer.
- [x] Expand to 2D $\delta \in [0.01, 0.50]$ & $\sigma \in [0.05, 0.50]$ sensitivity surface with `0.02` step size.

### Task 12: Cross-Domain Modality Benchmarking (High-Dimensional Text / NLP)
- [x] Evaluated `20Newsgroups` sparse text ($D = 20,000$, `99.68%` sparsity) with MI-batched 128-bit Zobrist evaluation.

### Task 13: Empirical Negative Controls & Random-Walk Swarm Ablation
- [x] Benchmarked `Random+BE` negative control (`4,665.1 ms` vs `33.88 ms` `NSB-FSA v2` on Arcene).


---

## Top-Tier Venue Addenda (Tasks 1, 4, 11 Addenda & Task 14)
- [x] **Task 1 (Addendum): KD-Tree Spatial Indexing for Continuous $\delta$-Neighborhoods**
  - Replace $O(N^2)$ pairwise matrix with `cKDTree(metric='chebyshev', p=np.inf)` ($O(N \log N)$ query, $O(N)$ memory) and benchmark scaling up to $N = 10,000$.
- [x] **Task 4 (Addendum): Holm-Bonferroni FWER Correction on Pairwise Tests**
  - Apply Holm-Bonferroni multiplicity correction across all pairwise Wilcoxon comparisons against `NSB-FSA v2`.
- [x] **Task 11 (Addendum): Fish Swarm Parameter Robustness (`Visual`, `crowd_factor`)**
  - Sweep `visual_step` $\in \{1, 2, 3, 4\}$ and `crowd_factor` $\in \{0.3, 0.5, 0.618, 0.8\}$ to demonstrate parameter invariance.
- [x] **Task 14 (New — Reproducibility & Open Science):**
  - Generate `requirements.txt`, `run_all_experiments.sh`, `reproducibility/hardware_env.json`, and `reproducibility/cv_fold_manifests.json`.

---

## IEEE TKDE Diff-FRS-Landmark Final Overhaul Checklist
- [x] **Frozen Orthonormal Subspace ($V^\top V = I_r$):** Eliminates orthogonality drift ($2.53 \times 10^{-7}$ vs.\ $1.18 \times 10^2$) and preserves Theorem 2 idempotency.
- [x] **Tightened Empirical-Norm Theorem 1 Bound:** Non-vacuous $< 1.0$ Rademacher generalization bound at $N=2{,}000$ (`Madelon-UCI`) via Popoviciu LogSumExp variance bounds, Maurer contraction, and Frobenius peeling.
- [x] **Two-Tier Active-Gate Canonical Deduplication:** Slashes correlated redundancy inside active Tier 1 gates while keeping Tier 2 pruned noise strictly behind active features.
- [x] **Unified Single Model + Deterministic Regime Rule:** Eliminated `Joint` vs.\ `Alone` split; `lambda_ce in {0, 0.10}` tuned cleanly via inner CV alongside `select_regime_metric(X_tr)`.
- [x] **Fair Uncapped $D=100{,}000$ Evaluation & Epistatic Noise Suite:** Removed $P_{\mathrm{pool}}$ cap on `mRMR`/`FMMNN-FRFS`, standardized 4-candidate tuning, saved `saved_models/` + `--only-proposed` cache, and expanded Table 8 to 6 epistatic/HDLSS datasets across $0\%$–$30\%$ asymmetric noise.
