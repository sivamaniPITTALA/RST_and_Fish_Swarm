# Response to Reviewers (Diff-FRS-Landmark Revision)

We thank the reviewers for their rigorous critique. Below we address every methodological, scalability, and leakage concern using our newly executed 10-fold nested cross-validation benchmarks (`benchmarks/run_baselines_comparison.py`, `benchmarks/run_diff_frs_benchmark.py`, and `benchmarks/run_diff_frs_stats_and_plots.py`).

### Point 1: XOR / Epistatic Robustness (Theorem 2 Validation)
> *Concern: Discrete rough-set wrappers collapse on non-linear parity manifolds.*

**Response:** As shown in Table 1 (`results/diff_frs_baselines_comparison.csv`), discrete heuristic search (`NSB-FSA v2`) collapses to near-chance accuracy on Madelon ($54.00\%$ RF accuracy, $I_K = 0.0010$), and evolutionary fuzzy-rough search (`MOEA/D-FRFS`) similarly yields $52.50\%$ RF ($I_K = -0.0075$). Under identical 10-fold nested CV splits and matched cardinality budgets ($|S^*| = 5.5$), **Diff-FRS-Landmark** achieves **$86.83\%$ RF accuracy** ($85.67\%$ LinearSVM, $86.50\%$ HistGB) and **$I_K = 0.7557$** Kuncheva stability, matching continuous gating baselines (`STG` $87.50\%$, `LassoNet` $87.17\%$) while maintaining top-tier stability (Friedman $p = 0.0194$ across all 7 methods). This empirically validates the subspace-conditioned gate monotonicity established in **Theorem 2**.

### Point 2: Ultra-High-Dimensional Scalability ($D = 100,000$)
> *Concern: Pairwise fuzzy-rough similarity matrices incur $\mathcal{O}(B \cdot K_{\text{tot}} \cdot D)$ 3D tensor memory blowup.*

**Response:** As shown in Table 2 (`results/diff_frs_d100k.csv`), our 2D matrix factorization eliminates the 3D broadcast tensor (which would require $>2.56\text{ GB}$ intermediate VRAM per mini-batch at $B=128, K_{\text{tot}}=50, D=100{,}000$), keeping intermediate 2D VRAM under $75\text{ MB}$ and enabling convergence on 20Newsgroups ($2{,}266 \times 100{,}000$) in **$4.51\text{ s/epoch}$** with total host memory capped at **$1{,}113.2\text{ MB}$** via `torch.sparse_coo_tensor` mini-batch slicing ($|S^*| = 5{,}000$, $76.65\%$ LR accuracy).

### Point 3: Zero Data Leakage Protocol
> *Concern: Preprocessing, prototype initialization, or boundary buffers may leak across folds or epochs.*

**Response:** In `algorithms/diff_frs_landmark.py` (`fit_diff_frs_fold`), all per-feature means/standard deviations $(\mu_{\text{train}}, \sigma_{\text{train}})$ and $K$-Means base prototypes (`initialize_prototypes_from_train`) are fitted strictly on the inner training fold, `update_boundary_buffer()` explicitly detaches boundary instances ($\nabla_X = 0$), and `model.reset_epoch_boundary_buffer()` is invoked at the start of every outer-loop training epoch to guarantee complete epoch isolation. Downstream classifiers (Random Forest, Linear SVM, HistGB) are trained and evaluated on frozen outer folds.
