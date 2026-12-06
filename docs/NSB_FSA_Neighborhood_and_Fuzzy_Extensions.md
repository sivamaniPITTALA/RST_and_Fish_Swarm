# Long-Term Research Extensions: Neighborhood (`NRS-NSB-FSA`) & Fuzzy (`FRS-NSB-FSA`) Rough Set Architectures

**Author:** Sivamani Pittala  
**Affiliation:** Department of Computer and Information Sciences, University of Hyderabad  
**Implementation Location:** `notebooks/final_Rough_Set_Theory_and_Fish_Swarm.ipynb` (Section 15)  
**Evaluated Benchmarks:** Iris ($150 \times 4$), Wine ($178 \times 13$), Breast Cancer Wisconsin ($569 \times 30$) — Raw Continuous Numerical Features (MinMax $[0, 1]$, Zero Pre-Discretization)

---

## 1. Motivation: Eliminating Discretization Loss in `NSB-FSA`

Classical Pawlak Rough Set Theory (`NSB-FSA v1` and `v2`) relies on exact equivalence classes $[x]_P$, which requires **quantile pre-discretization** ($q = 3$ or $q = 4$ bins) on continuous numerical datasets. While pre-discretization enables fast integer hashing, it introduces **quantization boundary artifacts**—two nearly identical samples straddling a bin edge are treated as completely distinct, while distant samples inside the same bin are treated as indistinguishable.

To eliminate discretization loss completely, we extend `NSB-FSA` into two continuous soft-computing paradigms while preserving its core mechanisms (**bitmask state indexing, bounded ancestor cache, boundary-only refinement, and weighted majority voting**):

1. **Neighborhood Rough Set `NSB-FSA` (`NRS-NSB-FSA`)** — crisp $\delta$-neighborhood granules.
2. **Fuzzy Rough Set `NSB-FSA` (`FRS-NSB-FSA`)** — continuous fuzzy similarity relations with soft boundary freezing.

---

## 2. Mathematical Formulations & Boundary-Restricted Architectures

### 2.1 Neighborhood Rough Set Extension (`NRS-NSB-FSA`)
Given continuous features normalized to $[0, 1]^{|C|}$ and a neighborhood radius $\delta > 0$ ($\delta = 0.15$):

$$n_\delta^P(x) = \left\{ y \in U \;\middle|\; \max_{a \in P} |x_a - y_a| \le \delta \right\}$$

An object $x$ belongs to the **neighborhood lower approximation** $N_\delta^P(D)$ if and only if all of its $\delta$-neighbors share its decision class:

$$N_\delta^P(D) = \left\{ x \in U \;\middle|\; n_\delta^P(x) \subseteq [x]_D \right\}, \qquad \gamma_\delta^P(D) = \frac{|N_\delta^P(D)|}{|U|}$$

- **Monotonic Boundary Restriction:** For $P \subseteq Q$, adding attributes shrinks the Chebyshev neighborhood ($n_\delta^Q(x) \subseteq n_\delta^P(x)$), guaranteeing $N_\delta^P(D) \subseteq N_\delta^Q(D)$. Therefore, `NRSEvaluator` freezes all consistent objects in $N_\delta^P(D)$ and evaluates only the remaining boundary objects $B_P = U \setminus N_\delta^P(D)$ via precomputed boolean adjacency `adj[subset_objects][:, :, cols]`.

### 2.2 Fuzzy Rough Set Extension (`FRS-NSB-FSA`)
For noisy or overlapping continuous spaces, hard $\delta$-cutoffs can be sensitive to outliers. We define a **continuous feature similarity** ($\sigma = 0.25$) and **min t-norm** aggregation:

$$S_a(x, y) = \max\!\left(0, \; 1 - \frac{|x_a - y_a|}{\sigma}\right), \qquad R_F^P(x, y) = \min_{a \in P} S_a(x, y)$$

Using the **Kleene-Dienes fuzzy implicator**, the lower approximation membership of object $x$ is:

$$\mu_{R^P}^D(x) = \inf_{y \notin [x]_D} \left(1 - R_F^P(x, y)\right) = 1 - \max_{y \notin [x]_D} R_F^P(x, y), \qquad \gamma_{\text{FRS}}^P(D) = \frac{1}{|U|} \sum_{x \in U} \mu_{R^P}^D(x)$$

- **Soft Boundary Freezing:** Since $P \subseteq Q \implies R_F^Q(x, y) \le R_F^P(x, y) \implies \mu_{R^Q}^D(x) \ge \mu_{R^P}^D(x)$, any object reaching **soft certainty** $\mu_{R^P}^D(x) \ge 1 - \epsilon$ ($\epsilon = 0.01$) has its membership sum frozen (`anc_frozen_sum`), and subsequent refinements evaluate only the remaining **soft boundary** objects $B_P = \{x \in U \mid \mu_{R^P}^D(x) < 1 - \epsilon\}$.

---

## 3. Empirical Results

### 3.1 Attribute Reduction, Dependency Preservation & Runtime

*(Executed in `notebooks/final_Rough_Set_Theory_and_Fish_Swarm.ipynb` Section 15, Seed `42`, `pop_size=15`, `max_iter=20`, `tol=1e-4`)*

| Dataset | Model | Reduct Size ($\|R\|$) | Reduction (%) | $\gamma_R / \gamma_C$ | Runtime (ms) | Boundary Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Iris** ($150 \times 4$) | `NRS-NSB-FSA` ($\delta=0.15$) | **4 / 4** | 0.0% | `0.7067 / 0.7067` | **6.31 ms** | 14 |
| **Iris** ($150 \times 4$) | `FRS-NSB-FSA` ($\sigma=0.25, \epsilon=0.01$) | **4 / 4** | 0.0% | `0.7666 / 0.7666` | **5.83 ms** | 5 |
| **Wine** ($178 \times 13$) | `NRS-NSB-FSA` ($\delta=0.15$) | **7 / 13** | **46.2%** | `1.0000 / 1.0000` | **12.01 ms** | 82 |
| **Wine** ($178 \times 13$) | `FRS-NSB-FSA` ($\sigma=0.25, \epsilon=0.01$) | 13 / 13 | 0.0% | `0.9835 / 0.9837` | 93.98 ms | 44 |
| **Breast Cancer** ($569 \times 30$) | `NRS-NSB-FSA` ($\delta=0.15$) | **22 / 30** | **26.7%** | `0.8207 / 0.8207` | 1,607.19 ms | 184 |
| **Breast Cancer** ($569 \times 30$) | `FRS-NSB-FSA` ($\sigma=0.25, \epsilon=0.01$) | **26 / 30** | 13.3% | `0.7970 / 0.7971` | 11,819.01 ms | 162 |

---

### 3.2 Downstream 10-Fold Stratified CV Accuracy (Continuous vs. Discretized Pawlak)

| Dataset | Model & Feature Representation | $\|R\|$ | SVM Acc (%) | Random Forest Acc (%) | KNN Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Iris** | Full Continuous Set ($C$) | 4 | 96.00% | 95.33% | 96.00% |
| **Iris** | Discrete Pawlak `NSB-FSA` ($q=4$) | 4 | 94.00% | 92.67% | 90.67% |
| **Iris** | **Continuous `NRS-NSB-FSA`** | **4** | **96.00%** *(+2.00%)* | **95.33%** *(+2.66%)* | **96.00%** *(+5.33%)* |
| **Iris** | **Continuous `FRS-NSB-FSA`** | **4** | **96.00%** *(+2.00%)* | **95.33%** *(+2.66%)* | **96.00%** *(+5.33%)* |
| **Wine** | Full Continuous Set ($C$) | 13 | 98.33% | 98.89% | 96.11% |
| **Wine** | Discrete Pawlak `NSB-FSA` ($q=3$) | 7 | 91.67% | 91.08% | 89.90% |
| **Wine** | **Continuous `NRS-NSB-FSA`** | **7** | **93.82%** *(+2.15%)* | **94.90%** *(+3.82%)* | **93.24%** *(+3.34%)* |
| **Wine** | **Continuous `FRS-NSB-FSA`** | 13 | **98.33%** | **98.89%** | **96.11%** |
| **Breast Cancer** | Full Continuous Set ($C$) | 30 | 97.54% | 95.44% | 96.66% |
| **Breast Cancer** | **Continuous `NRS-NSB-FSA`** | **22** | **97.54%** *(Matches Full)* | 94.56% | **96.66%** *(Matches Full)* |
| **Breast Cancer** | **Continuous `FRS-NSB-FSA`** | **26** | **97.54%** *(Matches Full)* | **95.26%** | **96.84%** *(+0.18% vs Full)* |

---

## 4. Deep Explanations & Scientific Findings

1. **Eliminating Discretization Loss Directly Boosts Downstream Accuracy (`+2.0% to +5.33%`):**
   - On **Iris** and **Wine** (same `|R| = 7` on Wine!), removing quantile binning via `NRS-NSB-FSA` improves **SVM by +2.15%**, **Random Forest by +3.82%**, and **KNN by +3.34%** compared to discrete Pawlak `NSB-FSA`. On **Breast Cancer**, `NRS-NSB-FSA` drops 8 features (`30 -> 22`) while matching the exact `97.54%` SVM and `96.66%` KNN accuracy of the full feature set.
2. **Why `FRS-NSB-FSA` Retains Larger Reducts Under Strict Tolerance (`tol = 1e-4`):**
   - Unlike crisp Pawlak or $\delta$-neighborhood dependencies (which change in discrete $1/|U|$ steps), fuzzy dependency $\gamma_{\text{FRS}}^P(D)$ is **continuous and strictly non-decreasing**—almost every feature adds a tiny $\Delta \gamma \in [0.0001, 0.005]$ to boundary memberships. Under strict `tol = 1e-4`, `FRS-NSB-FSA` keeps `13/13` features on Wine and `26/30` on Breast Cancer.
3. **Why Soft Boundary Freezing Requires Tight $\epsilon$ (`freeze_eps = 0.01` vs `0.05`):**
   - With `freeze_eps = 0.05` ($\mu \ge 0.95$), frozen objects contribute `0.95` instead of their true later `~0.99` value, causing a `0.0045` underestimation on Wine (`0.9792` vs `0.9837`). Tightening to `freeze_eps = 0.01` eliminates this drift (`0.9835` vs `0.9837` on Wine, `0.7970` vs `0.7971` on Breast Cancer).
4. **Why `NRS` and `FRS` Are Slower Than Zobrist `NSB-FSA v2` on Larger $N$:**
   - Discrete `NSB-FSA v2` evaluates equivalence classes in **$O(|B_P|)$** via 1D Zobrist XOR hashing (`~26 ms` on 2,600 rows).
   - Continuous `NRS` and `FRS` require pairwise neighbor/similarity comparisons of shape **$(|B_P|, N, |R|)$** ($O(N \cdot |B_P| \cdot |R|)$), taking `1.61 s` (`NRS`) and `11.82 s` (`FRS`) on Breast Cancer ($N=569$).

---

## 5. Conclusions & Future Engineering Recommendations

1. **`NRS-NSB-FSA` is the strongest immediate continuous extension:** It achieves **100% exact $\delta$-dependency preservation**, cuts **46.2%** of features on Wine (`12.01 ms`) and **26.7%** on Breast Cancer (`1.61 s`), and recovers **`+2% to +5.33%`** downstream accuracy lost to discretization.
2. **`FRS-NSB-FSA` needs an $\epsilon$-reduct tolerance ($\tau \approx 0.01\text{–}0.02$)** rather than `1e-4` to prevent near-zero-marginal-gain features from inflating reduct size.
3. **Scaling Continuous `NRS`/`FRS` Beyond $N > 1,000$:** Replacing the dense $(N, N, D)$ boolean/float tensor with **spatial KD-trees / Ball-trees** (for `NRS`) or **PyTorch/CuPy GPU warps** (PDF Section 8.3) will drop Breast Cancer and larger datasets from seconds to sub-100 ms.
