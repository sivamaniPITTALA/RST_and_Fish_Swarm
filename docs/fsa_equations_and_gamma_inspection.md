# Artificial Fish Swarm Movement Equations (4)–(6): Scalar vs. Vector Mathematics & Complete $\gamma_R(D)$ Correctness Audit Across All Algorithms

**Reference Base Paper:** Yuebin Su & Jin Guo (2017), *"A Novel Strategy for Minimum Attribute Reduction Based on Rough Set Theory and Fish Swarm Algorithm"*, Computational Intelligence and Neuroscience, Vol. 2017, Article ID 6573623 ([PDF](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/research%20papers/A_Novel_Strategy_for_Minimum_Attribute_Reduction_B.pdf)).

---

## Executive Summary

1. **Why Eqs. (4)–(6) Looked Garbled When Pasted from the PDF:** Copying directly from the Hindawi PDF dropped the fraction bars and rendered Euclidean vector norm bars `‖ ... ‖` as `󵄩 󵄩`. Below are the exact restored equations from Section 2.2 (p. 2) of Su & Guo (2017).
2. **Scalar vs. Vector Resolution:**
   - In the **general $D$-dimensional formulation (Eqs. 4–6)**, positions ($X_i, X_j, X_i^c, X_i^{\max}, X_{i|\text{next}}$), differences ($X_{\text{target}} - X_i$), and normalized directions are **$D$-dimensional vectors** ($\in \mathbb{R}^D$), whereas food scores ($Y_i, Y_j, Y_c, Y_{\max}$), $\text{rand}$, $\text{step}$, $\sigma$, $n_f$, and Euclidean norm denominators ($\|X_{\text{target}} - X_i\|_2$) are **scalars** ($\in \mathbb{R}$ or $\mathbb{Z}_{\ge 0}$). Dividing a **vector** difference by its **scalar** norm creates a **unit direction vector** — you are *not* dividing a vector by another vector.
   - In **Su & Guo's discrete combinatorial encoding (`DetoCo`, Eq. 12–13)** implemented in [`fsa_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py) and [`fsa_memory_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_memory_rst.py), each $m$-attribute subset is bijectively mapped to a **1D integer rank scalar** ($D = 1$, $X_i \in \{1, \dots, C_n^m\}$). Consequently, $\|X_{\text{target}} - X_i\|_2$ reduces to scalar $|X_{\text{target}} - X_i|$, the unit direction simplifies to $\text{sgn}(X_{\text{target}} - X_i) \in \{-1, +1\}$, and the continuous step $\Delta$ is discretized by **Eq. (13)** (`apply_discrete_step`).
3. **Repository-Wide $\gamma_R(D)$ Correctness Audit:**
   - **Classical Pawlak $\gamma_R(D) = |\text{POS}_R(D)| / |U|$ is computed identically and accurately (`max abs diff = 0.000000000000` verified live across 100 random subset trials)** by [`rst_core.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/rst_core.py), [`fsa_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py), [`fsa_memory_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_memory_rst.py), [`ga_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/ga_rst.py), [`aso_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/aso_rst.py), [`aco_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/aco_rst.py), and [`DIPC_SR`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/dipc_optimizer.py).
   - **Four critical nuances/distinctions discovered in the codebase:**
     1. **`PSO_RST` ([`pso_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/pso_rst.py)):** Computes exact classical $\gamma_R(D)$, then wraps it inside Wang et al. (2007)'s **composite fitness** $F(R) = \alpha \gamma_R(D) + (1 - \alpha)(|C| - |R|)/|C|$ ($\alpha = 0.9$).
     2. **`IFSANRSR` ([`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) Cell 1 & Cell 9):** Uses **Neighborhood Rough Set (NRS) dependency $\gamma^\delta_R(D)$** (`calculate_nrs_dependency`, Euclidean radius $\delta = 0.15$ on $z$-scored features), which is **mathematically NOT classical Pawlak $\gamma_R(D)$** on continuous data.
     3. **`Re-heat SA` (Notebook Cell 11):** Evaluates exact classical $\gamma_R(D)$, but returns the final Markov chain state rather than preserving the best valid reduct seen so far.
     4. **Un-discretized Continuous Tables in Notebooks vs. Quantile-Discretized Tables in Python Modules:** `final_Rough_Set_Theory_and_Fish_Swarm.ipynb` Cell 17 loads `Iris` and `Wine` as un-discretized floats (making continuous classical equality trivial and diverging from NRS $\gamma^\delta$), whereas `test_benchmark_comparison.py` and `DIPC_SR` quantile-discretize `Iris` (`q=4`) and `Wine` (`q=3`).

---

## 1. Exact Restored Equations (4), (5), and (6)

From Su & Guo (2017), Section 2.2 (*"The Principle of FSA"*, p. 2), with the missing fraction bars and Euclidean norm delimiters $\|\cdot\|$ restored:

### Equation (4): Preying Behavior — $\text{prey}(X_i)$

$$
X_{i|\text{next}} =
\begin{cases}
X_i + \text{rand} \times \text{step} \times \dfrac{X_j - X_i}{\|X_j - X_i\|}, & Y_i < Y_j \\[10pt]
X_i + \text{rand} \times \text{step}, & \text{else}
\end{cases}
\tag{4}
$$

- **Meaning:** Fish $X_i$ samples a random candidate neighbor $X_j$ within its `visual` distance (up to `try_number` attempts). As soon as it finds a better food concentration ($Y_i < Y_j$), it takes a stochastic step along the unit direction from $X_i$ toward $X_j$. If no better neighbor is found after `try_number` trials (`else`), it takes a random exploratory move to escape local optima.

### Equation (5): Swarming Behavior — $\text{swarm}(X_i)$

$$
X_{i|\text{next}} =
\begin{cases}
X_i + \text{rand} \times \text{step} \times \dfrac{X_i^c - X_i}{\|X_i^c - X_i\|}, & \sigma Y_i < \dfrac{Y_c}{n_f} \\[10pt]
\text{prey}(X_i), & \text{else}
\end{cases}
\tag{5}
$$

- **Meaning:** Fish $X_i$ identifies the $n_f$ companions currently inside its `visual` scope and computes their centroid position $X_i^c$ with food concentration $Y_c = F(X_i^c)$. If the center has higher per-fish food satisfaction after applying crowd factor $\sigma \in (0, 1)$ (i.e., $\sigma Y_i < Y_c / n_f$, meaning attractive and not overly crowded), it moves toward $X_i^c$; otherwise it falls back to $\text{prey}(X_i)$.

### Equation (6): Following Behavior — $\text{follow}(X_i)$

$$
X_{i|\text{next}} =
\begin{cases}
X_i + \text{rand} \times \text{step} \times \dfrac{X_i^{\max} - X_i}{\|X_i^{\max} - X_i\|}, & \sigma Y_i < \dfrac{Y_{\max}}{n_f} \\[10pt]
\text{prey}(X_i), & \text{else}
\end{cases}
\tag{6}
$$

- **Meaning:** Fish $X_i$ locates the companion $X_i^{\max}$ with the highest fitness $Y_{\max}$ inside its `visual` scope (with $n_f$ total companions in scope). If $\sigma Y_i < Y_{\max} / n_f$ (and $Y_{\max} > Y_i$ in standard FSA / `fsa_rst.py`), it swims toward $X_i^{\max}$; otherwise it executes $\text{prey}(X_i)$.

---

## 2. Scalars vs. Vectors & How the Calculation Works Step-by-Step

### 2.1 Complete Classification Table: General Continuous Space vs. RFSA-RST Discrete Space

Understanding why Eqs. (4)–(6) look like vector algebra on page 2 yet execute with single numbers in `fsa_rst.py` comes down to coordinate dimension $D$:

| Symbol | Physical / Algorithmic Role | General AFSA (Section 2.2, $\mathbb{R}^D$) | `RFSA_RST` / `RFSA_Memory_RST` (`DetoCo`, $D = 1$) | Typical Domain / Range |
| :--- | :--- | :--- | :--- | :--- |
| $X_i$ | Current position of fish $i$ | **Vector** $(x_{i,1}, \dots, x_{i,D}) \in \mathbb{R}^D$ | **1D Integer Scalar** rank $x_i \in \{1, \dots, C_n^m\}$ | State coordinate |
| $X_j$ | Random trial position in visual scope | **Vector** $\in \mathbb{R}^D$ | **1D Integer Scalar** rank $x_j$ | Neighbor state |
| $X_i^c$ | Swarm neighbor centroid | **Vector** $\frac{1}{n_f} \sum_{k \in N(i)} X_k \in \mathbb{R}^D$ | **1D Rounded Scalar** $\text{round}(\text{mean}(x_k))$ | [`fsa_rst.py#L219`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L219) |
| $X_i^{\max}$ | Best-fitness neighbor in visual scope | **Vector** $\in \mathbb{R}^D$ | **1D Integer Scalar** `best_neighbor.position` | [`fsa_rst.py#L265`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L265) |
| $X_{\text{target}} - X_i$ | Raw displacement to target | **Vector** (component-wise subtraction) | **Scalar** signed integer difference | Direction + distance |
| $\lVert X_{\text{target}} - X_i \rVert$ | Euclidean distance $d_{i,\text{target}}$ | **Scalar** $\sqrt{\sum_{k=1}^D (x_{\text{target},k} - x_{i,k})^2}$ | **Scalar** $\sqrt{(x_{\text{target}} - x_i)^2} = \lvert x_{\text{target}} - x_i \rvert$ | $\mathbb{R}_{\ge 0}$ |
| $\dfrac{X_{\text{target}} - X_i}{\lVert X_{\text{target}} - X_i \rVert}$ | Normalized direction | **Unit Vector** $\hat{u} \in \mathbb{R}^D$ ($\lVert \hat{u} \rVert = 1$) | **Sign Scalar** $\text{sgn}(x_{\text{target}} - x_i) \in \{-1, +1\}$ | Normalized direction |
| $Y_i, Y_j, Y_c, Y_{\max}$ | Food concentration / RST dependency | **Scalar** ($Y = F(X) \in \mathbb{R}$) | **Scalar** ($\gamma_{h(X) \cup \text{Core}}(D)$) | $[0.0, 1.0]$ |
| $\text{rand}$ | Stochastic step multiplier | **Scalar** $\sim U(0, 1)$ (or vector in fallback) | **Scalar** `np.random.rand()` | $[0, 1)$ |
| $\text{step}$ | Adaptive maximum stride | **Scalar** (Gaussian-decayed, Eq. 7) | **Scalar** float (`step >= 1.0`) | $\mathbb{R}_{>0}$ |
| $\sigma$ | Crowd tolerance factor | **Scalar** (`crowd_factor`) | **Scalar** (`0.618`) | $(0, 1)$ |
| $n_f$ | Count of neighbors within `visual` | **Scalar Integer** | **Scalar Integer** (`len(neighbors)`) | $\{0, 1, \dots, N-1\}$ |

### 2.2 Key Algebraic Question: *"Are We Dividing a Vector by a Vector?"*

**No.** Look closely at the term inside Eqs. (4)–(6):

$$
\text{rand} \times \text{step} \times \frac{\mathbf{T} - \mathbf{X}_i}{\|\mathbf{T} - \mathbf{X}_i\|}
$$

where target $\mathbf{T} \in \{\mathbf{X}_j, \mathbf{X}_i^c, \mathbf{X}_i^{\max}\}$:

1. The numerator $(\mathbf{T} - \mathbf{X}_i)$ is a **vector** pointing from $\mathbf{X}_i$ toward $\mathbf{T}$, whose length happens to equal the distance between them.
2. The double vertical bars $\|\mathbf{T} - \mathbf{X}_i\|$ denote the **Euclidean ($L_2$) norm**, which collapses a vector into a **single non-negative scalar number** equal to its geometric length:
   $$L = \|\mathbf{T} - \mathbf{X}_i\|_2 = \sqrt{\sum_{k=1}^{D} (T_k - X_{i,k})^2} \in \mathbb{R}_{\ge 0}.$$
3. Dividing each component of the vector $(\mathbf{T} - \mathbf{X}_i)$ by the positive **scalar** $L$ yields the **unit direction vector** $\hat{\mathbf{u}}$ ($\|\hat{\mathbf{u}}\|_2 = 1$). This deliberately **removes the raw distance** between $\mathbf{X}_i$ and $\mathbf{T}$ so the move size is strictly controlled by $\text{rand} \times \text{step}$ (scalar magnitude) rather than accidentally overshooting when $\mathbf{T}$ is far away.
4. Finally, scalar multiplication $(\text{rand} \times \text{step}) \cdot \hat{\mathbf{u}}$ produces a displacement vector of exact length $\text{rand} \times \text{step}$, which is added element-wise to $\mathbf{X}_i$.

> [!NOTE]
> **Subtlety in the `else` branch of Eq. (4):** As printed in Su & Guo (2017) p. 2, Eq. (4) writes $X_i + \text{rand} \times \text{step}$. In multi-dimensional continuous AFSA, $\text{rand}$ in that fallback branch must be signed (e.g., $\text{Uniform}(-1, 1)^D$) or the swarm can only drift along positive coordinates. In [`fsa_rst.py#L180-L183`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L180-L183), the implementation handles this cleanly by sampling `direction = np.random.choice([-1.0, 1.0])` before multiplying by `np.random.rand() * step`.

---

### 2.3 Worked Numerical Example A: General 3D Continuous Vector Space ($D = 3$)

Suppose $D = 3$, fish $i$ is at $\mathbf{X}_i = (2.0,\ 1.0,\ 4.0)$ with food fitness scalar $Y_i = 0.50$, and we have `rand = 0.6`, `step = 2.5`, crowd factor $\sigma = 0.618$.

#### Case 1: Preying Move — Eq. (4) when $Y_i < Y_j$
Suppose a random neighbor $\mathbf{X}_j = (5.0,\ 5.0,\ 4.0)$ has fitness scalar $Y_j = 0.80 > Y_i = 0.50$:

1. **Vector subtraction ($\mathbf{X}_j - \mathbf{X}_i$):**
   $$\mathbf{d} = (5.0 - 2.0,\ 5.0 - 1.0,\ 4.0 - 4.0) = (3.0,\ 4.0,\ 0.0) \quad \text{(Vector)}$$
2. **Scalar Euclidean norm ($\|\mathbf{X}_j - \mathbf{X}_i\|_2$):**
   $$L = \sqrt{3.0^2 + 4.0^2 + 0.0^2} = \sqrt{9 + 16 + 0} = 5.0 \quad \text{(Scalar)}$$
3. **Unit direction vector ($\hat{\mathbf{u}} = \mathbf{d} / L$):**
   $$\hat{\mathbf{u}} = \frac{(3.0,\ 4.0,\ 0.0)}{5.0} = (0.60,\ 0.80,\ 0.00) \quad \text{(Unit Vector, } \|\hat{\mathbf{u}}\| = 1\text{)}$$
4. **Scalar stride ($\text{rand} \times \text{step}$):**
   $$s = 0.6 \times 2.5 = 1.5 \quad \text{(Scalar)}$$
5. **Scaled step vector ($s \cdot \hat{\mathbf{u}}$):**
   $$\Delta \mathbf{X} = 1.5 \times (0.60,\ 0.80,\ 0.00) = (0.90,\ 1.20,\ 0.00) \quad \text{(Vector)}$$
6. **Updated position ($\mathbf{X}_{i|\text{next}} = \mathbf{X}_i + \Delta \mathbf{X}$):**
   $$\mathbf{X}_{i|\text{next}} = (2.0,\ 1.0,\ 4.0) + (0.90,\ 1.20,\ 0.00) = (2.90,\ 2.20,\ 4.00) \quad \text{(Vector)}$$

#### Case 2: Swarming Crowding Check — Eq. (5)
Notice that the condition $\sigma Y_i < \dfrac{Y_c}{n_f}$ compares two **pure scalars**:
- Suppose $n_f = 1$ neighbor is within visual scope with centroid $\mathbf{X}_i^c = (4.0,\ 2.0,\ 4.0)$ and $Y_c = 0.80$:
  - Left-hand side (scalar): $\sigma Y_i = 0.618 \times 0.50 = 0.309$
  - Right-hand side (scalar): $Y_c / n_f = 0.80 / 1 = 0.800$
  - Since $0.309 < 0.800$ is `True`, fish $i$ computes vector move toward $\mathbf{X}_i^c$ using Steps 1–6 above.
- Suppose instead $n_f = 4$ neighbors are packed inside visual scope with centroid $Y_c = 0.80$:
  - Right-hand side (scalar): $Y_c / n_f = 0.80 / 4 = 0.200$
  - Now $0.309 < 0.200$ is `False` (too crowded!), so the `else` branch triggers $\text{prey}(\mathbf{X}_i)$.

---

### 2.4 Worked Numerical Example B: How `fsa_rst.py` Actually Computes It in 1D Rank Space (Su & Guo Eq. 12–13)

Using Table 1 ($C(7, 4) = 35$ combinations) from Su & Guo (2017, p. 3), verified directly via [`CombinatorialCoder`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/rst_core.py#L166-L235):

- Fish $i$ sits at combinatorial rank $X_i = 14 \xrightarrow{\text{DetoCo}} \{1, 3, 5, 6\}$, with $\gamma = Y_i = 0.50$.
- Neighbor $X_j = 22 \xrightarrow{\text{DetoCo}} \{2, 3, 4, 6\}$, with $\gamma = Y_j = 0.75 > Y_i$.
- Parameters: `rand = 0.4`, `step = 3.0`.

In [`fsa_rst.py#L176-L184`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L176-L184), because `DetoCo` already compressed the 4-attribute subset into a **1D integer scalar** ($D = 1$):

1. Scalar difference: $X_j - X_i = 22 - 14 = +8$.
2. Norm collapses to scalar absolute value: $\|X_j - X_i\| = |22 - 14| = 8$.
3. Normalized direction collapses to scalar sign: $\dfrac{22 - 14}{|22 - 14|} = \dfrac{+8}{8} = +1$.
4. Continuous step increment (scalar float):
   $$\Delta = \text{rand} \times \text{step} \times (+1) = 0.4 \times 3.0 \times (+1) = +1.2.$$
5. **Discrete Mapping Eq. (13)** via [`apply_discrete_step`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L46-L61):
   $$X_{i|\text{next}} = \begin{cases} X_i + \text{round}(\Delta) + 1, & \Delta > 0 \\ X_i + \text{round}(\Delta) - 1, & \Delta < 0 \end{cases}$$
   Since $\Delta = +1.2 > 0$:
   $$X_{i|\text{next}} = \text{clip}\big(14 + \text{round}(1.2) + 1,\ 1,\ 35\big) = 14 + 1 + 1 = 16 \xrightarrow{\text{DetoCo}} \{1, 3, 6, 7\}.$$

### 2.5 Three Important Implementation Realities Across This Codebase

1. **Hybrid Geometry in [`fsa_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py) and [`fsa_memory_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_memory_rst.py):**
   - **Neighborhood membership (`visual_h`) in `_swarm_behavior` / `_follow_behavior`** uses **discrete set Hamming distance** $d_H(h(X_i), h(X_k)) = |h(X_i) \oplus h(X_k)|$ on the *decoded feature subsets* ([`fsa_rst.py#L129-L137`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L129-L137), [`fsa_memory_rst.py#L116-L154`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_memory_rst.py#L116-L154)), because neighbors close in feature overlap can be far apart in lexicographical rank!
   - **Centroid and displacement**, however, still operate in **1D combinatorial rank space**: `center_pos = round(mean([f.position for f in neighbors]))` ([`fsa_rst.py#L219`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L219)) and `(target - xi) / abs(target - xi)`, followed by Eq. (13). And `_prey_behavior` ([`fsa_rst.py#L162`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L162)) probes integer offsets within `[-visual, +visual]` directly in rank space.
2. **Strict Unnormalized Crowding Bottleneck in Eq. (5)–(6):**
   - Literally implementing $\sigma Y_i < Y_c / n_f$ (with $\sigma = 0.618$ and unnormalized neighbor count $n_f \in \mathbb{Z}_{\ge 1}$, as in [`fsa_rst.py#L224,L269`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L224-L269)) makes the right-hand side shrink by $1 / n_f$. For example, if $Y_i = 0.60$, $Y_{\max} = 0.90$, and $n_f = 3$, then $0.618 \times 0.60 = 0.3708 \not< 0.90 / 3 = 0.300$ — forcing the fish back to `prey()` even though the leader is 50% stronger!
   - By contrast, [`DIPC_SR/dipc_optimizer.py#L353-L385`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/dipc_optimizer.py#L353-L385) normalizes crowding density by swarm size (`crowd_ratio = len(neighbors) / pop_count`) and checks `sigma * crowd_ratio * Y_i < Y_target`, preventing excessive choking when several neighbors sit within `visual_h`.
3. **True Subset-Space Vectors in `DIPC_SR`:**
   - Rather than compressing subsets to a 1D integer rank (which breaks $C(500, 10) > 10^{20}$ on high-$D$ tables), [`DIPC_SR/dipc_optimizer.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/dipc_optimizer.py) represents each fish directly as a canonical attribute subset $R \subseteq C$ (equivalent to a $|C|$-dimensional binary vector). [`_step_toward_target`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/dipc_optimizer.py#L301-L325) moves directly along the Hamming symmetric difference $(R_{\text{target}} \setminus R_i)$ vs. $(R_i \setminus R_{\text{target}})$, and [`_swarm`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/dipc_optimizer.py#L360-L386) forms a genuine set-space majority centroid (`counts.most_common(m)`).

---

## 3. Complete Inspection of $\gamma$ Across All Algorithms in the Codebase

### 3.1 Ground-Truth Mathematical Definition (Pawlak 1994; Su & Guo 2017 Eqs. 1–2)

For decision table $S = (U, C \cup D, V, f)$ and condition subset $R \subseteq C$:

1. **Indiscernibility Relation (Eq. 1):**
   $$\text{IND}(R) = \{(x, y) \in U \times U \mid f(x, a) = f(y, a),\ \forall a \in R\}$$
   which partitions $U$ into equivalence classes $U/\text{IND}(R) = \{[x]_R : x \in U\}$.
2. **$R$-Lower Approximation & Positive Region:**
   $$\underline{R}(X) = \{x \in U \mid [x]_R \subseteq X\}, \qquad \text{POS}_R(D) = \bigcup_{X \in U/\text{IND}(D)} \underline{R}(X)$$
   Equivalently, an equivalence class $[x]_R$ lies inside $\text{POS}_R(D)$ **if and only if every object inside $[x]_R$ shares the exact same decision value** ($|D([x]_R)| = 1$).
3. **Rough Set Dependency Degree $\gamma_R(D)$ (Eq. 2):**
   $$\gamma_R(D) = \frac{|\text{POS}_R(D)|}{|U|} \in [0, 1].$$

---

### 3.2 Master Audit Table — All Algorithms & Evaluators

| Module / Notebook Function | Source Location | Underlying $\gamma$ Method | Matches Exact Classical $\gamma_R(D)$? | Verified Findings, Formula Nuances & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **`calculate_dependency`** | [`rst_core.py#L49-L72`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/rst_core.py#L49-L72) | `pandas groupby` + `nunique == 1` | **Yes (Exact)** | Returns `0.0` if `cond_list == []`. Caveat: `groupby(..., dropna=True)` drops missing rows if input contains uncleaned `NaN`s. |
| **`FastRSTEvaluator`** | [`rst_core.py#L75-L136`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/rst_core.py#L75-L136) | NumPy `np.unique(..., axis=0)` + `max_dec == min_dec` | **Yes (Exact)** | Pre-encodes attributes to `int64`. Matches `calculate_dependency` to `0.00e+00` while running 50x–100x faster. Empty subset returns `0.0`. |
| **`RFSA_RST`** | [`fsa_rst.py#L115-L123`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_rst.py#L115-L123) | `FastRSTEvaluator.eval_indices(core + L_sel)` | **Yes (Exact)** | Pure RST dependency fitness $F(X) = \gamma_{h(X) \cup \text{Core}}(D)$ (Eq. 14). Stops when $\gamma \approx \gamma_C$ (`atol=1e-5`). |
| **`RFSA_Memory_RST`** | [`fsa_memory_rst.py#L156-L208`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_memory_rst.py#L156-L208) | `FastRSTEvaluator` + 3-tier cache | **Yes (Exact)** | Global memory key `tuple(sorted(core + L_sel))` is mathematically lossless because $\text{IND}(R)$ is permutation-invariant. |
| **`RGA_RST`** | [`ga_rst.py#L72-L75`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/ga_rst.py#L72-L75) | `FastRSTEvaluator.eval_indices(core + non_core)` | **Yes (Exact)** | Pure $\gamma_R(D)$ fitness inside restrained cardinality levels $m=1\dots n$. Mutation safely deduplicates & refills to size `m`. |
| **`PSO_RST`** (`.py`) | [`pso_rst.py#L74-L89`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/pso_rst.py#L74-L89) | `FastRSTEvaluator` + Wang et al. composite fitness | **$\gamma$ Exact; Search Optimizes Composite $F$** | True $\gamma_R(D)$ is computed accurately on L84 & L202 (`dependency`), **but `pbest`/`gbest` rank composite** $F(R) = 0.9\gamma_R(D) + 0.1(\lvert C \rvert - \lvert R \rvert)/\lvert C \rvert$. Tracked `best_valid_reduct_X` (L188–200) protects valid $\gamma_C$ solutions when found. |
| **`ASO_RST` / `ACO_RST`** | [`aso_rst.py#L80-L154`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/aso_rst.py#L80-L154), [`aco_rst.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/aco_rst.py) | `FastRSTEvaluator.eval_indices` | **Yes (Exact)** | Exact marginal gain $\eta_a = \max(10^{-4}, \gamma_{R \cup \{a\}} - \gamma_R)$ plus backward pruning guaranteeing $\gamma_R = \gamma_C$. |
| **`StaticRSTEvaluator`** (`DIPC_SR`) | [`DIPC_SR/baseline_rst.py#L95-L170`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/baseline_rst.py#L95-L170) | Vectorized `np.unique` + `canonicalize_partition` | **Yes (Exact)** | Exact classical $U/R$ & $\text{POS}_R(D)$. Minor $R=\emptyset$ distinction: `compute_gamma_only(()) -> 0.0`, while `evaluate_state(()) -> 1.0` if $D$ is constant across all of $U$ (matches strict theory). |
| **`DynamicIncrementalEvaluator`** (`DIPC_SR`) | [`DIPC_SR/incremental_partition.py#L109-L354`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/incremental_partition.py#L109-L354) | Boundary-only refinement + 2-step quotient-then-refine | **Yes (100% Exact)** | Exploits $\text{POS}_P(D) \subseteq \text{POS}_Q(D)$ on supersets; `is_exact_equivalence_partition` guard blocks unsafe merges from partially skipped states. |
| **`LexicographicalSubsetTrie`** (`DIPC_SR`) | [`DIPC_SR/trie_cache.py#L153-L236`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/trie_cache.py#L153-L236) | Exact cache + RST Monotonicity inheritance | **Yes (100% Exact)** | Upward saturation ($\gamma_A = \gamma_C \implies \gamma_R = \gamma_C$ for $A \subseteq R$) and downward zero ($\gamma_S = 0 \implies \gamma_R = 0$ for $R \subseteq S$) are mathematical theorems, zero approximation. |
| **Notebook `RFSA-RST`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cell 3) | Notebook `calculate_dependency` | **Yes (Exact)** | Uses simplified $\pm 1$ random stepping rather than full Eq. (4)–(6) prey/swarm/follow, but $\gamma$ formula & `+ core` inclusion are exact. |
| **Notebook `PSO-RST`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cell 5) | Notebook `calculate_dependency` | **Yes (Exact)** | Unlike `pso_rst.py`, uses **raw** $\gamma_R(D)$ (no size penalty in fitness) and breaks ties with `sum(X[i]) < sum(gbest)`. |
| **Notebook `PDA QuickReduct`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cell 7) | Notebook `calculate_dependency` | **Yes (Exact)** | Greedy forward selection computing exact $\gamma_{R \cup \{a\}}(D)$ until `best_gamma == gamma_c`. |
| **Notebook `IFSANRSR (NRS)`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cells 1 & 9) | `calculate_nrs_dependency(radius=0.15)` | **No (Different Measure: $\gamma^\delta_R(D)$)** | Computes **Neighborhood Rough Set** dependency via $L_2$ balls of radius $\delta = 0.15$ on $z$-scored columns. Not equivalent to Pawlak $\gamma_R(D)$ on continuous attributes! |
| **Notebook `Re-heat SA`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cell 11) | Notebook `calculate_dependency` | **$\gamma$ Exact; Output Not Guaranteed Valid** | Evaluates exact $\gamma$, but returns `current_state` at termination instead of `best_valid`, so an accepted uphill/downhill move before `max_steps` can return $\gamma < \gamma_C$. |
| **Notebook `RFSA-Memory` & `RFSA-MG`** | [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cells 14 & 16) | Cached `calculate_dependency` | **Yes (Exact)** | `RFSA-Memory` caches by `tuple(sorted(attrs))`; `RFSA-MG` validates full dependency first and prunes redundant non-core attributes. |

---

### 3.3 Detailed Code Inspection & Empirical Cross-Verification Findings

#### A. Live Cross-Verification of $\gamma_R(D)$ Parity (`0.000000000000` Difference)

Running 100 randomized subset trials (25 trials per dataset) across all four classical RST evaluators in this workspace confirmed exact numerical equivalence:

| Dataset | $\lvert U \rvert$ | $\lvert C \rvert$ | Discretization | True $\gamma_C(D)$ | Max $\lvert \Delta \gamma \rvert$ (`pandas` vs `FastRST` vs `StaticRST` vs `DynamicInc`) |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Zoo** | 101 | 16 | Native categorical | `1.000000` | **`0.000000000000`** |
| **Iris** | 150 | 4 | Quantile (`q=4`) | `0.913333` | **`0.000000000000`** |
| **Wine** | 178 | 13 | Quantile (`q=3`) | `1.000000` | **`0.000000000000`** |
| **SPECT Heart** | 267 | 22 | Native binary `{0,1}` | `0.816479` | **`0.000000000000`** |

*(And in `DIPC_SR`, every one of the 18 runs across Zoo, Iris, Wine, SPECT, Madelon, and Arcene passed [`validate_reduct_independently`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/profiler.py#L170-L183) against an uncached `StaticRSTEvaluator` within `1e-9`.)*

#### B. Live Algorithm Verification (`RFSA_RST`, `RFSA_Memory_RST`, `RGA_RST`, `PSO_RST`, `ASO_RST`)

Comparing each algorithm's self-reported `'dependency'` against an independent call to `rst_core.calculate_dependency(df, res['reduct'], 'D')` (`seed = 42`):

| Algorithm | Zoo ($\lvert C \rvert = 16$, $\gamma_C = 1.0$) | Iris `q=4` ($\lvert C \rvert = 4$, $\gamma_C = 0.913333$) | $\lvert \text{reported } \gamma - \text{true } \gamma \rvert$ | Valid Reduct ($\gamma_R = \gamma_C$)? |
| :--- | :--- | :--- | :---: | :---: |
| `RFSA_RST` | $\lvert R \rvert = 5$, $\gamma = 1.000000$ | $\lvert R \rvert = 4$, $\gamma = 0.913333$ | `0.0e+00` | **True** |
| `RFSA_Memory_RST` | $\lvert R \rvert = 5$, $\gamma = 1.000000$ | $\lvert R \rvert = 4$, $\gamma = 0.913333$ | `0.0e+00` | **True** |
| `RGA_RST` | $\lvert R \rvert = 5$, $\gamma = 1.000000$ | $\lvert R \rvert = 4$, $\gamma = 0.913333$ | `0.0e+00` | **True** |
| `PSO_RST` | $\lvert R \rvert = 5$, $\gamma = 1.000000$ | $\lvert R \rvert = 4$, $\gamma = 0.913333$ | `0.0e+00` | **True** |
| `ASO_RST` | $\lvert R \rvert = 5$, $\gamma = 1.000000$ | $\lvert R \rvert = 4$, $\gamma = 0.913333$ | `0.0e+00` | **True** |

#### C. Crucial Findings & Nuances Discovered During Code Inspection

1. **`PSO_RST` Composite Fitness vs. Pure $\gamma_R(D)$ ([`pso_rst.py#L84-L89`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/pso_rst.py#L84-L89)):**
   - Inside `_eval_particle`, `PSO_RST` computes exact $\gamma_R(D)$ first (`gamma = self.evaluator.eval_indices(selected_indices)`), then computes:
     $$F(R) = \alpha \cdot \gamma_R(D) + (1 - \alpha) \cdot \frac{|C| - |R|}{|C|}, \qquad \alpha = 0.9.$$
   - Because dropping features awards up to $0.10$ in $F(R)$, a smaller *invalid* subset ($\gamma < \gamma_C$) can outscore a larger *valid* subset ($\gamma = \gamma_C$) in `gbest`. Fortunately, [`pso_rst.py#L145,L188-L202`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/pso_rst.py#L145-L202) guards against returning a degraded `gbest` by separately tracking `best_valid_reduct_X` whenever $\gamma_R(D) \approx \gamma_C$, and always recomputing true $\gamma$ for `'dependency'`. (Only if no particle ever visits a $\gamma_C$-valid subset within `max_iter` does it fall back to `gbest_X`.)

2. **Why `IFSANRSR` (`calculate_nrs_dependency`) Differs from Classical $\gamma$ ([`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) Cell 1 & Cell 9):**
   - `calculate_nrs_dependency` computes:
     $$\delta_R(x_i) = \left\{ x_k \in U \ \middle|\ \left\| \frac{f(x_k, R) - f(x_i, R)}{\sigma_R} \right\|_2 \le 0.15 \right\}, \qquad \gamma^\delta_R(D) = \frac{|\{x_i \in U : \forall x_k \in \delta_R(x_i),\ D(x_k) = D(x_i)\}|}{|U|}.$$
   - On discrete/integer tables (like `Zoo`), consecutive attribute values are at least $1.0/\sigma_a > 0.15$ apart, so $\delta_R(x_i)$ collapses to exact equality $[x_i]_R$ and matches classical $\gamma_R(D)$.
   - **However, on un-discretized continuous tables (`Cell 17` loads raw `Iris` and raw `Wine`), NRS $\gamma^\delta$ diverges sharply from classical $\gamma$:**
     - Raw Continuous `Iris` (first 2 features): classical $\gamma = 0.8400$ vs. NRS $\gamma^\delta(0.15) = 0.6800$.
     - Raw Continuous `Wine` (first 2 features): classical $\gamma = 1.0000$ vs. NRS $\gamma^\delta(0.15) = 0.7697$.
   - This directly explains why, in the saved thesis comparison ([`main.tex#L514-L545`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/main.tex#L514-L545)), `IFSANRSR` kept `10` features on continuous `Wine` while classical `RFSA-RST` stopped at `2` features (two continuous floats already gave unique object equivalence keys!). Also note a subtle NRS property: fixing scalar `radius = 0.15` while the unnormalized Euclidean vector dimension $|R|$ grows causes $\| \cdot \|_2$ distances to scale by $\sim\sqrt{|R|}$, making $\delta$-balls shrink purely from dimensionality.

3. **Un-discretized vs. Discretized Benchmark Datasets Across Workspace Files:**
   - [`final_Rough_Set_Theory_and_Fish_Swarm.ipynb`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/final_Rough_Set_Theory_and_Fish_Swarm.ipynb) (Cell 17) loads `Iris` and `Wine` without discretization and loads only `SPECT.train` (80 rows, $\gamma_C = 0.7250$).
   - [`test_benchmark_comparison.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/test_benchmark_comparison.py#L44-L74) and [`DIPC_SR/datasets.py`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/datasets.py#L260-L300) properly quantile-discretize `Iris` (`q=4`, $\gamma_C = 0.913333$) and `Wine` (`q=3`, $\gamma_C = 1.0$), and `DIPC_SR` combines `SPECT.train + SPECT.test` (267 rows, $\gamma_C = 0.816479$). When comparing reduct sizes or $\gamma_C$ across thesis tables, always distinguish whether a run used raw floats vs. discretized tables or `SPECT.train` (80 rows) vs. full `SPECT` (267 rows).

4. **Incremental Exactness Guard in `DIPC_SR` ([`DIPC_SR/incremental_partition.py#L195,L344`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech%20cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR/incremental_partition.py#L195-L344)):**
   - Pure superset boundary refinement (`incremental_refine`) skips objects already inside $\text{POS}_P(D)$ and splits only `boundary_indices`. While $\gamma$ and the boundary classes are **100% exact**, the skipped consistent blocks are intentionally frozen without subdividing consistent objects along newly added columns.
   - Because decremental merging (`incremental_quotient_then_refine`) relies on knowing exact finest $U/\text{IND}(P)$ classes before removing an attribute, `DynamicIncrementalEvaluator` sets `is_exact_equivalence_partition = False` whenever consistent blocks were skipped (`parent.pos_count > 0`) and forces a safe `fallback_full_scan` if a removal/swap originates from such a state — preventing any subtle false-merge error in $\gamma_R(D)$.
