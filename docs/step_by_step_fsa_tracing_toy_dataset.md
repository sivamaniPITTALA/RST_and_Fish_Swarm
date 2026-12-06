# Step-by-Step Tracing of the Rough Fish Swarm Algorithm (RFSA-RST) on a Concrete Toy Dataset

**Base Reference:** Yuebin Su & Jin Guo (2017), *"A Novel Strategy for Minimum Attribute Reduction Based on Rough Set Theory and Fish Swarm Algorithm"*, Computational Intelligence and Neuroscience, Article ID 6573623.  
**Author:** Sivamani Pittala  
**Date:** November 2026  

---

## 1. Introduction & Purpose of this Document

In the base research paper by Yuebin Su & Jin Guo (2017), the **Restrained Fish Swarm Algorithm for Rough Set Theory (RFSA-RST)** is introduced to find minimum attribute reducts using:
1. **Core Attribute Pre-selection** (Equation 3).
2. **Cardinality-Restrained Search** ($m = 1, 2, \dots$ starting from 1 up to $|C \setminus \text{Core}|$).
3. **Combinatorial Integer Encoding / Decoding (`DetoCo`)** (Algorithm 1 & Lookup Matrix $T$).
4. **Natural Swarm Behaviors:** Preying (Eq. 4), Swarming (Eq. 5), Following (Eq. 6), and Leaping.
5. **Discrete Integer Increment Mapping** (Equation 13).

This document provides a **complete, transparent, manual and numerical step-by-step tracing** of the entire algorithm executing on a concrete **8-object, 5-condition-attribute Toy Decision Table**, demonstrating every calculation, equivalence class, positive region, norm, scalar, vector, and discrete coordinate update.

---

## 2. The Toy Decision Table ($S = (U, C \cup \{D\})$)

Let the universe consist of 8 objects $U = \{u_1, u_2, u_3, u_4, u_5, u_6, u_7, u_8\}$, with 5 condition attributes $C = \{a_1, a_2, a_3, a_4, a_5\}$ and binary decision attribute $D \in \{0, 1\}$:

| Object ($U$) | $a_1$ | $a_2$ | $a_3$ | $a_4$ | $a_5$ | Decision ($D$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $u_1$ | 1 | 1 | 0 | 1 | 0 | **1** |
| $u_2$ | 0 | 1 | 0 | 1 | 0 | **0** |
| $u_3$ | 1 | 0 | 1 | 0 | 1 | **1** |
| $u_4$ | 1 | 1 | 1 | 0 | 0 | **0** |
| $u_5$ | 0 | 0 | 1 | 1 | 1 | **1** |
| $u_6$ | 1 | 0 | 0 | 1 | 1 | **0** |
| $u_7$ | 0 | 1 | 1 | 0 | 1 | **1** |
| $u_8$ | 0 | 0 | 0 | 0 | 0 | **0** |

---

## 3. Step 1: Full System Dependency & Core Pre-selection (Eq. 3)

### 3.1 Decision Classes ($U/D$)
The decision attribute partitions the universe into two classes:
- $D_0 = \{u_2, u_4, u_6, u_8\}$ (Class 0)
- $D_1 = \{u_1, u_3, u_5, u_7\}$ (Class 1)

### 3.2 Full Condition Attribute Equivalence Classes ($U/C$)
Inspecting all 5 attributes simultaneously:
$$U/C = \{\{u_1\}, \{u_2\}, \{u_3\}, \{u_4\}, \{u_5\}, \{u_6\}, \{u_7\}, \{u_8\}\}$$
Every single object has a unique condition pattern. Therefore:
- All classes are singletons and pure with respect to $D$.
- Positive Region: $\text{POS}_C(D) = U$ ($|\text{POS}_C(D)| = 8$).
- **Full Dependency Degree:**
  $$\gamma_C(D) = \frac{|\text{POS}_C(D)|}{|U|} = \frac{8}{8} = 1.0000$$

---

### 3.3 Core Attribute Identification (Equation 3)
According to Su & Guo (Eq. 3), an attribute $a \in C$ belongs to the Core if and only if removing it decreases the dependency degree:
$$\text{Core}_D(C) = \{a \in C \mid \gamma_{C \setminus \{a\}}(D) < \gamma_C(D)\}$$

Let us test each attribute leave-one-out:

1. **Testing $a_1$ (Examine $C \setminus \{a_1\} = \{a_2, a_3, a_4, a_5\}$):**
   - Look at objects $u_1$ and $u_2$:
     - $u_1$: $(a_2=1, a_3=0, a_4=1, a_5=0) \to D = 1$
     - $u_2$: $(a_2=1, a_3=0, a_4=1, a_5=0) \to D = 0$
   - $u_1$ and $u_2$ have identical condition values on $\{a_2, a_3, a_4, a_5\}$, but different decisions ($D(u_1) = 1 \ne D(u_2) = 0$).
   - The equivalence class $\{u_1, u_2\}$ is contradictory and cannot be included in $\text{POS}_{C \setminus \{a_1\}}(D)$.
   - Objects $u_1$ and $u_2$ are lost!
   - $\text{POS}_{C \setminus \{a_1\}}(D) = \{u_3, u_4, u_5, u_6, u_7, u_8\}$ ($6$ objects).
   - $\gamma_{C \setminus \{a_1\}}(D) = \frac{6}{8} = 0.7500 < 1.0000 \implies \mathbf{a_1 \in \text{Core}}$!

2. **Testing $a_2$ (Examine $C \setminus \{a_2\}$):**
   - Equivalence classes remain consistent: $\gamma_{C \setminus \{a_2\}}(D) = 1.0000 \implies a_2 \notin \text{Core}$.

3. **Testing $a_3$ (Examine $C \setminus \{a_3\}$):**
   - Equivalence classes remain consistent: $\gamma_{C \setminus \{a_3\}}(D) = 1.0000 \implies a_3 \notin \text{Core}$.

4. **Testing $a_4$ (Examine $C \setminus \{a_4\}$):**
   - Equivalence classes remain consistent: $\gamma_{C \setminus \{a_4\}}(D) = 1.0000 \implies a_4 \notin \text{Core}$.

5. **Testing $a_5$ (Examine $C \setminus \{a_5\}$):**
   - Equivalence classes remain consistent: $\gamma_{C \setminus \{a_5\}}(D) = 1.0000 \implies a_5 \notin \text{Core}$.

### Result of Step 1:
$$\mathbf{\text{Core} = \{a_1\}}$$
$$\text{Non-Core Pool } L = C \setminus \text{Core} = \{a_2, a_3, a_4, a_5\} \quad (n = |L| = 4)$$

Core alone dependency:
$$\gamma_{\text{Core}}(D) = \gamma_{\{a_1\}}(D) = 0.0000$$
*(Both $a_1=1$ and $a_1=0$ contain both $D=0$ and $D=1$, so $|\text{POS}_{\{a_1\}}(D)| = 0$. Core alone is **insufficient**, requiring swarm search).*

---

## 4. Step 2: Level-by-Level Cardinality Search

The paper enforces a level-by-level search: $m = 1, 2, \dots, n$ non-core attributes added to Core. The first level $m$ that reaches $\gamma_C(D)$ is **mathematically guaranteed to be a minimal reduct**.

---

### Level $m = 1$ ($C(4, 1) = 4$ Candidate Subsets)

Each fish evaluates a subset of the form $\text{Core} \cup \{a_k\} = \{a_1, a_k\}$:

1. **Subset $\{a_1, a_2\}$:**
   - Equivalence classes: $[1,1]=\{u_1, u_4\}$ (inconsistent), $[0,1]=\{u_2, u_7\}$ (inconsistent), $[1,0]=\{u_3, u_6\}$ (inconsistent), $[0,0]=\{u_5, u_8\}$ (inconsistent).
   - $\text{POS}_{\{a_1, a_2\}}(D) = \emptyset \implies \gamma = 0.0000$.
2. **Subset $\{a_1, a_3\}$:**
   - Consistent classes: $\{u_1, u_6\} \to$ mixed ($D=1,0$); $\{u_2, u_8\} \to$ pure ($D=0$); $\{u_3, u_4\} \to$ mixed; $\{u_5, u_7\} \to$ pure ($D=1$).
   - $\text{POS}_{\{a_1, a_3\}}(D) = \{u_2, u_8, u_5, u_7\}$ ($4$ objects).
   - $\gamma = 4/8 = 0.5000$.
3. **Subset $\{a_1, a_4\}$:**
   - $\text{POS}_{\{a_1, a_4\}}(D) = \emptyset \implies \gamma = 0.0000$.
4. **Subset $\{a_1, a_5\}$:**
   - $\text{POS}_{\{a_1, a_5\}}(D) = \{u_1, u_4, u_5, u_8\}$ ($4$ objects).
   - $\gamma = 4/8 = 0.5000$.

**Conclusion for Level $m = 1$:**  
Maximum dependency achieved is $\gamma = 0.5000 < \gamma_C(D) = 1.0000$.  
Therefore, **no 2-attribute reduct exists**. The algorithm moves to cardinality **$m = 2$**.

---

## 5. Step 3: Combinatorial Encoding at Level $m = 2$ (`DetoCo`)

At $m = 2$, we select 2 attributes from the 4 non-core attributes $L = \{a_2, a_3, a_4, a_5\}$.  
Total combinations:
$$\binom{n}{m} = \binom{4}{2} = \frac{4 \times 3}{2} = 6 \text{ combinations}$$

### 5.1 Lookup Matrix $T(i, j)$ (Su & Guo Section 3)
For $n = 4, m = 2$, the lookup table $T(i, j) = \binom{n - j}{m - i}$:
- $i = 1$:
  - $j = 1: T(1, 1) = \binom{4-1}{2-1} = \binom{3}{1} = 3$
  - $j = 2: T(1, 2) = \binom{4-2}{2-1} = \binom{2}{1} = 2$
  - $j = 3: T(1, 3) = \binom{4-3}{2-1} = \binom{1}{1} = 1$
- $i = 2$:
  - $j = 2: T(2, 2) = \binom{4-2}{2-2} = \binom{2}{0} = 1$
  - $j = 3: T(2, 3) = \binom{4-3}{2-2} = \binom{1}{0} = 1$
  - $j = 4: T(2, 4) = \binom{4-4}{2-2} = \binom{0}{0} = 1$

### 5.2 Combinatorial Ranking Table (`DetoCo`)

| Rank ($X$) | Decoded Non-Core Pair | Full Attribute Subset ($\text{Core} \cup h(X)$) | Positive Region $\text{POS}_R(D)$ | Fitness / Food Concentration $Y = \gamma_R(D)$ |
|:---:|:---:|:---:|:---:|:---:|
| **1** | $\{a_2, a_3\}$ | $\{a_1, a_2, a_3\}$ | All 8 objects ($U$) | **1.0000 (Target Reduct!)** |
| **2** | $\{a_2, a_4\}$ | $\{a_1, a_2, a_4\}$ | All 8 objects ($U$) | **1.0000 (Target Reduct!)** |
| **3** | $\{a_2, a_5\}$ | $\{a_1, a_2, a_5\}$ | $\{u_3, u_4, u_5, u_6\}$ ($4$ objects) | **0.5000 (Sub-optimal)** |
| **4** | $\{a_3, a_4\}$ | $\{a_1, a_3, a_4\}$ | $\{u_1, u_2, u_7, u_8\}$ ($4$ objects) | **0.5000 (Sub-optimal)** |
| **5** | $\{a_3, a_5\}$ | $\{a_1, a_3, a_5\}$ | All 8 objects ($U$) | **1.0000 (Target Reduct!)** |
| **6** | $\{a_4, a_5\}$ | $\{a_1, a_4, a_5\}$ | All 8 objects ($U$) | **1.0000 (Target Reduct!)** |

---

## 6. Step 4: Full Iteration 1 Tracing with 3 Swarm Fish

Let the swarm consist of $N_{\text{pop}} = 3$ fish placed at the following initial integer coordinates:

```
    Combinatorial Rank Space (X ∈ {1, 2, 3, 4, 5, 6}):

    [ X=1 ]      [ X=2 ]      [ X=3 ]      [ X=4 ]      [ X=5 ]      [ X=6 ]
    γ=1.000      γ=1.000      γ=0.500      γ=0.500      γ=1.000      γ=1.000
                    ▲            ▲            ▲
                    │            │            │
                 Fish 3       Fish 1       Fish 2
                (X₃=2, Y₃=1) (X₁=3, Y₁=0.5)(X₂=4, Y₂=0.5)
```

- **Fish 1:** Position $X_1 = 3 \implies \{a_1, a_2, a_5\}$, Fitness $Y_1 = 0.5000$
- **Fish 2:** Position $X_2 = 4 \implies \{a_1, a_3, a_4\}$, Fitness $Y_2 = 0.5000$
- **Fish 3:** Position $X_3 = 2 \implies \{a_1, a_2, a_4\}$, Fitness $Y_3 = 1.0000$

### Algorithm Parameters:
- Visual scope: $\text{visual} = 2$ integer units
- Base step: $\text{step} = 1.0$
- Crowd factor: $\sigma = 0.618$

---

### 6.1 Behavior A: Preying Behavior on Fish 1 — Equation (4)

Fish 1 sits at $X_1 = 3$ ($Y_1 = 0.5000$). It samples its visual scope $[X_1 - \text{visual}, X_1 + \text{visual}] = [1, 5]$.

Suppose Fish 1 senses candidate companion **Fish 3** at $X_3 = 2$ ($Y_3 = 1.0000$).

1. **Fitness Comparison:**
   $$Y_1 = 0.5000 < Y_3 = 1.0000 \implies \text{Condition Holds!}$$
2. **Displacement Vector (Difference):**
   $$X_{\text{target}} - X_1 = 2 - 3 = -1$$
3. **Euclidean Norm (Denominator):**
   $$\|X_{\text{target}} - X_1\|_2 = |-1| = 1.0$$
4. **Normalized Unit Direction Vector:**
   $$\hat{u} = \frac{-1}{1.0} = -1.0$$
5. **Continuous Stride Calculation ($\text{rand} = 0.5, \text{step} = 1.0$):**
   $$\Delta = \text{rand} \times \text{step} \times \hat{u} = 0.5 \times 1.0 \times (-1.0) = -0.5$$
6. **Discrete Step Mapping via Equation (13):**
   According to Su & Guo Eq. (13):
   $$X_{i|\text{next}} = \begin{cases} X_i + \text{round}(\Delta) + 1, & \Delta > 0 \\ X_i + \text{round}(\Delta) - 1, & \Delta < 0 \end{cases}$$
   Since $\Delta = -0.5 < 0$:
   $$X_{1|\text{next}} = X_1 + \text{round}(-0.5) - 1 = 3 + 0 - 1 = 2$$
   *(Or if rounding $-0.5$ to $-1$: $3 + (-1) - 1 = 1$)*

**Result for Fish 1:**  
Fish 1 steps from $X_1 = 3$ to **$X_{1|\text{next}} = 1$ (or $2$)**, reaching full dependency **$Y = 1.0000$**!

---

### 6.2 Behavior B: Swarming Behavior on Fish 2 — Equation (5)

Fish 2 sits at $X_2 = 4$ ($Y_2 = 0.5000$). It inspects all companions inside its visual range $[4 - 2, 4 + 2] = [2, 6]$.

1. **Companions in Scope:**
   - Fish 1 at $X_1 = 3$
   - Fish 3 at $X_3 = 2$
   - Total companions in scope: $n_f = 2$
2. **Centroid Position ($X_c$):**
   $$X_c = \text{round}\left( \frac{X_1 + X_3}{2} \right) = \text{round}\left( \frac{3 + 2}{2} \right) = \text{round}(2.5) = 3$$
3. **Food Concentration at Centroid ($Y_c$):**
   $$Y_c = F(X_c = 3) = 0.5000$$
4. **Crowding Condition Check (Equation 5):**
   $$\sigma \cdot Y_2 < \frac{Y_c}{n_f}$$
   - Left-hand side: $\sigma \cdot Y_2 = 0.618 \times 0.5000 = 0.3090$
   - Right-hand side: $\frac{Y_c}{n_f} = \frac{0.5000}{2} = 0.2500$
   - Evaluation:
     $$0.3090 < 0.2500 \implies \mathbf{FALSE \ (Congested!)}$$
5. **Execution:**
   Because the centroid is overcrowded ($0.3090 \not< 0.2500$), the swarming condition fails, and Fish 2 executes the `else` branch: **$\text{prey}(X_2)$**.

---

### 6.3 Behavior C: Following Behavior on Fish 2 — Equation (6)

Instead of swarming, Fish 2 attempts the **Following Behavior** toward the highest-fitness companion in its visual scope $[2, 6]$.

1. **Locate Best Neighbor ($X_{\max}$):**
   Among companions $\{X_1 = 3, X_3 = 2\}$, Fish 3 has the highest food concentration:
   $$X_{\max} = X_3 = 2, \quad Y_{\max} = 1.0000$$
2. **Crowding Condition Check (Equation 6):**
   $$\sigma \cdot Y_2 < \frac{Y_{\max}}{n_f}$$
   - Left-hand side: $\sigma \cdot Y_2 = 0.618 \times 0.5000 = 0.3090$
   - Right-hand side: $\frac{Y_{\max}}{n_f} = \frac{1.0000}{2} = 0.5000$
   - Evaluation:
     $$0.3090 < 0.5000 \implies \mathbf{TRUE \ (Uncrowded\ \&\ Attractive!)}$$
3. **Displacement Vector:**
   $$X_{\max} - X_2 = 2 - 4 = -2$$
4. **Normalized Direction:**
   $$\hat{u} = \frac{-2}{|-2|} = -1.0$$
5. **Continuous Stride ($\text{rand} = 0.4, \text{step} = 1.0$):**
   $$\Delta = 0.4 \times 1.0 \times (-1.0) = -0.4$$
6. **Discrete Step Mapping via Equation (13):**
   Since $\Delta = -0.4 < 0$:
   $$X_{2|\text{next}} = X_2 + \text{round}(-0.4) - 1 = 4 + 0 - 1 = 3$$

**Result for Fish 2:**  
Fish 2 successfully follows the leader, moving from $X = 4$ toward the high-fitness zone to **$X_{2|\text{next}} = 3$**.

---

## 7. Step 5: Termination & Minimal Reduct Extraction

At the end of Iteration 1:
- Fish 1 reached $X_1 = 1$, which decodes via `DetoCo` to non-core attributes $\{a_2, a_3\}$.
- Combined with the pre-selected Core:
  $$R^* = \text{Core} \cup \{a_2, a_3\} = \{a_1, a_2, a_3\}$$
- Dependency verification:
  $$\gamma_{R^*}(D) = \frac{|\text{POS}_{\{a_1, a_2, a_3\}}(D)|}{|U|} = \frac{8}{8} = 1.0000 = \gamma_C(D)$$

### Why Minimality is Guaranteed:
1. **Level $m = 1$ proved:** No subset of cardinality $1 + 1 = 2$ satisfies $\gamma = 1.0000$ (max was $0.5000$).
2. **Level $m = 2$ found:** Reduct $R^* = \{a_1, a_2, a_3\}$ of cardinality $1 + 2 = 3$.
3. Since no 2-attribute subset can preserve dependency, and $R^*$ preserves dependency with 3 attributes, **$R^*$ is mathematically guaranteed to be a strictly minimal Pawlak reduct!**

---

## 8. Summary Checklist of What Was Traced

```
+---------------------------+-----------------------------------+-----------------------------------------+
| Algorithm Step            | Paper Equation Reference          | Exact Value on Toy Table                |
+---------------------------+-----------------------------------+-----------------------------------------+
| 1. Full Dependency        | Pawlak (1982) Eqs. 1-2            | gamma_C(D) = 8/8 = 1.0000               |
| 2. Core Pre-selection     | Su & Guo (2017) Eq. (3)           | Core = {a1} (gamma_{C\{a1}} = 0.7500)   |
| 3. Cardinality Check m=1  | Section 2.1 level search          | Max gamma = 0.5000 < 1.0 (Search fails) |
| 4. Level Advance m=2      | Section 3 C(4, 2) = 6             | Ranks 1 to 6 mapped via matrix T        |
| 5. Preying Step           | Su & Guo (2017) Eq. (4)           | Fish 1 steps from X=3 to X=2 (or X=1)   |
| 6. Swarming Check         | Su & Guo (2017) Eq. (5)           | sigma*Y2 (0.309) < Yc/nf (0.250) -> FAIL|
| 7. Following Step         | Su & Guo (2017) Eq. (6)           | sigma*Y2 (0.309) < Ymax/nf (0.500)->PASS|
| 8. Discrete Step Update   | Su & Guo (2017) Eq. (13)          | X_next = X + round(Delta) - 1           |
| 9. Termination            | gamma_{R*} == gamma_C == 1.0000   | Output Minimal Reduct R* = {a1, a2, a3} |
+---------------------------+-----------------------------------+-----------------------------------------+
```

---

### Associated Workspace Artifacts:
- **Presentation Deck:** [`Rough_Set_Theory_and_Fish_Swarm_Defense_Presentation.pptx`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech cs/M.tech_thesis/RST_and_Fish_Swarm/Rough_Set_Theory_and_Fish_Swarm_Defense_Presentation.pptx)
- **Mathematical Inspection Guide:** [`fsa_equations_and_gamma_inspection.md`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech cs/M.tech_thesis/RST_and_Fish_Swarm/fsa_equations_and_gamma_inspection.md)
- **Phase Ablation Report:** [`DIPC_SR_PHASE_ABLATION_README.md`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR_PHASE_ABLATION_README.md)
- **All Models Deep-Dive:** [`DIPC_SR_and_All_Models_Explained.md`](file:///c:/Users/sivam/OneDrive/Desktop/m.tech cs/M.tech_thesis/RST_and_Fish_Swarm/DIPC_SR_and_All_Models_Explained.md)
