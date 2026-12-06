"""
execute_and_append_to_notebook.py
=============================================================================
1. Creates the Section 12 markdown cell and Section 12 execution code cell.
2. Executes the code cell in a fresh isolated kernel using NotebookClient.
3. Appends the markdown cell and executed code cell to
   final_Rough_Set_Theory_and_Fish_Swarm.ipynb.
4. Saves the updated notebook with all rendered outputs intact.
=============================================================================
"""

import sys
import asyncio
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import json
import nbformat as nbf
from nbclient import NotebookClient

NOTEBOOK_PATH = "final_Rough_Set_Theory_and_Fish_Swarm.ipynb"

# 1. Section 12 Markdown
sec12_md = r"""## Section 12: Negative-State Boundary Fish Swarm Optimization (NSB-FSA) & Exclusive Swarm Benchmark

### 1. Architectural Foundations of NSB-FSA
This section integrates and evaluates the **Negative-State Boundary Fish Swarm Optimization (NSB-FSA)** model, designed to maximize computational efficiency in Rough Set Theory (RST) attribute reduction through four unified principles:

1. **State Reduction via Negative Attributes & Positive Count:**
   - Instead of storing dense partition arrays or selected subsets in memory, each candidate state is represented as a compact tuple:
     $$S = (\text{neg\_mask}, \text{pos\_count})$$
     where $\text{neg\_mask} = C \setminus P$ (the unselected/omitted negative attributes), and $\text{pos\_count} = |\text{POS}_P(D)|$.
   - Rough set dependency is directly evaluated in $O(1)$ from scalar counts:
     $$\gamma_P(D) = \frac{\text{pos\_count}}{|U|}$$

2. **Fixed-Size Hash Memory & Hamming Distance Retrieval:**
   - A bounded LRU cache (capacity $K = 2,048$) stores state bitsets.
   - Hamming distance between states is computed via bitwise XOR operations:
     $$d_H(M_1, M_2) = (M_1 \oplus M_2).\text{bit\_count}()$$
   - State retrieval queries the nearest ancestor bitset $M_{\text{base}} \subset M_{\text{target}}$ with minimal Hamming distance to reuse cached boundary objects.

3. **Partition Refinement using Cached Boundary Regions:**
   - By Pawlak's monotonicity theorem, $\text{POS}_P(D) \subseteq \text{POS}_Q(D)$ for any $P \subseteq Q$.
   - Consistent objects never become inconsistent. Hence, state evaluation restricts equivalence partitioning exclusively to the cached boundary region:
     $$B_P = U \setminus \text{POS}_P(D)$$
     eliminating redundant passes over already-consistent objects and drastically accelerating high-cardinality evaluations.

4. **Majority Voting Consensus:**
   - The swarm maintains an elite pool of top-performing fish reaching target dependency.
   - The final consensus reduct is constructed via component-wise majority voting across elite bitsets:
     $$a_j \in R_{\text{consensus}} \iff \sum_{k \in \text{Elite}} \mathbb{I}(a_j \in X_k) \ge \frac{|\text{Elite}|}{2}$$
     finalized with a deterministic backward minimality pass.

---

### 2. Exclusive Fish Swarm Model Comparison Scope
The execution cell below benchmarks **NSB-FSA** exclusively against the project's other Fish Swarm Optimization models:
- **`RFSA-RST`**: Base literature Artificial Fish Swarm with corrected crowding factor.
- **`RFSA-Memory`**: Hash-memoized Artificial Fish Swarm.
- **`RFSA-MG`**: Proposed Hybrid AFSA with post-processing Modified Greedy pruning.
- **`DIPC-SR`**: Dynamic Incremental Partitioning and Caching-Based Swarm Reduction.
- **`NSB-FSA`**: Negative-State Boundary FSA with Hamming Hash Memory & Majority Voting."""

# 2. Section 12 Code Cell
sec12_code = r"""# =====================================================================
# SECTION 12 EXECUTION: NSB-FSA IMPLEMENTATION & EXCLUSIVE SWARM COMPARISON
# =====================================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rst_core import FastRSTEvaluator
from DIPC_SR.datasets import (
    load_iris_rst,
    load_zoo,
    load_wine_rst,
    load_spect,
    load_madelon,
)
from DIPC_SR.dipc_optimizer import DIPCSROptimizer
from run_research_remediation_benchmarks import run_fixed_rfsa, prune_reduct_greedy
from nsb_fsa import NegativeStateBoundaryFSA

print("=" * 85)
print("EXECUTING EXCLUSIVE FISH SWARM BENCHMARK SUITE")
print("Models: RFSA-RST, RFSA-Memory, RFSA-MG, DIPC-SR, NSB-FSA")
print("=" * 85)

benchmark_datasets = [
    load_iris_rst(),
    load_zoo(),
    load_wine_rst(),
    load_spect(),
    load_madelon(),
]

fsa_results = []
seeds = [42, 43, 44, 45, 46]

for ds in benchmark_datasets:
    print(f"\n>>> Evaluating Dataset: {ds.name} (|U|={ds.n_objects}, |C|={ds.n_features}, Core={len(ds.core_indices)})")
    df_temp = pd.DataFrame(ds.X, columns=ds.feature_names)
    df_temp['__D__'] = ds.y
    ev = FastRSTEvaluator(df_temp, ds.feature_names, '__D__')
    is_large = (ds.n_features >= 100)
    eval_seeds = seeds[:3] if is_large else seeds

    for s in eval_seeds:
        # 1. RFSA-RST
        if not is_large:
            t0 = time.perf_counter()
            r_rfsa, g_rfsa, _ = run_fixed_rfsa(ev, ds.core_indices, use_memory=False, seed=s)
            t_rfsa = time.perf_counter() - t0
            fsa_results.append({
                "Dataset": ds.name,
                "Algorithm": "RFSA-RST",
                "Seed": s,
                "Reduct Size (|R|)": len(r_rfsa),
                "Execution Time (s)": t_rfsa,
                "Final Gamma": g_rfsa,
                "Valid": np.isclose(g_rfsa, ds.gamma_c, atol=1e-5),
            })

        # 2. RFSA-Memory
        t0 = time.perf_counter()
        r_mem, g_mem, _ = run_fixed_rfsa(
            ev, ds.core_indices, use_memory=True,
            pop_size=10 if is_large else 15,
            max_iter=10 if is_large else 15,
            seed=s
        )
        t_mem = time.perf_counter() - t0
        fsa_results.append({
            "Dataset": ds.name,
            "Algorithm": "RFSA-Memory",
            "Seed": s,
            "Reduct Size (|R|)": len(r_mem),
            "Execution Time (s)": t_mem,
            "Final Gamma": g_mem,
            "Valid": np.isclose(g_mem, ds.gamma_c, atol=1e-5),
        })

        # 3. RFSA-MG
        t0 = time.perf_counter()
        r_mg = prune_reduct_greedy(ev, r_mem, ds.core_indices)
        t_mg = t_mem + (time.perf_counter() - t0)
        g_mg = ev.eval_indices(r_mg)
        fsa_results.append({
            "Dataset": ds.name,
            "Algorithm": "RFSA-MG",
            "Seed": s,
            "Reduct Size (|R|)": len(r_mg),
            "Execution Time (s)": t_mg,
            "Final Gamma": g_mg,
            "Valid": np.isclose(g_mg, ds.gamma_c, atol=1e-5),
        })

        # 4. DIPC-SR
        t0 = time.perf_counter()
        dipc_opt = DIPCSROptimizer(
            ds, mode="dipc_sr",
            pop_size=10 if is_large else 12,
            max_iter=10 if is_large else 12,
            seed=s
        )
        dipc_rec = dipc_opt.run()
        t_dipc = time.perf_counter() - t0
        fsa_results.append({
            "Dataset": ds.name,
            "Algorithm": "DIPC-SR",
            "Seed": s,
            "Reduct Size (|R|)": dipc_rec.reduct_cardinality,
            "Execution Time (s)": t_dipc,
            "Final Gamma": dipc_rec.verified_static_gamma,
            "Valid": np.isclose(dipc_rec.verified_static_gamma, ds.gamma_c, atol=1e-5),
        })

        # 5. NSB-FSA (New Model)
        t0 = time.perf_counter()
        nsb_opt = NegativeStateBoundaryFSA(
            ds.X, ds.y, ds.core_indices,
            pop_size=10 if is_large else 15,
            max_iter=10 if is_large else 20,
            seed=s
        )
        nsb_res = nsb_opt.run()
        fsa_results.append({
            "Dataset": ds.name,
            "Algorithm": "NSB-FSA",
            "Seed": s,
            "Reduct Size (|R|)": nsb_res["reduct_size"],
            "Execution Time (s)": nsb_res["time_s"],
            "Final Gamma": nsb_res["gamma"],
            "Valid": nsb_res["is_valid"],
        })

df_fsa_raw = pd.DataFrame(fsa_results)

# Aggregated Summary Table
df_fsa_summary = df_fsa_raw.groupby(["Dataset", "Algorithm"]).agg(
    Reduct_Size_Mean=("Reduct Size (|R|)", "mean"),
    Reduct_Size_Std=("Reduct Size (|R|)", "std"),
    Time_Mean_s=("Execution Time (s)", "mean"),
    Time_Std_s=("Execution Time (s)", "std"),
    Final_Gamma=("Final Gamma", "mean"),
    Validity=("Valid", lambda x: f"{x.mean() * 100:.1f}%")
).reset_index()

df_fsa_summary["Reduct_Size_Mean"] = df_fsa_summary["Reduct_Size_Mean"].round(2)
df_fsa_summary["Reduct_Size_Std"] = df_fsa_summary["Reduct_Size_Std"].fillna(0.0).round(2)
df_fsa_summary["Time_Mean_s"] = df_fsa_summary["Time_Mean_s"].round(4)
df_fsa_summary["Time_Std_s"] = df_fsa_summary["Time_Std_s"].fillna(0.0).round(4)
df_fsa_summary["Final_Gamma"] = df_fsa_summary["Final_Gamma"].round(4)

print("\n" + "=" * 85)
print("TABLE: EXCLUSIVE FISH SWARM RUNTIME & CARDINALITY COMPARISON")
print("=" * 85)
print(df_fsa_summary.to_string(index=False))

# Visualization: Runtime Comparison Across Fish Swarm Architectures
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
df_pivot_time = df_fsa_summary.pivot(index="Dataset", columns="Algorithm", values="Time_Mean_s")
swarm_cols = [c for c in ["RFSA-RST", "RFSA-Memory", "RFSA-MG", "DIPC-SR", "NSB-FSA"] if c in df_pivot_time.columns]
df_pivot_time = df_pivot_time[swarm_cols]
df_pivot_time.plot(kind="bar", ax=plt.gca(), colormap="viridis", logy=True)
plt.title("Figure 5: Exclusive Fish Swarm Runtime Comparison (Log Scale)", fontsize=11, fontweight='bold')
plt.ylabel("Execution Time (seconds, log scale)")
plt.xlabel("Dataset")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title="Fish Swarm Model", fontsize=9)

plt.subplot(1, 2, 2)
df_pivot_size = df_fsa_summary.pivot(index="Dataset", columns="Algorithm", values="Reduct_Size_Mean")
df_pivot_size = df_pivot_size[swarm_cols]
df_pivot_size.plot(kind="bar", ax=plt.gca(), colormap="plasma")
plt.title("Figure 6: Discovered Reduct Cardinality (|R|) Across Swarm Models", fontsize=11, fontweight='bold')
plt.ylabel("Reduct Size (|R|)")
plt.xlabel("Dataset")
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title="Fish Swarm Model", fontsize=9)

plt.tight_layout()
plt.savefig("exclusive_fish_swarm_comparison_figure.png", dpi=300)
plt.show()
print("Exclusive fish swarm comparison figure saved and rendered.")
"""

def main():
    print("Step 1: Reading original notebook...")
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = nbf.read(f, as_version=4)

    # Filter out any prior Section 12 additions to ensure clean append
    cleaned_cells = []
    for c in nb["cells"]:
        src = "".join(c.get("source", ""))
        if "Section 12: Negative-State Boundary" in src or "SECTION 12 EXECUTION: NSB-FSA" in src:
            continue
        cleaned_cells.append(c)

    print(f"Original clean cell count: {len(cleaned_cells)}")

    # Create temporary execution notebook with only the code cell
    temp_nb = nbf.v4.new_notebook()
    exec_cell = nbf.v4.new_code_cell(sec12_code)
    temp_nb.cells.append(exec_cell)

    print("Step 2: Executing Section 12 execution code cell via NotebookClient...")
    client = NotebookClient(temp_nb, timeout=600, kernel_name='python3')
    client.execute()

    executed_cell = temp_nb.cells[0]
    print(f"Execution finished. Output count: {len(executed_cell.outputs)}")

    # Append Section 12 markdown and executed code cell
    cleaned_cells.append(nbf.v4.new_markdown_cell(sec12_md))
    cleaned_cells.append(executed_cell)

    nb["cells"] = cleaned_cells

    print(f"Step 3: Writing updated notebook with {len(nb['cells'])} cells to {NOTEBOOK_PATH}...")
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print("SUCCESS: Section 12 successfully executed and appended to notebook!")


if __name__ == '__main__':
    main()
