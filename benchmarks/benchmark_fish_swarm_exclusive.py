"""
benchmark_fish_swarm_exclusive.py
=============================================================================
Exclusive Comparative Benchmark of All Fish Swarm Optimization Architectures:
  1. RFSA-RST      (Classical literature AFSA with corrected crowding)
  2. RFSA-Memory   (Memoized AFSA)
  3. RFSA-MG       (Proposed Hybrid AFSA + Modified Greedy)
  4. DIPC-SR       (Dynamic Incremental Partitioning & Caching Swarm Reduction)
  5. NSB-FSA       (Negative-State Boundary FSA with Hamming Hash Memory & Majority Voting)

Datasets:
  - Iris
  - Zoo
  - Wine
  - SPECT Heart
  - Madelon
=============================================================================
"""

import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any

from rst_core import FastRSTEvaluator
from DIPC_SR.datasets import (
    load_zoo,
    load_spect,
    load_iris_rst,
    load_wine_rst,
    load_madelon,
    RSTDataset,
)
from DIPC_SR.dipc_optimizer import DIPCSROptimizer
from run_research_remediation_benchmarks import run_fixed_rfsa, prune_reduct_greedy
from nsb_fsa import NegativeStateBoundaryFSA


def run_exclusive_fish_swarm_benchmarks(n_seeds: int = 10) -> pd.DataFrame:
    datasets = [
        load_iris_rst(),
        load_zoo(),
        load_wine_rst(),
        load_spect(),
        load_madelon(),
    ]
    
    seeds = [42 + i for i in range(n_seeds)]
    records: List[Dict[str, Any]] = []

    print("=" * 85)
    print("STARTING EXCLUSIVE FISH SWARM ARCHITECTURE BENCHMARK")
    print(f"Models: RFSA-RST, RFSA-Memory, RFSA-MG, DIPC-SR, NSB-FSA")
    print(f"Seeds: {seeds[0]}..{seeds[-1]} ({n_seeds} independent runs)")
    print("=" * 85)

    for ds in datasets:
        print(f"\n>>> Dataset: {ds.name} (|U|={ds.n_objects}, |C|={ds.n_features}, Core={len(ds.core_indices)})")
        df_ds = pd.DataFrame(ds.X, columns=ds.feature_names)
        df_ds['__D__'] = ds.y
        ev = FastRSTEvaluator(df_ds, ds.feature_names, '__D__')

        # For Madelon (500 features), RFSA-RST without memory would take excessively long
        # or timeout on combination levels, so we adjust iteration parameters appropriately
        is_large = ds.n_features >= 100
        ds_seeds = seeds if not is_large else seeds[:5]  # 5 runs for large dataset

        for s in ds_seeds:
            # 1. RFSA-RST
            if not is_large:
                t0 = time.perf_counter()
                r_rfsa, g_rfsa, _ = run_fixed_rfsa(ev, ds.core_indices, use_memory=False, seed=s)
                t_rfsa = time.perf_counter() - t0
                records.append({
                    "Dataset": ds.name,
                    "Algorithm": "RFSA-RST (Base)",
                    "Seed": s,
                    "Reduct Size": len(r_rfsa),
                    "Time (s)": t_rfsa,
                    "Gamma": g_rfsa,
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
            records.append({
                "Dataset": ds.name,
                "Algorithm": "RFSA-Memory (Memoized)",
                "Seed": s,
                "Reduct Size": len(r_mem),
                "Time (s)": t_mem,
                "Gamma": g_mem,
                "Valid": np.isclose(g_mem, ds.gamma_c, atol=1e-5),
            })

            # 3. RFSA-MG
            t0 = time.perf_counter()
            r_mg = prune_reduct_greedy(ev, r_mem, ds.core_indices)
            t_mg = t_mem + (time.perf_counter() - t0)
            g_mg = ev.eval_indices(r_mg)
            records.append({
                "Dataset": ds.name,
                "Algorithm": "RFSA-MG (Proposed Hybrid)",
                "Seed": s,
                "Reduct Size": len(r_mg),
                "Time (s)": t_mg,
                "Gamma": g_mg,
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
            records.append({
                "Dataset": ds.name,
                "Algorithm": "DIPC-SR (Incremental+Trie)",
                "Seed": s,
                "Reduct Size": dipc_rec.reduct_cardinality,
                "Time (s)": t_dipc,
                "Gamma": dipc_rec.verified_static_gamma,
                "Valid": np.isclose(dipc_rec.verified_static_gamma, ds.gamma_c, atol=1e-5),
            })

            # 5. NSB-FSA
            t0 = time.perf_counter()
            nsb_opt = NegativeStateBoundaryFSA(
                ds.X, ds.y, ds.core_indices,
                pop_size=10 if is_large else 15,
                max_iter=10 if is_large else 20,
                seed=s
            )
            nsb_res = nsb_opt.run()
            records.append({
                "Dataset": ds.name,
                "Algorithm": "NSB-FSA (Negative-State Boundary)",
                "Seed": s,
                "Reduct Size": nsb_res["reduct_size"],
                "Time (s)": nsb_res["time_s"],
                "Gamma": nsb_res["gamma"],
                "Valid": nsb_res["is_valid"],
            })

        print(f"    Finished {ds.name}.")

    df = pd.DataFrame(records)
    return df


if __name__ == '__main__':
    df_raw = run_exclusive_fish_swarm_benchmarks(n_seeds=10)
    df_raw.to_csv("exclusive_fish_swarm_benchmark_raw.csv", index=False)

    # Aggregated summary
    summary = df_raw.groupby(["Dataset", "Algorithm"]).agg(
        Size_Mean=("Reduct Size", "mean"),
        Size_Std=("Reduct Size", "std"),
        Time_Mean=("Time (s)", "mean"),
        Time_Std=("Time (s)", "std"),
        Final_Gamma=("Gamma", "mean"),
        Validity=("Valid", lambda x: f"{x.mean() * 100:.1f}%")
    ).reset_index()

    summary["Size_Mean"] = summary["Size_Mean"].round(2)
    summary["Size_Std"] = summary["Size_Std"].fillna(0.0).round(2)
    summary["Time_Mean"] = summary["Time_Mean"].round(4)
    summary["Time_Std"] = summary["Time_Std"].fillna(0.0).round(4)
    summary["Final_Gamma"] = summary["Final_Gamma"].round(4)

    summary.to_csv("exclusive_fish_swarm_benchmark_summary.csv", index=False)
    print("\n" + "=" * 85)
    print("EXCLUSIVE FISH SWARM BENCHMARK SUMMARY TABLE:")
    print("=" * 85)
    print(summary.to_string(index=False))
