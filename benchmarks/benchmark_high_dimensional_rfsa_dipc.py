
import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# -*- coding: utf-8 -*-
"""
benchmark_high_dimensional_rfsa_dipc.py
=============================================================================
Executes:
  1. RFSA-Memory
  2. RFSA-MG (RFSA-Memory + Greedy Backward Elimination)
  3. DIPC-SR (Dynamic Incremental Partitioning & Caching)
on the two major high-dimensional datasets:
  - Madelon (2,600 objects x 500 features, q=3)
  - Arcene  (200 objects x 10,000 features, q=3)

Collects:
  - Reduct Cardinality (|R|) & Reduction Ratio (%)
  - Execution Time (s) & Speedup
  - Total fitness requests vs. uncached evaluations
  - Cache Hit Rate (%)
  - Number of positive region calculations
  - Final Dependency Verification (gamma_R == gamma_C == 1.0)
=============================================================================
"""

import time
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any, Optional

from DIPC_SR.datasets import compute_exact_positive_region_count
from DIPC_SR.dipc_optimizer import DIPCSROptimizer


class HighDimRFSAMemory:
    """
    High-Dimensional Native RFSA-Memory:
    Operates directly on discrete feature index tuples Tuple[int, ...]
    without 64-bit integer overflow. Uses multi-tier global dependency memory.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, feature_names: List[str],
                 core_indices: Tuple[int, ...], gamma_c: float,
                 pop_size: int = 12, max_iter: int = 12, try_number: int = 4,
                 crowd_factor: float = 0.618, seed: int = 42):
        self.X = X
        self.y = y
        self.n_u, self.n_c = X.shape
        self.feature_names = feature_names
        self.core = list(core_indices)
        self.gamma_c = float(gamma_c)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.try_number = try_number
        self.crowd_factor = crowd_factor
        self.seed = seed

        self.non_core = [i for i in range(self.n_c) if i not in self.core]

        # Multi-tier memory
        self.global_memory: Dict[Tuple[int, ...], float] = {}
        self.hamming_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}

        self.eval_requests = 0
        self.uncached_evals = 0
        self.cache_hits = 0
        self.hamming_checks = 0

    def evaluate_fitness(self, subset: Tuple[int, ...]) -> float:
        self.eval_requests += 1
        key = tuple(sorted(subset))
        if key in self.global_memory:
            self.cache_hits += 1
            return self.global_memory[key]

        self.uncached_evals += 1
        if len(key) == 0:
            fit = 0.0
        else:
            pos_cnt = compute_exact_positive_region_count(self.X[:, list(key)], self.y)
            fit = pos_cnt / self.n_u

        self.global_memory[key] = fit
        return fit

    def get_hamming_distance(self, sub1: Tuple[int, ...], sub2: Tuple[int, ...]) -> int:
        self.hamming_checks += 1
        k1, k2 = tuple(sorted(sub1)), tuple(sorted(sub2))
        pair_key = (k1, k2) if k1 <= k2 else (k2, k1)
        if pair_key in self.hamming_cache:
            return self.hamming_cache[pair_key]
        dist = len(set(sub1) ^ set(sub2))
        self.hamming_cache[pair_key] = dist
        return dist

    def run(self) -> Tuple[List[str], float, Dict[str, Any]]:
        np.random.seed(self.seed)
        start_t = time.perf_counter()

        # Step 1: Check core alone
        if len(self.core) > 0:
            core_fit = self.evaluate_fitness(tuple(self.core))
            if np.isclose(core_fit, self.gamma_c, atol=1e-5):
                el = time.perf_counter() - start_t
                return [self.feature_names[i] for i in self.core], core_fit, self._telemetry(el)

        if not self.non_core:
            el = time.perf_counter() - start_t
            return self.feature_names, self.gamma_c, self._telemetry(el)

        # Level-by-level search (m = 1, 2, ..., up to max search level)
        for m in range(1, min(len(self.non_core) + 1, 25)):
            swarm_subsets = []
            swarm_fitness = []

            for _ in range(self.pop_size):
                picked = list(np.random.choice(self.non_core, size=m, replace=False))
                cand = tuple(sorted(self.core + picked))
                fit = self.evaluate_fitness(cand)
                swarm_subsets.append(cand)
                swarm_fitness.append(fit)
                if np.isclose(fit, self.gamma_c, atol=1e-5):
                    el = time.perf_counter() - start_t
                    return [self.feature_names[i] for i in cand], fit, self._telemetry(el)

            visual_h = max(2, int(round(2.0 * m * 0.8)))

            for gen in range(1, self.max_iter + 1):
                new_subsets = []
                new_fitness = []

                for i in range(self.pop_size):
                    xi = swarm_subsets[i]
                    yi = swarm_fitness[i]

                    # Neighbors within Hamming distance
                    neighbors = []
                    for j in range(self.pop_size):
                        if j != i and self.get_hamming_distance(xi, swarm_subsets[j]) <= visual_h:
                            neighbors.append(j)
                    nf = len(neighbors)

                    # 1. Following behavior (normalized crowding)
                    cand_follow = None
                    if nf > 0:
                        best_j = max(neighbors, key=lambda idx: swarm_fitness[idx])
                        xmax = swarm_subsets[best_j]
                        ymax = swarm_fitness[best_j]
                        if ymax > yi and ((self.crowd_factor * (nf / self.pop_size) * yi) < ymax):
                            # Step toward xmax: swap differing features
                            diff = list(set(xmax) - set(xi))
                            if diff:
                                pick_add = np.random.choice(diff)
                                rem_candidates = [idx for idx in xi if idx not in self.core]
                                if rem_candidates:
                                    drop_idx = np.random.choice(rem_candidates)
                                    cand_follow = tuple(sorted((set(xi) - {drop_idx}) | {pick_add}))

                    # 2. Swarming behavior (set-space majority voting)
                    cand_swarm = None
                    if nf > 0:
                        votes: Dict[int, int] = {}
                        for idx in neighbors:
                            for f_id in swarm_subsets[idx]:
                                votes[f_id] = votes.get(f_id, 0) + 1
                        sorted_feats = sorted(votes.keys(), key=lambda f: -votes[f])
                        center_non_core = [f for f in sorted_feats if f not in self.core][:m]
                        if len(center_non_core) < m:
                            add_pool = [f for f in self.non_core if f not in center_non_core]
                            if add_pool:
                                center_non_core += list(np.random.choice(add_pool, size=m - len(center_non_core), replace=False))
                        cand_c = tuple(sorted(self.core + center_non_core))
                        yc = self.evaluate_fitness(cand_c)
                        if (self.crowd_factor * (nf / self.pop_size) * yi) < yc:
                            diff = list(set(cand_c) - set(xi))
                            if diff:
                                pick_add = np.random.choice(diff)
                                rem_candidates = [idx for idx in xi if idx not in self.core]
                                if rem_candidates:
                                    drop_idx = np.random.choice(rem_candidates)
                                    cand_swarm = tuple(sorted((set(xi) - {drop_idx}) | {pick_add}))

                    # 3. Preying behavior
                    cand_prey = None
                    for _ in range(self.try_number):
                        rem_candidates = [idx for idx in xi if idx not in self.core]
                        if rem_candidates:
                            drop_idx = np.random.choice(rem_candidates)
                            add_pool = [idx for idx in self.non_core if idx not in xi]
                            if add_pool:
                                add_idx = np.random.choice(add_pool)
                                test_cand = tuple(sorted((set(xi) - {drop_idx}) | {add_idx}))
                                if self.evaluate_fitness(test_cand) > yi:
                                    cand_prey = test_cand
                                    break
                    if cand_prey is None:
                        rem_candidates = [idx for idx in xi if idx not in self.core]
                        if rem_candidates:
                            drop_idx = np.random.choice(rem_candidates)
                            add_pool = [idx for idx in self.non_core if idx not in xi]
                            if add_pool:
                                add_idx = np.random.choice(add_pool)
                                cand_prey = tuple(sorted((set(xi) - {drop_idx}) | {add_idx}))

                    # Pick best available candidate
                    cands = [c for c in [cand_follow, cand_swarm, cand_prey] if c is not None]
                    if cands:
                        best_cand = max(cands, key=lambda c: self.evaluate_fitness(c))
                        best_fit = self.evaluate_fitness(best_cand)
                    else:
                        best_cand = xi
                        best_fit = yi

                    new_subsets.append(best_cand)
                    new_fitness.append(best_fit)

                    if np.isclose(best_fit, self.gamma_c, atol=1e-5):
                        el = time.perf_counter() - start_t
                        return [self.feature_names[i] for i in best_cand], best_fit, self._telemetry(el)

                swarm_subsets = new_subsets
                swarm_fitness = new_fitness

        el = time.perf_counter() - start_t
        return self.feature_names, self.gamma_c, self._telemetry(el)

    def _telemetry(self, elapsed_s: float) -> Dict[str, Any]:
        hit_rate = (self.cache_hits / max(1, self.eval_requests)) * 100.0
        return {
            "elapsed_s": elapsed_s, "eval_requests": self.eval_requests,
            "uncached_evals": self.uncached_evals, "cache_hits": self.cache_hits,
            "cache_hit_rate": hit_rate, "hamming_checks": self.hamming_checks
        }


def run_high_dim_rfsa_mg(X: np.ndarray, y: np.ndarray, feature_names: List[str],
                         core_indices: Tuple[int, ...], gamma_c: float,
                         pop_size: int = 12, max_iter: int = 12, seed: int = 42) -> Tuple[List[str], float, Dict[str, Any]]:
    """
    RFSA-MG on high-dimensional data:
    1. Locates valid reduct via RFSA-Memory.
    2. Executes greedy backward elimination to enforce irreducibility.
    """
    start_t = time.perf_counter()
    rfsa_mem = HighDimRFSAMemory(X, y, feature_names, core_indices, gamma_c,
                                 pop_size=pop_size, max_iter=max_iter, seed=seed)
    initial_reduct, fit, telem = rfsa_mem.run()

    # Step 2: Backward pruning
    reduct_idxs = [feature_names.index(f) for f in initial_reduct]
    pruned_idxs = list(reduct_idxs)

    pruning_evals = 0
    for idx in sorted(reduct_idxs, reverse=True):
        if idx in core_indices:
            continue
        candidate = tuple(sorted([x for x in pruned_idxs if x != idx]))
        pruning_evals += 1
        pos_cnt = compute_exact_positive_region_count(X[:, list(candidate)], y)
        if (pos_cnt / len(y)) >= gamma_c - 1e-9:
            pruned_idxs = list(candidate)

    el = time.perf_counter() - start_t
    final_reduct = [feature_names[i] for i in pruned_idxs]
    final_gamma = compute_exact_positive_region_count(X[:, pruned_idxs], y) / len(y)

    total_evals = telem['eval_requests'] + pruning_evals
    uncached = telem['uncached_evals'] + pruning_evals
    hit_rate = (telem['cache_hits'] / max(1, total_evals)) * 100.0

    mg_telem = {
        "elapsed_s": el, "eval_requests": total_evals,
        "uncached_evals": uncached, "cache_hits": telem['cache_hits'],
        "cache_hit_rate": hit_rate, "pruning_evals": pruning_evals
    }
    return final_reduct, final_gamma, mg_telem


def main():
    print("=" * 80)
    print("EXECUTING HIGH-DIMENSIONAL BENCHMARK: RFSA-Memory vs RFSA-MG vs DIPC-SR")
    print("=" * 80)

    datasets = [
        ("Madelon", "madelon.npz"),
        ("Arcene", "arcene.npz")
    ]

    all_records = []

    for name, npz_file in datasets:
        path = os.path.join("DIPC_SR", "data_cache", npz_file)
        d = np.load(path, allow_pickle=True)
        X = d['X']
        y = d['y']
        feature_names = [str(f) for f in d['feature_names']]
        core_indices = tuple(d['core_indices']) if 'core_indices' in d else ()
        gamma_c = float(d['gamma_c'])

        print(f"\\n>>> DATASET: {name} (Objects |U|={len(X)}, Features |C|={len(feature_names)}, gamma_C={gamma_c:.4f}, Core={len(core_indices)})")

        # 1. RFSA-Memory
        print(f"  [1/3] Running RFSA-Memory on {name}...")
        mem_algo = HighDimRFSAMemory(X, y, feature_names, core_indices, gamma_c, seed=42)
        r_mem, g_mem, t_mem = mem_algo.run()
        print(f"        -> Reduct |R|: {len(r_mem)}, Time: {t_mem['elapsed_s']:.3f} s, Hit Rate: {t_mem['cache_hit_rate']:.1f}%, gamma: {g_mem:.4f}")
        all_records.append({
            "Dataset": name, "Algorithm": "RFSA-Memory", "Objects": len(X), "Total Features": len(feature_names),
            "Reduct Size (|R|)": len(r_mem), "Reduction Ratio (%)": round((1.0 - len(r_mem)/len(feature_names)) * 100.0, 2),
            "Execution Time (s)": round(t_mem['elapsed_s'], 4), "Eval Requests": t_mem['eval_requests'],
            "Actual Uncached Evals": t_mem['uncached_evals'], "Cache Hit Rate (%)": round(t_mem['cache_hit_rate'], 1),
            "Final gamma": round(g_mem, 4), "Valid": np.isclose(g_mem, gamma_c, atol=1e-5)
        })

        # 2. RFSA-MG
        print(f"  [2/3] Running RFSA-MG on {name}...")
        r_mg, g_mg, t_mg = run_high_dim_rfsa_mg(X, y, feature_names, core_indices, gamma_c, seed=42)
        print(f"        -> Reduct |R|: {len(r_mg)}, Time: {t_mg['elapsed_s']:.3f} s, Hit Rate: {t_mg['cache_hit_rate']:.1f}%, gamma: {g_mg:.4f}")
        all_records.append({
            "Dataset": name, "Algorithm": "RFSA-MG (Proposed)", "Objects": len(X), "Total Features": len(feature_names),
            "Reduct Size (|R|)": len(r_mg), "Reduction Ratio (%)": round((1.0 - len(r_mg)/len(feature_names)) * 100.0, 2),
            "Execution Time (s)": round(t_mg['elapsed_s'], 4), "Eval Requests": t_mg['eval_requests'],
            "Actual Uncached Evals": t_mg['uncached_evals'], "Cache Hit Rate (%)": round(t_mg['cache_hit_rate'], 1),
            "Final gamma": round(g_mg, 4), "Valid": np.isclose(g_mg, gamma_c, atol=1e-5)
        })

        # 3. DIPC-SR
        print(f"  [3/3] Running DIPC-SR on {name}...")
        from DIPC_SR.datasets import load_madelon, load_arcene
        ds_obj = load_madelon() if name == "Madelon" else load_arcene()
        dipc_opt = DIPCSROptimizer(ds_obj, mode="dipc_sr", seed=42)
        rec = dipc_opt.run()
        print(f"        -> Reduct |R|: {rec.reduct_cardinality}, Time: {rec.wall_time_s:.3f} s, Hit Rate: {rec.cache_hit_rate_pct:.1f}%, gamma: {rec.reported_gamma:.4f}")
        all_records.append({
            "Dataset": name, "Algorithm": "DIPC-SR (Advanced)", "Objects": len(X), "Total Features": len(feature_names),
            "Reduct Size (|R|)": rec.reduct_cardinality, "Reduction Ratio (%)": round(rec.reduction_ratio_pct, 2),
            "Execution Time (s)": round(rec.wall_time_s, 4), "Eval Requests": rec.eval_requests,
            "Actual Uncached Evals": rec.actual_partition_ops, "Cache Hit Rate (%)": round(rec.cache_hit_rate_pct, 1),
            "Final gamma": round(rec.reported_gamma, 4), "Valid": rec.exact_match_validated
        })

    df_out = pd.DataFrame(all_records)
    print("\\n" + "=" * 80)
    print("HIGH-DIMENSIONAL BENCHMARK RESULTS (MADELON & ARCENE)")
    print("=" * 80)
    print(df_out.to_string(index=False))

    # Save to markdown report
    md_table = df_out.to_markdown(index=False)
    with open("high_dimensional_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write("# High-Dimensional Benchmark Report: Madelon (500 features) & Arcene (10,000 features)\\n\\n")
        f.write("Target Algorithms: **RFSA-Memory**, **RFSA-MG**, and **DIPC-SR**\\n\\n")
        f.write(md_table + "\\n")
    print("\\n[OK] Results saved to high_dimensional_benchmark_report.md")


if __name__ == '__main__':
    main()
