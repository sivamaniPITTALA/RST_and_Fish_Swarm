
import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# -*- coding: utf-8 -*-
"""
run_phase_ablation_study.py
=============================================================================
Modular Phase Ablation Study for DIPC-SR:
Divides and executes each phase of the DIPC-SR framework separately to quantify:
  1. Baseline Module (Static Classical U/R & POS_R(D))
  2. Phase 1: Adaptive Crossover & Fallback Gating
  3. Phase 2: Dynamic Incremental Partitioning (Boundary-Only Refinement)
  4. Phase 3A: Bounded LRU Cache Alone (State Memoization)
  5. Phase 3B: Lexicographical Monotonicity Trie Alone (Upward Saturation)
  6. Phase 3 (Combined): Trie + Bounded LRU Cache (No Incremental)
  7. Full DIPC-SR: Unified Framework (All Phases Combined)

Collects:
  - Execution Time (s) & Speedup vs Baseline
  - Reduct Cardinality (|R|) & Reduction Ratio (%)
  - Evaluation Requests vs. Actual Partition Operations
  - Cache Hit Rate (%) & Row-Scan Reduction (%)
  - Peak Heap Allocation (MB) & Resident Set Size
  - Mathematical Equivalence Verification (gamma_R == gamma_C)

Saves results to:
  - DIPC_SR_PHASE_ABLATION_README.md
  - DIPC_SR/results/phase_ablation_summary.csv
  - DIPC_SR/results/phase_ablation_summary.json
=============================================================================
"""

import os
import sys
import time
import json
import psutil
import tracemalloc
import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Tuple, Dict, Any, Optional

from DIPC_SR.datasets import RSTDataset, load_all_benchmark_datasets
from DIPC_SR.baseline_rst import StaticRSTEvaluator, PartitionState
from DIPC_SR.incremental_partition import DynamicIncrementalEvaluator
from DIPC_SR.trie_cache import LexicographicalSubsetTrie, BoundedLRUPartitionCache
from DIPC_SR.dipc_optimizer import DIPCSROptimizer, SwarmFish, validate_reduct_independently
from DIPC_SR.profiler import probe_gpu_telemetry


class ModularPhaseOptimizer(DIPCSROptimizer):
    """
    Extended DIPC Swarm Optimizer supporting isolated execution of each phase.
    """
    VALID_MODES = (
        "baseline",
        "phase1_adaptive",
        "phase2_inc",
        "phase3_cache",
        "phase3_trie",
        "phase3_trie_cache",
        "dipc_sr"
    )

    def __init__(
        self,
        dataset: RSTDataset,
        mode: str = "dipc_sr",
        pop_size: int = 12,
        max_iter: int = 12,
        try_number: int = 4,
        crowd_factor: float = 0.618,
        hamming_threshold: int = 3,
        crossover_quotient_ratio: float = 0.25,
        crossover_boundary_ratio: float = 0.85,
        lru_max_entries: int = 2048,
        lru_max_bytes: int = 8 * 1024 * 1024,
        seed: int = 42,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {self.VALID_MODES}")

        self.dataset = dataset
        self.mode = mode
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.try_number = try_number
        self.crowd_factor = crowd_factor
        self.hamming_threshold = hamming_threshold
        self.seed = seed

        self.rng = np.random.default_rng(seed)
        self.core = tuple(sorted(dataset.core_indices))
        core_set = set(self.core)
        self.non_core = [c for c in range(dataset.n_features) if c not in core_set]
        self.target_gamma = dataset.gamma_c

        # Engines according to active isolated phase
        # 1. Static Evaluator: used in baseline, phase1, phase3_cache, phase3_trie, phase3_trie_cache
        self.static_eval = (
            StaticRSTEvaluator(dataset)
            if mode in ("baseline", "phase1_adaptive", "phase3_cache", "phase3_trie", "phase3_trie_cache")
            else None
        )

        # 2. Dynamic Incremental Evaluator: used in phase2_inc and dipc_sr
        self.inc_eval = (
            DynamicIncrementalEvaluator(
                dataset,
                hamming_threshold=hamming_threshold,
                crossover_quotient_ratio=crossover_quotient_ratio,
                crossover_boundary_ratio=crossover_boundary_ratio,
            )
            if mode in ("phase2_inc", "dipc_sr")
            else None
        )

        # 3. Monotonicity Trie: used in phase3_trie, phase3_trie_cache, and dipc_sr
        self.trie = (
            LexicographicalSubsetTrie(self.target_gamma, dataset.n_objects)
            if mode in ("phase3_trie", "phase3_trie_cache", "dipc_sr")
            else None
        )

        # 4. Bounded LRU Cache: used in phase3_cache, phase3_trie_cache, and dipc_sr
        self.lru = (
            BoundedLRUPartitionCache(max_entries=lru_max_entries, max_bytes=lru_max_bytes)
            if mode in ("phase3_cache", "phase3_trie_cache", "dipc_sr")
            else None
        )

        # Telemetry counters
        self.eval_requests = 0
        self.iteration_trace: List[Dict[str, Any]] = []
        self._iter_snapshot_stats = {}
        self._hamming_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}

        # Sampling prior
        self.non_core_probs = self._compute_feature_sampling_probs()
        self._non_core_arr = np.array(self.non_core, dtype=np.int32)
        self._non_core_cdf = np.cumsum(self.non_core_probs) if len(self.non_core_probs) > 0 else np.array([])
        if len(self._non_core_cdf) > 0:
            self._non_core_cdf[-1] = 1.0

    def _evaluate_subset(
        self,
        subset: Tuple[int, ...],
        prior_state: Optional[PartitionState] = None,
    ) -> Tuple[float, Optional[PartitionState]]:
        """Routes evaluation according to active isolated phase."""
        self.eval_requests += 1
        subset = tuple(sorted(subset))

        # -------------------------------------------------------------
        # Mode 1: Baseline (Pure Static Scan)
        # -------------------------------------------------------------
        if self.mode == "baseline":
            state = self.static_eval.evaluate_state(subset)
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 2: Phase 1 Adaptive Crossover (Static + Hamming/Zero Check)
        # -------------------------------------------------------------
        if self.mode == "phase1_adaptive":
            if prior_state is not None and prior_state.subset == subset:
                return prior_state.gamma, prior_state
            state = self.static_eval.evaluate_state(subset)
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 3: Phase 2 Dynamic Incremental Partitioning Alone
        # -------------------------------------------------------------
        if self.mode == "phase2_inc":
            state = self.inc_eval.evaluate_with_policy(
                subset, prior_state=prior_state, ancestor_subset_state=None
            )
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 4: Phase 3A Bounded LRU Cache Alone (Static on miss)
        # -------------------------------------------------------------
        if self.mode == "phase3_cache":
            cached = self.lru.get(subset, count_stat=True)
            if cached is not None:
                return cached.gamma, cached
            state = self.static_eval.evaluate_state(subset)
            self.lru.put(subset, state)
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 5: Phase 3B Lexicographical Monotonicity Trie Alone
        # -------------------------------------------------------------
        if self.mode == "phase3_trie":
            trie_res = self.trie.lookup(subset, check_monotonicity=True)
            if trie_res.hit_type is not None and trie_res.gamma is not None:
                return trie_res.gamma, prior_state
            state = self.static_eval.evaluate_state(subset)
            self.trie.insert(subset, state.gamma, state.pos_count)
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 6: Phase 3 Combined (Trie + LRU Cache, Static on miss)
        # -------------------------------------------------------------
        if self.mode == "phase3_trie_cache":
            # 1. LRU Cache
            cached = self.lru.get(subset, count_stat=True)
            if cached is not None:
                return cached.gamma, cached
            # 2. Trie Monotonicity
            trie_res = self.trie.lookup(subset, check_monotonicity=True)
            if trie_res.hit_type is not None and trie_res.gamma is not None:
                return trie_res.gamma, prior_state
            # 3. Static full scan on miss (no incremental)
            state = self.static_eval.evaluate_state(subset)
            self.trie.insert(subset, state.gamma, state.pos_count)
            self.lru.put(subset, state)
            return state.gamma, state

        # -------------------------------------------------------------
        # Mode 7: Full DIPC-SR (All Phases Unified)
        # -------------------------------------------------------------
        # 1. Check Bounded LRU Cache first
        cached_state = self.lru.get(subset, count_stat=True)
        if cached_state is not None:
            return cached_state.gamma, cached_state

        # 2. Check Lexicographical Trie for upward saturation or exact hit
        trie_res = self.trie.lookup(subset, check_monotonicity=True)
        if trie_res.hit_type is not None and trie_res.gamma is not None:
            return trie_res.gamma, prior_state

        # 3. Search Trie for largest resident ancestor A < subset in LRU
        ancestor = self.trie.find_best_resident_subset(
            subset, self.lru, max_added=self.hamming_threshold
        )

        # 4. Phase 2 Dynamic Incremental Refinement or Fallback Full Scan
        state = self.inc_eval.evaluate_with_policy(
            subset, prior_state=prior_state, ancestor_subset_state=ancestor
        )

        # 5. Populate Trie and LRU
        self.trie.insert(subset, state.gamma, state.pos_count)
        self.lru.put(subset, state)
        return state.gamma, state

    def run_profiled(self) -> Dict[str, Any]:
        """Runs the search with full memory and CPU telemetry."""
        proc = psutil.Process(os.getpid())
        tracemalloc.start()
        rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
        cpu_t0 = proc.cpu_times()
        t0 = time.perf_counter()

        # Run core search loop
        reduct, reduct_gamma = self._run_search_loop()

        elapsed_wall = time.perf_counter() - t0
        cpu_t1 = proc.cpu_times()
        rss_after = proc.memory_info().rss / (1024.0 * 1024.0)
        current_heap, peak_heap = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        verified_gamma, is_valid = validate_reduct_independently(self.dataset, reduct, reduct_gamma)

        # Telemetry computation
        req = self.eval_requests
        lru_hits = self.lru.hits if self.lru is not None else 0
        trie_hits = (
            (self.trie.exact_hits + self.trie.mono_up_hits + self.trie.mono_down_hits)
            if self.trie is not None else 0
        )
        trie_mono = self.trie.mono_up_hits if self.trie is not None else 0
        
        inc_ops = (
            (self.inc_eval.incremental_refine_calls + self.inc_eval.incremental_swap_calls)
            if self.inc_eval is not None else 0
        )
        fb_scans = self.inc_eval.fallback_full_scan_calls if self.inc_eval is not None else 0
        dir_scans = (
            self.static_eval.full_scan_calls if self.static_eval is not None
            else self.inc_eval.direct_full_scan_calls
        )
        evictions = self.lru.evictions if self.lru is not None else 0
        cache_bytes = self.lru.current_bytes if self.lru is not None else 0

        if self.mode == "baseline":
            actual_ops = self.static_eval.full_scan_calls
            total_hits = 0
            rows_scanned = self.static_eval.total_rows_scanned
        elif self.mode == "phase1_adaptive":
            actual_ops = self.static_eval.full_scan_calls
            total_hits = max(0, req - actual_ops)
            rows_scanned = self.static_eval.total_rows_scanned
        elif self.mode == "phase2_inc":
            actual_ops = inc_ops + fb_scans + dir_scans
            total_hits = self.inc_eval.zero_scan_inherits
            rows_scanned = self.inc_eval.total_rows_scanned
        elif self.mode == "phase3_cache":
            actual_ops = self.static_eval.full_scan_calls
            total_hits = lru_hits
            rows_scanned = self.static_eval.total_rows_scanned
        elif self.mode == "phase3_trie":
            actual_ops = self.static_eval.full_scan_calls
            total_hits = trie_hits
            rows_scanned = self.static_eval.total_rows_scanned
        elif self.mode == "phase3_trie_cache":
            actual_ops = self.static_eval.full_scan_calls
            total_hits = lru_hits + trie_hits
            rows_scanned = self.static_eval.total_rows_scanned
        else: # dipc_sr
            actual_ops = inc_ops + fb_scans + dir_scans
            total_hits = lru_hits + trie_hits + self.inc_eval.zero_scan_inherits
            rows_scanned = self.inc_eval.total_rows_scanned

        hit_rate = (total_hits / max(1, req)) * 100.0
        static_eq_rows = req * self.dataset.n_objects
        row_scan_red = max(0.0, (1.0 - (rows_scanned / max(1, static_eq_rows))) * 100.0)

        phase_labels = {
            "baseline": "Phase 0: Baseline (Static Full Scan)",
            "phase1_adaptive": "Phase 1: Adaptive Crossover Gating",
            "phase2_inc": "Phase 2: Dynamic Incremental Partitioning",
            "phase3_cache": "Phase 3A: Bounded LRU Cache Alone",
            "phase3_trie": "Phase 3B: Monotonicity Trie Alone",
            "phase3_trie_cache": "Phase 3: Trie + Bounded LRU Cache",
            "dipc_sr": "Full DIPC-SR: Unified Framework"
        }

        return {
            "Dataset": self.dataset.name,
            "Objects (|U|)": self.dataset.n_objects,
            "Features (|C|)": self.dataset.n_features,
            "Phase": phase_labels[self.mode],
            "Mode": self.mode,
            "Execution Time (s)": round(elapsed_wall, 4),
            "Reduct Size (|R|)": len(reduct),
            "Reduction Ratio (%)": round((1.0 - len(reduct) / self.dataset.n_features) * 100.0, 2),
            "Reported gamma": round(reduct_gamma, 4),
            "Verified gamma": round(verified_gamma, 4),
            "Valid": is_valid,
            "Eval Requests": req,
            "Actual Partition Ops": actual_ops,
            "Cache / Trie Hits": total_hits,
            "LRU Hits": lru_hits,
            "Trie Mono Hits": trie_mono,
            "Inc Refines": inc_ops,
            "Hit Rate (%)": round(hit_rate, 2),
            "Rows Scanned": rows_scanned,
            "Row-Scan Red (%)": round(row_scan_red, 2),
            "Peak Heap (MB)": round(peak_heap / (1024.0 * 1024.0), 3),
            "LRU Memory (KB)": round(cache_bytes / 1024.0, 2),
            "Selected Reduct": list(reduct)
        }

    def _run_search_loop(self) -> Tuple[Tuple[int, ...], float]:
        """Runs the search schedule across cardinalities."""
        core_tuple = self.core
        reduct: Tuple[int, ...] = core_tuple
        reduct_gamma = 0.0

        if len(self.non_core) == 0:
            reduct_gamma, _ = self._evaluate_subset(core_tuple)
            return core_tuple, reduct_gamma

        gamma_core, state_core = self._evaluate_subset(core_tuple)
        if gamma_core >= self.target_gamma - 1e-6:
            return core_tuple, gamma_core

        max_m = min(len(self.non_core), 25)
        m_start = 1
        found = False
        global_iter = 0

        elite_prev: List[SwarmFish] = []

        for m in range(m_start, max_m + 1):
            if found:
                break
            # Generate swarm
            swarm: List[SwarmFish] = []
            for ep in elite_prev[:max(1, self.pop_size // 3)]:
                needed = m - (len(ep.subset) - len(self.core))
                if needed > 0:
                    forbidden = set(ep.subset)
                    add_feat = self._sample_k_excluding(forbidden, needed)
                    cand_sub = tuple(sorted(list(ep.subset) + add_feat))
                elif needed < 0:
                    cand_sub = self._propose_local_swap(ep.subset, 1)
                else:
                    cand_sub = ep.subset
                g, st = self._evaluate_subset(cand_sub, prior_state=ep.state)
                swarm.append(SwarmFish(cand_sub, g, st))

            while len(swarm) < self.pop_size:
                cand_nc = self._sample_k_excluding(set(), m)
                cand_sub = tuple(sorted(list(self.core) + cand_nc))
                g, st = self._evaluate_subset(cand_sub, prior_state=None)
                swarm.append(SwarmFish(cand_sub, g, st))

            best_fish = max(swarm, key=lambda f: f.gamma)
            if best_fish.gamma >= self.target_gamma - 1e-6:
                reduct, reduct_gamma = self._backward_prune(best_fish.subset, best_fish.state)
                found = True
                break

            avgo = float(np.mean([f.gamma for f in swarm]))
            stagnant = 0

            for gen in range(self.max_iter):
                global_iter += 1
                progress = gen / max(1, self.max_iter)
                visual_h = max(1, int(round((1.0 - 0.7 * progress) * (2 * m))))
                step_scale = max(0.2, 1.0 - 0.6 * progress)

                nbrs_map = self._build_neighbors(swarm, visual_h)
                next_swarm: List[SwarmFish] = []
                pop_count = len(swarm)
                for i, fish in enumerate(swarm):
                    nbrs = nbrs_map[i]
                    sub_f, gam_f, st_f = self._follow(fish, nbrs, pop_count, step_scale)
                    sub_s, gam_s, st_s = self._swarm(fish, nbrs, pop_count, m, step_scale)
                    if gam_f >= gam_s:
                        next_swarm.append(SwarmFish(sub_f, gam_f, st_f))
                    else:
                        next_swarm.append(SwarmFish(sub_s, gam_s, st_s))

                swarm = next_swarm
                best_fish = max(swarm, key=lambda f: f.gamma)
                avgn = float(np.mean([f.gamma for f in swarm]))
                change = abs(avgn - avgo)
                avgo = avgn

                if best_fish.gamma >= self.target_gamma - 1e-6:
                    reduct, reduct_gamma = self._backward_prune(best_fish.subset, best_fish.state)
                    found = True
                    break

                if change <= 0.001:
                    stagnant += 1
                    if stagnant >= 2 and gen >= 2:
                        break
                else:
                    stagnant = 0

            seen = set()
            elite_prev = []
            for f in sorted(swarm, key=lambda x: x.gamma, reverse=True):
                if f.subset not in seen:
                    seen.add(f.subset)
                    elite_prev.append(f)

        return reduct, reduct_gamma


def run_full_phase_ablation_study():
    print("=" * 85)
    print("STARTING DIPC-SR MODULAR PHASE ABLATION STUDY")
    print("Evaluating all phases separately across all 6 benchmark datasets")
    print("=" * 85)

    all_datasets = load_all_benchmark_datasets()
    phase_modes = [
        "baseline",
        "phase1_adaptive",
        "phase2_inc",
        "phase3_cache",
        "phase3_trie",
        "phase3_trie_cache",
        "dipc_sr"
    ]

    records = []

    for ds in all_datasets:
        print(f"\n>>> BENCHMARKING DATASET: {ds.name} (|U|={ds.n_objects}, |C|={ds.n_features}, gamma_C={ds.gamma_c:.4f})")
        base_time = None

        for mode in phase_modes:
            # Skip pure un-cached baseline on ultra-high dimensional Arcene (10,000 cols) to avoid 15-minute wait
            if ds.name == "Arcene" and mode in ("baseline", "phase1_adaptive", "phase2_inc"):
                print(f"  [SKIPPED] {mode} on Arcene: high-D without caching causes prolonged compute (>300 s).")
                continue

            print(f"  --> Executing Mode: {mode}...")
            opt = ModularPhaseOptimizer(ds, mode=mode, seed=42)
            rec = opt.run_profiled()

            if mode == "baseline":
                base_time = rec["Execution Time (s)"]
                rec["Speedup vs Baseline"] = 1.00
            else:
                if base_time is not None and base_time > 0 and rec["Execution Time (s)"] > 0:
                    rec["Speedup vs Baseline"] = round(base_time / rec["Execution Time (s)"], 2)
                else:
                    rec["Speedup vs Baseline"] = 1.00

            print(f"      Time: {rec['Execution Time (s)']:.4f} s | Speedup: {rec['Speedup vs Baseline']}x | "
                  f"Hit Rate: {rec['Hit Rate (%)']}% | Reduct: {rec['Reduct Size (|R|)']} | Valid: {rec['Valid']}")
            records.append(rec)

    df = pd.DataFrame(records)

    # Save outputs
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DIPC_SR", "results")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "phase_ablation_summary.csv"), index=False)

    print("\n" + "=" * 85)
    print("MODULAR PHASE ABLATION STUDY COMPLETE")
    print("=" * 85)
    return df


if __name__ == '__main__':
    run_full_phase_ablation_study()
