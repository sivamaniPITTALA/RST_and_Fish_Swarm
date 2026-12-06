"""
crossover_analysis.py
=============================================================================
Phase 1: Static Profiling & Empirical Crossover Analysis.

Profiles static RST evaluation cost (CPU time & peak memory) across both
synthetic datasets of varying sizes and the 6 UCI benchmark datasets, then
identifies empirical crossover points where dynamic incremental partition
updates become more expensive than full vectorized static scans as a function of:
  1. Feature / Hamming Perturbation Rate rho_H = d_H / |P| (Two-step Quotient + Refine)
  2. Object / Streaming Perturbation Rate rho_obj = |Delta U| / |U| (Hash-bucket maintenance)
across dataset sizes |U| in {250, 1000, 4000, 10000, 20000}.
=============================================================================
"""

import time
import tracemalloc
from typing import List, Dict, Any, Tuple
import numpy as np

from .datasets import RSTDataset, generate_synthetic_dataset
from .baseline_rst import StaticRSTEvaluator
from .incremental_partition import DynamicIncrementalEvaluator


def _interpolate_crossover(x_vals: List[float], ratio_vals: List[float]) -> float:
    """Finds linearly interpolated x where cost ratio T_inc / T_full crosses 1.0."""
    for idx in range(len(x_vals) - 1):
        y0, y1 = ratio_vals[idx], ratio_vals[idx + 1]
        if y0 <= 1.0 <= y1:
            if abs(y1 - y0) < 1e-12:
                return x_vals[idx]
            frac = (1.0 - y0) / (y1 - y0)
            return float(x_vals[idx] + frac * (x_vals[idx + 1] - x_vals[idx]))
    if all(r > 1.0 for r in ratio_vals):
        return float(x_vals[0])
    return float("nan")


def profile_static_datasets(datasets: List[RSTDataset]) -> List[Dict[str, Any]]:
    """
    Profiles single static U/C and mid-size subset U/R equivalence partition cost
    and memory footprint across synthetic & UCI benchmark datasets.
    """
    records = []
    for ds in datasets:
        ev = StaticRSTEvaluator(ds)
        probe_m = min(ds.n_features, max(4, min(12, ds.n_features // 2 if ds.n_features > 4 else 4)))
        probe_subset = tuple(range(probe_m))

        tracemalloc.start()
        t0 = time.perf_counter()
        n_rep = 10 if ds.n_objects <= 3000 else 5
        state = None
        for _ in range(n_rep):
            state = ev.evaluate_state(probe_subset)
        dt_sub = (time.perf_counter() - t0) / n_rep
        _, peak_sub = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        t0 = time.perf_counter()
        full_state = ev.evaluate_state(tuple(range(ds.n_features)))
        dt_c = time.perf_counter() - t0
        _, peak_c = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        records.append({
            "dataset": ds.name,
            "n_objects": ds.n_objects,
            "n_features": ds.n_features,
            "gamma_c": ds.gamma_c,
            "core_size": len(ds.core_indices),
            "probe_m": probe_m,
            "static_probe_ms": dt_sub * 1000.0,
            "static_probe_peak_kb": peak_sub / 1024.0,
            "static_full_C_ms": dt_c * 1000.0,
            "static_full_C_peak_kb": peak_c / 1024.0,
            "eq_classes_C": full_state.n_eq_classes,
            "fragmentation_C": full_state.n_eq_classes / ds.n_objects,
        })
    return records


def run_feature_perturbation_crossover(
    sizes: Tuple[int, ...] = (500, 2000, 8000, 16000),
    swap_fractions: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90),
    base_cardinality: int = 10,
    n_repeats: int = 10,
) -> Dict[str, Any]:
    """
    Benchmarks Dynamic Incremental Two-Step Partitioning vs Static Full Scan under
    varying dataset sizes |U| and Hamming swap perturbation rates rho_H = k_swap / |P|.
    Also measures pure additive refinement (0 removals, varying Delta+) for contrast.
    """
    feature_rows = []
    crossovers = []
    n_total_features = 50

    for n_u in sizes:
        ds = generate_synthetic_dataset(n_u, n_features=n_total_features, n_informative=4, n_bins=3, seed=42)
        static_ev = StaticRSTEvaluator(ds)
        inc_ev = DynamicIncrementalEvaluator(ds, hamming_threshold=999, crossover_quotient_ratio=1.0, crossover_boundary_ratio=1.0)

        # Anchor state with base_cardinality features
        base_subset = tuple(range(base_cardinality))
        parent_state = static_ev.evaluate_state(base_subset)

        x_rhos = []
        ratios_swap = []
        for rho in swap_fractions:
            k_swap = max(1, min(base_cardinality - 1, int(round(rho * base_cardinality))))
            actual_rho = k_swap / base_cardinality
            d_hamming = 2 * k_swap
            target_swap = tuple(sorted(list(base_subset[k_swap:]) + list(range(20, 20 + k_swap))))
            target_add = tuple(sorted(list(base_subset) + list(range(20, 20 + k_swap))))

            # Warmup 1 pass before timing to avoid cold JIT/cache jitter
            _ = static_ev.evaluate_state(target_swap)
            _ = inc_ev.incremental_quotient_then_refine(parent_state, target_swap)

            # Full scan benchmark (swap target)
            t0 = time.perf_counter()
            s_full = None
            for _ in range(n_repeats):
                s_full = static_ev.evaluate_state(target_swap)
            t_full_ms = (time.perf_counter() - t0) / n_repeats * 1000.0

            # Incremental swap benchmark (Two-Step Quotient-Then-Refine)
            t0 = time.perf_counter()
            s_inc_swap = None
            for _ in range(n_repeats):
                s_inc_swap = inc_ev.incremental_quotient_then_refine(parent_state, target_swap)
            t_inc_swap_ms = (time.perf_counter() - t0) / n_repeats * 1000.0
            assert abs(s_full.gamma - s_inc_swap.gamma) < 1e-9

            # Pure addition benchmark (Boundary Refinement only)
            t0 = time.perf_counter()
            s_add_full = None
            for _ in range(n_repeats):
                s_add_full = static_ev.evaluate_state(target_add)
            t_add_full_ms = (time.perf_counter() - t0) / n_repeats * 1000.0

            t0 = time.perf_counter()
            s_inc_add = None
            for _ in range(n_repeats):
                s_inc_add = inc_ev.incremental_refine(parent_state, target_add)
            t_inc_add_ms = (time.perf_counter() - t0) / n_repeats * 1000.0
            assert abs(s_add_full.gamma - s_inc_add.gamma) < 1e-9

            ratio_swap = t_inc_swap_ms / max(1e-6, t_full_ms)
            ratio_add = t_inc_add_ms / max(1e-6, t_add_full_ms)

            x_rhos.append(actual_rho)
            ratios_swap.append(ratio_swap)
            feature_rows.append({
                "n_objects": n_u,
                "perturbation_rate": actual_rho,
                "k_swapped": k_swap,
                "hamming_step": d_hamming,
                "parent_eq_ratio": parent_state.n_eq_classes / n_u,
                "full_scan_ms": t_full_ms,
                "inc_swap_ms": t_inc_swap_ms,
                "swap_cost_ratio": ratio_swap,
                "inc_add_ms": t_inc_add_ms,
                "add_full_ms": t_add_full_ms,
                "add_cost_ratio": ratio_add,
            })

        rho_cross = _interpolate_crossover(x_rhos, ratios_swap)
        crossovers.append({
            "n_objects": n_u,
            "crossover_rho_feature_swap": rho_cross,
            "crossover_hamming_step": rho_cross * 2 * base_cardinality if not np.isnan(rho_cross) else float("nan"),
        })

    return {"rows": feature_rows, "crossovers": crossovers}


def run_object_perturbation_crossover(
    sizes: Tuple[int, ...] = (500, 2000, 8000, 16000),
    obj_pert_rates: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 0.90),
    n_repeats: int = 8,
) -> Dict[str, Any]:
    """
    Benchmarks dynamic hash-bucket object partition maintenance (updating delta_U = rho * |U|
    perturbed objects in an indexed equivalence-bucket table + object block-ID vector) vs
    vectorized static full-scan partition & positive region derivation.
    Isolates the empirical object-perturbation crossover rho_obj* across universe sizes.
    """
    rng = np.random.default_rng(101)
    rows = []
    crossovers = []
    n_attrs = 8
    pow_base = (3 ** np.arange(n_attrs, dtype=np.int64))

    for n_u in sizes:
        X = rng.integers(0, 3, size=(n_u, n_attrs), dtype=np.int32)
        y = ((X[:, 0] + X[:, 1]) % 2).astype(np.int32)
        X_sub = np.ascontiguousarray(X)
        # Integer signature keys (apples-to-apples packed representation for static vs incremental)
        base_codes = (X_sub @ pow_base).tolist()

        # Prebuild hash-bucket dictionary: code -> [block_id, cnt0, cnt1]
        base_buckets: Dict[int, List[int]] = {}
        base_obj_block = np.empty(n_u, dtype=np.int32)
        base_consistent_blocks: set = set()
        next_bid = 0
        for idx in range(n_u):
            code = base_codes[idx]
            b = base_buckets.get(code)
            if b is None:
                b = [next_bid, 0, 0]
                base_buckets[code] = b
                next_bid += 1
            b[1 + int(y[idx])] += 1
            base_obj_block[idx] = b[0]

        base_pos = 0
        for b in base_buckets.values():
            if b[1] == 0 or b[2] == 0:
                base_consistent_blocks.add(b[0])
                base_pos += b[1] + b[2]

        rhos = []
        ratios = []
        for rho in obj_pert_rates:
            n_pert = max(1, int(round(rho * n_u)))
            pert_indices = rng.choice(n_u, size=n_pert, replace=False)
            new_rows = rng.integers(0, 3, size=(n_pert, n_attrs), dtype=np.int32)
            X_pert = X_sub.copy()
            X_pert[pert_indices] = new_rows
            pert_list = pert_indices.tolist()
            y_vals = [int(y[r_idx]) for r_idx in pert_list]

            # Warmup static & reset clean bucket timing
            _ = np.unique(X_pert @ pow_base, return_inverse=True)

            # Static full scan timing on perturbed table (canonical vectorized packed/2D scan)
            t0 = time.perf_counter()
            static_pos = 0
            for _ in range(n_repeats):
                codes_s = X_pert @ pow_base
                _, inv = np.unique(codes_s, return_inverse=True)
                neq = int(inv.max()) + 1
                mx = np.full(neq, -1, dtype=np.int32)
                mn = np.full(neq, 999999, dtype=np.int32)
                np.maximum.at(mx, inv, y)
                np.minimum.at(mn, inv, y)
                cnt = np.bincount(inv, minlength=neq)
                static_pos = int(cnt[mx == mn].sum())
            t_static_ms = (time.perf_counter() - t0) / n_repeats * 1000.0

            # Incremental hash-bucket update maintaining object block IDs & boundary membership
            t_inc_total = 0.0
            pos_inc = 0
            for _ in range(n_repeats):
                buckets = {k: [v[0], v[1], v[2]] for k, v in base_buckets.items()}
                obj_codes = base_codes.copy()
                obj_block = base_obj_block.copy()
                cons_blocks = set(base_consistent_blocks)
                pos_inc = base_pos
                nb_id = next_bid
                new_codes = (new_rows @ pow_base).tolist()

                t0 = time.perf_counter()
                for r_idx, new_c, yi in zip(pert_list, new_codes, y_vals):
                    old_c = obj_codes[r_idx]
                    obj_codes[r_idx] = new_c

                    ob = buckets[old_c]
                    if ob[1] == 0 or ob[2] == 0:
                        pos_inc -= ob[1] + ob[2]
                        cons_blocks.discard(ob[0])
                    ob[1 + yi] -= 1
                    tot_ob = ob[1] + ob[2]
                    if tot_ob > 0 and (ob[1] == 0 or ob[2] == 0):
                        pos_inc += tot_ob
                        cons_blocks.add(ob[0])

                    nb = buckets.get(new_c)
                    if nb is None:
                        nb = [nb_id, 0, 0]
                        buckets[new_c] = nb
                        nb_id += 1
                    else:
                        if nb[1] == 0 or nb[2] == 0:
                            pos_inc -= nb[1] + nb[2]
                            cons_blocks.discard(nb[0])
                    nb[1 + yi] += 1
                    obj_block[r_idx] = nb[0]
                    if nb[1] == 0 or nb[2] == 0:
                        pos_inc += nb[1] + nb[2]
                        cons_blocks.add(nb[0])
                t_inc_total += time.perf_counter() - t0
            assert pos_inc == static_pos, f"Object incremental mismatch: {pos_inc} != {static_pos}"
            t_inc_ms = (t_inc_total / n_repeats) * 1000.0

            ratio = t_inc_ms / max(1e-6, t_static_ms)
            rhos.append(rho)
            ratios.append(ratio)
            rows.append({
                "n_objects": n_u,
                "perturbation_rate": rho,
                "n_perturbed": n_pert,
                "full_scan_ms": t_static_ms,
                "inc_bucket_ms": t_inc_ms,
                "cost_ratio": ratio,
            })

        rho_cross = _interpolate_crossover(rhos, ratios)
        crossovers.append({
            "n_objects": n_u,
            "crossover_rho_obj": rho_cross,
        })

    return {"rows": rows, "crossovers": crossovers}


def run_universe_size_scaling_benchmark(
    sizes: Tuple[int, ...] = (250, 1000, 2500, 6000, 12000),
    n_features: int = 24,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generates synthetic tables with duplicated informative columns (guaranteeing Core = empty)
    so Baseline, Phase 2 Incremental, and DIPC-SR all execute non-trivial swarm reduction across
    increasing universe sizes |U| for Fig 1 execution-time vs dataset-size scaling curves.
    """
    from .dipc_optimizer import DIPCSROptimizer
    from .datasets import compute_exact_core_zobrist

    scaling_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for n_u in sizes:
        X = rng.integers(0, 3, size=(n_u, n_features), dtype=np.int32)
        # Duplicate columns 0..3 into 4..7 so no single column is in Core (must still find a 4-reduct)
        X[:, 4:8] = X[:, 0:4]
        y = ((X[:, 0] * 1 + X[:, 1] * 2 + X[:, 2] * 3 + X[:, 3] * 1) % 3).astype(np.int32)
        gamma_c, core = compute_exact_core_zobrist(X, y)
        ds = RSTDataset(
            name=f"Synth_{n_u}",
            X=X,
            y=y,
            feature_names=[f"S{i+1}" for i in range(n_features)],
            n_objects=n_u,
            n_features=n_features,
            n_classes=int(y.max() + 1),
            gamma_c=gamma_c,
            core_indices=core,
            source="Redundant Synthetic Scaling Suite",
            discretization_note="Ternary, duplicated 4-feature informative block",
        )
        for mode in ("baseline", "phase2_inc", "dipc_sr"):
            opt = DIPCSROptimizer(
                ds,
                mode=mode,
                pop_size=10,
                max_iter=8,
                try_number=4,
                seed=seed,
            )
            rec = opt.run()
            assert rec.exact_match_validated
            scaling_rows.append({
                "n_objects": n_u,
                "n_features": n_features,
                "mode": mode,
                "phase_name": rec.phase_name,
                "wall_time_s": rec.wall_time_s,
                "peak_heap_mb": rec.peak_heap_mb,
                "eval_requests": rec.eval_requests,
                "actual_ops": rec.actual_partition_ops,
                "hit_rate_pct": rec.cache_hit_rate_pct,
                "reduct_cardinality": rec.reduct_cardinality,
            })
    return scaling_rows


def run_phase1_crossover_suite(datasets: List[RSTDataset]) -> Dict[str, Any]:
    """Executes complete Phase 1 static & crossover analysis pipeline."""
    synth_sizes = (250, 1000, 3000, 8000, 16000)
    synth_ds = [generate_synthetic_dataset(n, n_features=30, seed=42) for n in synth_sizes]

    static_uci = profile_static_datasets(datasets)
    static_synth = profile_static_datasets(synth_ds)
    feat_crossover = run_feature_perturbation_crossover(
        sizes=(500, 2000, 8000, 16000),
        swap_fractions=(0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90),
        base_cardinality=10,
        n_repeats=15,
    )
    obj_crossover = run_object_perturbation_crossover(
        sizes=(500, 2000, 8000, 16000),
        obj_pert_rates=(0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 0.90),
        n_repeats=15,
    )
    return {
        "static_uci": static_uci,
        "static_synth": static_synth,
        "feature_crossover": feat_crossover,
        "object_crossover": obj_crossover,
    }
