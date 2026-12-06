"""
dipc_optimizer.py
=============================================================================
Unified Discrete Subset Artificial Fish Swarm Optimizer implementing:
  - mode='baseline'  : Classical Static RST Partitioning (U/R from scratch)
  - mode='phase2_inc': Phase 2 Dynamic Incremental Partitioning + Hamming Fallback
  - mode='dipc_sr'   : Full DIPC-SR (Incremental + Fallback + Lexicographical
                       Monotonicity Trie + Bounded LRU Cache + Symmetric Neighbors)

All three modes execute the exact same swarm equations (Su & Guo, 2017:
Preying Eq 4, Swarming Eq 5, Following Eq 6, Adaptive Lorentzian/Gaussian Eq 7)
over discrete feature-subset states R <= C, guaranteeing rigorous apples-to-apples
empirical comparison across low-D and high-D benchmarks (4 to 10,000 features).
=============================================================================
"""

from collections import Counter
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from .datasets import RSTDataset
from .baseline_rst import PartitionState, StaticRSTEvaluator
from .incremental_partition import DynamicIncrementalEvaluator
from .trie_cache import LexicographicalSubsetTrie, BoundedLRUPartitionCache
from .profiler import (
    PhaseProfileRecord,
    resource_monitor,
    validate_reduct_independently,
)


def _lorentzian(x: float, x0: float = 0.0, gamma: float = 2.0) -> float:
    return 1.0 / (1.0 + ((x - x0) / gamma) ** 2)


def _gaussian(x: float) -> float:
    return float(np.exp(-(x ** 2) / 2.0))


class SwarmFish:
    __slots__ = ("subset", "gamma", "state")

    def __init__(self, subset: Tuple[int, ...], gamma: float, state: Optional[PartitionState] = None):
        self.subset = subset
        self.gamma = gamma
        self.state = state


class DIPCSROptimizer:
    """
    Unified Swarm Optimizer supporting 'baseline', 'phase2_inc', and 'dipc_sr' modes.
    """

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
        if mode not in ("baseline", "phase2_inc", "dipc_sr"):
            raise ValueError(f"Invalid mode: {mode}")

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

        # Engines per mode
        self.static_eval = StaticRSTEvaluator(dataset) if mode == "baseline" else None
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
        self.trie = (
            LexicographicalSubsetTrie(self.target_gamma, dataset.n_objects)
            if mode == "dipc_sr"
            else None
        )
        self.lru = (
            BoundedLRUPartitionCache(max_entries=lru_max_entries, max_bytes=lru_max_bytes)
            if mode == "dipc_sr"
            else None
        )

        # Telemetry
        self.eval_requests = 0
        self.iteration_trace: List[Dict[str, Any]] = []
        self._iter_snapshot_stats = {}
        self._hamming_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}

        # Feature selection weights (fast 1D normalized conditional purity)
        self.non_core_probs = self._compute_feature_sampling_probs()
        self._non_core_arr = np.array(self.non_core, dtype=np.int32)
        self._non_core_cdf = np.cumsum(self.non_core_probs) if len(self.non_core_probs) > 0 else np.array([])
        if len(self._non_core_cdf) > 0:
            self._non_core_cdf[-1] = 1.0

    def _compute_feature_sampling_probs(self) -> np.ndarray:
        """
        Computes fast vectorized single-feature class separation prior in O(|U| * |C|)
        to keep swarm sampling effective across both tiny (4) and huge (10,000) spaces.
        Identical across Baseline, Phase 2, and DIPC-SR for controlled fairness.
        """
        n_nc = len(self.non_core)
        if n_nc == 0:
            return np.array([], dtype=np.float64)

        X_nc = self.dataset.X[:, self.non_core]
        y = self.dataset.y
        n_u = self.dataset.n_objects
        n_cls = max(2, self.dataset.n_classes)
        max_bin = int(X_nc.max()) + 1 if X_nc.size > 0 else 1

        # Conditional bin purity: fraction of majority class summed across feature bins
        # Baseline accuracy is majority class fraction
        cls_counts = np.bincount(y, minlength=n_cls)
        base_acc = cls_counts.max() / n_u
        scores = np.zeros(n_nc, dtype=np.float64)

        for v in range(max_bin):
            mask_v = (X_nc == v)  # shape (n_u, n_nc)
            # count per class for bin v
            cls_v_counts = np.zeros((n_cls, n_nc), dtype=np.int32)
            for c in range(n_cls):
                y_c = (y == c)[:, None]
                cls_v_counts[c] = np.sum(mask_v & y_c, axis=0)
            scores += np.max(cls_v_counts, axis=0) / n_u

        gain = np.maximum(0.0, scores - base_acc)
        if n_nc > 60:
            # Sharpen focus toward discriminative attributes in high-D spaces (e.g. 500-10000 cols)
            top_k = min(n_nc, 40)
            top_idx = np.argsort(gain)[-top_k:]
            weights = np.full(n_nc, 1e-5, dtype=np.float64)
            weights[top_idx] = ((gain[top_idx] + 0.005) ** 3) * 100.0
        else:
            weights = (gain + 0.02) ** 2
        if float(weights.sum()) <= 0.0:
            return np.full(n_nc, 1.0 / n_nc, dtype=np.float64)
        return weights / float(weights.sum())

    def _evaluate_subset(
        self,
        subset: Tuple[int, ...],
        prior_state: Optional[PartitionState] = None,
    ) -> Tuple[float, Optional[PartitionState]]:
        """Routes evaluation according to active phase mode."""
        self.eval_requests += 1
        subset = tuple(sorted(subset))

        if self.mode == "baseline":
            state = self.static_eval.evaluate_state(subset)
            return state.gamma, state

        if self.mode == "phase2_inc":
            state = self.inc_eval.evaluate_with_policy(
                subset, prior_state=prior_state, ancestor_subset_state=None
            )
            return state.gamma, state

        # mode == "dipc_sr": Phase 3 Trie + LRU + Phase 2 Incremental + Hamming Fallback
        assert self.lru is not None and self.trie is not None and self.inc_eval is not None

        # 1. Check Bounded LRU Cache first for full PartitionState
        cached_state = self.lru.get(subset, count_stat=True)
        if cached_state is not None:
            return cached_state.gamma, cached_state

        # 2. Check Lexicographical Trie (exact match OR rough set monotonicity inheritance)
        trie_res = self.trie.lookup(subset, check_monotonicity=True)
        if trie_res.hit_type is not None and trie_res.gamma is not None:
            return trie_res.gamma, prior_state  # lightweight inheritance, 0 partition ops

        # 3. Search Trie for largest subset A < subset resident in LRU cache
        ancestor = self.trie.find_best_resident_subset(
            subset, self.lru, max_added=self.hamming_threshold
        )

        # 4. Run Phase 2 Dynamic Incremental / Fallback Full Scan
        state = self.inc_eval.evaluate_with_policy(
            subset, prior_state=prior_state, ancestor_subset_state=ancestor
        )

        # 5. Update Trie & Bounded LRU Cache
        self.trie.insert(subset, state.gamma, state.pos_count)
        self.lru.put(subset, state)
        return state.gamma, state

    def _hamming_distance(self, sub1: Tuple[int, ...], sub2: Tuple[int, ...]) -> int:
        if self.mode == "baseline":
            return self.static_eval.hamming_distance(sub1, sub2)
        if self.mode == "phase2_inc":
            return len(set(sub1) ^ set(sub2))
        if sub1 == sub2:
            return 0
        key = (sub1, sub2) if sub1 < sub2 else (sub2, sub1)
        cached = self._hamming_cache.get(key)
        if cached is not None:
            return cached
        d = len(set(sub1) ^ set(sub2))
        self._hamming_cache[key] = d
        return d

    def _build_neighbors(self, swarm: List[SwarmFish], visual_h: int) -> List[List[SwarmFish]]:
        n_pop = len(swarm)
        if self.mode != "dipc_sr":
            nbrs = []
            for i in range(n_pop):
                lst = []
                for j in range(n_pop):
                    if i != j and self._hamming_distance(swarm[i].subset, swarm[j].subset) <= visual_h:
                        lst.append(swarm[j])
                nbrs.append(lst)
            return nbrs

        # DIPC-SR symmetric single pass
        nbrs = [[] for _ in range(n_pop)]
        for i in range(n_pop):
            si = swarm[i].subset
            for j in range(i + 1, n_pop):
                if self._hamming_distance(si, swarm[j].subset) <= visual_h:
                    nbrs[i].append(swarm[j])
                    nbrs[j].append(swarm[i])
        return nbrs

    def _sample_k_excluding(self, forbidden: set, k: int) -> List[int]:
        """O(k log |C|) CDF rejection sampler avoiding O(|C|) list/dict rebuilds."""
        picked: List[int] = []
        n_nc = len(self._non_core_arr)
        max_avail = n_nc - len(forbidden)
        target_k = min(k, max_avail)
        if target_k <= 0:
            return picked

        # When drawing from dense remaining pools, CDF binary search hits in 1-2 tries
        tries = 0
        max_tries = target_k * 20 + 25
        while len(picked) < target_k and tries < max_tries:
            tries += 1
            idx = int(np.searchsorted(self._non_core_cdf, self.rng.random(), side="right"))
            if idx >= n_nc:
                idx = n_nc - 1
            feat = int(self._non_core_arr[idx])
            if feat not in forbidden and feat not in picked:
                picked.append(feat)

        if len(picked) < target_k:
            avail = [c for c in self.non_core if c not in forbidden and c not in picked]
            need = target_k - len(picked)
            if avail and need > 0:
                extra = self.rng.choice(avail, size=min(need, len(avail)), replace=False)
                picked.extend(int(x) for x in extra)
        return picked

    def _propose_local_swap(
        self,
        base_subset: Tuple[int, ...],
        n_swaps: int,
    ) -> Tuple[int, ...]:
        """Perturbs subset by swapping n_swaps non-core attributes (d_H = 2 * n_swaps)."""
        core_set = set(self.core)
        base_nc = [c for c in base_subset if c not in core_set]
        n_avail = len(self.non_core) - len(base_nc)
        if not base_nc or n_avail <= 0:
            return base_subset

        k = min(n_swaps, len(base_nc), n_avail)
        drop_idx = self.rng.choice(len(base_nc), size=k, replace=False)
        drop_set = {base_nc[i] for i in drop_idx}
        kept_nc = [c for c in base_nc if c not in drop_set]

        forbidden = set(base_nc)
        add_choices = self._sample_k_excluding(forbidden, k)
        return tuple(sorted(list(self.core) + kept_nc + add_choices))

    def _step_toward_target(
        self,
        src: Tuple[int, ...],
        dst: Tuple[int, ...],
        step_fraction: float,
    ) -> Tuple[int, ...]:
        """Moves src subset toward dst subset along symmetric difference."""
        core_set = set(self.core)
        src_nc = [c for c in src if c not in core_set]
        dst_nc = [c for c in dst if c not in core_set]
        src_set = set(src_nc)
        dst_set = set(dst_nc)

        to_remove = [c for c in src_nc if c not in dst_set]
        to_add = [c for c in dst_nc if c not in src_set]
        max_swaps = min(len(to_remove), len(to_add))
        if max_swaps == 0:
            # Small random jitter around src when already coincident
            return self._propose_local_swap(src, 1)

        k = max(1, min(max_swaps, int(np.ceil(step_fraction * max_swaps))))
        drop_sel = set(int(x) for x in self.rng.choice(to_remove, size=k, replace=False))
        add_sel = [int(x) for x in self.rng.choice(to_add, size=k, replace=False)]
        new_nc = [c for c in src_nc if c not in drop_sel] + add_sel
        return tuple(sorted(list(self.core) + new_nc))

    def _prey(self, fish: SwarmFish, step_scale: float) -> Tuple[Tuple[int, ...], float, Optional[PartitionState]]:
        for t in range(self.try_number):
            # Mix local d_H=2 probes with exploratory jumps (d_H=4) on later tries
            n_swaps = 1 if (t < 2 or step_scale < 0.45) else 2
            cand = self._propose_local_swap(fish.subset, n_swaps)
            if cand == fish.subset:
                continue
            cand_gamma, cand_state = self._evaluate_subset(cand, prior_state=fish.state)
            if cand_gamma > fish.gamma + 1e-12:
                return cand, cand_gamma, cand_state
        # Escape jump (wider swap triggers fallback if exceeding hamming_threshold)
        escape_swaps = 2 if step_scale >= 0.4 else 1
        esc = self._propose_local_swap(fish.subset, escape_swaps)
        esc_gamma, esc_state = self._evaluate_subset(esc, prior_state=fish.state)
        return esc, esc_gamma, esc_state

    def _follow(
        self,
        fish: SwarmFish,
        neighbors: List[SwarmFish],
        pop_count: int,
        step_scale: float,
    ) -> Tuple[Tuple[int, ...], float, Optional[PartitionState]]:
        if not neighbors:
            return self._prey(fish, step_scale)
        best_nbr = max(neighbors, key=lambda f: f.gamma)
        crowd_ratio = len(neighbors) / max(1, pop_count)
        if best_nbr.gamma > fish.gamma and (self.crowd_factor * crowd_ratio * fish.gamma < best_nbr.gamma):
            cand = self._step_toward_target(fish.subset, best_nbr.subset, float(self.rng.random()) * step_scale)
            cand_gamma, cand_state = self._evaluate_subset(cand, prior_state=fish.state)
            return cand, cand_gamma, cand_state
        return self._prey(fish, step_scale)

    def _swarm(
        self,
        fish: SwarmFish,
        neighbors: List[SwarmFish],
        pop_count: int,
        m: int,
        step_scale: float,
    ) -> Tuple[Tuple[int, ...], float, Optional[PartitionState]]:
        if not neighbors:
            return self._prey(fish, step_scale)
        core_set = set(self.core)
        counts: Counter = Counter()
        for f in neighbors:
            for c in f.subset:
                if c not in core_set:
                    counts[c] += 1
        if len(counts) < m:
            return self._prey(fish, step_scale)
        center_nc = [attr for attr, _ in counts.most_common(m)]
        center_sub = tuple(sorted(list(self.core) + center_nc))
        yc, center_state = self._evaluate_subset(center_sub, prior_state=fish.state)
        crowd_ratio = len(neighbors) / max(1, pop_count)
        if self.crowd_factor * crowd_ratio * fish.gamma < yc:
            cand = self._step_toward_target(fish.subset, center_sub, float(self.rng.random()) * step_scale)
            cand_gamma, cand_state = self._evaluate_subset(cand, prior_state=fish.state)
            return cand, cand_gamma, cand_state
        return self._prey(fish, step_scale)

    def _backward_prune(
        self,
        subset: Tuple[int, ...],
        state: Optional[PartitionState],
    ) -> Tuple[Tuple[int, ...], float]:
        """Strips redundant non-core attributes while preserving target gamma_C."""
        core_set = set(self.core)
        current = list(subset)
        curr_state = state
        curr_gamma = self.target_gamma

        changed = True
        while changed:
            changed = False
            for attr in list(current):
                if attr in core_set:
                    continue
                trial = tuple(c for c in current if c != attr)
                if not trial:
                    continue
                t_gam, t_state = self._evaluate_subset(trial, prior_state=curr_state)
                if t_gam >= self.target_gamma - 1e-6:
                    current = list(trial)
                    curr_state = t_state
                    curr_gamma = t_gam
                    changed = True
                    break
        return tuple(sorted(current)), curr_gamma

    def _snapshot_metrics(self) -> Dict[str, int]:
        if self.mode == "baseline":
            return {
                "req": self.eval_requests,
                "hits": 0,
                "misses": self.eval_requests,
                "lru_hits": 0,
                "trie_hits": 0,
                "inc_ops": 0,
                "fallback": 0,
                "full_scans": self.static_eval.full_scan_calls,
                "evictions": 0,
                "cache_bytes": 0,
            }
        elif self.mode == "phase2_inc":
            inc_ops = self.inc_eval.incremental_refine_calls + self.inc_eval.incremental_swap_calls
            return {
                "req": self.eval_requests,
                "hits": self.inc_eval.zero_scan_inherits,
                "misses": self.eval_requests - self.inc_eval.zero_scan_inherits,
                "lru_hits": 0,
                "trie_hits": 0,
                "inc_ops": inc_ops,
                "fallback": self.inc_eval.fallback_full_scan_calls,
                "full_scans": self.inc_eval.direct_full_scan_calls,
                "evictions": 0,
                "cache_bytes": 0,
            }
        else:
            trie_hits = self.trie.exact_hits + self.trie.mono_up_hits + self.trie.mono_down_hits
            hits = self.lru.hits + trie_hits + self.inc_eval.zero_scan_inherits
            inc_ops = self.inc_eval.incremental_refine_calls + self.inc_eval.incremental_swap_calls
            return {
                "req": self.eval_requests,
                "hits": hits,
                "misses": max(0, self.eval_requests - hits),
                "lru_hits": self.lru.hits,
                "trie_hits": trie_hits,
                "inc_ops": inc_ops,
                "fallback": self.inc_eval.fallback_full_scan_calls,
                "full_scans": self.inc_eval.direct_full_scan_calls,
                "evictions": self.lru.evictions,
                "cache_bytes": self.lru.current_bytes,
            }

    def _record_iteration_trace(self, global_iter: int, m: int, best_gamma: float, curr_card: int) -> None:
        cur = self._snapshot_metrics()
        prev = self._iter_snapshot_stats
        d_req = cur["req"] - prev.get("req", 0)
        d_hits = cur["hits"] - prev.get("hits", 0)
        d_lru = cur["lru_hits"] - prev.get("lru_hits", 0)
        d_trie = cur["trie_hits"] - prev.get("trie_hits", 0)
        d_inc = cur["inc_ops"] - prev.get("inc_ops", 0)
        d_fb = cur["fallback"] - prev.get("fallback", 0)
        d_fs = cur["full_scans"] - prev.get("full_scans", 0)
        d_miss = max(0, d_req - d_hits)
        hit_pct = (d_hits / max(1, d_req)) * 100.0
        miss_pct = (d_miss / max(1, d_req)) * 100.0
        self._iter_snapshot_stats = cur
        self.iteration_trace.append({
            "iteration": global_iter,
            "cardinality_m": m,
            "requests": d_req,
            "total_hits": d_hits,
            "total_misses": d_miss,
            "lru_hits": d_lru,
            "trie_hits": d_trie,
            "inc_ops": d_inc,
            "fallback_scans": d_fb,
            "direct_full_scans": d_fs,
            "evictions": cur["evictions"],
            "cache_bytes": cur["cache_bytes"],
            "hit_rate_pct": hit_pct,
            "miss_rate_pct": miss_pct,
            "best_gamma": best_gamma,
            "curr_card": curr_card,
        })

    def run(self) -> PhaseProfileRecord:
        phase_label = {
            "baseline": "Baseline (Static U/R)",
            "phase2_inc": "Phase 2 (Dynamic Incremental + Fallback)",
            "dipc_sr": "DIPC-SR (Phase 2 + Trie + LRU Cache)",
        }[self.mode]

        reduct: Tuple[int, ...] = tuple(range(self.dataset.n_features))
        reduct_gamma = self.target_gamma

        with resource_monitor() as rmon:
            self._iter_snapshot_stats = self._snapshot_metrics()

            # Step 0: Evaluate Core attributes first
            if self.core:
                core_gamma, core_state = self._evaluate_subset(self.core, prior_state=None)
            else:
                core_gamma, core_state = 0.0, None

            found = False
            if self.core and core_gamma >= self.target_gamma - 1e-6:
                reduct = self.core
                reduct_gamma = core_gamma
                found = True
                self._record_iteration_trace(1, 0, core_gamma, len(self.core))

            global_iter = 0
            elite_prev: List[SwarmFish] = []
            max_m = min(len(self.non_core), 28 if len(self.non_core) > 40 else len(self.non_core))

            for m in range(1, max_m + 1):
                if found:
                    break

                # Initialize population for cardinality level m
                swarm: List[SwarmFish] = []
                used_subs = set()

                # Half of population expands top elite from level m - 1 (pure superset add, d_H = 1!)
                n_expand = min(len(elite_prev), self.pop_size // 2) if m > 1 else 0
                for idx in range(n_expand):
                    parent_f = elite_prev[idx]
                    parent_set = set(parent_f.subset)
                    adds = self._sample_k_excluding(parent_set, 1)
                    if adds:
                        cand_sub = tuple(sorted(list(parent_f.subset) + adds))
                        if cand_sub not in used_subs:
                            used_subs.add(cand_sub)
                            gam, st = self._evaluate_subset(cand_sub, prior_state=parent_f.state)
                            swarm.append(SwarmFish(cand_sub, gam, st))

                # Fill remaining population via weighted CDF sampling without replacement
                attempts = 0
                while len(swarm) < min(self.pop_size, len(self.non_core)) and attempts < self.pop_size * 5:
                    attempts += 1
                    chosen = self._sample_k_excluding(set(), m)
                    if len(chosen) < m:
                        break
                    cand_sub = tuple(sorted(list(self.core) + chosen))
                    if cand_sub in used_subs:
                        continue
                    used_subs.add(cand_sub)
                    anchor = elite_prev[0].state if elite_prev else core_state
                    gam, st = self._evaluate_subset(cand_sub, prior_state=anchor)
                    swarm.append(SwarmFish(cand_sub, gam, st))

                # Early check on initial swarm
                best_fish = max(swarm, key=lambda f: f.gamma)
                if best_fish.gamma >= self.target_gamma - 1e-6:
                    global_iter += 1
                    self._record_iteration_trace(global_iter, m, best_fish.gamma, len(best_fish.subset))
                    reduct, reduct_gamma = self._backward_prune(best_fish.subset, best_fish.state)
                    found = True
                    break

                # Run swarm iterations at level m
                avgo = float(np.mean([f.gamma for f in swarm]))
                stagnant = 0

                for gen in range(1, self.max_iter + 1):
                    global_iter += 1
                    norm_gen = gen / self.max_iter
                    lor = _lorentzian(4.0 * norm_gen, 0.0, 2.0)
                    step_scale = max(0.15, _gaussian(norm_gen))
                    visual_h = max(2, int(round(2.0 * m * (0.4 + 0.6 * lor))))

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

                    self._record_iteration_trace(global_iter, m, best_fish.gamma, len(best_fish.subset))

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

                # Carry elite distinct fish forward to m + 1
                seen = set()
                elite_prev = []
                for f in sorted(swarm, key=lambda x: x.gamma, reverse=True):
                    if f.subset not in seen:
                        seen.add(f.subset)
                        elite_prev.append(f)

        # Independent mathematical validation using clean StaticRSTEvaluator
        verified_gamma, is_valid = validate_reduct_independently(self.dataset, reduct, reduct_gamma)

        # Compile telemetry
        if self.mode == "baseline":
            actual_ops = self.static_eval.full_scan_calls
            lru_hits = trie_exact = trie_mono = inc_ref = inc_swp = fb_scans = z_inh = evict = 0
            dir_scans = self.static_eval.full_scan_calls
            cache_peak_kb = trie_peak_kb = 0.0
            rows_scanned = self.static_eval.total_rows_scanned
            static_eq_rows = self.static_eval.total_rows_scanned
            hit_rate = 0.0
        elif self.mode == "phase2_inc":
            lru_hits = trie_exact = trie_mono = evict = 0
            inc_ref = self.inc_eval.incremental_refine_calls
            inc_swp = self.inc_eval.incremental_swap_calls
            fb_scans = self.inc_eval.fallback_full_scan_calls
            dir_scans = self.inc_eval.direct_full_scan_calls
            z_inh = self.inc_eval.zero_scan_inherits
            actual_ops = inc_ref + inc_swp + fb_scans + dir_scans
            cache_peak_kb = trie_peak_kb = 0.0
            rows_scanned = self.inc_eval.total_rows_scanned
            static_eq_rows = self.inc_eval.static_equivalent_rows
            hit_rate = (z_inh / max(1, self.eval_requests)) * 100.0
        else:
            lru_hits = self.lru.hits
            trie_exact = self.trie.exact_hits
            trie_mono = self.trie.mono_up_hits + self.trie.mono_down_hits
            inc_ref = self.inc_eval.incremental_refine_calls
            inc_swp = self.inc_eval.incremental_swap_calls
            fb_scans = self.inc_eval.fallback_full_scan_calls
            dir_scans = self.inc_eval.direct_full_scan_calls
            z_inh = self.inc_eval.zero_scan_inherits
            evict = self.lru.evictions
            actual_ops = inc_ref + inc_swp + fb_scans + dir_scans
            cache_peak_kb = self.lru.peak_bytes / 1024.0
            trie_peak_kb = self.trie.estimated_memory_bytes / 1024.0
            rows_scanned = self.inc_eval.total_rows_scanned
            static_eq_rows = self.inc_eval.static_equivalent_rows
            total_hits = lru_hits + trie_exact + trie_mono + z_inh
            hit_rate = (total_hits / max(1, self.eval_requests)) * 100.0

        row_red_pct = (1.0 - rows_scanned / max(1, static_eq_rows)) * 100.0
        red_ratio_pct = (1.0 - len(reduct) / max(1, self.dataset.n_features)) * 100.0

        return PhaseProfileRecord(
            dataset_name=self.dataset.name,
            phase_name=phase_label,
            mode=self.mode,
            reduct=reduct,
            reduct_cardinality=len(reduct),
            n_features=self.dataset.n_features,
            n_objects=self.dataset.n_objects,
            reduction_ratio_pct=red_ratio_pct,
            reported_gamma=reduct_gamma,
            verified_static_gamma=verified_gamma,
            exact_match_validated=is_valid,
            wall_time_s=rmon["wall_time_s"],
            cpu_user_s=rmon["cpu_user_s"],
            cpu_sys_s=rmon["cpu_sys_s"],
            peak_heap_mb=rmon["peak_heap_mb"],
            rss_before_mb=rmon["rss_before_mb"],
            rss_after_mb=rmon["rss_after_mb"],
            rss_delta_mb=rmon["rss_delta_mb"],
            gpu_info=rmon["gpu_info"],
            eval_requests=self.eval_requests,
            actual_partition_ops=actual_ops,
            lru_hits=lru_hits,
            trie_exact_hits=trie_exact,
            trie_mono_hits=trie_mono,
            inc_refine_ops=inc_ref,
            inc_swap_ops=inc_swp,
            fallback_full_scans=fb_scans,
            direct_full_scans=dir_scans,
            zero_scan_inherits=z_inh,
            cache_evictions=evict,
            cache_peak_kb=cache_peak_kb,
            trie_peak_kb=trie_peak_kb,
            rows_scanned=rows_scanned,
            static_equivalent_rows=static_eq_rows,
            row_scan_reduction_pct=row_red_pct,
            cache_hit_rate_pct=hit_rate,
            iteration_trace=self.iteration_trace,
        )

