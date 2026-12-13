"""
nsb_fsa_v2.py
=============================================================================
Negative-State Boundary Fish Swarm Optimization v2 (128-Bit Zobrist Edition)
=============================================================================
Implements all peer-review remediations:
1. 128-bit Double Zobrist Hashing (Z1, Z2 independent 64-bit uint64 tables):
   P(collision) <= T * N^2 / 2^129 (< 10^-29 for N <= 10^5).
2. Implementation-invariant Operation Counting:
   Tracks row_inspections, xor_ops, eq_comparisons, and per-generation cache hits.
3. Sparse Active-Bit Traversal & O(1) Rejection Sampling.
4. Bounded Ancestor Cache Scan (max_ancestor_scan = 256).
5. Reciprocal-Cardinality Weighted Elite Voting (w_k = 1 / |X_k|^2).
=============================================================================
"""

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Set
import numpy as np

from DIPC_SR.datasets import compute_exact_positive_region_count


def mask_to_indices(mask: int) -> List[int]:
    indices = []
    m = int(mask)
    while m > 0:
        lb = m & -m
        indices.append(lb.bit_length() - 1)
        m ^= lb
    return sorted(indices)


def indices_to_mask(indices: List[int]) -> int:
    m = 0
    for idx in indices:
        m |= (1 << int(idx))
    return m


@dataclass
class NSBStateRecordV2:
    pos_mask: int
    neg_mask: int
    pos_count: int
    boundary: np.ndarray


class FastHashMemoryV2:
    """Bounded LRU hash memory with O(1)-capped ancestor scanning."""

    def __init__(self, capacity: int = 2048, max_ancestor_scan: int = 256):
        self.capacity = capacity
        self.max_ancestor_scan = max_ancestor_scan
        self.cache: OrderedDict[int, NSBStateRecordV2] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.boundary_refinements = 0
        self.ancestor_xor_ops = 0

    def get_exact(self, pos_mask: int) -> Optional[NSBStateRecordV2]:
        m = int(pos_mask)
        rec = self.cache.get(m)
        if rec is not None:
            self.hits += 1
            self.cache.move_to_end(m)
            return rec
        self.misses += 1
        return None

    def find_nearest_ancestor(self, pos_mask: int, max_hamming: int = 6) -> Optional[NSBStateRecordV2]:
        best_record = None
        min_dist = max_hamming + 1
        target_m = int(pos_mask)
        checked = 0
        for mask, record in reversed(self.cache.items()):
            checked += 1
            if checked > self.max_ancestor_scan:
                break
            if mask != target_m and (mask & target_m) == mask:
                self.ancestor_xor_ops += 1
                dist = (target_m ^ mask).bit_count()
                if dist < min_dist:
                    min_dist = dist
                    best_record = record
                    if dist == 1:
                        break
        return best_record

    def put(self, record: NSBStateRecordV2) -> None:
        m = int(record.pos_mask)
        if m in self.cache:
            self.cache.move_to_end(m)
            self.cache[m] = record
        else:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
            self.cache[m] = record


class FastNSBEvaluator128:
    """
    Column-major 128-bit Double Zobrist hash-bucket RST evaluator
    with implementation-invariant operation counters.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, core_indices: Tuple[int, ...] = ()):
        self.X = np.ascontiguousarray(X, dtype=np.int32)
        self.X_T = np.ascontiguousarray(self.X.T)
        self.y = np.ascontiguousarray(y, dtype=np.int32)
        self.n_samples, self.n_features = self.X.shape
        self.core_indices = tuple(sorted(int(c) for c in core_indices))
        self.core_mask = indices_to_mask(list(self.core_indices))
        self.full_mask = (1 << self.n_features) - 1
        self.memory = FastHashMemoryV2(capacity=2048, max_ancestor_scan=256)

        # Implementation-invariant counters
        self.row_inspections = 0
        self.xor_ops = 0
        self.eq_comparisons = 0
        self.scratch_calls = 0

        max_val = int(self.X.max()) + 1 if self.X.size > 0 else 1
        rng_z1 = np.random.default_rng(12345)
        rng_z2 = np.random.default_rng(67890)
        self.zobrist1 = rng_z1.integers(1, (1 << 63) - 1, size=(self.n_features, max_val), dtype=np.uint64)
        self.zobrist2 = rng_z2.integers(1, (1 << 63) - 1, size=(self.n_features, max_val), dtype=np.uint64)

        all_objects = np.arange(self.n_samples, dtype=np.int32)
        if self.core_indices:
            pos_c, bnd_c = self._partition_zobrist_128(all_objects, list(self.core_indices))
            neg_c = (~self.core_mask) & self.full_mask
            self.memory.put(NSBStateRecordV2(self.core_mask, neg_c, pos_c, bnd_c))
        else:
            self.memory.put(NSBStateRecordV2(0, self.full_mask, 0, all_objects))

        pos_all, _ = self._partition_zobrist_128(all_objects, list(range(self.n_features)))
        self.gamma_c = pos_all / self.n_samples
        self.target_pos_count = pos_all

    def _partition_zobrist_128(self, subset_objects: np.ndarray, col_indices: List[int]) -> Tuple[int, np.ndarray]:
        n_sub = len(subset_objects)
        if len(col_indices) == 0:
            return 0, subset_objects
        if n_sub == 0:
            return 0, np.empty(0, dtype=np.int32)

        self.row_inspections += n_sub
        self.xor_ops += n_sub * len(col_indices) * 2
        self.eq_comparisons += 1

        h_pair = np.zeros((n_sub, 2), dtype=np.uint64)
        h1 = h_pair[:, 0]
        h2 = h_pair[:, 1]
        for c in col_indices:
            vals = self.X_T[c, subset_objects]
            h1 ^= self.zobrist1[c, vals]
            h2 ^= self.zobrist2[c, vals]

        # 128-bit structured view for exact O(N_B log N_B) 1D-like unique
        h_view = h_pair.view(dtype=np.dtype([("h1", np.uint64), ("h2", np.uint64)])).ravel()
        _, inv = np.unique(h_view, return_inverse=True)
        num_eq = int(inv.max()) + 1
        sub_y = self.y[subset_objects]

        max_dec = np.full(num_eq, -1, dtype=np.int32)
        min_dec = np.full(num_eq, 2_000_000_000, dtype=np.int32)
        np.maximum.at(max_dec, inv, sub_y)
        np.minimum.at(min_dec, inv, sub_y)

        consistent_objs = (max_dec == min_dec)[inv]
        pos_count = int(np.sum(consistent_objs))
        boundary_objects = subset_objects[~consistent_objs]
        return pos_count, boundary_objects

    def eval_mask(self, pos_mask: int) -> Tuple[int, float]:
        m = int(pos_mask)
        cached = self.memory.get_exact(m)
        if cached is not None:
            return cached.pos_count, cached.pos_count / self.n_samples

        cols = mask_to_indices(m)
        neg_mask = (~m) & self.full_mask
        if not cols:
            return 0, 0.0

        ancestor = self.memory.find_nearest_ancestor(m, max_hamming=6)
        if ancestor is not None and len(ancestor.boundary) > 0:
            self.memory.boundary_refinements += 1
            add_pos, new_bnd = self._partition_zobrist_128(ancestor.boundary, cols)
            new_pos_count = ancestor.pos_count + add_pos
            self.memory.put(NSBStateRecordV2(m, neg_mask, new_pos_count, new_bnd))
            return new_pos_count, new_pos_count / self.n_samples

        self.scratch_calls += 1
        all_objs = np.arange(self.n_samples, dtype=np.int32)
        pos_count, boundary = self._partition_zobrist_128(all_objs, cols)
        self.memory.put(NSBStateRecordV2(m, neg_mask, pos_count, boundary))
        return pos_count, pos_count / self.n_samples


class NSBFSAv2:
    """
    Optimized 128-bit Zobrist NSB-FSA v2 with per-generation telemetry,
    elite archive diversity tracking, and operation counting.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        core_indices: Tuple[int, ...] = (),
        pop_size: int = 15,
        max_iter: int = 20,
        visual_step: int = 2,
        crowd_factor: float = 0.618,
        seed: int = 42,
        verify_exact: bool = True,
        uniform_voting: bool = False,
    ):
        self.evaluator = FastNSBEvaluator128(X, y, core_indices)
        self.core_indices = self.evaluator.core_indices
        self.core_mask = self.evaluator.core_mask
        self.n_features = self.evaluator.n_features
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.visual_step = visual_step
        self.crowd_factor = crowd_factor
        self.verify_exact = verify_exact
        self.uniform_voting = uniform_voting
        self.rng = np.random.default_rng(seed)
        self.swarm_xor_ops = 0
        self.generation_trace: List[Dict[str, float]] = []

    def _sample_unselected(self, cur_mask: int, non_core: List[int], n_non_core: int) -> Optional[int]:
        if cur_mask.bit_count() >= self.n_features:
            return None
        for _ in range(32):
            f = non_core[int(self.rng.integers(0, n_non_core))]
            if not (cur_mask & (1 << f)):
                return f
        avail = [f for f in non_core if not (cur_mask & (1 << f))]
        return int(self.rng.choice(avail)) if avail else None

    def run(self) -> Dict[str, object]:
        t0 = time.perf_counter()
        target_gamma = self.evaluator.gamma_c
        target_pos = self.evaluator.target_pos_count

        if self.core_mask != 0:
            _, gam_c = self.evaluator.eval_mask(self.core_mask)
            if np.isclose(gam_c, target_gamma, atol=1e-5):
                return self._finalize(list(self.core_indices), set([self.core_mask]), target_gamma, t0)

        non_core = [c for c in range(self.n_features) if not (self.core_mask & (1 << c))]
        n_non_core = len(non_core)
        swarm_masks, swarm_pos_counts, swarm_gammas = [], [], []
        elite_masks: Set[int] = set()

        init_size = max(1, min(n_non_core, 2))
        for _ in range(self.pop_size):
            chosen = [int(c) for c in self.rng.choice(non_core, size=init_size, replace=False)]
            mask = self.core_mask | indices_to_mask(chosen)
            swarm_masks.append(mask)
            pos_cnt, gam = self.evaluator.eval_mask(mask)
            swarm_pos_counts.append(pos_cnt)
            swarm_gammas.append(gam)
            if pos_cnt == target_pos or np.isclose(gam, target_gamma, atol=1e-5):
                elite_masks.add(mask)

        for gen in range(1, self.max_iter + 1):
            next_masks, next_pos_counts, next_gammas = [], [], []
            for i in range(self.pop_size):
                cur_mask = swarm_masks[i]
                cur_pos = swarm_pos_counts[i]
                cur_gam = swarm_gammas[i]

                self.swarm_xor_ops += self.pop_size - 1
                nbr_indices = [
                    j for j in range(self.pop_size)
                    if i != j and (cur_mask ^ swarm_masks[j]).bit_count() <= self.visual_step
                ]
                nf = len(nbr_indices)
                moved = False

                if nf > 1:
                    union_mask = 0
                    for j in nbr_indices:
                        union_mask |= swarm_masks[j]
                    union_mask &= ~self.core_mask
                    center_mask = self.core_mask
                    threshold = nf / 2.0
                    for feat in mask_to_indices(union_mask):
                        bit_votes = sum(1 for j in nbr_indices if (swarm_masks[j] & (1 << feat)))
                        if bit_votes > threshold:
                            center_mask |= (1 << feat)

                    if center_mask != cur_mask:
                        _, cen_gam = self.evaluator.eval_mask(center_mask)
                        if self.crowd_factor * (nf / self.pop_size) * cur_gam < cen_gam:
                            diff_feats = mask_to_indices((cur_mask ^ center_mask) & ~self.core_mask)
                            if diff_feats:
                                flip_f = int(self.rng.choice(diff_feats))
                                new_mask = cur_mask ^ (1 << flip_f)
                                new_pos, new_gam = self.evaluator.eval_mask(new_mask)
                                next_masks.append(new_mask); next_pos_counts.append(new_pos); next_gammas.append(new_gam)
                                moved = True
                                if new_pos == target_pos:
                                    elite_masks.add(new_mask)

                if not moved and nf > 0:
                    best_nbr_idx = max(nbr_indices, key=lambda j: swarm_gammas[j])
                    best_nbr_mask = swarm_masks[best_nbr_idx]
                    best_nbr_gam = swarm_gammas[best_nbr_idx]
                    if best_nbr_gam > cur_gam and (self.crowd_factor * (nf / self.pop_size) * cur_gam < best_nbr_gam):
                        diff_feats = mask_to_indices((cur_mask ^ best_nbr_mask) & ~self.core_mask)
                        if diff_feats:
                            flip_f = int(self.rng.choice(diff_feats))
                            new_mask = cur_mask ^ (1 << flip_f)
                            new_pos, new_gam = self.evaluator.eval_mask(new_mask)
                            next_masks.append(new_mask); next_pos_counts.append(new_pos); next_gammas.append(new_gam)
                            moved = True
                            if new_pos == target_pos:
                                elite_masks.add(new_mask)

                if not moved:
                    if cur_pos < target_pos:
                        add_f = self._sample_unselected(cur_mask, non_core, n_non_core)
                        if add_f is not None:
                            trial_mask = cur_mask | (1 << add_f)
                            t_pos, t_gam = self.evaluator.eval_mask(trial_mask)
                            if t_gam >= cur_gam or self.rng.random() < 0.25:
                                next_masks.append(trial_mask); next_pos_counts.append(t_pos); next_gammas.append(t_gam)
                                moved = True
                                if t_pos == target_pos:
                                    elite_masks.add(trial_mask)

                    if not moved:
                        toggle_f = non_core[int(self.rng.integers(0, n_non_core))]
                        trial_mask = cur_mask ^ (1 << toggle_f)
                        t_pos, t_gam = self.evaluator.eval_mask(trial_mask)
                        if t_gam >= cur_gam or self.rng.random() < 0.15:
                            next_masks.append(trial_mask); next_pos_counts.append(t_pos); next_gammas.append(t_gam)
                            if t_pos == target_pos:
                                elite_masks.add(trial_mask)
                        else:
                            next_masks.append(cur_mask); next_pos_counts.append(cur_pos); next_gammas.append(cur_gam)

            swarm_masks, swarm_pos_counts, swarm_gammas = next_masks, next_pos_counts, next_gammas
            mem = self.evaluator.memory
            tot_reqs = mem.hits + mem.misses
            self.generation_trace.append({
                "generation": gen,
                "cache_hits": mem.hits,
                "cache_misses": mem.misses,
                "hit_rate_pct": (mem.hits / tot_reqs * 100.0) if tot_reqs > 0 else 0.0,
                "row_inspections": self.evaluator.row_inspections,
                "best_gamma": max(swarm_gammas) if swarm_gammas else 0.0,
            })
            if len(elite_masks) >= 5:
                break

        if not elite_masks:
            sorted_swarm = sorted(zip(swarm_masks, swarm_gammas), key=lambda x: x[1], reverse=True)
            elite_pool = [m for m, _ in sorted_swarm[:max(3, self.pop_size // 3)]]
        else:
            elite_pool = list(elite_masks)

        vote_weights: Dict[int, float] = {}
        total_weight = 0.0
        for m in elite_pool:
            feats = mask_to_indices(m)
            w = 1.0 if self.uniform_voting else 1.0 / (max(1, len(feats)) ** 2)
            total_weight += w
            for f in feats:
                vote_weights[f] = vote_weights.get(f, 0.0) + w

        majority_threshold = total_weight / 2.0
        consensus_features = set(self.core_indices)
        for f, w in vote_weights.items():
            if w >= majority_threshold:
                consensus_features.add(f)

        cons_pos, cons_gam = self.evaluator.eval_mask(indices_to_mask(list(consensus_features)))
        if cons_pos < target_pos:
            ranked_remaining = sorted(
                [f for f in vote_weights if f not in consensus_features],
                key=lambda f: vote_weights[f],
                reverse=True,
            )
            for f in ranked_remaining:
                consensus_features.add(f)
                cons_pos, cons_gam = self.evaluator.eval_mask(indices_to_mask(list(consensus_features)))
                if cons_pos == target_pos or np.isclose(cons_gam, target_gamma, atol=1e-5):
                    break

        while cons_pos < target_pos and len(consensus_features) < self.n_features:
            add_f = self._sample_unselected(indices_to_mask(list(consensus_features)), non_core, n_non_core)
            if add_f is None:
                break
            consensus_features.add(add_f)
            cons_pos, cons_gam = self.evaluator.eval_mask(indices_to_mask(list(consensus_features)))

        core_set = set(self.core_indices)
        final_reduct = sorted(list(consensus_features))
        improved = True
        while improved:
            improved = False
            candidates = sorted([a for a in final_reduct if a not in core_set], key=lambda a: vote_weights.get(a, 0.0))
            for a in candidates:
                trial = [x for x in final_reduct if x != a]
                t_pos, t_gam = self.evaluator.eval_mask(indices_to_mask(trial))
                if t_pos == target_pos or np.isclose(t_gam, target_gamma, atol=1e-5):
                    final_reduct = trial
                    improved = True
                    break

        return self._finalize(final_reduct, set(elite_pool), target_gamma, t0)

    def _finalize(self, final_reduct: List[int], elite_pool: Set[int], target_gamma: float, t0: float) -> Dict[str, object]:
        t_exec = time.perf_counter() - t0
        if self.verify_exact:
            exact_pos = compute_exact_positive_region_count(self.evaluator.X[:, final_reduct], self.evaluator.y)
            exact_gam = exact_pos / self.evaluator.n_samples
        else:
            _, exact_gam = self.evaluator.eval_mask(indices_to_mask(final_reduct))

        mem = self.evaluator.memory
        return {
            "reduct": final_reduct,
            "reduct_size": len(final_reduct),
            "gamma": exact_gam,
            "is_valid": bool(np.isclose(exact_gam, target_gamma, atol=1e-5)),
            "time_s": t_exec,
            "row_inspections": self.evaluator.row_inspections,
            "eq_comparisons": self.evaluator.eq_comparisons,
            "xor_ops": self.evaluator.xor_ops + self.swarm_xor_ops + mem.ancestor_xor_ops,
            "cache_hits": mem.hits,
            "cache_misses": mem.misses,
            "boundary_refinements": mem.boundary_refinements,
            "elite_pool": list(elite_pool),
            "generation_trace": self.generation_trace,
        }
