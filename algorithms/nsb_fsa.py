r"""
nsb_fsa.py
=============================================================================
Negative-State Boundary Fish Swarm Optimization (NSB-FSA) for Rough Set Theory
=============================================================================
Novel Architecture combining:
1. State Reduction:
   Stores state as (neg_mask, pos_count), where neg_mask represents unselected
   negative attributes (C \ P) as a bitmask, and pos_count = |POS_P(D)| is the
   scalar integer positive region count. Fitness is gamma_P(D) = pos_count / |U|.
2. Fixed-Size Hash Memory & Hamming Distance Bit-Set Retrieval:
   Bounded LRU hash memory of bitsets with O(1) Hamming distance matching:
   dH(M1, M2) = (M1 ^ M2).bit_count().
   Retrieves nearest predecessor states to reuse cached boundary regions.
3. Boundary Region Partition Refinement:
   Monotonic Pawlak partition refinement restricted strictly to B_P = U \ POS_P(D),
   eliminating redundant scans over consistent objects.
4. Majority Voting Consensus:
   Aggregates diverse elite swarm fish into a robust consensus reduct via
   majority voting over attribute bitsets, finalized with a minimality pass.
=============================================================================
"""

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Set
import numpy as np
import pandas as pd


def mask_to_indices(mask: int) -> List[int]:
    """Extracts 0-indexed feature positions from an arbitrary-precision bitmask in O(k)."""
    indices = []
    m = int(mask)
    while m > 0:
        low_bit = m & -m
        indices.append(low_bit.bit_length() - 1)
        m ^= low_bit
    return sorted(indices)


def indices_to_mask(indices: List[int]) -> int:
    """Converts feature index list into arbitrary-precision integer bitmask."""
    m = 0
    for idx in indices:
        m |= (1 << int(idx))
    return m


@dataclass
class NSBStateRecord:
    pos_mask: int
    neg_mask: int
    pos_count: int
    boundary: np.ndarray  # 1D array of row indices in boundary region B_P


class FixedHashMemory:
    """
    Fixed-size bounded hash memory storing bit-set states with
    Hamming distance search and boundary region caching.
    """
    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        # OrderedDict mapping pos_mask (int) -> NSBStateRecord
        self.cache: OrderedDict[int, NSBStateRecord] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.boundary_refinements = 0

    def get_exact(self, pos_mask: int) -> Optional[NSBStateRecord]:
        m = int(pos_mask)
        if m in self.cache:
            self.hits += 1
            self.cache.move_to_end(m)
            return self.cache[m]
        self.misses += 1
        return None

    def find_nearest_ancestor(self, pos_mask: int, max_hamming: int = 6) -> Optional[NSBStateRecord]:
        """
        Finds cached state M_base that is a strict subset of pos_mask
        with minimum Hamming distance d_H(pos_mask, M_base).
        """
        best_record = None
        min_dist = max_hamming + 1
        target_m = int(pos_mask)

        # Search recent entries (temporal locality)
        for mask, record in reversed(self.cache.items()):
            if mask != target_m and (mask & target_m) == mask:
                dist = (target_m ^ mask).bit_count()
                if dist < min_dist:
                    min_dist = dist
                    best_record = record
                    if dist == 1:
                        break  # Optimal 1-attribute step
        return best_record

    def put(self, record: NSBStateRecord):
        m = int(record.pos_mask)
        if m in self.cache:
            self.cache.move_to_end(m)
            self.cache[m] = record
            return

        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)  # Evict LRU
        self.cache[m] = record


class NSBRSTEvaluator:
    """
    High-performance RST Evaluator implementing state reduction,
    boundary-only partition refinement, and fixed-size hash memory.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, core_indices: Tuple[int, ...] = ()):
        self.X = X.astype(np.int32)
        self.y = y.astype(np.int32)
        self.n_samples, self.n_features = X.shape
        self.core_indices = tuple(sorted([int(c) for c in core_indices]))
        self.core_mask = indices_to_mask(list(self.core_indices))
        self.full_mask = (1 << self.n_features) - 1
        self.memory = FixedHashMemory(capacity=2048)

        all_objects = np.arange(self.n_samples, dtype=np.int32)
        
        # Pre-seed Core state in memory
        if self.core_indices:
            pos_c, bnd_c = self._partition_scratch(all_objects, list(self.core_indices))
            neg_c = (~self.core_mask) & self.full_mask
            self.core_record = NSBStateRecord(self.core_mask, neg_c, pos_c, bnd_c)
            self.memory.put(self.core_record)
        else:
            self.core_record = NSBStateRecord(0, self.full_mask, 0, all_objects)
            self.memory.put(self.core_record)

        # Compute full target gamma_C
        pos_all, _ = self._partition_scratch(all_objects, list(range(self.n_features)))
        self.gamma_c = pos_all / self.n_samples
        self.target_pos_count = pos_all

    def _partition_scratch(self, subset_objects: np.ndarray, col_indices: List[int]) -> Tuple[int, np.ndarray]:
        """Scratch partition calculation for given objects and attributes."""
        if len(col_indices) == 0:
            return 0, subset_objects
        if len(subset_objects) == 0:
            return 0, np.empty(0, dtype=np.int32)

        sub_mat = self.X[subset_objects][:, col_indices]
        sub_y = self.y[subset_objects]

        _, inv = np.unique(sub_mat, axis=0, return_inverse=True)
        num_eq = int(inv.max()) + 1

        max_dec = np.empty(num_eq, dtype=np.int32)
        min_dec = np.empty(num_eq, dtype=np.int32)
        max_dec.fill(-1)
        min_dec.fill(2_000_000_000)

        np.maximum.at(max_dec, inv, sub_y)
        np.minimum.at(min_dec, inv, sub_y)

        consistent_class = (max_dec == min_dec)
        consistent_objs = consistent_class[inv]

        pos_count = int(np.sum(consistent_objs))
        boundary_objects = subset_objects[~consistent_objs]
        return pos_count, boundary_objects

    def eval_mask(self, pos_mask: int) -> Tuple[int, float]:
        """
        Evaluates a candidate state pos_mask.
        Returns (pos_count, gamma).
        Utilizes exact hash cache and nearest-ancestor boundary refinement.
        """
        m = int(pos_mask)
        # 1. Exact match in fixed hash memory
        cached = self.memory.get_exact(m)
        if cached is not None:
            return cached.pos_count, cached.pos_count / self.n_samples

        # 2. Extract selected columns
        cols = mask_to_indices(m)
        neg_mask = (~m) & self.full_mask

        # If empty
        if not cols:
            return 0, 0.0

        # 3. Search for nearest ancestor in hash memory
        ancestor = self.memory.find_nearest_ancestor(m, max_hamming=6)
        if ancestor is not None and len(ancestor.boundary) > 0:
            # Boundary partition refinement!
            self.memory.boundary_refinements += 1
            # Newly resolved consistent objects inside ancestor's boundary
            add_pos, new_bnd = self._partition_scratch(ancestor.boundary, cols)
            new_pos_count = ancestor.pos_count + add_pos
            rec = NSBStateRecord(m, neg_mask, new_pos_count, new_bnd)
            self.memory.put(rec)
            return new_pos_count, new_pos_count / self.n_samples

        # 4. Fallback: partition from core or scratch
        all_objs = np.arange(self.n_samples, dtype=np.int32)
        pos_count, boundary = self._partition_scratch(all_objs, cols)
        rec = NSBStateRecord(m, neg_mask, pos_count, boundary)
        self.memory.put(rec)
        return pos_count, pos_count / self.n_samples

    def eval_indices(self, indices: List[int]) -> float:
        mask = indices_to_mask(indices)
        _, gamma = self.eval_mask(mask)
        return gamma


class NegativeStateBoundaryFSA:
    """
    Fish Swarm Optimization with Negative-State Boundary Refinement,
    Fixed-Size Hash Memory, and Majority Voting Consensus.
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
    ):
        self.evaluator = NSBRSTEvaluator(X, y, core_indices)
        self.core_indices = self.evaluator.core_indices
        self.core_mask = self.evaluator.core_mask
        self.n_features = self.evaluator.n_features
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.visual_step = visual_step
        self.crowd_factor = crowd_factor
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def run(self) -> Dict[str, any]:
        t0 = time.perf_counter()
        target_gamma = self.evaluator.gamma_c
        target_pos = self.evaluator.target_pos_count

        # Check if Core is already a full reduct
        if self.core_mask != 0:
            pos_c, gam_c = self.evaluator.eval_mask(self.core_mask)
            if np.isclose(gam_c, target_gamma, atol=1e-5):
                t_exec = time.perf_counter() - t0
                reduct = list(self.core_indices)
                return {
                    "reduct": reduct,
                    "reduct_size": len(reduct),
                    "gamma": gam_c,
                    "target_gamma": target_gamma,
                    "is_valid": True,
                    "time_s": t_exec,
                    "cache_hits": self.evaluator.memory.hits,
                    "cache_misses": self.evaluator.memory.misses,
                    "boundary_refinements": self.evaluator.memory.boundary_refinements,
                    "elite_count": 1,
                }

        non_core = [c for c in range(self.n_features) if c not in set(self.core_indices)]
        n_non_core = len(non_core)
        
        # Initialize fish population (each fish is an integer bitmask)
        swarm_masks = []
        swarm_pos_counts = []
        swarm_gammas = []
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

        # Main Swarm Iteration Loop
        for iteration in range(self.max_iter):
            next_masks = []
            next_pos_counts = []
            next_gammas = []

            for i in range(self.pop_size):
                cur_mask = swarm_masks[i]
                cur_pos = swarm_pos_counts[i]
                cur_gam = swarm_gammas[i]

                # Identify visual neighbors within Hamming distance visual_step
                nbr_indices = [
                    j for j in range(self.pop_size)
                    if i != j and (cur_mask ^ swarm_masks[j]).bit_count() <= self.visual_step
                ]
                nf = len(nbr_indices)

                moved = False

                # 1. Swarming Behavior: compute consensus center of neighbors
                if nf > 1:
                    center_mask = self.core_mask
                    threshold = nf / 2.0
                    for feat in non_core:
                        bit_votes = sum(1 for j in nbr_indices if (swarm_masks[j] & (1 << feat)))
                        if bit_votes > threshold:
                            center_mask |= (1 << feat)

                    if center_mask != cur_mask:
                        cen_pos, cen_gam = self.evaluator.eval_mask(center_mask)
                        # Crowding condition check: crowd_factor * (nf / N) * cur_gam < cen_gam
                        if (self.crowd_factor * (nf / self.pop_size) * cur_gam < cen_gam):
                            diff = cur_mask ^ center_mask
                            diff_feats = [f for f in non_core if (diff & (1 << f))]
                            if diff_feats:
                                flip_f = int(self.rng.choice(diff_feats))
                                new_mask = cur_mask ^ (1 << flip_f)
                                new_pos, new_gam = self.evaluator.eval_mask(new_mask)
                                next_masks.append(new_mask)
                                next_pos_counts.append(new_pos)
                                next_gammas.append(new_gam)
                                moved = True
                                if new_pos == target_pos:
                                    elite_masks.add(new_mask)

                # 2. Following Behavior: track highest fitness neighbor
                if not moved and nf > 0:
                    best_nbr_idx = max(nbr_indices, key=lambda j: swarm_gammas[j])
                    best_nbr_mask = swarm_masks[best_nbr_idx]
                    best_nbr_gam = swarm_gammas[best_nbr_idx]

                    if best_nbr_gam > cur_gam and (self.crowd_factor * (nf / self.pop_size) * cur_gam < best_nbr_gam):
                        diff = cur_mask ^ best_nbr_mask
                        diff_feats = [f for f in non_core if (diff & (1 << f))]
                        if diff_feats:
                            flip_f = int(self.rng.choice(diff_feats))
                            new_mask = cur_mask ^ (1 << flip_f)
                            new_pos, new_gam = self.evaluator.eval_mask(new_mask)
                            next_masks.append(new_mask)
                            next_pos_counts.append(new_pos)
                            next_gammas.append(new_gam)
                            moved = True
                            if new_pos == target_pos:
                                elite_masks.add(new_mask)

                # 3. Preying / Foraging Behavior (Local trial step)
                if not moved:
                    if cur_pos < target_pos:
                        avail = [f for f in non_core if not (cur_mask & (1 << f))]
                        if avail:
                            add_f = int(self.rng.choice(avail))
                            trial_mask = cur_mask | (1 << add_f)
                            t_pos, t_gam = self.evaluator.eval_mask(trial_mask)
                            if t_gam >= cur_gam or self.rng.random() < 0.25:
                                next_masks.append(trial_mask)
                                next_pos_counts.append(t_pos)
                                next_gammas.append(t_gam)
                                moved = True
                                if t_pos == target_pos:
                                    elite_masks.add(trial_mask)

                    if not moved:
                        toggle_f = int(self.rng.choice(non_core))
                        trial_mask = cur_mask ^ (1 << toggle_f)
                        t_pos, t_gam = self.evaluator.eval_mask(trial_mask)
                        if t_gam >= cur_gam or self.rng.random() < 0.15:
                            next_masks.append(trial_mask)
                            next_pos_counts.append(t_pos)
                            next_gammas.append(t_gam)
                            moved = True
                            if t_pos == target_pos:
                                elite_masks.add(trial_mask)
                        else:
                            next_masks.append(cur_mask)
                            next_pos_counts.append(cur_pos)
                            next_gammas.append(cur_gam)

            swarm_masks = next_masks
            swarm_pos_counts = next_pos_counts
            swarm_gammas = next_gammas

            # Early break if enough distinct elite solutions found
            if len(elite_masks) >= 5:
                break

        # =================================================================
        # MAJORITY VOTING CONSENSUS OVER ELITE FISH POOL
        # =================================================================
        if not elite_masks:
            sorted_swarm = sorted(zip(swarm_masks, swarm_gammas), key=lambda x: x[1], reverse=True)
            top_k = max(3, self.pop_size // 3)
            elite_pool = [m for m, g in sorted_swarm[:top_k]]
        else:
            elite_pool = list(elite_masks)

        # Majority Vote over attribute bits
        vote_counts = {f: 0 for f in range(self.n_features)}
        for m in elite_pool:
            feats = mask_to_indices(m)
            for f in feats:
                vote_counts[f] += 1

        n_elite = len(elite_pool)
        majority_threshold = n_elite / 2.0

        # Construct consensus candidate
        consensus_features = set(self.core_indices)
        for f in range(self.n_features):
            if vote_counts[f] >= majority_threshold:
                consensus_features.add(f)

        consensus_mask = indices_to_mask(list(consensus_features))
        cons_pos, cons_gam = self.evaluator.eval_mask(consensus_mask)

        # Forward recovery if majority set missed full consistency
        if cons_pos < target_pos:
            ranked_remaining = sorted(
                [f for f in range(self.n_features) if f not in consensus_features],
                key=lambda f: vote_counts[f],
                reverse=True
            )
            for f in ranked_remaining:
                consensus_features.add(f)
                consensus_mask = indices_to_mask(list(consensus_features))
                cons_pos, cons_gam = self.evaluator.eval_mask(consensus_mask)
                if cons_pos == target_pos or np.isclose(cons_gam, target_gamma, atol=1e-5):
                    break

        # Minimality pass: Backward elimination of redundant non-core attributes,
        # pruning least-voted attributes from the elite pool first.
        core_set = set(self.core_indices)
        final_reduct = sorted(list(consensus_features))
        improved = True
        while improved:
            improved = False
            candidates = sorted(
                [a for a in final_reduct if a not in core_set],
                key=lambda a: (vote_counts.get(a, 0), a),
            )
            for a in candidates:
                trial = [x for x in final_reduct if x != a]
                trial_mask = indices_to_mask(trial)
                t_pos, t_gam = self.evaluator.eval_mask(trial_mask)
                if t_pos == target_pos or np.isclose(t_gam, target_gamma, atol=1e-5):
                    final_reduct = trial
                    improved = True
                    break

        t_exec = time.perf_counter() - t0
        final_pos, final_gam = self.evaluator.eval_mask(indices_to_mask(final_reduct))

        return {
            "reduct": final_reduct,
            "reduct_size": len(final_reduct),
            "gamma": final_gam,
            "target_gamma": target_gamma,
            "is_valid": np.isclose(final_gam, target_gamma, atol=1e-5),
            "time_s": t_exec,
            "cache_hits": self.evaluator.memory.hits,
            "cache_misses": self.evaluator.memory.misses,
            "boundary_refinements": self.evaluator.memory.boundary_refinements,
            "elite_count": len(elite_pool),
        }
