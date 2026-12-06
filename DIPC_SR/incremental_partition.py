"""
incremental_partition.py
=============================================================================
Phase 2: Dynamic Incremental Partition Updates & Hamming Fallback Mechanism.

Provides exact incremental Rough Set dependency derivation from prior states:
  1. Pure Superset Boundary Refinement (P subset Q, Delta+ = Q \\ P):
     Exploits Rough Set Monotonicity POS_P(D) subset POS_Q(D).
     Completely skips all already-consistent objects in POS_P(D), partitioning
     ONLY the smaller boundary region B_P = U \\ POS_P(D) across added columns.
  2. Two-Step Quotient-Then-Refine Swap Update (P -> K -> Q when d_H <= tau_H):
     Step 1 (Decremental merge P -> K = P & Q) operates solely on 1 representative
     per equivalence class of U/P (valid because all members of [x]_P agree on K).
     Step 2 splits only the merged boundary B_K across added columns Q \\ K.
  3. Configurable Hamming-Distance & Crossover Fallback:
     Automatically falls back to a vectorized full scan whenever Hamming step
     distance d_H > hamming_threshold or quotient fragmentation exceeds the
     empirical crossover ratio identified in Phase 1.
=============================================================================
"""

from typing import Tuple, Optional
import time
import numpy as np

from .datasets import RSTDataset
from .baseline_rst import PartitionState, canonicalize_partition


class DynamicIncrementalEvaluator:
    """
    Phase 2 incremental partition derivation engine with configurable
    Hamming-distance fallback threshold.
    """

    def __init__(
        self,
        dataset: RSTDataset,
        hamming_threshold: int = 3,
        crossover_quotient_ratio: float = 0.25,
        crossover_boundary_ratio: float = 0.85,
    ):
        self.dataset = dataset
        self.X = dataset.X
        self.y = dataset.y
        self.n_u = dataset.n_objects
        self.n_c = dataset.n_features
        self._max_bin = int(self.X.max()) + 1 if self.X.size > 0 else 1
        self.hamming_threshold = hamming_threshold
        self.crossover_quotient_ratio = crossover_quotient_ratio
        self.crossover_boundary_ratio = crossover_boundary_ratio
        self.reset_stats()

    def reset_stats(self) -> None:
        self.direct_full_scan_calls = 0
        self.fallback_full_scan_calls = 0
        self.incremental_refine_calls = 0
        self.incremental_swap_calls = 0
        self.zero_scan_inherits = 0
        self.total_rows_scanned = 0
        self.total_cells_scanned = 0
        self.static_equivalent_rows = 0
        self.static_equivalent_cells = 0
        self.eval_time_s = 0.0

    def full_scan(self, subset: Tuple[int, ...], is_fallback: bool = False) -> PartitionState:
        """Executes vectorized full U/R scan; logs fallback vs initial full scans."""
        t0 = time.perf_counter()
        if is_fallback:
            self.fallback_full_scan_calls += 1
        else:
            self.direct_full_scan_calls += 1

        m = len(subset)
        self.static_equivalent_rows += self.n_u
        self.static_equivalent_cells += self.n_u * max(1, m)

        if m == 0:
            cons = bool(self.y.min() == self.y.max())
            state = PartitionState(
                subset=(),
                block_ids=np.zeros(self.n_u, dtype=np.int32),
                n_consistent_classes=1 if cons else 0,
                n_eq_classes=1,
                pos_count=self.n_u if cons else 0,
                gamma=1.0 if cons else 0.0,
                boundary_indices=np.empty(0, dtype=np.int32) if cons else np.arange(self.n_u, dtype=np.int32),
                source_op="fallback_full_scan" if is_fallback else "direct_full_scan",
            )
            self.eval_time_s += time.perf_counter() - t0
            return state

        self.total_rows_scanned += self.n_u
        self.total_cells_scanned += self.n_u * m

        sub = self.X[:, subset]
        _, inv = np.unique(sub, axis=0, return_inverse=True)
        n_eq = int(inv.max()) + 1
        state = canonicalize_partition(
            subset,
            inv,
            n_eq,
            self.y,
            source_op="fallback_full_scan" if is_fallback else "direct_full_scan",
        )
        self.eval_time_s += time.perf_counter() - t0
        return state

    def incremental_refine(
        self,
        parent: PartitionState,
        target_subset: Tuple[int, ...],
    ) -> PartitionState:
        """
        Pure superset refinement: derives partition of target_subset (Q supset P)
        strictly from parent's boundary_indices and added columns Q \\ P.
        Preserves canonical [consistent | boundary] class ID invariant.
        """
        t0 = time.perf_counter()
        parent_set = set(parent.subset)
        added = [c for c in target_subset if c not in parent_set]

        self.static_equivalent_rows += self.n_u
        self.static_equivalent_cells += self.n_u * max(1, len(target_subset))

        if not added:
            self.zero_scan_inherits += 1
            self.eval_time_s += time.perf_counter() - t0
            return parent

        bnd = parent.boundary_indices
        n_bnd = int(len(bnd))

        # If parent already has 0 boundary objects (gamma == 1.0), target cannot improve!
        if n_bnd == 0:
            self.zero_scan_inherits += 1
            state = PartitionState(
                subset=target_subset,
                block_ids=parent.block_ids,
                n_consistent_classes=parent.n_consistent_classes,
                n_eq_classes=parent.n_eq_classes,
                pos_count=parent.pos_count,
                gamma=parent.gamma,
                boundary_indices=bnd,
                source_op="inc_zero_boundary",
                is_exact_equivalence_partition=False,
            )
            self.eval_time_s += time.perf_counter() - t0
            return state

        self.incremental_refine_calls += 1
        k_add = len(added)
        self.total_rows_scanned += n_bnd
        self.total_cells_scanned += n_bnd * (k_add + 1)

        # Pack (parent_block_id, added_cols...) into a single int64 key when bounds fit
        # to eliminate 2D structured-array sorting overhead in np.unique(..., axis=0).
        if k_add <= 3 and self._max_bin <= 64 and parent.n_eq_classes < (1 << 36):
            packed = parent.block_ids[bnd].astype(np.int64)
            shift_base = int(self._max_bin)
            for col in added:
                packed = packed * shift_base + self.X[bnd, col]
            _, b_inv = np.unique(packed, return_inverse=True)
        else:
            keys = np.column_stack([parent.block_ids[bnd], self.X[bnd][:, added]])
            _, b_inv = np.unique(keys, axis=0, return_inverse=True)
        b_neq = int(b_inv.max()) + 1
        b_y = self.y[bnd]

        mx = np.full(b_neq, -1, dtype=np.int32)
        mn = np.full(b_neq, 2_000_000_000, dtype=np.int32)
        np.maximum.at(mx, b_inv, b_y)
        np.minimum.at(mn, b_inv, b_y)
        b_cons = (mx == mn)

        new_c = np.flatnonzero(b_cons)
        new_b = np.flatnonzero(~b_cons)
        n_new_c = len(new_c)
        n_cons_base = parent.n_consistent_classes

        remap = np.empty(b_neq, dtype=np.int32)
        if n_new_c > 0:
            remap[new_c] = n_cons_base + np.arange(n_new_c, dtype=np.int32)
        if len(new_b) > 0:
            remap[new_b] = n_cons_base + n_new_c + np.arange(len(new_b), dtype=np.int32)

        remapped_b_inv = remap[b_inv]
        child_blocks = parent.block_ids.copy()
        child_blocks[bnd] = remapped_b_inv

        child_n_cons = n_cons_base + n_new_c
        child_bnd = bnd[remapped_b_inv >= child_n_cons].astype(np.int32)
        child_pos = self.n_u - int(len(child_bnd))

        is_exact_child = parent.is_exact_equivalence_partition and (parent.pos_count == 0)
        state = PartitionState(
            subset=target_subset,
            block_ids=child_blocks,
            n_consistent_classes=child_n_cons,
            n_eq_classes=n_cons_base + b_neq,
            pos_count=child_pos,
            gamma=child_pos / self.n_u,
            boundary_indices=child_bnd,
            source_op="inc_refine",
            is_exact_equivalence_partition=is_exact_child,
        )
        self.eval_time_s += time.perf_counter() - t0
        return state

    def incremental_quotient_then_refine(
        self,
        prior: PartitionState,
        target_subset: Tuple[int, ...],
    ) -> PartitionState:
        """
        Two-step general Hamming update (P -> K = P & Q -> Q):
        Step 1 merges U/P classes onto K using 1 representative per equivalence block.
        Step 2 runs boundary refinement from K to Q on Delta+ = Q \\ K.
        """
        t0 = time.perf_counter()
        self.incremental_swap_calls += 1
        prior_set = set(prior.subset)
        kept = tuple(c for c in target_subset if c in prior_set)
        added = [c for c in target_subset if c not in prior_set]

        self.static_equivalent_rows += self.n_u
        self.static_equivalent_cells += self.n_u * max(1, len(target_subset))

        # Step 1: Decremental quotient merge from prior classes onto kept
        if not kept:
            cons = bool(self.y.min() == self.y.max())
            k_state = PartitionState(
                subset=(),
                block_ids=np.zeros(self.n_u, dtype=np.int32),
                n_consistent_classes=1 if cons else 0,
                n_eq_classes=1,
                pos_count=self.n_u if cons else 0,
                gamma=1.0 if cons else 0.0,
                boundary_indices=np.empty(0, dtype=np.int32) if cons else np.arange(self.n_u, dtype=np.int32),
                source_op="inc_swap_base",
            )
        else:
            n_eq = prior.n_eq_classes
            rep_idx = np.empty(n_eq, dtype=np.int32)
            rep_idx[prior.block_ids] = np.arange(self.n_u, dtype=np.int32)

            self.total_rows_scanned += n_eq
            self.total_cells_scanned += n_eq * len(kept)

            rep_sub = self.X[rep_idx][:, kept]
            if len(kept) <= 12 and self._max_bin <= 8 and (self._max_bin ** len(kept)) < (1 << 58):
                packed = np.zeros(n_eq, dtype=np.int64)
                shift_base = int(self._max_bin)
                for col_i in range(len(kept)):
                    packed = packed * shift_base + rep_sub[:, col_i]
                _, r_inv = np.unique(packed, return_inverse=True)
            else:
                _, r_inv = np.unique(rep_sub, axis=0, return_inverse=True)
            k_raw_blocks = r_inv[prior.block_ids]
            k_neq = int(r_inv.max()) + 1
            k_state = canonicalize_partition(kept, k_raw_blocks, k_neq, self.y, source_op="inc_quotient")

        self.eval_time_s += time.perf_counter() - t0

        if not added:
            return k_state

        # Note: adjust static counters cleanly so incremental_refine doesn't double-count static baseline
        self.static_equivalent_rows -= self.n_u
        self.static_equivalent_cells -= self.n_u * max(1, len(target_subset))
        refined = self.incremental_refine(k_state, target_subset)
        # Preserve accurate op label
        if refined.source_op == "inc_refine":
            self.incremental_refine_calls -= 1
            refined.source_op = "inc_swap_refine"
        return refined

    def evaluate_with_policy(
        self,
        target_subset: Tuple[int, ...],
        prior_state: Optional[PartitionState] = None,
        ancestor_subset_state: Optional[PartitionState] = None,
    ) -> PartitionState:
        """
        Selects optimal partition derivation strategy:
          1. If resident ancestor subset A subset Q exists within Hamming threshold,
             refine A -> Q cleanly using boundary-only split.
          2. Else inspect prior fish state P:
             - If Hamming step d_H(P, Q) > hamming_threshold -> Fallback Full Scan.
             - If P subset Q (pure addition):
               Refine P -> Q incrementally (unless added ratio hits full-scan crossover).
             - If swap/removal with d_H <= hamming_threshold:
               If quotient compression ratio n_eq / U <= crossover_quotient_ratio,
               run Two-Step Quotient-Then-Refine; otherwise Fallback Full Scan.
          3. Else initial Direct Full Scan.
        """
        if len(target_subset) == 0:
            return self.full_scan(target_subset, is_fallback=False)

        # Priority 1: Pure superset refinement from closest resident subset A subset Q
        if ancestor_subset_state is not None:
            d_anc = len(target_subset) - len(ancestor_subset_state.subset)
            bnd_ratio = len(ancestor_subset_state.boundary_indices) / max(1, self.n_u)
            if d_anc == 0:
                return ancestor_subset_state
            if d_anc <= self.hamming_threshold or len(ancestor_subset_state.boundary_indices) == 0:
                # Crossover check: if boundary is near 100% on small U, full scan avoids scatter overhead
                if self.n_u <= 250 and bnd_ratio > 0.80:
                    return self.full_scan(target_subset, is_fallback=True)
                if not (bnd_ratio > self.crossover_boundary_ratio and d_anc >= 0.75 * len(target_subset)):
                    return self.incremental_refine(ancestor_subset_state, target_subset)
                return self.full_scan(target_subset, is_fallback=True)

        # Priority 2: Derive directly from moving fish's prior state P
        if prior_state is not None:
            if prior_state.subset == target_subset:
                self.zero_scan_inherits += 1
                self.static_equivalent_rows += self.n_u
                self.static_equivalent_cells += self.n_u * len(target_subset)
                return prior_state

            p_set = set(prior_state.subset)
            q_set = set(target_subset)
            removed_cnt = len(p_set - q_set)
            added_cnt = len(q_set - p_set)
            d_h = removed_cnt + added_cnt

            # Configurable Hamming-distance fallback rule
            if d_h > self.hamming_threshold:
                return self.full_scan(target_subset, is_fallback=True)

            if removed_cnt == 0:
                bnd_ratio = len(prior_state.boundary_indices) / max(1, self.n_u)
                if self.n_u <= 250 and bnd_ratio > 0.80:
                    return self.full_scan(target_subset, is_fallback=True)
                if bnd_ratio > self.crossover_boundary_ratio and added_cnt >= 0.75 * len(target_subset):
                    return self.full_scan(target_subset, is_fallback=True)
                return self.incremental_refine(prior_state, target_subset)

            # Swap / removal within threshold: apply exactness + Phase 1 quotient crossover check
            quotient_ratio = prior_state.n_eq_classes / max(1, self.n_u)
            kept_cnt = len(p_set & q_set)
            if (
                prior_state.is_exact_equivalence_partition
                and self.n_u >= 250
                and kept_cnt > 0
                and quotient_ratio <= self.crossover_quotient_ratio
            ):
                return self.incremental_quotient_then_refine(prior_state, target_subset)
            return self.full_scan(target_subset, is_fallback=True)

        # Priority 3: Initial cold evaluation
        return self.full_scan(target_subset, is_fallback=False)

