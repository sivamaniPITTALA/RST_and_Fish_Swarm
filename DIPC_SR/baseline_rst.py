"""
baseline_rst.py
=============================================================================
Baseline Module: Classical static Rough Set Theory equivalence class (U/R)
partitioning, positive region calculation POS_R(D), dependency gamma_R(D),
and static baseline attribute reduction utilities.

Zero incremental state reuse, zero Trie, zero LRU cache: every query executes
a fresh full scan over the U x |R| data matrix.
=============================================================================
"""

from dataclasses import dataclass
from typing import Tuple, List, Optional
import time
import numpy as np

from .datasets import RSTDataset


@dataclass
class PartitionState:
    """
    Canonical Rough Set Partition State for attribute subset R.

    Maintains the compact ordering invariant:
      - Block IDs [0 .. n_consistent_classes - 1] are consistent classes (in POS_R(D)).
      - Block IDs [n_consistent_classes .. n_eq_classes - 1] are boundary classes.
    This lets Phase 2 superset refinements touch ONLY boundary_indices without
    re-indexing or scanning consistent objects.
    """
    subset: Tuple[int, ...]
    block_ids: np.ndarray            # shape (n_objects,), int32
    n_consistent_classes: int
    n_eq_classes: int
    pos_count: int
    gamma: float
    boundary_indices: np.ndarray     # shape (n_objects - pos_count,), int32
    source_op: str = "full_scan"
    is_exact_equivalence_partition: bool = True

    @property
    def nbytes(self) -> int:
        # Exact footprint of arrays + small Python tuple/object overhead (~128 B)
        return (
            int(self.block_ids.nbytes)
            + int(self.boundary_indices.nbytes)
            + len(self.subset) * 8
            + 128
        )


def canonicalize_partition(
    subset: Tuple[int, ...],
    raw_inv: np.ndarray,
    n_eq: int,
    y: np.ndarray,
    source_op: str = "full_scan",
) -> PartitionState:
    """Canonicalizes raw inverse IDs into [consistent classes | boundary classes]."""
    n_u = len(y)
    mx = np.full(n_eq, -1, dtype=np.int32)
    mn = np.full(n_eq, 2_000_000_000, dtype=np.int32)
    np.maximum.at(mx, raw_inv, y)
    np.minimum.at(mn, raw_inv, y)
    cons_mask = (mx == mn)

    cons_ids = np.flatnonzero(cons_mask)
    bnd_ids = np.flatnonzero(~cons_mask)
    n_cons = len(cons_ids)

    remap = np.empty(n_eq, dtype=np.int32)
    if n_cons > 0:
        remap[cons_ids] = np.arange(n_cons, dtype=np.int32)
    if len(bnd_ids) > 0:
        remap[bnd_ids] = n_cons + np.arange(len(bnd_ids), dtype=np.int32)

    canon_blocks = remap[raw_inv]
    bnd_obj_mask = (canon_blocks >= n_cons)
    boundary_indices = np.flatnonzero(bnd_obj_mask).astype(np.int32)
    pos_count = n_u - int(len(boundary_indices))

    return PartitionState(
        subset=subset,
        block_ids=canon_blocks,
        n_consistent_classes=n_cons,
        n_eq_classes=n_eq,
        pos_count=pos_count,
        gamma=pos_count / n_u,
        boundary_indices=boundary_indices,
        source_op=source_op,
    )


class StaticRSTEvaluator:
    """
    Classical static RST evaluator: computes equivalence classes U/IND(R)
    and positive region POS_R(D) completely from scratch on each request.
    """

    def __init__(self, dataset: RSTDataset):
        self.dataset = dataset
        self.X = dataset.X
        self.y = dataset.y
        self.n_u = dataset.n_objects
        self.n_c = dataset.n_features
        self.reset_stats()

    def reset_stats(self) -> None:
        self.full_scan_calls = 0
        self.positive_region_calls = 0
        self.total_rows_scanned = 0
        self.total_cells_scanned = 0
        self.hamming_distance_calls = 0
        self.eval_time_s = 0.0

    def compute_gamma_only(self, subset: Tuple[int, ...]) -> float:
        """Static positive region evaluation returning scalar gamma_R(D)."""
        t0 = time.perf_counter()
        self.full_scan_calls += 1
        self.positive_region_calls += 1
        m = len(subset)
        if m == 0:
            self.eval_time_s += time.perf_counter() - t0
            return 0.0
        self.total_rows_scanned += self.n_u
        self.total_cells_scanned += self.n_u * m

        sub = self.X[:, subset]
        _, inv = np.unique(sub, axis=0, return_inverse=True)
        n_eq = int(inv.max()) + 1
        mx = np.full(n_eq, -1, dtype=np.int32)
        mn = np.full(n_eq, 2_000_000_000, dtype=np.int32)
        np.maximum.at(mx, inv, self.y)
        np.minimum.at(mn, inv, self.y)
        cnt = np.bincount(inv, minlength=n_eq)
        pos = int(cnt[mx == mn].sum())
        self.eval_time_s += time.perf_counter() - t0
        return pos / self.n_u

    def evaluate_state(self, subset: Tuple[int, ...]) -> PartitionState:
        """Computes a full PartitionState statically from scratch."""
        t0 = time.perf_counter()
        self.full_scan_calls += 1
        self.positive_region_calls += 1
        m = len(subset)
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
                source_op="full_scan",
            )
            self.eval_time_s += time.perf_counter() - t0
            return state

        self.total_rows_scanned += self.n_u
        self.total_cells_scanned += self.n_u * m
        sub = self.X[:, subset]
        _, inv = np.unique(sub, axis=0, return_inverse=True)
        n_eq = int(inv.max()) + 1
        state = canonicalize_partition(subset, inv, n_eq, self.y, source_op="full_scan")
        self.eval_time_s += time.perf_counter() - t0
        return state

    def hamming_distance(self, sub1: Tuple[int, ...], sub2: Tuple[int, ...]) -> int:
        """Uncached subset symmetric difference Hamming distance |R1 ^ R2|."""
        self.hamming_distance_calls += 1
        return len(set(sub1) ^ set(sub2))


def static_quick_reduct(dataset: RSTDataset, max_steps: Optional[int] = None) -> dict:
    """
    Classical static QuickReduct forward-addition baseline using U/R and POS_R(D)
    without incremental updates or caching (for reference validation on small/medium C).
    """
    ev = StaticRSTEvaluator(dataset)
    reduct: List[int] = list(dataset.core_indices)
    target = dataset.gamma_c
    curr_gamma = ev.compute_gamma_only(tuple(sorted(reduct))) if reduct else 0.0
    remaining = [c for c in range(dataset.n_features) if c not in reduct]
    limit = max_steps or dataset.n_features

    steps = 0
    while curr_gamma < target - 1e-9 and remaining and steps < limit:
        best_attr = None
        best_gam = -1.0
        for attr in remaining:
            cand = tuple(sorted(reduct + [attr]))
            gam = ev.compute_gamma_only(cand)
            if gam > best_gam:
                best_gam = gam
                best_attr = attr
        if best_attr is None or best_gam <= curr_gamma + 1e-12:
            # Break ties by preferring first remaining attribute that increases eq classes
            best_attr = remaining[0]
            best_gam = ev.compute_gamma_only(tuple(sorted(reduct + [best_attr])))
        reduct.append(best_attr)
        remaining.remove(best_attr)
        curr_gamma = best_gam
        steps += 1

    return {
        "reduct": tuple(sorted(reduct)),
        "cardinality": len(reduct),
        "gamma": curr_gamma,
        "full_scan_calls": ev.full_scan_calls,
    }

