"""
cc_nsb_fsa.py
=============================================================================
Confidence-Calibrated, Signature-Inherited Negative-State Boundary FSA (CC-NSB-FSA)

Mathematical & Algorithmic Breakthroughs:
1. True Expected O(|B_P|) Equivalence-Class Partitioning:
   - Incremental Ancestor Signature Inheritance: stores boundary 128-bit Zobrist
     signatures (bnd_h1, bnd_h2) in NSBStateRecordV3 so superset refinement M > M_base
     XORs only delta columns (M \\ M_base), reducing per-evaluation hashing from
     O(|R| * |B_P|) to O(|Delta| * |B_P|).
   - Conflict-Free Vectorized Open-Addressed Double-Hash Peeling: replaces O(N_B log N_B)
     np.unique/argsort sorting with vectorized slot claiming and double-hash probing,
     achieving strict expected O(|B_P|) word-RAM grouping with zero sorting.
2. Theorem-Backed Impure-Boundary Bincount Refinement in Phase 1:
   - Because N_E * LCB_z(N_E, 1) = N_E^2 / (N_E + z^2) is strictly super-additive
     (pure granules lose statistical witness when split, and singletons N_E = 1
     contribute 0), only impure non-singleton objects B_imp need re-partitioning
     in Phase 1 via 1D C-level np.bincount(cur_gid * V_max * K + x_j * K + y).
3. Resolving the Singleton Equivalence Paradox & Zero-Core Instability:
   - Wilson Lower-Bound Granular Dependency (gamma_W) guarantees 0 weight on
     singletons, discovers certified anchor R_W, weights elite consensus by
     w_k = (gamma_W(X_k) + eps) / |X_k|^2, and triggers adaptive halting when
     exact Pawlak completion collapses statistical support (over-shattering guard).
=============================================================================
"""

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


def mask_to_indices(mask: int) -> List[int]:
    """Extracts 0-indexed set bits from an arbitrary-precision integer bitmask in O(|R|)."""
    indices: List[int] = []
    m = int(mask)
    while m > 0:
        lb = m & -m
        indices.append(lb.bit_length() - 1)
        m ^= lb
    return indices


def indices_to_mask(indices: List[int]) -> int:
    """Converts feature index list into an arbitrary-precision integer bitmask."""
    m = 0
    for idx in indices:
        m |= (1 << int(idx))
    return m


def _next_pow2(x: int) -> int:
    p = 8
    while p < x:
        p <<= 1
    return p


@dataclass
class NSBStateRecordV3:
    pos_mask: int
    neg_mask: int
    pos_count: int
    boundary: np.ndarray   # shape (N_B,), int32 object indices in B_P
    bnd_h1: np.ndarray     # shape (N_B,), uint64 inherited Zobrist signature 1 on B_P
    bnd_h2: np.ndarray     # shape (N_B,), uint64 inherited Zobrist signature 2 on B_P


class BoundedAncestorMemoryV3:
    """Bounded LRU hash memory storing boundary objects AND their 128-bit signatures."""

    def __init__(self, capacity: int = 2048, max_ancestor_scan: int = 128):
        self.capacity = capacity
        self.max_ancestor_scan = max_ancestor_scan
        self.cache: OrderedDict[int, NSBStateRecordV3] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.boundary_refinements = 0
        self.ancestor_xor_ops = 0

    def get_exact(self, pos_mask: int) -> Optional[NSBStateRecordV3]:
        m = int(pos_mask)
        rec = self.cache.get(m)
        if rec is not None:
            self.hits += 1
            self.cache.move_to_end(m)
            return rec
        self.misses += 1
        return None

    def find_nearest_ancestor(self, pos_mask: int, max_hamming: int = 8) -> Optional[NSBStateRecordV3]:
        """Finds strict subset ancestor M_base < target_m minimizing Hamming distance."""
        best_rec: Optional[NSBStateRecordV3] = None
        min_dist = max_hamming + 1
        target_m = int(pos_mask)
        checked = 0
        for mask, rec in reversed(self.cache.items()):
            checked += 1
            if checked > self.max_ancestor_scan:
                break
            if mask != target_m and (mask & target_m) == mask:
                self.ancestor_xor_ops += 1
                dist = (target_m ^ mask).bit_count()
                if dist < min_dist:
                    min_dist = dist
                    best_rec = rec
                    if dist == 1:
                        break
        return best_rec

    def put(self, record: NSBStateRecordV3) -> None:
        m = int(record.pos_mask)
        if m in self.cache:
            self.cache.move_to_end(m)
            self.cache[m] = record
            return
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        self.cache[m] = record


class ConfidenceNSBEvaluator:
    """
    O(|B_P|) Incremental Zobrist-Inherited Rough Set Evaluator using conflict-free
    vectorized double-hash bucket peeling (zero O(N log N) sorting).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, core_indices: Tuple[int, ...] = (), wilson_z: float = 1.28):
        self.X = np.ascontiguousarray(X, dtype=np.int32)
        self.X_T = np.ascontiguousarray(self.X.T)
        _, y_norm = np.unique(y, return_inverse=True)
        self.y = np.ascontiguousarray(y_norm, dtype=np.int32)
        self.n_samples, self.n_features = self.X.shape
        self.n_classes = int(self.y.max()) + 1 if self.n_samples > 0 else 1
        self.pi_vec = np.bincount(self.y, minlength=self.n_classes).astype(np.float64) / max(1, self.n_samples)
        self.wilson_z = float(wilson_z)
        self.max_val = int(self.X.max()) + 1 if self.X.size > 0 else 1

        self.core_indices = tuple(sorted(int(c) for c in core_indices))
        self.core_mask = indices_to_mask(list(self.core_indices))
        self.full_mask = (1 << self.n_features) - 1
        self.memory = BoundedAncestorMemoryV3(capacity=2048, max_ancestor_scan=128)

        # Implementation-invariant complexity & telemetry counters
        self.row_inspections = 0
        self.xor_ops = 0
        self.eq_comparisons = 0
        self.hash_peel_rounds = 0
        self.scratch_calls = 0

        rng1 = np.random.default_rng(12345)
        rng2 = np.random.default_rng(67890)
        self.zobrist1 = rng1.integers(1, (1 << 63) - 1, size=(self.n_features, self.max_val), dtype=np.uint64)
        self.zobrist2 = rng2.integers(1, (1 << 63) - 1, size=(self.n_features, self.max_val), dtype=np.uint64)

        if self.n_features * self.n_samples <= 4_000_000:
            col_idx = np.arange(self.n_features, dtype=np.int32)[:, None]
            self.H1 = np.ascontiguousarray(self.zobrist1[col_idx, self.X_T])
            self.H2 = np.ascontiguousarray(self.zobrist2[col_idx, self.X_T])
            self._precomputed_H = True
        else:
            self.H1 = None
            self.H2 = None
            self._precomputed_H = False

        self._buf_cap = _next_pow2(max(16, int(self.n_samples * 2.5) + 4))
        self._owner_idx = np.empty(self._buf_cap, dtype=np.int32)
        self._owner_h1 = np.empty(self._buf_cap, dtype=np.uint64)
        self._owner_h2 = np.empty(self._buf_cap, dtype=np.uint64)
        self._slot_gid = np.full(self._buf_cap, -1, dtype=np.int32)

        all_objs = np.arange(self.n_samples, dtype=np.int32)
        zero_h = np.zeros(self.n_samples, dtype=np.uint64)
        self.memory.put(NSBStateRecordV3(0, self.full_mask, 0, all_objs, zero_h, zero_h.copy()))

        if self.core_indices:
            h1_c, h2_c = self._xor_delta(all_objs, zero_h, zero_h, list(self.core_indices))
            pos_c, bnd_c, bh1_c, bh2_c = self._partition_hashes_peel(all_objs, h1_c, h2_c)
            neg_c = (~self.core_mask) & self.full_mask
            self.memory.put(NSBStateRecordV3(self.core_mask, neg_c, pos_c, bnd_c, bh1_c, bh2_c))

        all_cols = list(range(self.n_features))
        h1_all, h2_all = self._xor_delta(all_objs, zero_h, zero_h, all_cols)
        pos_all, _, _, _ = self._partition_hashes_peel(all_objs, h1_all, h2_all)
        self.target_pos_count = int(pos_all)
        self.gamma_c = self.target_pos_count / max(1, self.n_samples)

    def _xor_delta(
        self,
        subset_objects: np.ndarray,
        base_h1: np.ndarray,
        base_h2: np.ndarray,
        delta_cols: List[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        h1 = base_h1.copy()
        h2 = base_h2.copy()
        n_sub = len(subset_objects)
        if n_sub == 0 or not delta_cols:
            return h1, h2
        self.xor_ops += n_sub * len(delta_cols) * 2
        if self._precomputed_H:
            for c in delta_cols:
                h1 ^= self.H1[c, subset_objects]
                h2 ^= self.H2[c, subset_objects]
        else:
            for c in delta_cols:
                vals = self.X_T[c, subset_objects]
                h1 ^= self.zobrist1[c, vals]
                h2 ^= self.zobrist2[c, vals]
        return h1, h2

    def _group_peel(self, h1: np.ndarray, h2: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Conflict-free vectorized open-addressed double-hash grouping in expected O(n).
        Zero np.unique / argsort calls.
        """
        n = len(h1)
        m = _next_pow2(max(16, int(n * 2.5) + 4))
        if m > self._buf_cap:
            self._buf_cap = m
            self._owner_idx = np.empty(m, dtype=np.int32)
            self._owner_h1 = np.empty(m, dtype=np.uint64)
            self._owner_h2 = np.empty(m, dtype=np.uint64)
            self._slot_gid = np.full(m, -1, dtype=np.int32)

        mask_u64 = np.uint64(m - 1)
        mask_i64 = m - 1

        owner_idx = self._owner_idx
        owner_h1 = self._owner_h1
        owner_h2 = self._owner_h2
        slot_gid = self._slot_gid

        inv = np.empty(n, dtype=np.int32)
        active = np.arange(n, dtype=np.int32)
        act_slot = (h1 & mask_u64).astype(np.int64)
        occupied_chunks: List[np.ndarray] = []
        n_groups = 0

        while len(active) > 0:
            self.hash_peel_rounds += 1
            unclaimed = slot_gid[act_slot] < 0
            if np.any(unclaimed):
                ua = active[unclaimed]
                us = act_slot[unclaimed]
                owner_idx[us] = ua
                won = owner_idx[us] == ua
                win_u = ua[won]
                win_s = us[won]
                k_new = len(win_s)
                owner_h1[win_s] = h1[win_u]
                owner_h2[win_s] = h2[win_u]
                slot_gid[win_s] = np.arange(n_groups, n_groups + k_new, dtype=np.int32)
                n_groups += k_new
                occupied_chunks.append(win_s)

            match = (h1[active] == owner_h1[act_slot]) & (h2[active] == owner_h2[act_slot])
            if np.any(match):
                inv[active[match]] = slot_gid[act_slot[match]]

            rem = ~match
            if not np.any(rem):
                break
            active = active[rem]
            stride = ((h2[active] | np.uint64(1)) & mask_u64).astype(np.int64)
            act_slot = (act_slot[rem] + stride) & mask_i64

        for ch in occupied_chunks:
            slot_gid[ch] = -1

        return inv, n_groups

    def _partition_hashes_peel(
        self, subset_objects: np.ndarray, h1: np.ndarray, h2: np.ndarray
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        n_sub = len(subset_objects)
        if n_sub == 0:
            empty_i = np.empty(0, dtype=np.int32)
            empty_u = np.empty(0, dtype=np.uint64)
            return 0, empty_i, empty_u, empty_u

        self.row_inspections += n_sub
        self.eq_comparisons += 1

        inv, num_eq = self._group_peel(h1, h2)
        sub_y = self.y[subset_objects]

        max_dec = np.full(num_eq, -1, dtype=np.int32)
        min_dec = np.full(num_eq, 2_000_000_000, dtype=np.int32)
        np.maximum.at(max_dec, inv, sub_y)
        np.minimum.at(min_dec, inv, sub_y)

        consistent_objs = (max_dec == min_dec)[inv]
        pos_count = int(np.sum(consistent_objs))
        bnd_mask = ~consistent_objs
        return pos_count, subset_objects[bnd_mask], h1[bnd_mask], h2[bnd_mask]

    def eval_mask(self, pos_mask: int) -> Tuple[int, float]:
        """Evaluates exact Pawlak dependency using signature-inherited boundary refinement."""
        m = int(pos_mask)
        cached = self.memory.get_exact(m)
        if cached is not None:
            return cached.pos_count, cached.pos_count / max(1, self.n_samples)

        if m == 0:
            return 0, 0.0

        neg_mask = (~m) & self.full_mask
        ancestor = self.memory.find_nearest_ancestor(m, max_hamming=8)
        if ancestor is not None:
            if len(ancestor.boundary) == 0:
                rec = NSBStateRecordV3(m, neg_mask, ancestor.pos_count, ancestor.boundary, ancestor.bnd_h1, ancestor.bnd_h2)
                self.memory.put(rec)
                return ancestor.pos_count, ancestor.pos_count / max(1, self.n_samples)
            self.memory.boundary_refinements += 1
            delta_cols = mask_to_indices(m ^ ancestor.pos_mask)
            h1_new, h2_new = self._xor_delta(ancestor.boundary, ancestor.bnd_h1, ancestor.bnd_h2, delta_cols)
            add_pos, new_bnd, new_h1, new_h2 = self._partition_hashes_peel(ancestor.boundary, h1_new, h2_new)
            new_pos = ancestor.pos_count + add_pos
            self.memory.put(NSBStateRecordV3(m, neg_mask, new_pos, new_bnd, new_h1, new_h2))
            return new_pos, new_pos / max(1, self.n_samples)

        self.scratch_calls += 1
        all_objs = np.arange(self.n_samples, dtype=np.int32)
        cols = mask_to_indices(m)
        zero_h = np.zeros(self.n_samples, dtype=np.uint64)
        h1_full, h2_full = self._xor_delta(all_objs, zero_h, zero_h, cols)
        pos_cnt, boundary, bh1, bh2 = self._partition_hashes_peel(all_objs, h1_full, h2_full)
        self.memory.put(NSBStateRecordV3(m, neg_mask, pos_cnt, boundary, bh1, bh2))
        return pos_cnt, pos_cnt / max(1, self.n_samples)

    def _wilson_metrics_from_counts(self, cls_counts: np.ndarray) -> Tuple[float, float, float]:
        cnt = cls_counts.sum(axis=1).astype(np.float64)
        valid = cnt > 0
        if not np.any(valid):
            return 0.0, 0.0, 0.0
        cc = cls_counts[valid]
        cnt = cnt[valid]
        maj_cls = cc.argmax(axis=1)
        maj = cc[np.arange(len(cnt)), maj_cls].astype(np.float64)

        p = maj / cnt
        z = self.wilson_z
        z2 = z * z
        lcb = (p + z2 / (2.0 * cnt) - z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * cnt)) / cnt)) / (1.0 + z2 / cnt)
        null_p = np.maximum(self.pi_vec[maj_cls], 1.0 / self.n_classes)
        lift = np.where((cnt >= 2.0) & (lcb > null_p), (lcb - null_p) / np.maximum(1.0 - null_p, 1e-6), 0.0)

        w_sum = float(np.sum(cnt * lift))
        pure = (maj == cnt)
        pos_sum = float(np.sum(cnt[pure]))
        sing_sum = float(np.sum(cnt[pure & (cnt == 1.0)]))
        return w_sum, pos_sum, sing_sum

    def eval_wilson_from_hashes(self, h1: np.ndarray, h2: np.ndarray) -> Tuple[float, float, float]:
        n = len(h1)
        if n == 0:
            return 0.0, 0.0, 0.0
        self.row_inspections += n
        self.eq_comparisons += 1
        inv, num_eq = self._group_peel(h1, h2)
        cls_counts = np.zeros((num_eq, self.n_classes), dtype=np.int32)
        np.add.at(cls_counts, (inv, self.y), 1)
        w_sum, pos_sum, sing_sum = self._wilson_metrics_from_counts(cls_counts)
        return w_sum / n, pos_sum / n, sing_sum / n

    def eval_wilson_mask(self, pos_mask: int) -> Tuple[float, float, float]:
        cols = mask_to_indices(int(pos_mask))
        if not cols:
            return 0.0, 0.0, 0.0
        all_objs = np.arange(self.n_samples, dtype=np.int32)
        zero_h = np.zeros(self.n_samples, dtype=np.uint64)
        h1, h2 = self._xor_delta(all_objs, zero_h, zero_h, cols)
        return self.eval_wilson_from_hashes(h1, h2)

    def eval_wilson_impure_bincount(
        self,
        imp_objs: np.ndarray,
        imp_gid: np.ndarray,
        n_imp_groups: int,
        cand_col: int,
        locked_pure_wilson: float,
    ) -> float:
        """
        O(|B_imp|) C-level np.bincount evaluation of candidate feature `cand_col` on top
        of impure non-singleton equivalence groups (`n_E >= 2` and impure).
        """
        n_imp = len(imp_objs)
        if n_imp == 0 or n_imp_groups == 0:
            return locked_pure_wilson / max(1, self.n_samples)
        self.row_inspections += n_imp
        V = self.max_val
        K = self.n_classes
        flat_key = (imp_gid * V + self.X_T[cand_col, imp_objs]) * K + self.y[imp_objs]
        bc = np.bincount(flat_key, minlength=n_imp_groups * V * K).reshape(n_imp_groups * V, K)
        # Keep only non-empty buckets
        cnt = bc.sum(axis=1)
        nz = cnt > 0
        w_imp, _, _ = self._wilson_metrics_from_counts(bc[nz])
        return (locked_pure_wilson + w_imp) / max(1, self.n_samples)

    def eval_wilson_impure_batch(
        self,
        imp_objs: np.ndarray,
        imp_gid: np.ndarray,
        n_imp_groups: int,
        cand_cols: np.ndarray,
        locked_pure_wilson: float,
    ) -> np.ndarray:
        """
        Batched O(P * |B_imp|) C-level evaluation of P candidate features on B_imp
        in chunks via a single vectorized np.bincount per chunk.
        """
        P = len(cand_cols)
        if P == 0:
            return np.empty(0, dtype=np.float64)
        n_imp = len(imp_objs)
        if n_imp == 0 or n_imp_groups == 0:
            return np.full(P, locked_pure_wilson / max(1, self.n_samples), dtype=np.float64)

        V = self.max_val
        K = self.n_classes
        G = n_imp_groups
        y_imp = self.y[imp_objs]
        base_g = imp_gid * V
        z = self.wilson_z
        z2 = z * z
        denom_scale = max(1, self.n_samples)
        out = np.empty(P, dtype=np.float64)

        # Keep flattened bincount array bounded in L2/L3 cache (<= ~2M entries)
        stride = max(1, G * V * K)
        chunk_w = max(1, min(64, 1_500_000 // stride))
        for s in range(0, P, chunk_w):
            e = min(P, s + chunk_w)
            W = e - s
            self.row_inspections += W * n_imp
            X_blk = self.X_T[cand_cols[s:e]][:, imp_objs]  # (W, n_imp)
            offsets = (np.arange(W, dtype=np.int64) * stride)[:, None]
            flat_key = offsets + ((base_g[None, :] + X_blk) * K + y_imp[None, :])
            bc = np.bincount(flat_key.ravel(), minlength=W * stride).reshape(W * G * V, K)
            cnt = bc.sum(axis=1)
            nz = cnt >= 2
            if not np.any(nz):
                out[s:e] = locked_pure_wilson / denom_scale
                continue
            cc_nz = bc[nz]
            cnt_nz = cnt[nz].astype(np.float64)
            maj_cls = cc_nz.argmax(axis=1)
            maj_nz = cc_nz[np.arange(len(cnt_nz)), maj_cls].astype(np.float64)
            p = maj_nz / cnt_nz
            lcb = (p + z2 / (2.0 * cnt_nz) - z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * cnt_nz)) / cnt_nz)) / (1.0 + z2 / cnt_nz)
            null_p = np.maximum(self.pi_vec[maj_cls], 1.0 / K)
            lift = np.where(lcb > null_p, (lcb - null_p) / np.maximum(1.0 - null_p, 1e-6), 0.0)
            # Scatter-sum weighted lift back per candidate feature in [0, W)
            nz_cand = np.flatnonzero(nz) // (G * V)
            w_cand = np.bincount(nz_cand, weights=cnt_nz * lift, minlength=W)
            out[s:e] = (locked_pure_wilson + w_cand) / denom_scale
        return out

    def probe_pairwise_xor(self, max_cands: int = 256) -> Tuple[List[int], float]:
        """
        Second-order Walsh-Hadamard interaction probe invoked ONLY on exact
        zero-marginal plateaus (when 1-D Wilson scores vanish everywhere).
        Detects 2-way XOR interactions in O(N * P^2) BLAS matmul.
        """
        D = self.n_features
        if D < 2 or self.n_samples < 8:
            return [], 0.0
        P = min(D, max_cands)
        # Prefer features with highest Shannon / marginal balance
        cols = np.arange(D, dtype=np.int32)
        if D > P:
            variances = self.X.var(axis=0)
            cols = np.argsort(variances)[-P:].astype(np.int32)

        # Evaluate binary / binarized parity interactions via one BLAS matrix product
        Xp = self.X[:, cols].astype(np.float64)
        mu = Xp.mean(axis=0, keepdims=True)
        Z = np.where(Xp > mu, 1.0, -1.0)
        best_pair: List[int] = []
        best_gw = 0.0
        top_pairs: List[Tuple[int, int]] = []
        for cls in range(self.n_classes):
            yc = np.where(self.y == cls, 1.0, -1.0)
            # Normalize for class imbalance: center yc
            yc = yc - yc.mean()
            M = np.abs(Z.T @ (Z * yc[:, None]))
            np.fill_diagonal(M, -1.0)
            idx = int(np.argmax(M))
            i_loc, j_loc = divmod(idx, P)
            if i_loc != j_loc:
                top_pairs.append((int(cols[i_loc]), int(cols[j_loc])))

        for a, b in top_pairs:
            gw, _, _ = self.eval_wilson_mask((1 << a) | (1 << b))
            if gw > best_gw and gw >= 0.05:
                best_gw = gw
                best_pair = sorted([a, b])
        return best_pair, best_gw

    def vectorized_1d_wilson_scores(self) -> np.ndarray:
        """Computes exact 1-D Wilson dependency across ALL D features in one vectorized pass."""
        D = self.n_features
        K = self.n_classes
        max_v = self.max_val
        scores = np.zeros(D, dtype=np.float64)
        z = self.wilson_z
        z2 = z * z
        chunk = min(D, 2000)
        for s in range(0, D, chunk):
            e = min(D, s + chunk)
            w = e - s
            Xc = self.X[:, s:e]
            cls_counts = np.zeros((w, max_v, K), dtype=np.float64)
            for v in range(max_v):
                mask_v = (Xc == v)
                for c in range(K):
                    cls_counts[:, v, c] = mask_v[self.y == c].sum(axis=0)
            cnt = cls_counts.sum(axis=2)
            maj_cls = cls_counts.argmax(axis=2)
            maj = np.take_along_axis(cls_counts, maj_cls[:, :, None], axis=2).squeeze(2)
            safe_cnt = np.maximum(cnt, 1.0)
            p = maj / safe_cnt
            lcb = (p + z2 / (2.0 * safe_cnt) - z * np.sqrt((p * (1.0 - p) + z2 / (4.0 * safe_cnt)) / safe_cnt)) / (1.0 + z2 / safe_cnt)
            null_p = np.maximum(self.pi_vec[maj_cls], 1.0 / K)
            lift = np.where((cnt >= 2.0) & (lcb > null_p), (lcb - null_p) / np.maximum(1.0 - null_p, 1e-6), 0.0)
            scores[s:e] = np.sum(cnt * lift, axis=1) / max(1, self.n_samples)
        return scores


class ConfidenceNSBFSA:
    """
    CC-NSB-FSA: Confidence-Calibrated & Signature-Inherited Negative-State Boundary FSA.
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
        wilson_z: float = 1.28,
        max_anchor_steps: int = 16,
        anchor_screen_cap: int = 512,
        use_wilson_anchor: bool = True,
        use_wilson_voting: bool = True,
        use_impure_bincount: bool = True,
        seed: int = 42,
    ):
        self.evaluator = ConfidenceNSBEvaluator(X, y, core_indices, wilson_z=wilson_z)
        self.core_indices = self.evaluator.core_indices
        self.core_mask = self.evaluator.core_mask
        self.n_features = self.evaluator.n_features
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.visual_step = visual_step
        self.crowd_factor = crowd_factor
        self.max_anchor_steps = max_anchor_steps
        self.anchor_screen_cap = anchor_screen_cap
        self.use_wilson_anchor = use_wilson_anchor
        self.use_wilson_voting = use_wilson_voting
        self.use_impure_bincount = use_impure_bincount
        self.rng = np.random.default_rng(seed)
        self.swarm_xor_ops = 0

    def _sample_unselected(self, cur_mask: int, pool: List[int], n_pool: int) -> Optional[int]:
        if cur_mask.bit_count() >= self.n_features or n_pool == 0:
            return None
        for _ in range(32):
            f = pool[int(self.rng.integers(0, n_pool))]
            if not (cur_mask & (1 << f)):
                return f
        avail = [f for f in pool if not (cur_mask & (1 << f))]
        return int(self.rng.choice(avail)) if avail else None

    def _discover_wilson_anchor(self, scores_1d: np.ndarray) -> Tuple[List[int], float]:
        """
        Discovers non-singleton Wilson-certified anchor R_W using theorem-backed
        impure-boundary np.bincount refinement (O(|B_imp|) per candidate).
        """
        ev = self.evaluator
        D = self.n_features
        rw = list(self.core_indices)
        all_objs = np.arange(ev.n_samples, dtype=np.int32)
        zero_h = np.zeros(ev.n_samples, dtype=np.uint64)

        if rw:
            h1_c, h2_c = ev._xor_delta(all_objs, zero_h, zero_h, rw)
            inv, n_eq = ev._group_peel(h1_c, h2_c)
        else:
            h1_c, h2_c = zero_h.copy(), zero_h.copy()
            inv = np.zeros(ev.n_samples, dtype=np.int32)
            n_eq = 1

        # Finite-sample multiple-testing guard: under HDLSS (D > 2N), searching
        # hundreds of noise columns on tiny residual B_imp induces spurious splits;
        # cap pool to max(64, N // 3), whereas when D <= 2N allow full anchor_screen_cap.
        eff_cap = self.anchor_screen_cap if (D <= 2 * ev.n_samples) else min(self.anchor_screen_cap, max(64, ev.n_samples // 3))
        if D <= eff_cap:
            cand_pool = list(range(D))
        else:
            cand_pool = np.argsort(scores_1d)[::-1][:eff_cap].tolist()

        rw_set = set(rw)
        best_w = 0.0

        for step in range(min(self.max_anchor_steps, len(cand_pool))):
            # Compute current block class counts -> isolate impure non-singleton boundary B_imp
            cls_counts = np.zeros((n_eq, ev.n_classes), dtype=np.int32)
            np.add.at(cls_counts, (inv, ev.y), 1)
            cnt = cls_counts.sum(axis=1)
            maj = cls_counts.max(axis=1)
            pure_blk = (maj == cnt)
            impure_blk = (~pure_blk) & (cnt >= 2)

            # Locked Wilson sum from pure non-singleton blocks (never increases on split!)
            w_pure_locked, _, _ = ev._wilson_metrics_from_counts(cls_counts[pure_blk])
            if step == 0 and rw:
                w_imp_cur, _, _ = ev._wilson_metrics_from_counts(cls_counts[impure_blk])
                best_w = (w_pure_locked + w_imp_cur) / max(1, ev.n_samples)

            if not np.any(impure_blk):
                break

            # Remap impure blocks densely to 0 .. n_imp_groups - 1
            imp_map = np.full(n_eq, -1, dtype=np.int32)
            imp_blk_ids = np.flatnonzero(impure_blk)
            imp_map[imp_blk_ids] = np.arange(len(imp_blk_ids), dtype=np.int32)
            n_imp_groups = len(imp_blk_ids)

            obj_imp_gid = imp_map[inv]
            imp_mask = obj_imp_gid >= 0
            imp_objs = all_objs[imp_mask]
            imp_gid = obj_imp_gid[imp_mask]

            best_j = None
            best_sc = best_w + 1e-4

            if step == 0 and not rw:
                j0 = int(np.argmax(scores_1d))
                s0 = float(scores_1d[j0])
                pair, gw_pair = ([], 0.0)
                if s0 < 0.05:
                    pair, gw_pair = ev.probe_pairwise_xor(max_cands=256)
                if pair and gw_pair > max(best_sc, s0 * 1.5):
                    rw.extend(pair)
                    rw_set.update(pair)
                    best_w = gw_pair
                    h1_c, h2_c = ev._xor_delta(all_objs, h1_c, h2_c, pair)
                    inv, n_eq = ev._group_peel(h1_c, h2_c)
                    continue
                if s0 > best_sc:
                    best_j, best_sc = j0, s0
            else:
                rem_cands = np.array([j for j in cand_pool if j not in rw_set], dtype=np.int32)
                if len(rem_cands) > 0:
                    if self.use_impure_bincount:
                        gws = ev.eval_wilson_impure_batch(imp_objs, imp_gid, n_imp_groups, rem_cands, w_pure_locked)
                        top_loc = int(np.argmax(gws))
                        if float(gws[top_loc]) > best_sc:
                            best_sc = float(gws[top_loc])
                            best_j = int(rem_cands[top_loc])
                    else:
                        for j in rem_cands.tolist():
                            hj1, hj2 = ev._xor_delta(all_objs, h1_c, h2_c, [j])
                            gw, _, _ = ev.eval_wilson_from_hashes(hj1, hj2)
                            if gw > best_sc:
                                best_sc = gw
                                best_j = j

            if best_j is None:
                break

            rw.append(best_j)
            rw_set.add(best_j)
            best_w = best_sc
            h1_c, h2_c = ev._xor_delta(all_objs, h1_c, h2_c, [best_j])
            inv, n_eq = ev._group_peel(h1_c, h2_c)

        return sorted(rw), best_w

    def run(self) -> Dict[str, object]:
        t0 = time.perf_counter()
        ev = self.evaluator
        target_gamma = ev.gamma_c
        target_pos = ev.target_pos_count

        if self.core_mask != 0:
            pos_c, gam_c = ev.eval_mask(self.core_mask)
            if pos_c == target_pos or np.isclose(gam_c, target_gamma, atol=1e-5):
                return self._finalize(list(self.core_indices), list(self.core_indices), {self.core_mask}, target_gamma, t0)

        scores_1d = ev.vectorized_1d_wilson_scores() if (self.use_wilson_anchor or self.n_features > 600) else None

        # Phase 1: Wilson Lower-Bound Non-Singleton Anchor Discovery
        if self.use_wilson_anchor:
            rw_list, _ = self._discover_wilson_anchor(scores_1d)
        else:
            rw_list = list(self.core_indices)

        rw_mask = indices_to_mask(rw_list)
        rw_set = set(rw_list)
        non_core = [c for c in range(self.n_features) if not (self.core_mask & (1 << c))]
        n_non_core = len(non_core)

        if self.n_features > 600:
            top_cands = [int(i) for i in np.argsort(scores_1d)[::-1][:300] if not (self.core_mask & (1 << int(i)))]
            forage_pool = top_cands if top_cands else non_core
        else:
            forage_pool = non_core
        n_forage = len(forage_pool)

        # Phase 2: Signature-Inherited Negative-State Boundary Swarm Search
        swarm_masks: List[int] = []
        swarm_pos: List[int] = []
        swarm_gam: List[float] = []
        elite_masks: Set[int] = set()

        init_k = max(1, min(n_forage, 2))
        for idx in range(self.pop_size):
            if rw_mask != 0 and idx < max(1, self.pop_size // 2):
                add_feats = [int(c) for c in self.rng.choice(forage_pool, size=min(init_k, n_forage), replace=False)]
                m = rw_mask | indices_to_mask(add_feats)
            else:
                chosen = [int(c) for c in self.rng.choice(forage_pool, size=init_k, replace=False)]
                m = self.core_mask | indices_to_mask(chosen)
            p_cnt, gam = ev.eval_mask(m)
            swarm_masks.append(m)
            swarm_pos.append(p_cnt)
            swarm_gam.append(gam)
            if p_cnt == target_pos or np.isclose(gam, target_gamma, atol=1e-5):
                elite_masks.add(m)

        if rw_mask != 0:
            p_rw, g_rw = ev.eval_mask(rw_mask)
            if p_rw == target_pos or np.isclose(g_rw, target_gamma, atol=1e-5):
                elite_masks.add(rw_mask)

        for _ in range(self.max_iter):
            next_masks, next_pos, next_gam = [], [], []
            for i in range(self.pop_size):
                cur_m, cur_p, cur_g = swarm_masks[i], swarm_pos[i], swarm_gam[i]
                self.swarm_xor_ops += self.pop_size - 1
                nbr_idx = [
                    j for j in range(self.pop_size)
                    if i != j and (cur_m ^ swarm_masks[j]).bit_count() <= self.visual_step
                ]
                nf = len(nbr_idx)
                moved = False

                if nf > 1:
                    union_m = 0
                    for j in nbr_idx:
                        union_m |= swarm_masks[j]
                    union_m &= ~self.core_mask
                    cen_m = self.core_mask
                    thr = nf / 2.0
                    for feat in mask_to_indices(union_m):
                        if sum(1 for j in nbr_idx if (swarm_masks[j] & (1 << feat))) > thr:
                            cen_m |= (1 << feat)
                    if cen_m != cur_m:
                        _, cen_g = ev.eval_mask(cen_m)
                        if self.crowd_factor * (nf / self.pop_size) * cur_g < cen_g:
                            diff_f = mask_to_indices((cur_m ^ cen_m) & ~self.core_mask)
                            if diff_f:
                                new_m = cur_m ^ (1 << int(self.rng.choice(diff_f)))
                                np_cnt, ng = ev.eval_mask(new_m)
                                next_masks.append(new_m); next_pos.append(np_cnt); next_gam.append(ng)
                                moved = True
                                if np_cnt == target_pos:
                                    elite_masks.add(new_m)

                if not moved and nf > 0:
                    best_j = max(nbr_idx, key=lambda j: swarm_gam[j])
                    bn_m, bn_g = swarm_masks[best_j], swarm_gam[best_j]
                    if bn_g > cur_g and self.crowd_factor * (nf / self.pop_size) * cur_g < bn_g:
                        diff_f = mask_to_indices((cur_m ^ bn_m) & ~self.core_mask)
                        if diff_f:
                            new_m = cur_m ^ (1 << int(self.rng.choice(diff_f)))
                            np_cnt, ng = ev.eval_mask(new_m)
                            next_masks.append(new_m); next_pos.append(np_cnt); next_gam.append(ng)
                            moved = True
                            if np_cnt == target_pos:
                                elite_masks.add(new_m)

                if not moved:
                    if cur_p < target_pos:
                        add_f = self._sample_unselected(cur_m, forage_pool, n_forage)
                        if add_f is not None:
                            tr_m = cur_m | (1 << add_f)
                            tp, tg = ev.eval_mask(tr_m)
                            if tg >= cur_g or self.rng.random() < 0.25:
                                next_masks.append(tr_m); next_pos.append(tp); next_gam.append(tg)
                                moved = True
                                if tp == target_pos:
                                    elite_masks.add(tr_m)
                    if not moved:
                        tog_f = forage_pool[int(self.rng.integers(0, n_forage))]
                        tr_m = cur_m ^ (1 << tog_f)
                        tp, tg = ev.eval_mask(tr_m)
                        if tg >= cur_g or self.rng.random() < 0.15:
                            next_masks.append(tr_m); next_pos.append(tp); next_gam.append(tg)
                            if tp == target_pos:
                                elite_masks.add(tr_m)
                        else:
                            next_masks.append(cur_m); next_pos.append(cur_p); next_gam.append(cur_g)

            swarm_masks, swarm_pos, swarm_gam = next_masks, next_pos, next_gam
            if len(elite_masks) >= 5:
                break

        if not elite_masks:
            sorted_sw = sorted(zip(swarm_masks, swarm_gam), key=lambda x: x[1], reverse=True)
            elite_pool = [m for m, _ in sorted_sw[:max(3, self.pop_size // 3)]]
        else:
            elite_pool = list(elite_masks)

        vote_w: Dict[int, float] = {}
        tot_w = 0.0
        for m in elite_pool:
            feats = mask_to_indices(m)
            if self.use_wilson_voting:
                gw_k, _, _ = ev.eval_wilson_mask(m)
                w = (gw_k + 0.05) / (max(1, len(feats)) ** 2)
            else:
                w = 1.0 / (max(1, len(feats)) ** 2)
            tot_w += w
            for f in feats:
                vote_w[f] = vote_w.get(f, 0.0) + w

        maj_thr = tot_w / 2.0
        consensus: Set[int] = set(self.core_indices) | set(rw_list)
        for f, w in vote_w.items():
            if w >= maj_thr:
                consensus.add(f)

        cons_pos, cons_gam = ev.eval_mask(indices_to_mask(list(consensus)))

        if cons_pos < target_pos:
            ranked_rem = sorted([f for f in vote_w if f not in consensus], key=lambda f: vote_w[f], reverse=True)
            for f in ranked_rem:
                consensus.add(f)
                cons_pos, cons_gam = ev.eval_mask(indices_to_mask(list(consensus)))
                if cons_pos == target_pos or np.isclose(cons_gam, target_gamma, atol=1e-5):
                    break

        if cons_pos < target_pos:
            rem_pool = [f for f in forage_pool if f not in consensus]
            while cons_pos < target_pos and rem_pool:
                cur_rec = ev.memory.get_exact(indices_to_mask(list(consensus)))
                if cur_rec is not None and len(cur_rec.boundary) > 0:
                    bnd_objs = cur_rec.boundary
                    bnd_gid, n_beq = ev._group_peel(cur_rec.bnd_h1, cur_rec.bnd_h2)
                    bnd_y = ev.y[bnd_objs]
                    V, K = ev.max_val, ev.n_classes
                    best_f, best_key = None, (-1, -1, -1.0)
                    for f in rem_pool[:96]:
                        ev.row_inspections += len(bnd_objs)
                        fk = (bnd_gid * V + ev.X_T[f, bnd_objs]) * K + bnd_y
                        bc = np.bincount(fk, minlength=n_beq * V * K).reshape(n_beq * V, K)
                        cnt_f = bc.sum(axis=1)
                        maj_f = bc.max(axis=1)
                        pure_mask = (cnt_f > 0) & (maj_f == cnt_f)
                        non_sing_add = int(cnt_f[pure_mask & (cnt_f >= 2)].sum())
                        add_p = int(cnt_f[pure_mask].sum())
                        sc1d = float(scores_1d[f]) if scores_1d is not None else 0.0
                        key = (non_sing_add, add_p, sc1d)
                        if add_p > 0 and key > best_key:
                            best_key, best_f = key, f
                    if best_f is None:
                        best_f = rem_pool[0]
                    consensus.add(best_f)
                    rem_pool.remove(best_f)
                    cons_pos, cons_gam = ev.eval_mask(indices_to_mask(list(consensus)))
                else:
                    break

        while cons_pos < target_pos and len(consensus) < self.n_features:
            add_f = self._sample_unselected(indices_to_mask(list(consensus)), non_core, n_non_core)
            if add_f is None:
                break
            consensus.add(add_f)
            cons_pos, cons_gam = ev.eval_mask(indices_to_mask(list(consensus)))

        core_set = set(self.core_indices)
        final_reduct = sorted(list(consensus))
        for tier_filter in (
            lambda a: a not in core_set and a not in rw_set,
            lambda a: a not in core_set and a in rw_set,
        ):
            improved = True
            while improved:
                improved = False
                cands = sorted(
                    [a for a in final_reduct if tier_filter(a)],
                    key=lambda a: (vote_w.get(a, 0.0), -a),
                )
                for a in cands:
                    trial = [x for x in final_reduct if x != a]
                    t_pos, t_gam = ev.eval_mask(indices_to_mask(trial))
                    if t_pos == target_pos or np.isclose(t_gam, target_gamma, atol=1e-5):
                        final_reduct = trial
                        improved = True
                        break

        return self._finalize(final_reduct, rw_list if rw_list else final_reduct, set(elite_pool), target_gamma, t0)

    def _finalize(
        self,
        final_reduct: List[int],
        wilson_reduct: List[int],
        elite_pool: Set[int],
        target_gamma: float,
        t0: float,
    ) -> Dict[str, object]:
        t_exec = time.perf_counter() - t0
        ev = self.evaluator
        _, exact_gam = ev.eval_mask(indices_to_mask(final_reduct))
        gw_exact, gp_exact, sing_exact = ev.eval_wilson_mask(indices_to_mask(final_reduct))
        gw_cc, gp_cc, sing_cc = ev.eval_wilson_mask(indices_to_mask(wilson_reduct))

        # Statistical Over-Shattering Guard:
        # Halt at certified R_W whenever full Pawlak completion shatters >= 85% into
        # singletons AND collapses verified multi-object Wilson support below 0.5%,
        # while R_W retains substantial certified non-singleton structure (>= 15%).
        is_singleton_collapse = (
            sing_exact >= 0.85
            and gw_exact < 0.005
            and gw_cc >= 0.15
        )
        reduct_adaptive = wilson_reduct if is_singleton_collapse else final_reduct

        mem = ev.memory
        return {
            "reduct": final_reduct,
            "reduct_cc": wilson_reduct,
            "reduct_adaptive": reduct_adaptive,
            "singleton_collapse_detected": bool(is_singleton_collapse),
            "reduct_size": len(final_reduct),
            "reduct_cc_size": len(wilson_reduct),
            "gamma": float(exact_gam),
            "target_gamma": float(target_gamma),
            "gamma_wilson": float(gw_exact),
            "gamma_wilson_cc": float(gw_cc),
            "singleton_ratio": float(sing_exact),
            "singleton_ratio_cc": float(sing_cc),
            "is_valid": bool(np.isclose(exact_gam, target_gamma, atol=1e-5)),
            "time_s": float(t_exec),
            "row_inspections": ev.row_inspections,
            "eq_comparisons": ev.eq_comparisons,
            "hash_peel_rounds": ev.hash_peel_rounds,
            "xor_ops": ev.xor_ops + self.swarm_xor_ops + mem.ancestor_xor_ops,
            "cache_hits": mem.hits,
            "cache_misses": mem.misses,
            "boundary_refinements": mem.boundary_refinements,
            "elite_count": len(elite_pool),
        }
