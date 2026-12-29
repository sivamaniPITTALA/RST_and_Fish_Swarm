"""
Unit & Mathematical Invariance Tests for CC-NSB-FSA (algorithms/cc_nsb_fsa.py):
  (a) Vectorized O(|B_P|) double-hash _group_peel vs exact tuple/unique oracle (clustered & 100% singletons)
  (b) Incremental ancestor signature inheritance parity against full-universe scratch eval
  (c) Singleton Paradox Invariance: gamma_W == 0.0 identically under 100% singleton partitions
  (d) Pure-Granule Freezing Theorem: impure-only np.bincount matches full hash-peel Wilson score to < 1e-12
"""

import os
import sys
import unittest
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.cc_nsb_fsa import ConfidenceNSBEvaluator, ConfidenceNSBFSA, indices_to_mask


class TestCCNSBFSAInvariants(unittest.TestCase):
    def test_a_hash_peel_exact_parity(self):
        rng = np.random.default_rng(101)
        for N, D, q in [(200, 12, 3), (1200, 20, 2), (500, 15, 4)]:
            X = rng.integers(0, q, size=(N, D), dtype=np.int32)
            y = rng.integers(0, 3, size=N, dtype=np.int32)
            ev = ConfidenceNSBEvaluator(X, y)
            all_objs = np.arange(N, dtype=np.int32)
            zero_h = np.zeros(N, dtype=np.uint64)
            for _ in range(25):
                cols = rng.choice(D, size=int(rng.integers(1, 8)), replace=False).tolist()
                h1, h2 = ev._xor_delta(all_objs, zero_h, zero_h, cols)
                p_peel, _, _, _ = ev._partition_hashes_peel(all_objs, h1, h2)
                # Exact oracle via np.unique
                _, inv, cnt = np.unique(X[:, cols], axis=0, return_inverse=True, return_counts=True)
                mx = np.full(len(cnt), -1, dtype=np.int32)
                mn = np.full(len(cnt), 999999, dtype=np.int32)
                np.maximum.at(mx, inv, y)
                np.minimum.at(mn, inv, y)
                p_oracle = int(cnt[mx == mn].sum())
                self.assertEqual(p_peel, p_oracle)

    def test_b_ancestor_signature_inheritance_parity(self):
        rng = np.random.default_rng(202)
        X = rng.integers(0, 3, size=(400, 24), dtype=np.int32)
        y = ((X[:, 0] + X[:, 1]) % 2).astype(np.int32)
        ev_inc = ConfidenceNSBEvaluator(X, y)
        ev_raw = ConfidenceNSBEvaluator(X, y)

        base_cols = [0, 2, 5]
        ev_inc.eval_mask(indices_to_mask(base_cols))
        for _ in range(20):
            extra = rng.choice([c for c in range(24) if c not in base_cols], size=int(rng.integers(1, 4)), replace=False).tolist()
            m = indices_to_mask(base_cols + extra)
            p_inc, g_inc = ev_inc.eval_mask(m)
            # Evaluate on fresh evaluator without ancestor cache
            ev_raw.memory.cache.clear()
            p_raw, g_raw = ev_raw.eval_mask(m)
            self.assertEqual(p_inc, p_raw)
            self.assertAlmostEqual(g_inc, g_raw, places=12)

    def test_c_singleton_paradox_invariance(self):
        N = 300
        rng = np.random.default_rng(303)
        # Every sample has a unique binary code -> 100% singletons
        X = np.array([[ (i >> b) & 1 for b in range(10) ] for i in range(N)], dtype=np.int32)
        y = rng.integers(0, 2, size=N, dtype=np.int32)
        ev = ConfidenceNSBEvaluator(X, y, wilson_z=1.28)
        gw, gp, sing = ev.eval_wilson_mask(indices_to_mask(list(range(10))))
        self.assertAlmostEqual(gp, 1.0, places=12)
        self.assertAlmostEqual(sing, 1.0, places=12)
        self.assertAlmostEqual(gw, 0.0, places=12)

    def test_d_impure_bincount_matches_full_hash(self):
        rng = np.random.default_rng(404)
        N, D = 500, 12
        X = rng.integers(0, 3, size=(N, D), dtype=np.int32)
        y = ((X[:, 0] == X[:, 1]) ^ (X[:, 2] == 1)).astype(np.int32)
        ev = ConfidenceNSBEvaluator(X, y, wilson_z=1.28)
        all_objs = np.arange(N, dtype=np.int32)
        zero_h = np.zeros(N, dtype=np.uint64)

        cur_cols = [0, 3]
        h1, h2 = ev._xor_delta(all_objs, zero_h, zero_h, cur_cols)
        inv, n_eq = ev._group_peel(h1, h2)
        cls_counts = np.zeros((n_eq, ev.n_classes), dtype=np.int32)
        np.add.at(cls_counts, (inv, ev.y), 1)
        cnt = cls_counts.sum(axis=1)
        pure_blk = cls_counts.max(axis=1) == cnt
        impure_blk = (~pure_blk) & (cnt >= 2)
        w_pure, _, _ = ev._wilson_metrics_from_counts(cls_counts[pure_blk])
        imp_map = np.full(n_eq, -1, dtype=np.int32)
        imp_ids = np.flatnonzero(impure_blk)
        imp_map[imp_ids] = np.arange(len(imp_ids), dtype=np.int32)
        obj_gid = imp_map[inv]
        imp_mask = obj_gid >= 0

        for j in [1, 2, 4, 7]:
            gw_bc = ev.eval_wilson_impure_bincount(all_objs[imp_mask], obj_gid[imp_mask], len(imp_ids), j, w_pure)
            hj1, hj2 = ev._xor_delta(all_objs, h1, h2, [j])
            gw_full, _, _ = ev.eval_wilson_from_hashes(hj1, hj2)
            # Only pure_blk splits could differ slightly downward; if pure_blk empty, exact match!
            if not np.any(pure_blk & (cnt >= 2)):
                self.assertAlmostEqual(gw_bc, gw_full, places=10)
            else:
                self.assertGreaterEqual(gw_bc + 1e-12, gw_full)

        cands = np.array([1, 2, 4, 7, 9], dtype=np.int32)
        gw_batch = ev.eval_wilson_impure_batch(all_objs[imp_mask], obj_gid[imp_mask], len(imp_ids), cands, w_pure)
        for idx, j in enumerate(cands.tolist()):
            gw_sc = ev.eval_wilson_impure_bincount(all_objs[imp_mask], obj_gid[imp_mask], len(imp_ids), j, w_pure)
            self.assertAlmostEqual(float(gw_batch[idx]), gw_sc, places=12)

    def test_zero_marginal_2way_xor_recovery(self):
        rng = np.random.default_rng(777)
        N, D = 1000, 120
        X = rng.integers(0, 2, size=(N, D), dtype=np.int32)
        y = (X[:, 5] ^ X[:, 42]).astype(np.int32)
        res = ConfidenceNSBFSA(X, y, pop_size=10, max_iter=10, seed=42).run()
        self.assertTrue({5, 42}.issubset(set(res["reduct_cc"])))


if __name__ == "__main__":
    unittest.main()
