"""
Unit & Systems Verification Tests for Diff-FRS-Landmark:
  (a) Frozen orthonormal subspace V (||I_r - V^T V||_2 < 1e-5) and row-wise ||u_k||_2 <= R_p projection
  (b) Sample-adaptive inverse temperature beta(x_i) in [beta_min, 15.0] & NaN-safe empty masks (h_same=0 or h_diff=0)
  (c) End-to-end sparse COO slicing parity, convergence, and < 75 MB peak intermediate tensor allocation at D=100,000
  (d) Sparse cosine similarity invariance to zero-padded high-D noise columns & a-priori select_regime_metric
  (e) Two-tier active-gate canonical deduplication (cuts correlated twins inside Tier 1 without promoting Tier 2 noise)
  (f) Correlation-coupled Graph-Laplacian gate consensus on correlated feature twins
"""

import ctypes
from ctypes import wintypes
import os
import sys
import unittest
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix, lil_matrix, random as sp_random

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import (
    DiffFRSLandmark,
    SparseCOOBatchLoader,
    build_correlation_edges,
    fit_diff_frs_fold,
    group_aware_rank_and_dedup,
    scipy_to_torch_coo,
    select_regime_metric,
)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb():
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    p = PROCESS_MEMORY_COUNTERS()
    p.cb = ctypes.sizeof(p)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.WorkingSetSize / (1024.0 ** 2), p.PeakWorkingSetSize / (1024.0 ** 2)


class TestDiffFRSEnhancements(unittest.TestCase):
    def test_a_frozen_orthonormal_subspace_and_row_bound(self):
        """(a) Frozen V stays orthonormal (drift < 1e-5) and prototype row projection caps ||P_base||_inf <= R_p."""
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        N, D, Kc = 128, 80, 3
        X = rng.standard_normal((N, D)).astype(np.float32)
        y = rng.integers(0, Kc, size=N)
        X_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)

        m = DiffFRSLandmark(D, Kc, kp_per_class=4, subspace_rank=32, proto_bound=5.0, freeze_V=True, similarity_mode="euclidean")
        m.initialize_prototypes_from_train(X, y, seed=42, build_corr=False)
        self.assertFalse(m.V.requires_grad)
        init_drift = m.orthogonality_drift()
        self.assertLess(init_drift, 1e-5)

        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.1)
        m.train()
        for _ in range(10):
            opt.zero_grad()
            logits, l_fr, l_0, _ = m(X_t, y_t)
            loss = 0.1 * nn.CrossEntropyLoss()(logits, y_t) + l_fr + l_0
            loss.backward()
            opt.step()
            m.project_prototypes()

        self.assertLess(m.orthogonality_drift(), 1e-5)
        with torch.no_grad():
            p_rec_inf = float((m.U_proto @ m.V.t()).abs().max().item())
            u_row_max = float(m.U_proto.norm(dim=1).max().item())
        self.assertLessEqual(u_row_max, 5.0 + 1e-4)
        self.assertLessEqual(p_rec_inf, 5.0 + 1e-4)

    def test_b_adaptive_beta_and_nan_safe_empty_masks(self):
        """(b) Sample-adaptive beta(x_i) attenuates OOD vs ID and produces zero NaNs when h_same=0 or h_diff=0."""
        torch.manual_seed(7)
        D, Kc = 16, 3
        m = DiffFRSLandmark(
            D, Kc, kp_per_class=2, beta_min=3.0, beta_max=15.0, adaptive_beta=True, freeze_V=True
        )
        A_test = torch.tensor([[0.95, 0.20, 0.10], [0.02, 0.01, 0.01]], dtype=torch.float32)
        beta_vec = m.compute_adaptive_beta(A_test)
        self.assertEqual(beta_vec.shape, (2, 1))
        self.assertGreater(float(beta_vec[0, 0]), float(beta_vec[1, 0]))
        self.assertGreaterEqual(float(beta_vec.min()), 3.0)
        self.assertLessEqual(float(beta_vec.max()), 15.0)

        m_rare = DiffFRSLandmark(D, 3, kp_per_class=2, beta_min=3.0, beta_max=15.0, adaptive_beta=True, freeze_V=True)
        m_rare.proto_labels.fill_(0)  # triggers h_same == 0 for class 2 and h_diff == 0 for class 0
        m_rare.train()
        X_b = torch.randn(16, D)
        y_b = torch.tensor([0] * 8 + [2] * 8, dtype=torch.long)
        std_t = torch.ones(D)

        logits, l_fr, l_0, _ = m_rare(X_b, y_b, std_t)
        total = nn.CrossEntropyLoss()(logits, y_b) + l_fr + l_0
        total.backward()

        self.assertTrue(torch.isfinite(l_fr).item())
        self.assertTrue(torch.isfinite(m_rare.gates.log_alpha.grad).all().item())
        self.assertTrue(torch.isfinite(m_rare.U_proto.grad).all().item())

    def test_c_sparse_coo_parity_and_memory_under_75mb(self):
        """(c) End-to-end sparse COO matches dense baseline, trains cleanly, and uses < 75 MB intermediates at D=100k."""
        torch.manual_seed(11)
        N, D, Kc = 64, 400, 3
        X_sp = sp_random(N, D, density=0.05, format="csr", random_state=42)
        y_np = np.random.default_rng(42).integers(0, Kc, size=N)
        mu_np = np.asarray(X_sp.mean(axis=0)).ravel().astype(np.float32)
        ex2 = np.asarray(X_sp.power(2).mean(axis=0)).ravel().astype(np.float32)
        std_np = np.sqrt(np.maximum(ex2 - mu_np ** 2, 1e-6)).astype(np.float32)
        std_t = torch.from_numpy(std_np)

        m_sp = DiffFRSLandmark(D, Kc, kp_per_class=4, subspace_rank=32, similarity_mode="cosine", adaptive_beta=True, beta_min=3.0, beta_max=15.0, freeze_V=False)
        m_sp.initialize_prototypes_from_train(X_sp, y_np, mu_train=mu_np, std_train=std_np, seed=42, build_corr=False)
        m_dn = DiffFRSLandmark(D, Kc, kp_per_class=4, subspace_rank=32, similarity_mode="cosine", adaptive_beta=True, beta_min=3.0, beta_max=15.0, freeze_V=False)
        m_dn.load_state_dict(m_sp.state_dict())

        m_sp.eval(); m_dn.eval()
        loader = SparseCOOBatchLoader(X_sp, y_np, batch_size=N, shuffle=False, drop_single=False)
        X_coo, y_b = next(iter(loader))
        self.assertTrue(X_coo.is_sparse)
        X_dense = X_coo.to_dense() / torch.sqrt(std_t + 1e-8)

        log_s, _ = m_sp(X_coo, feature_stds=std_t)
        log_d, _ = m_dn(X_dense, feature_stds=None)
        lfr_s, mu_s = m_sp.compute_fuzzy_rough_loss(X_coo, y_b, m_sp.gates.sample_gates(), std_t)
        lfr_d, mu_d = m_dn.compute_fuzzy_rough_loss(X_dense, y_b, m_dn.gates.sample_gates(), None)

        (log_s.sum() + lfr_s).backward()
        (log_d.sum() + lfr_d).backward()

        self.assertLess((log_s - log_d).abs().max().item(), 1e-4)
        self.assertLess((lfr_s - lfr_d).abs().max().item(), 1e-4)
        self.assertLess((mu_s - mu_d).abs().max().item(), 1e-4)
        self.assertLess((m_sp.gates.log_alpha.grad - m_dn.gates.log_alpha.grad).abs().max().item(), 1e-4)
        self.assertLess((m_sp.U_proto.grad - m_dn.U_proto.grad).abs().max().item(), 1e-4)

        res = fit_diff_frs_fold(
            X_sp, y_np, num_epochs=5, batch_size=32, lambda_ce=0.1, lambda_fr=1.0, lambda_0=0.05, freeze_V=True, seed=42
        )
        self.assertTrue(np.isfinite(res["gates"]).all())
        self.assertLess(res["ortho_drift"], 1e-5)

        D100k, B128, Kc4, kp5, R64 = 100000, 128, 4, 5, 64
        X_100k_sp = sp_random(B128, D100k, density=0.001, format="csr", random_state=42)
        X_100k_coo = scipy_to_torch_coo(X_100k_sp)
        y_100k = torch.randint(0, Kc4, (B128,))
        std_100k = torch.ones(D100k)
        m100 = DiffFRSLandmark(D100k, Kc4, kp_per_class=kp5, subspace_rank=R64, adaptive_beta=True, freeze_V=True)
        n_params = sum(p.numel() for p in m100.parameters())
        self.assertLess(n_params, (R64 + 3) * D100k)
        m100.train()

        param_ptrs = {p.data_ptr() for p in m100.parameters()} | {std_100k.data_ptr()}
        saved_info = {}
        saved_shapes = []

        def pack(x):
            if x.is_sparse:
                saved_info[id(x)] = x._values().numel() * 4 + x._indices().numel() * 8
            else:
                ptr = x.data_ptr()
                if ptr not in param_ptrs and id(x) not in saved_info:
                    saved_info[id(x)] = x.numel() * x.element_size()
                    saved_shapes.append(tuple(x.shape))
            return x

        def unpack(x):
            return x

        lw, lfrw, l0w, _ = m100(X_100k_coo, y_100k, std_100k)
        (nn.CrossEntropyLoss()(lw, y_100k) + lfrw + l0w).backward()
        m100.zero_grad(set_to_none=False)

        w0, _ = get_rss_mb()
        saved_info.clear()
        saved_shapes.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            logits, lfr, l0, _ = m100(X_100k_coo, y_100k, std_100k)
            loss = nn.CrossEntropyLoss()(logits, y_100k) + lfr + l0
        saved_mb = sum(saved_info.values()) / 1e6
        loss.backward()
        _, pk1 = get_rss_mb()
        rss_delta_mb = pk1 - w0

        print(f"\n[D=100k Subspace+Sparse COO Memory] Params={n_params:,} | Saved intermediates={saved_mb:.2f} MB | Steady-state RSS delta={rss_delta_mb:.2f} MB")
        self.assertNotIn((B128, D100k), saved_shapes)
        self.assertLess(saved_mb, 75.0)
        self.assertLess(rss_delta_mb, 75.0)

    def test_d_sparse_cosine_zero_preservation_and_regime_rule(self):
        """(d) Bounded cosine preserves sparsity; select_regime_metric distinguishes dense/low-D vs sparse/high-D."""
        torch.manual_seed(23)
        B, D_small, D_big, Kc, R = 16, 20, 50000, 2, 8
        X_base = torch.relu(torch.randn(B, D_small))
        y = torch.tensor([0] * (B // 2) + [1] * (B // 2), dtype=torch.long)
        X_big = lil_matrix((B, D_big), dtype=np.float32)
        X_big[:, :D_small] = X_base.numpy()
        X_big_coo = scipy_to_torch_coo(X_big.tocsr())

        m_s = DiffFRSLandmark(D_small, Kc, kp_per_class=2, subspace_rank=R, similarity_mode="cosine", adaptive_beta=False, freeze_V=True)
        m_b = DiffFRSLandmark(D_big, Kc, kp_per_class=2, subspace_rank=R, similarity_mode="cosine", adaptive_beta=False, freeze_V=True)
        with torch.no_grad():
            m_b.U_proto.copy_(m_s.U_proto)
            m_b.V.zero_()
            m_b.V[:D_small].copy_(m_s.V)
            m_s.gates.log_alpha.fill_(2.0)
            m_b.gates.log_alpha.fill_(2.0)

        m_s.eval(); m_b.eval()
        _, mu_s = m_s.compute_fuzzy_rough_loss(X_base, y, torch.ones(D_small), None)
        _, mu_b = m_b.compute_fuzzy_rough_loss(X_big_coo, y, torch.ones(D_big), torch.ones(D_big))
        self.assertLess((mu_s - mu_b).abs().max().item(), 1e-4)

        self.assertEqual(select_regime_metric(sp_random(64, 5000, density=0.05, format="csr", random_state=42)), "cosine")
        self.assertEqual(select_regime_metric(np.random.randn(64, 500).astype(np.float32)), "euclidean")
        self.assertEqual(select_regime_metric(sp_random(64, 54, density=0.22, format="csr", random_state=42)), "euclidean")

    def test_e_two_tier_active_gate_deduplication(self):
        """(e) Two-tier dedup prunes collinear twins inside Tier 1 while never promoting Tier 2 pruned gates."""
        rng = np.random.default_rng(7)
        N, D = 150, 12
        sig = rng.standard_normal((N, 1)).astype(np.float32)
        X = rng.standard_normal((N, D)).astype(np.float32)
        X[:, 0] = sig[:, 0]
        X[:, 1] = sig[:, 0] + 0.01 * rng.standard_normal(N).astype(np.float32)  # collinear twin of 0
        X[:, 2] = rng.standard_normal(N).astype(np.float32)  # independent active signal

        z_det = np.zeros(D, dtype=np.float32)
        z_det[0], z_det[1], z_det[2] = 0.99, 0.98, 0.90  # Tier 1: [0, 1, 2]
        ranks = group_aware_rank_and_dedup(X, z_det, z_det=z_det, corr_thresh=0.80, seed=42)
        self.assertEqual(set(ranks[:3]), {0, 1, 2})
        self.assertEqual(ranks[:2], [0, 2])  # twin 1 deferred behind 2, strictly ahead of Tier 2!

    def test_f_correlation_laplacian_consensus(self):
        """(f) Correlation-coupled Laplacian regularization drives correlated feature twins to shared open probabilities."""
        rng = np.random.default_rng(123)
        N, D = 200, 12
        sig = rng.standard_normal((N, 1)).astype(np.float32)
        y = (sig[:, 0] > 0.0).astype(np.int64)
        X = rng.standard_normal((N, D)).astype(np.float32) * 0.5
        X[:, 0] = sig[:, 0]
        X[:, 1] = sig[:, 0] + 0.02 * rng.standard_normal(N).astype(np.float32)
        X[:, 2] = sig[:, 0] + 0.02 * rng.standard_normal(N).astype(np.float32)

        src, dst, ew = build_correlation_edges(X, top_k=4, corr_thresh=0.5, seed=42)
        self.assertGreater(len(src), 0)
        edges = set(zip(src.tolist(), dst.tolist()))
        self.assertTrue((0, 1) in edges or (1, 0) in edges)

        res_coupled = fit_diff_frs_fold(
            X, y, num_epochs=25, batch_size=64, lambda_ce=0.0, lambda_fr=1.0,
            lambda_0=0.05, eta_stab=3.0, seed=42
        )
        twin_gates = res_coupled["gates"][:3]
        self.assertLess(float(np.std(twin_gates)), 0.08)
        self.assertGreater(float(np.mean(twin_gates)), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
