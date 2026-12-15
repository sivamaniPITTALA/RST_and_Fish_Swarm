"""
Unit & Systems Verification Tests for Diff-FRS-Landmark Enhancements:
  (a) Exponential time-decayed A-Res reservoir sampling for B_proto (size <= M_buf, decay across epochs, grad=0)
  (b) Sample-adaptive inverse temperature beta(x_i) in [beta_min, beta_max] & NaN-safe guards when h_same=0 or h_diff=0
  (c) End-to-end sparse COO slicing parity, convergence, and < 75 MB peak intermediate tensor allocation at D=100,000 (B=128, K_tot=50)
"""

import ctypes
from ctypes import wintypes
import os
import sys
import unittest
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import random as sp_random

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import (
    DiffFRSLandmark,
    SparseCOOBatchLoader,
    fit_diff_frs_fold,
    scipy_to_torch_coo,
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
    def test_a_time_decayed_reservoir_buffer(self):
        """(a) Reservoir stays <= M_buf, decays smoothly across epochs, adapts under drift, and detaches grad."""
        torch.manual_seed(42)
        M_buf, D, Kc = 16, 20, 2
        m = DiffFRSLandmark(D, Kc, kp_per_class=3, buffer_size=M_buf, gamma_decay=0.5, residual_weight=0.5)
        m.train()

        # Ingest multiple batches of ambiguous boundary candidates
        for step in range(8):
            X_b = torch.randn(32, D, requires_grad=True)
            y_b = torch.randint(0, Kc, (32,))
            mu_ex = torch.full((32,), 0.5)  # all candidates inside (0.001, 0.999)
            ce_res = torch.rand(32) * 2.0
            m.update_boundary_buffer(X_b, y_b, mu_ex, ce_residuals=ce_res, step_decay=0.95)
            self.assertLessEqual(m.boundary_protos.shape[0], M_buf)
            self.assertEqual(m.boundary_protos.shape[0], m.boundary_labels.shape[0])
            self.assertEqual(m.boundary_protos.shape[0], m.boundary_weights.shape[0])
            self.assertFalse(m.boundary_protos.requires_grad)

        self.assertEqual(m.boundary_protos.shape[0], M_buf)
        w_before_epoch = m.boundary_weights.clone()
        k_before_epoch = m.boundary_log_keys.clone()

        # Soft decay at epoch boundary (does NOT hard-flush buffer)
        m.reset_epoch_boundary_buffer(hard=False)
        self.assertEqual(m.boundary_protos.shape[0], M_buf)
        self.assertTrue(torch.allclose(m.boundary_weights, w_before_epoch * 0.5, atol=1e-6))
        self.assertTrue(torch.allclose(m.boundary_log_keys, k_before_epoch / 0.5, atol=1e-5))

        # Simulate concept drift: stamp shifted distribution (+4.0) across several decayed epochs
        for _ in range(6):
            m.reset_epoch_boundary_buffer(hard=False)
            X_drift = torch.randn(24, D) + 4.0
            y_drift = torch.randint(0, Kc, (24,))
            mu_ex = torch.full((24,), 0.5)
            m.update_boundary_buffer(X_drift, y_drift, mu_ex, ce_residuals=torch.ones(24) * 2.0)

        # Reservoir must retain drift-era exemplars (positive mean) while remaining capped at M_buf
        self.assertEqual(m.boundary_protos.shape[0], M_buf)
        self.assertGreater(float(m.boundary_protos.mean().item()), 1.5)

    def test_b_adaptive_beta_and_nan_safe_empty_masks(self):
        """(b) Sample-adaptive beta(x_i) attenuates OOD vs ID and produces zero NaNs when h_same=0 or h_diff=0."""
        torch.manual_seed(7)
        D, Kc = 16, 3
        m = DiffFRSLandmark(
            D, Kc, kp_per_class=2, buffer_size=10,
            beta_min=2.0, beta_max=20.0, adaptive_beta=True, beta_mode="density"
        )
        m.prototypes.data.zero_()
        # Set prototype 0 near origin for class 0; verify ID sample gets higher beta than distant OOD sample
        A_test = torch.tensor([[0.95, 0.20, 0.10], [0.02, 0.01, 0.01]], dtype=torch.float32)
        beta_vec = m.compute_adaptive_beta(A_test)
        self.assertEqual(beta_vec.shape, (2, 1))
        self.assertGreater(float(beta_vec[0, 0]), float(beta_vec[1, 0]))
        self.assertGreaterEqual(float(beta_vec.min()), 2.0)
        self.assertLessEqual(float(beta_vec.max()), 20.0)

        # Case 1: Rare class missing from prototypes -> triggers h_same(i) == 0 for class 2
        # Case 2: All prototypes belong to class 0 -> triggers h_diff(i) == 0 for class 0
        m_rare = DiffFRSLandmark(
            D, 3, kp_per_class=2, buffer_size=0,
            beta_min=2.0, beta_max=20.0, adaptive_beta=True, beta_mode="hybrid"
        )
        m_rare.proto_labels.fill_(0)  # All prototypes are class 0!
        m_rare.train()
        X_b = torch.randn(16, D)
        # Half samples class 0 (h_diff == 0!), half samples class 2 (h_same == 0!)
        y_b = torch.tensor([0] * 8 + [2] * 8, dtype=torch.long)
        std_t = torch.ones(D)

        logits, l_fr, l_0, z = m_rare(X_b, y_b, std_t)
        total = nn.CrossEntropyLoss()(logits, y_b) + l_fr + 0.1 * l_0
        total.backward()

        self.assertTrue(torch.isfinite(l_fr).item())
        self.assertTrue(torch.isfinite(m_rare.gates.log_alpha.grad).all().item())
        self.assertTrue(torch.isfinite(m_rare.prototypes.grad).all().item())

    def test_c_sparse_coo_parity_and_memory_under_75mb(self):
        """(c) End-to-end sparse COO matches dense baseline, trains cleanly, and uses < 75 MB intermediates at D=100k."""
        torch.manual_seed(11)
        N, D, Kc = 64, 400, 3
        X_sp = sp_random(N, D, density=0.05, format="csr", random_state=42)
        y_np = np.random.default_rng(42).integers(0, Kc, size=N)
        mu_np = np.asarray(X_sp.mean(axis=0)).ravel().astype(np.float32)
        ex2 = np.asarray(X_sp.power(2).mean(axis=0)).ravel().astype(np.float32)
        std_np = np.sqrt(np.maximum(ex2 - mu_np ** 2, 1e-6)).astype(np.float32)
        mu_t, std_t = torch.from_numpy(mu_np), torch.from_numpy(std_np)
        y_t = torch.from_numpy(y_np)

        m_sp = DiffFRSLandmark(D, Kc, kp_per_class=4, buffer_size=8, adaptive_beta=True, beta_min=2.0, beta_max=18.0)
        m_sp.initialize_prototypes_from_train(X_sp, y_np, mu_train=mu_np, std_train=std_np, seed=42)
        m_dn = DiffFRSLandmark(D, Kc, kp_per_class=4, buffer_size=8, adaptive_beta=True, beta_min=2.0, beta_max=18.0)
        m_dn.load_state_dict(m_sp.state_dict())

        bp = torch.randn(5, D)
        bl = torch.randint(0, Kc, (5,))
        m_sp.boundary_protos = bp.clone(); m_sp.boundary_labels = bl.clone()
        m_dn.boundary_protos = bp.clone(); m_dn.boundary_labels = bl.clone()

        m_sp.eval(); m_dn.eval()
        loader = SparseCOOBatchLoader(X_sp, y_np, batch_size=N, shuffle=False, drop_single=False)
        X_coo, y_b = next(iter(loader))
        self.assertTrue(X_coo.is_sparse)
        X_dense = (X_coo.to_dense() - mu_t) / std_t

        log_s, _ = m_sp(X_coo, feature_stds=std_t, mu_train=mu_t)
        log_d, _ = m_dn(X_dense)
        lfr_s, mu_s = m_sp.compute_fuzzy_rough_loss(X_coo, y_b, m_sp.gates.sample_gates(), std_t, mu_train=mu_t, logits=log_s, update_buffer=False)
        lfr_d, mu_d = m_dn.compute_fuzzy_rough_loss(X_dense, y_b, m_dn.gates.sample_gates(), std_t, logits=log_d, update_buffer=False)

        (log_s.sum() + lfr_s).backward()
        (log_d.sum() + lfr_d).backward()

        self.assertLess((log_s - log_d).abs().max().item(), 1e-5)
        self.assertLess((lfr_s - lfr_d).abs().max().item(), 1e-5)
        self.assertLess((mu_s - mu_d).abs().max().item(), 1e-5)
        self.assertLess((m_sp.gates.log_alpha.grad - m_dn.gates.log_alpha.grad).abs().max().item(), 1e-5)
        self.assertLess((m_sp.prototypes.grad - m_dn.prototypes.grad).abs().max().item(), 1e-5)

        # End-to-end sparse training via fit_diff_frs_fold
        res = fit_diff_frs_fold(
            X_sp, y_np, num_epochs=5, batch_size=32, lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.05, buffer_size=8, seed=42
        )
        self.assertTrue(np.isfinite(res["gates"]).all())
        self.assertLessEqual(res["model"].boundary_protos.shape[0], 8)

        # Memory check on D=100,000, B=128, K_tot=50 (K_base=20 + M_buf=30)
        D100k, B128, Kc4, kp5, M30 = 100000, 128, 4, 5, 30
        X_100k_sp = sp_random(B128, D100k, density=0.001, format="csr", random_state=42)
        X_100k_coo = scipy_to_torch_coo(X_100k_sp)
        y_100k = torch.randint(0, Kc4, (B128,))
        mu_100k, std_100k = torch.zeros(D100k), torch.ones(D100k)
        m100 = DiffFRSLandmark(D100k, Kc4, kp_per_class=kp5, buffer_size=M30, adaptive_beta=True)
        m100.boundary_protos = torch.randn(M30, D100k)
        m100.boundary_labels = torch.randint(0, Kc4, (M30,))
        m100.boundary_weights = torch.ones(M30)
        m100.boundary_log_keys = -torch.rand(M30)
        m100.train()

        param_ptrs = {p.data_ptr() for p in m100.parameters()} | {m100.boundary_protos.data_ptr(), mu_100k.data_ptr(), std_100k.data_ptr()}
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

        # Warmup pass keeping persistent .grad buffers (standard PyTorch zero_grad)
        lw, lfrw, l0w, _ = m100(X_100k_coo, y_100k, std_100k, mu_train=mu_100k)
        (nn.CrossEntropyLoss()(lw, y_100k) + lfrw + 0.1 * l0w).backward()
        m100.zero_grad(set_to_none=False)

        w0, _ = get_rss_mb()
        saved_info.clear()
        saved_shapes.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            logits, lfr, l0, _ = m100(X_100k_coo, y_100k, std_100k, mu_train=mu_100k)
            loss = nn.CrossEntropyLoss()(logits, y_100k) + lfr + 0.1 * l0
        saved_mb = sum(saved_info.values()) / 1e6
        loss.backward()
        _, pk1 = get_rss_mb()
        rss_delta_mb = pk1 - w0

        print(f"\n[D=100k Sparse COO Memory] Saved intermediates={saved_mb:.2f} MB | Steady-state RSS delta={rss_delta_mb:.2f} MB")
        self.assertNotIn((B128, D100k), saved_shapes)
        self.assertLess(saved_mb, 75.0)
        self.assertLess(rss_delta_mb, 75.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
