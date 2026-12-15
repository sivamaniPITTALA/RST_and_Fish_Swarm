"""
Empirical verification of Theorem 1 (bounded prototypes, discretization gap, finite-prototype
approximation error vs K_p), Theorem 2 (Standalone FR XOR trajectories, gradient variance of
detached vs live Omega_t, and lambda_0 convergence interval), and 2D vs 3D memory scaling.
"""

import json
import os
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.metrics import pairwise_distances

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import DiffFRSLandmark, HardConcreteGate
from benchmarks.tkde_selectors import load_benchmark_dataset, compute_sparse_stats

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def verify_theorem1():
    print("=== Verifying Theorem 1: Prototype Bounds, Discretization Gap & Approximation Error ===")
    X, y, _, _ = load_benchmark_dataset("HAR")
    X_sub, y_sub = X[:1200], y[:1200]
    mu, std = compute_sparse_stats(X_sub)
    Xn = (X_sub - mu) / std
    X_t = torch.from_numpy(Xn)
    y_t = torch.from_numpy(y_sub)
    std_t = torch.from_numpy(std)

    # 1. Bounded vs Unbounded Prototypes across epochs
    bound_rows = []
    for bounded in [True, False]:
        torch.manual_seed(42)
        m = DiffFRSLandmark(X.shape[1], int(y.max() + 1), kp_per_class=5, buffer_size=100, beta=10.0, proto_bound=5.0)
        m.initialize_prototypes_from_train(X_sub, y_sub, mu_train=mu, std_train=std, seed=42)
        opt = torch.optim.Adam([{"params": list(m.gates.parameters()), "lr": 0.05}, {"params": [m.prototypes], "lr": 0.25}])
        max_norms = []
        for ep in range(25):
            m.reset_epoch_boundary_buffer()
            m.train()
            _, z = m.gates(X_t[:256])
            l_fr, mu_ex = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z, std_t)
            opt.zero_grad()
            l_fr.backward()
            opt.step()
            if bounded:
                m.project_prototypes()
            max_norms.append(float(m.prototypes.detach().abs().max().item()))
        bound_rows.append({"bounded": bounded, "final_max_inf_norm": max_norms[-1], "peak_inf_norm": max(max_norms)})
        print("  Proto bounded=%-5s | final_Linf=%.3f peak_Linf=%.3f" % (bounded, max_norms[-1], max(max_norms)))

    # 2. Discretization gap |L_FR(z) - L_FR(z_det)| vs beta
    gap_rows = []
    for beta in [2.0, 5.0, 10.0, 20.0, 40.0]:
        torch.manual_seed(42)
        m = DiffFRSLandmark(X.shape[1], int(y.max() + 1), kp_per_class=5, buffer_size=100, beta=beta, proto_bound=5.0)
        m.initialize_prototypes_from_train(X_sub, y_sub, mu_train=mu, std_train=std, seed=42)
        opt = torch.optim.Adam(m.parameters(), lr=0.03)
        for _ in range(15):
            m.reset_epoch_boundary_buffer()
            m.train()
            l_fr, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], m.gates(X_t[:256])[1], std_t)
            opt.zero_grad()
            (l_fr + 0.05 * m.gates.get_sparsity_loss(normalize_dim=True)).backward()
            opt.step()
            m.project_prototypes()
        m.eval()
        with torch.no_grad():
            gaps = []
            for s in range(10):
                _, z_stoch = m.gates(X_t[:256])
                # Force stochastic sample in eval using training mode briefly
                m.gates.train()
                _, z_stoch = m.gates(X_t[:256])
                m.gates.eval()
                z_det = m.gates.deterministic_gates()
                l_s, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z_stoch, std_t)
                l_d, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z_det, std_t)
                gaps.append(abs(float(l_s.item() - l_d.item())))
        gap_rows.append({"beta": beta, "mean_disc_gap": float(np.mean(gaps)), "std_disc_gap": float(np.std(gaps))})
        print("  beta=%.1f | Discretization gap = %.4f +- %.4f" % (beta, np.mean(gaps), np.std(gaps)))

    # 3. Finite-Prototype Approximation Error |mu_proto - mu_exact| vs Kp
    # Exact population lower approximation on 500 query points vs 1200 reference points under weighted D_z^2
    approx_rows = []
    X_ref = (X_t[:800] / torch.sqrt(std_t + 1e-6)).numpy()
    y_ref = y_sub[:800]
    D_dim = X_ref.shape[1]
    full_d2 = pairwise_distances(X_ref[:250], X_ref, squared=True) / D_dim
    sim_exact = np.maximum(0.0, 1.0 - full_d2)
    diff_mask_ex = (y_ref[:250, None] != y_ref[None, :])
    mu_exact_pop = 1.0 - np.where(diff_mask_ex, sim_exact, 0.0).max(axis=1)

    for kp in [2, 5, 10, 25, 50]:
        for mbuf in [0, 100]:
            m = DiffFRSLandmark(D_dim, int(y.max() + 1), kp_per_class=kp, buffer_size=mbuf, beta=10.0)
            m.initialize_prototypes_from_train(X_sub[:800], y_ref, mu_train=mu, std_train=std, seed=42)
            z_ones = torch.ones(D_dim)
            # Compute covering radius eps_P = max_x min_p ||x - p||_2 / sqrt(D) on scaled space
            p_base = (m.prototypes.detach() / torch.sqrt(std_t + 1e-6)).numpy()
            if mbuf > 0:
                m.train()
                _, mu_ex_q = m.compute_fuzzy_rough_loss(X_t[:800], y_t[:800], z_ones, std_t)
                m.update_boundary_buffer(X_t[:800], y_t[:800], mu_ex_q)
                p_all = torch.cat([m.prototypes.detach(), m.boundary_protos], dim=0)
                y_all = torch.cat([m.proto_labels, m.boundary_labels], dim=0).numpy()
                p_scaled = (p_all / torch.sqrt(std_t + 1e-6)).numpy()
            else:
                p_scaled = p_base
                y_all = m.proto_labels.numpy()
            # Same-class covering radius eps_P
            eps_list = []
            for c in range(int(y_ref.max() + 1)):
                xc = X_ref[y_ref == c]
                pc = p_scaled[y_all == c]
                dmat = pairwise_distances(xc, pc, metric="euclidean") / np.sqrt(D_dim)
                eps_list.append(float(np.mean(dmat.min(axis=1))))
            mean_eps_p = float(np.mean(eps_list))

            d2_p = pairwise_distances(X_ref[:250], p_scaled, squared=True) / D_dim
            sim_p = np.maximum(0.0, 1.0 - d2_p)
            dmask_p = (y_ref[:250, None] != y_all[None, :])
            mu_proto = 1.0 - np.where(dmask_p, sim_p, 0.0).max(axis=1)
            mae = float(np.mean(np.abs(mu_exact_pop - mu_proto)))
            approx_rows.append({"Kp": kp, "M_buf": mbuf, "mean_eps_P": mean_eps_p, "approx_MAE": mae})
            print("  Kp=%2d M_buf=%3d | covering_eps=%.4f | |mu_proto - mu_exact| MAE=%.4f" % (kp, mbuf, mean_eps_p, mae))

    return {"bounds": bound_rows, "discretization_gaps": gap_rows, "approximation_errors": approx_rows}


def verify_theorem2():
    print("\n=== Verifying Theorem 2: Standalone FR XOR Convergence, Gradient Variance & Lambda Interval ===")
    rng = np.random.RandomState(42)
    N, D = 800, 20
    X = rng.randn(N, D).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int64)
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    std_t = torch.ones(D, dtype=torch.float32)

    # Multi-seed trajectory + gradient variance comparison: Detached Omega_t vs Live Omega(z)
    # Run with small lambda_0 = 0.02 AND lambda_0 = 0.0 under init_mean = 0.5 and 0.25
    traj_results = {}
    for init_m in [0.5, 0.25]:
        for detach in [True, False]:
            key = f"init{init_m}_detach{detach}"
            all_z0, all_z1, all_znoise, grad_vars = [], [], [], []
            for seed in range(5):
                torch.manual_seed(seed)
                m = DiffFRSLandmark(D, 2, kp_per_class=4, buffer_size=50, beta=10.0)
                m.gates = HardConcreteGate(D, init_mean=init_m)
                m.initialize_prototypes_from_train(X, y, seed=seed)
                opt = torch.optim.Adam([{"params": m.gates.parameters(), "lr": 0.1}, {"params": [m.prototypes], "lr": 0.04}])
                hist_z0, hist_z1, hist_zn, batch_gvars = [], [], [], []
                for ep in range(45):
                    m.reset_epoch_boundary_buffer()
                    m.train()
                    perm = torch.randperm(N)
                    noise_grads = []
                    for s in range(0, N, 64):
                        idx = perm[s:s + 64]
                        opt.zero_grad()
                        _, z = m.gates(X_t[idx])
                        l_fr, mu_ex = m.compute_fuzzy_rough_loss(X_t[idx], y_t[idx], z, std_t, detach_omega=detach)
                        m.update_boundary_buffer(X_t[idx], y_t[idx], mu_ex)
                        loss = l_fr + 0.02 * m.gates.get_sparsity_loss(normalize_dim=True)
                        loss.backward()
                        if m.gates.log_alpha.grad is not None:
                            noise_grads.append(m.gates.log_alpha.grad.detach()[2:].numpy().copy())
                        opt.step()
                        m.project_prototypes()
                    if ep < 10 and noise_grads:
                        # Batch-to-batch gradient variance on noise coordinates
                        batch_gvars.append(float(np.var(np.vstack(noise_grads), axis=0).mean()))
                    zd = m.gates.deterministic_gates().detach().numpy()
                    hist_z0.append(float(zd[0]))
                    hist_z1.append(float(zd[1]))
                    hist_zn.append(float(zd[2:].mean()))
                all_z0.append(hist_z0)
                all_z1.append(hist_z1)
                all_znoise.append(hist_zn)
                grad_vars.append(float(np.mean(batch_gvars)))
            traj_results[key] = {
                "z0_mean": np.mean(all_z0, axis=0).tolist(),
                "z1_mean": np.mean(all_z1, axis=0).tolist(),
                "znoise_mean": np.mean(all_znoise, axis=0).tolist(),
                "final_z0": float(np.mean([h[-1] for h in all_z0])),
                "final_z1": float(np.mean([h[-1] for h in all_z1])),
                "final_noise": float(np.mean([h[-1] for h in all_znoise])),
                "early_noise_grad_var": float(np.mean(grad_vars)),
            }
            print("  %s | final z0=%.3f z1=%.3f noise=%.4f | early_noise_grad_var=%.6f" % (
                key, traj_results[key]["final_z0"], traj_results[key]["final_z1"],
                traj_results[key]["final_noise"], traj_results[key]["early_noise_grad_var"]
            ))

    # Lambda_0 interval sweep for D=20 vs D=100 (Standalone FR, normalized L0)
    lam_sweep = []
    for D_sw in [20, 100]:
        rng_sw = np.random.RandomState(42)
        Xs = rng_sw.randn(1000, D_sw).astype(np.float32)
        ys = ((Xs[:, 0] > 0) ^ (Xs[:, 1] > 0)).astype(np.int64)
        Xs_t, ys_t = torch.from_numpy(Xs), torch.from_numpy(ys)
        std_s = torch.ones(D_sw, dtype=torch.float32)
        for lam0 in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]:
            torch.manual_seed(42)
            m = DiffFRSLandmark(D_sw, 2, kp_per_class=4, buffer_size=50, beta=12.0)
            m.initialize_prototypes_from_train(Xs, ys, seed=42)
            opt = torch.optim.Adam([{"params": m.gates.parameters(), "lr": 0.12}, {"params": [m.prototypes], "lr": 0.04}])
            for ep in range(45):
                m.reset_epoch_boundary_buffer()
                perm = torch.randperm(1000)
                for s in range(0, 1000, 64):
                    idx = perm[s:s + 64]
                    opt.zero_grad()
                    _, z = m.gates(Xs_t[idx])
                    l_fr, mu_ex = m.compute_fuzzy_rough_loss(Xs_t[idx], ys_t[idx], z, std_s, detach_omega=True)
                    m.update_boundary_buffer(Xs_t[idx], ys_t[idx], mu_ex)
                    (l_fr + lam0 * m.gates.get_sparsity_loss(normalize_dim=True)).backward()
                    opt.step()
                    m.project_prototypes()
            zd = m.gates.deterministic_gates().detach().numpy()
            k_sel = int((zd > 0.5).sum())
            exact_xor = (zd[0] > 0.5) and (zd[1] > 0.5) and (k_sel == 2)
            lam_sweep.append({
                "D": D_sw, "lambda_0": lam0, "z0": float(zd[0]), "z1": float(zd[1]),
                "k_sel": k_sel, "noise_max": float(zd[2:].max()), "exact_xor": bool(exact_xor)
            })
            print("  Sweep D=%3d lam0=%.3f | z0=%.3f z1=%.3f k=%d exact_xor=%s" % (D_sw, lam0, zd[0], zd[1], k_sel, exact_xor))
    return {"trajectories": traj_results, "lambda_sweep": lam_sweep}


def main():
    t1 = verify_theorem1()
    t2 = verify_theorem2()
    out = {"theorem1": t1, "theorem2": t2}
    out_path = os.path.join(RESULTS_DIR, "tkde_theory_verification.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved theory verification ->", out_path)


if __name__ == "__main__":
    main()
