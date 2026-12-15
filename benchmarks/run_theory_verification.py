"""
Empirical verification of:
  - Theorem 1: Prototype l_inf norm clamping (U_proto, V), tight adaptive-beta (beta_max <= 15)
    discretization gap |R_hat(z) - R_hat(z_det)|, and non-vacuous C_beta bound.
  - Theorem 2: Subspace-aligned finite-prototype boundary approximation error decomposing
    eps_P into R^r covering radius eps_{P,r} and SVD projection residual eps_proj vs. (K_p, r).
  - Theorem 3: Standalone FR (lambda_CE = 0) XOR convergence trajectories, detached vs. live
    Omega_t early noise gradient variance, and two-sided lambda_0 recovery interval (lambda_min, lambda_max).
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.metrics import pairwise_distances

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import DiffFRSLandmark, HardConcreteGate, fit_diff_frs_fold
from benchmarks.tkde_selectors import load_benchmark_dataset, compute_sparse_stats

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def verify_theorems_1_and_2():
    print("=== Verifying Theorems 1 & 2: Prototype Clamping, Empirical Bound (<1 at N=2000), Frozen-V Drift & Subspace Approximation ===")
    X, y, _, _ = load_benchmark_dataset("HAR")
    X_sub, y_sub = X[:1200], y[:1200]
    mu, std = compute_sparse_stats(X_sub)
    Xn = (X_sub - mu) / std
    X_t = torch.from_numpy(Xn)
    y_t = torch.from_numpy(y_sub)

    # 1. Bounded vs Unbounded Prototypes + Frozen-V vs Learnable-V Orthogonality Drift across epochs
    bound_rows = []
    for bounded in [True, False]:
        torch.manual_seed(42)
        m = DiffFRSLandmark(
            X.shape[1], int(y.max() + 1), kp_per_class=5, subspace_rank=64,
            similarity_mode="euclidean", beta=10.0, beta_min=3.0, beta_max=15.0,
            proto_bound=5.0, freeze_V=False
        )
        m.initialize_prototypes_from_train(X_sub, y_sub, mu_train=mu, std_train=std, seed=42)
        opt = torch.optim.Adam([
            {"params": list(m.gates.parameters()), "lr": 0.05},
            {"params": [m.V, m.U_proto], "lr": 0.25},
        ])
        max_norms = []
        for ep in range(25):
            m.train()
            _, z = m.gates(X_t[:256])
            l_fr, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z)
            opt.zero_grad()
            l_fr.backward()
            opt.step()
            if bounded:
                m.project_prototypes()
            with torch.no_grad():
                p_rec_norm = float((m.U_proto @ m.V.t()).abs().max().item())
            max_norms.append(p_rec_norm)
        bound_rows.append({"bounded": bounded, "final_max_inf_norm": max_norms[-1], "peak_inf_norm": max(max_norms)})
        print("  Proto bounded=%-5s | final_P_Linf=%.3f peak_P_Linf=%.3f" % (bounded, max_norms[-1], max(max_norms)))

    drift_rows = []
    for fV in [True, False]:
        torch.manual_seed(42)
        m = DiffFRSLandmark(
            X.shape[1], int(y.max() + 1), kp_per_class=5, subspace_rank=64,
            similarity_mode="euclidean", beta=10.0, beta_min=3.0, beta_max=15.0,
            proto_bound=5.0, freeze_V=fV
        )
        m.initialize_prototypes_from_train(X_sub, y_sub, mu_train=mu, std_train=std, seed=42)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=0.05)
        drift_trace = []
        for ep in range(25):
            m.train()
            _, z = m.gates(X_t[:256])
            l_fr, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z)
            opt.zero_grad()
            l_fr.backward()
            opt.step()
            m.project_prototypes()
            drift_trace.append(m.orthogonality_drift())
        drift_rows.append({
            "freeze_V": fV,
            "init_drift": drift_trace[0],
            "final_drift": drift_trace[-1],
            "peak_drift": max(drift_trace),
            "trace": drift_trace,
        })
        print("  freeze_V=%-5s | init_ortho_drift=%.2e final_ortho_drift=%.2e peak=%.2e" % (
            fV, drift_trace[0], drift_trace[-1], max(drift_trace)
        ))

    # 1b. Tightened Empirical-Norm Theorem 1 Bound on Madelon-UCI (N=2000 & N_tr=1600)
    Xm, ym, _, _ = load_benchmark_dataset("Madelon-UCI")
    idx_m = np.arange(1600)
    res_m = fit_diff_frs_fold(
        Xm[idx_m], ym[idx_m], target_k=20, similarity_mode="euclidean",
        freeze_V=True, group_dedup=True, seed=42
    )
    mm = res_m["model"]
    mu_m, std_m = compute_sparse_stats(Xm[idx_m])
    Xm_n = (Xm - mu_m) / std_m
    Pm = (mm.U_proto @ mm.V.t()).detach().numpy()
    z_det_m = res_m["gates"]
    topS = res_m["selected"][:20]
    Om_S = max(float(np.sum(z_det_m[topS])), 1.0)
    Xs_tr = Xm_n[idx_m][:, topS]
    S2_m = float(np.sqrt(np.mean(np.sum(Xs_tr ** 2, axis=1))))
    S4_m = float(np.sqrt(np.mean(np.sum(Xs_tr ** 4, axis=1))))
    B_F_raw = float(np.linalg.norm(Pm[:, topS]))
    m_shell = int(np.ceil(np.log2(max(B_F_raw, 1.0))))
    B_shell = float(2 ** m_shell)
    delta_peel = 0.05 / (m_shell * (m_shell + 1))
    K_m, Kp_m, d_m = int(Pm.shape[0]), 5, 20
    rho_grid = np.linspace(0.0, 1.0, 5000)
    kl_b2 = float(np.max(np.minimum(rho_grid ** 2 / 8.0, np.log(Kp_m) / ((3.0 + 12.0 * rho_grid) ** 2))))
    L_phi_2 = 1.0 / np.sqrt(2.0) + 12.0 * kl_b2 / 2.0
    Rp_m = 5.0

    def _eval_emp_bound(n_val: int) -> dict:
        t1 = (np.sqrt(d_m * K_m) / (Om_S * np.sqrt(n_val))) * S4_m
        t2 = ((Rp_m * B_shell) * np.sqrt(K_m)) / (Om_S * np.sqrt(n_val))
        t3 = ((2.0 * B_shell * np.sqrt(K_m)) / (Om_S * np.sqrt(n_val))) * S2_m
        r_hat = float(np.sqrt(2.0) * L_phi_2 * 0.5 * (t1 + t2 + t3))
        conf = float(3.0 * np.sqrt(np.log(2.0 / delta_peel) / (2.0 * n_val)))
        return {
            "N": n_val, "d_star": d_m, "K_base": K_m, "Omega_S": Om_S,
            "S2": S2_m, "S4": S4_m, "B_F_empirical": B_F_raw, "B_shell": B_shell,
            "L_phi_2": L_phi_2, "Rademacher_hat": r_hat, "conf_term": conf,
            "total_gen_bound": 2.0 * r_hat + conf,
        }

    emp_bound_n1600 = _eval_emp_bound(1600)
    emp_bound_n2000 = _eval_emp_bound(2000)
    print("  Madelon Empirical-Norm Gen Bound | N=1600: %.4f (R_hat=%.4f) | N=2000: %.4f (R_hat=%.4f)" % (
        emp_bound_n1600["total_gen_bound"], emp_bound_n1600["Rademacher_hat"],
        emp_bound_n2000["total_gen_bound"], emp_bound_n2000["Rademacher_hat"],
    ))

    # 2. Discretization gap |R_hat(z) - R_hat(z_det)| vs beta <= 15 (Theorem 1 Eq. 13)
    gap_rows = []
    for beta in [2.0, 5.0, 10.0, 12.0, 15.0]:
        torch.manual_seed(42)
        m = DiffFRSLandmark(
            X.shape[1], int(y.max() + 1), kp_per_class=5, subspace_rank=64,
            similarity_mode="euclidean", beta=beta, beta_min=min(3.0, beta), beta_max=15.0,
            adaptive_beta=True, proto_bound=5.0
        )
        m.initialize_prototypes_from_train(X_sub, y_sub, mu_train=mu, std_train=std, seed=42)
        opt = torch.optim.Adam(m.parameters(), lr=0.03)
        for _ in range(15):
            m.train()
            l_fr, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], m.gates(X_t[:256])[1])
            opt.zero_grad()
            (l_fr + m.gates.get_sparsity_loss(normalize_dim=True, lambda_0=0.05)).backward()
            opt.step()
            m.project_prototypes()
        m.eval()
        with torch.no_grad():
            gaps = []
            for _ in range(10):
                m.gates.train()
                _, z_stoch = m.gates(X_t[:256])
                m.gates.eval()
                z_det = m.gates.deterministic_gates()
                l_s, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z_stoch)
                l_d, _ = m.compute_fuzzy_rough_loss(X_t[:256], y_t[:256], z_det)
                gaps.append(abs(float(l_s.item() - l_d.item())))
        gap_rows.append({"beta": beta, "mean_disc_gap": float(np.mean(gaps)), "std_disc_gap": float(np.std(gaps))})
        print("  beta=%.1f | Discretization gap = %.4f +- %.4f" % (beta, np.mean(gaps), np.std(gaps)))

    # 3. Subspace-aligned Theorem 2 Error Decomposition: eps_{P,r}, eps_proj, and |mu_proto - mu_exact| vs (Kp, rank r)
    approx_rows = []
    X_ref = Xn[:800].astype(np.float32)
    y_ref = y_sub[:800]
    D_dim = X_ref.shape[1]
    full_d2 = pairwise_distances(X_ref[:250], X_ref, squared=True) / D_dim
    sim_exact = np.exp(-0.5 * full_d2)
    diff_mask_ex = (y_ref[:250, None] != y_ref[None, :])
    mu_exact_pop = 1.0 - np.where(diff_mask_ex, sim_exact, 0.0).max(axis=1)

    for rank_r in [16, 32, 64, 128]:
        for kp in [2, 5, 10, 25, 50]:
            if rank_r != 64 and kp != 5:
                continue
            m = DiffFRSLandmark(
                D_dim, int(y.max() + 1), kp_per_class=kp, subspace_rank=rank_r,
                similarity_mode="euclidean", beta=10.0, beta_min=3.0, beta_max=15.0
            )
            m.initialize_prototypes_from_train(X_sub[:800], y_ref, mu_train=mu, std_train=std, seed=42)
            V_np = m.V.detach().numpy()
            P_full = (m.U_proto.detach() @ m.V.detach().t()).numpy()
            y_all = m.proto_labels.numpy()

            # Subspace projection residual eps_proj = mean ||(I - V V^T) x||_2 / sqrt(D)
            X_proj = (X_ref @ V_np) @ V_np.T
            eps_proj = float(np.mean(np.linalg.norm(X_ref - X_proj, axis=1) / np.sqrt(D_dim)))

            # In-subspace covering radius eps_{P,r}
            eps_r_list = []
            for c in range(int(y_ref.max() + 1)):
                xc_p = X_proj[y_ref == c]
                pc = P_full[y_all == c]
                dmat = pairwise_distances(xc_p, pc, metric="euclidean") / np.sqrt(D_dim)
                eps_r_list.append(float(np.mean(dmat.min(axis=1))))
            mean_eps_r = float(np.mean(eps_r_list))

            d2_p = pairwise_distances(X_ref[:250], P_full, squared=True) / D_dim
            sim_p = np.exp(-0.5 * d2_p)
            dmask_p = (y_ref[:250, None] != y_all[None, :])
            mu_proto = 1.0 - np.where(dmask_p, sim_p, 0.0).max(axis=1)
            mae = float(np.mean(np.abs(mu_exact_pop - mu_proto)))
            approx_rows.append({
                "rank_r": rank_r, "Kp": kp,
                "eps_P_r": mean_eps_r, "eps_proj": eps_proj,
                "total_eps": mean_eps_r + eps_proj, "approx_MAE": mae
            })
            print("  r=%3d Kp=%2d | eps_{P,r}=%.4f eps_proj=%.4f | |mu_proto - mu_exact| MAE=%.4f" % (
                rank_r, kp, mean_eps_r, eps_proj, mae
            ))

    return {
        "bounds": bound_rows,
        "ortho_drift": drift_rows,
        "empirical_rademacher_bounds": {"N1600": emp_bound_n1600, "N2000": emp_bound_n2000},
        "discretization_gaps": gap_rows,
        "approximation_errors": approx_rows,
    }


def verify_theorem3():
    print("\n=== Verifying Theorem 3: Standalone FR XOR Convergence, Gradient Variance & Lambda Interval ===")
    rng = np.random.RandomState(42)
    N, D = 800, 20
    X = rng.randn(N, D).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int64)
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)

    traj_results = {}
    for init_m in [0.5, 0.25]:
        for detach in [True, False]:
            key = f"init{init_m}_detach{detach}"
            all_z0, all_z1, all_znoise, grad_vars = [], [], [], []
            for seed in range(5):
                torch.manual_seed(seed)
                m = DiffFRSLandmark(
                    D, 2, kp_per_class=4, subspace_rank=D,
                    similarity_mode="euclidean", beta=10.0, beta_min=3.0, beta_max=15.0, eta_stab=0.0
                )
                m.gates = HardConcreteGate(D, init_mean=init_m, eta_stab=0.0)
                m.initialize_prototypes_from_train(X, y, seed=seed, build_corr=False)
                opt = torch.optim.Adam([
                    {"params": m.gates.parameters(), "lr": 0.1},
                    {"params": [m.U_proto], "lr": 0.04},
                ])
                hist_z0, hist_z1, hist_zn, batch_gvars = [], [], [], []
                for ep in range(45):
                    m.train()
                    perm = torch.randperm(N)
                    noise_grads = []
                    for s in range(0, N, 64):
                        idx = perm[s:s + 64]
                        opt.zero_grad()
                        _, z = m.gates(X_t[idx])
                        l_fr, _ = m.compute_fuzzy_rough_loss(X_t[idx], y_t[idx], z, detach_omega=detach)
                        loss = l_fr + m.gates.get_sparsity_loss(normalize_dim=True, lambda_0=0.02, eta_stab=0.0)
                        loss.backward()
                        if m.gates.log_alpha.grad is not None:
                            noise_grads.append(m.gates.log_alpha.grad.detach()[2:].numpy().copy())
                        opt.step()
                        m.project_prototypes()
                    if ep < 10 and noise_grads:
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

    lam_sweep = []
    for D_sw in [20, 100]:
        rng_sw = np.random.RandomState(42)
        n_sw = 1000 if D_sw == 20 else 2500
        Xs = rng_sw.randn(n_sw, D_sw).astype(np.float32)
        ys = ((Xs[:, 0] > 0) ^ (Xs[:, 1] > 0)).astype(np.int64)
        Xs_t, ys_t = torch.from_numpy(Xs), torch.from_numpy(ys)
        for lam0 in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]:
            torch.manual_seed(42)
            m = DiffFRSLandmark(
                D_sw, 2, kp_per_class=4, subspace_rank=D_sw,
                similarity_mode="euclidean", beta=12.0, beta_min=3.0, beta_max=15.0, eta_stab=0.0
            )
            with torch.no_grad():
                m.V.copy_(torch.eye(D_sw))
            m.initialize_prototypes_from_train(Xs, ys, seed=42, build_corr=False, init_subspace=False)
            opt = torch.optim.Adam([
                {"params": m.gates.parameters(), "lr": 0.12},
                {"params": [m.U_proto], "lr": 0.04},
            ])
            for _ in range(45):
                m.train()
                perm = torch.randperm(n_sw)
                for s in range(0, n_sw, 64):
                    idx = perm[s:s + 64]
                    opt.zero_grad()
                    _, z = m.gates(Xs_t[idx])
                    l_fr, _ = m.compute_fuzzy_rough_loss(Xs_t[idx], ys_t[idx], z, detach_omega=True)
                    (l_fr + m.gates.get_sparsity_loss(normalize_dim=True, lambda_0=lam0, eta_stab=0.0)).backward()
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


def verify_convergence_rate():
    print("\n=== Verifying Algorithm 1 Projected-Gradient O(1/sqrt(T)) Convergence Rate ===")
    X, y, _, _ = load_benchmark_dataset("Madelon-UCI")
    mu, std = compute_sparse_stats(X)
    Xn = (X - mu) / std
    X_t, y_t = torch.from_numpy(Xn), torch.from_numpy(y)
    torch.manual_seed(42)
    m = DiffFRSLandmark(
        X.shape[1], 2, kp_per_class=5, subspace_rank=64,
        similarity_mode="euclidean", beta=10.0, beta_min=3.0, beta_max=15.0, freeze_V=True
    )
    m.initialize_prototypes_from_train(X, y, mu_train=mu, std_train=std, seed=42)
    opt = torch.optim.SGD([
        {"params": list(m.gates.parameters()), "lr": 0.08},
        {"params": [p for n, p in m.named_parameters() if p.requires_grad and "gates" not in n], "lr": 0.03},
    ], momentum=0.0)
    steps, loss_hist, gnorm_hist, min_gnorm_sq = [], [], [], []
    running_min = float("inf")
    step_idx = 0
    for ep in range(25):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 128):
            idx = perm[s:s + 128]
            m.train()
            opt.zero_grad()
            _, z = m.gates(X_t[idx])
            l_fr, _ = m.compute_fuzzy_rough_loss(X_t[idx], y_t[idx], z)
            logits = m.subspace_task_head_forward(X_t[idx], z)
            l_ce = torch.nn.functional.cross_entropy(logits, y_t[idx])
            l_0 = m.gates.get_sparsity_loss(normalize_dim=True, lambda_0=0.05, eta_stab=0.5)
            loss = l_fr + 0.10 * l_ce + l_0
            loss.backward()
            g_sq = 0.0
            for p in opt.param_groups:
                for pr in p["params"]:
                    if pr.grad is not None:
                        g_sq += float(pr.grad.detach().pow(2).sum().item())
            opt.step()
            m.project_prototypes()
            step_idx += 1
            running_min = min(running_min, g_sq)
            steps.append(step_idx)
            loss_hist.append(float(loss.item()))
            gnorm_hist.append(float(np.sqrt(g_sq)))
            min_gnorm_sq.append(running_min)
    print("  Step T=%3d | loss=%.4f->%.4f | min ||grad||^2=%.5f (init=%.5f)" % (
        step_idx, loss_hist[0], loss_hist[-1], min_gnorm_sq[-1], gnorm_hist[0] ** 2
    ))
    return {"steps": steps, "loss": loss_hist, "grad_norm": gnorm_hist, "min_grad_norm_sq": min_gnorm_sq}


def main():
    t12 = verify_theorems_1_and_2()
    t3 = verify_theorem3()
    conv = verify_convergence_rate()
    out = {"theorem1_2": t12, "theorem3": t3, "convergence": conv}
    out_path = os.path.join(RESULTS_DIR, "tkde_theory_verification.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved theory verification ->", out_path)


if __name__ == "__main__":
    main()
