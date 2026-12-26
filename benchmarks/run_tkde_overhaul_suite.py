"""
Comprehensive IEEE TKDE Benchmark Execution Suite (Overhauled Edition):
  1. Domain-agnostic dataset descriptors across 11 genuine benchmarks
  2. 5-fold outer CV + matched multi-family (LGBM + LR) 3-fold inner CV tuning
     across 10 core benchmarks x 14 methods (including FMMNN-FRFS, mRMR, ReliefF,
     unscreened Block-HSIC, cardinality-matched ConcreteAE, and dynamic Cosine vs. Centered L2 grid)
  3. Reconciled Hard-Concrete gate thresholding evaluation (S_det = {j : z_det > 0.5} & overlap)
  4. D=100,000 (20News-Multi-100k) 5-fold CV across all 14 methods + subprocess RSS/Tracemalloc profiling
  5. Large-N (Covertype 581k, KDDCup99 494k) subprocess profiling + Covertype BalAcc / Macro-F1
  6. Label-noise robustness (0% vs 15% label flips on Madelon-UCI & Gisette) + Ablation + Beta sweep + Stats
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import shutil
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from scipy.sparse import issparse
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.tkde_selectors import (
    CORE_10_DATASETS,
    compute_dataset_descriptors,
    compute_heldout_fr_dependency,
    compute_nogueira_stability,
    compute_subset_redundancy,
    evaluate_subset_tuned,
    load_benchmark_dataset,
    load_epistatic_benchmark,
    run_block_hsic_lasso,
    run_catboost_selector,
    run_concrete_ae_selector,
    run_diff_frs_selector,
    run_fmmnn_frfs_selector,
    run_l1_lr_selector,
    run_lassonet_selector,
    run_lightgbm_selector,
    run_mi_selector,
    run_mrmr_selector,
    run_relieff_selector,
    run_stg_selector,
)
from algorithms.diff_frs_landmark import select_regime_metric

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ALL_13_METHODS = [
    "Diff-FRS-Landmark",
    "CE+L0",
    "STG",
    "LassoNet",
    "ConcreteAE",
    "Block-HSIC",
    "FMMNN-FRFS",
    "mRMR",
    "ReliefF",
    "CatBoost",
    "LightGBM",
    "L1-LR",
    "MI",
]


def _inner_balanced_multifamily_score(X_in, y_in, in_splits, fit_fn, cfg, k_tune=20, seed=42):
    """
    Multi-family inner-CV validation score (0.5 * Acc_LGBM + 0.5 * Acc_LR)
    to eliminate single-evaluator selection bias against linear models (Directive 5.1).
    """
    d = X_in.shape[1]
    sp = issparse(X_in)
    lgb_jobs = 1 if os.environ.get("TKDE_WORKER_PROCESS", "0") == "1" else -1
    sc_list = []
    for itr, iva in in_splits:
        res = fit_fn(X_in[itr], y_in[itr], cfg)
        s = res["ranks"][:min(k_tune, d)]
        Xtr_s = X_in[itr][:, s].toarray() if sp else np.asarray(X_in[itr][:, s], dtype=np.float32)
        Xva_s = X_in[iva][:, s].toarray() if sp else np.asarray(X_in[iva][:, s], dtype=np.float32)

        clf_lgb = lgb.LGBMClassifier(n_estimators=40, max_depth=6, n_jobs=lgb_jobs, verbose=-1, random_state=seed)
        clf_lgb.fit(Xtr_s, y_in[itr])
        acc_lgb = accuracy_score(y_in[iva], clf_lgb.predict(Xva_s))

        scaler = StandardScaler()
        Xtr_sc = scaler.fit_transform(Xtr_s)
        Xva_sc = scaler.transform(Xva_s)
        clf_lr = LogisticRegression(C=1.0, max_iter=150, tol=1e-2, random_state=seed)
        clf_lr.fit(Xtr_sc, y_in[itr])
        acc_lr = accuracy_score(y_in[iva], clf_lr.predict(Xva_sc))

        sc_list.append(0.5 * (acc_lgb + acc_lr))
    return float(np.mean(sc_list))


def select_with_inner_cv(method: str, X_tr, y_tr, num_classes: int, k_tune: int = 20, seed: int = 42, is_100k: bool = False):
    """
    Executes equal-budget (4-candidate) inner validation tuning using balanced multi-family scoring.
    Diff-FRS-Landmark selects cosine vs. centered L2 a priori via select_regime_metric(X_tr)
    and tunes (lambda_ce, lambda_0, beta, eta_stab) jointly with frozen V and two-tier group dedup.
    """
    n, d = X_tr.shape
    bs = 512 if n > 50000 else (64 if n < 400 else 128)
    max_b_in = 25 if n > 10000 else None
    max_b_full = 60 if n > 50000 else None  # M_max = 60 batches/epoch on Covertype & KDDCup99
    ep_in = 10 if d < 50000 else 6
    ep_full = 18 if n > 50000 else (25 if d < 50000 else 25)
    if is_100k:
        bs, max_b_in, max_b_full, ep_in, ep_full = 128, None, None, 6, 12

    in_cap = 2000 if (method == "CatBoost" and num_classes > 8) else 6000
    if n > in_cap:
        skf_s = StratifiedKFold(n_splits=max(2, n // in_cap), shuffle=True, random_state=seed)
        _, sub_idx = next(skf_s.split(np.zeros(n), y_tr))
        X_in, y_in = X_tr[sub_idx], y_tr[sub_idx]
    else:
        X_in, y_in = X_tr, y_tr

    if is_100k:
        sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        in_splits = list(sss_in.split(np.zeros(len(y_in)), y_in))
    else:
        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        in_splits = list(skf_in.split(np.zeros(len(y_in)), y_in))

    def tune_grid(cands, fit_fn):
        if len(cands) == 1:
            return cands[0]
        best_cfg, best_sc = cands[0], -1.0
        for cfg in cands:
            m_sc = _inner_balanced_multifamily_score(X_in, y_in, in_splits, fit_fn, cfg, k_tune=k_tune, seed=seed)
            if m_sc > best_sc:
                best_sc, best_cfg = m_sc, cfg
        return best_cfg

    kp_use = 10 if (num_classes == 2 and d >= 500) else 5

    if method == "Diff-FRS-Landmark":
        sim_mode = select_regime_metric(X_tr)
        # Unified 4-candidate grid covering lambda_ce in {0.0, 0.10} and eta_stab in {0.0, 0.5}
        cands = [
            (0.10, 0.05, 10.0, 0.5),
            (0.10, 0.15, 12.0, 0.0),
            (0.00, 0.02, 10.0, 0.5),
            (0.00, 0.08, 12.0, 0.0),
        ]
        best = tune_grid(cands, lambda x, y, c: run_diff_frs_selector(
            x, y, num_classes, lambda_ce=c[0], lambda_fr=1.0, lambda_0=c[1], beta=c[2],
            kp=kp_use, eta_stab=c[3], similarity_mode=sim_mode, freeze_V=True, group_dedup=True,
            num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        res = run_diff_frs_selector(
            X_tr, y_tr, num_classes, lambda_ce=best[0], lambda_fr=1.0, lambda_0=best[1], beta=best[2],
            kp=kp_use, eta_stab=best[3], similarity_mode=sim_mode, freeze_V=True, group_dedup=True,
            num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )
        res["selected_metric"] = sim_mode
        res["selected_lambda_ce"] = best[0]
        return res

    if method == "CE+L0":
        cands = [0.02, 0.05, 0.25, 1.0]
        best = tune_grid(cands, lambda x, y, c: run_diff_frs_selector(
            x, y, num_classes, lambda_ce=1.0, lambda_fr=0.0, lambda_0=c, beta=10.0,
            kp=kp_use, eta_stab=0.0, similarity_mode="cosine", freeze_V=True, group_dedup=False,
            num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_diff_frs_selector(
            X_tr, y_tr, num_classes, lambda_ce=1.0, lambda_fr=0.0, lambda_0=best, beta=10.0,
            kp=kp_use, eta_stab=0.0, similarity_mode="cosine", freeze_V=True, group_dedup=False,
            num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "STG":
        cands = [0.01, 0.02, 0.1, 0.5]
        best = tune_grid(cands, lambda x, y, c: run_stg_selector(
            x, y, num_classes, lam=c, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_stg_selector(
            X_tr, y_tr, num_classes, lam=best, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "LassoNet":
        cands = [0.005, 0.01, 0.05, 0.2]
        best = tune_grid(cands, lambda x, y, c: run_lassonet_selector(
            x, y, num_classes, lam=c, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_lassonet_selector(
            X_tr, y_tr, num_classes, lam=best, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "ConcreteAE":
        slots = min(k_tune, d)
        cands = [0.02, 0.05, 0.08, 0.12]
        best = tune_grid(cands, lambda x, y, c: run_concrete_ae_selector(
            x, y, num_classes, num_slots=slots, lr=c, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_concrete_ae_selector(
            X_tr, y_tr, num_classes, num_slots=slots, lr=best, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "Block-HSIC":
        cands = [0.002, 0.01, 0.05, 0.2]
        best = tune_grid(cands, lambda x, y, c: run_block_hsic_lasso(x, y, block_size=32, sub_n=1024, alpha=c, seed=seed))
        return run_block_hsic_lasso(X_tr, y_tr, block_size=32, sub_n=1024, alpha=best, seed=seed)

    if method == "FMMNN-FRFS":
        cands = [0.20, 0.35, 0.50, 0.65]
        best = tune_grid(cands, lambda x, y, c: run_fmmnn_frfs_selector(
            x, y, theta_hb=c, max_boxes=120, k_greedy=max(30, k_tune), seed=seed
        ))
        return run_fmmnn_frfs_selector(X_tr, y_tr, theta_hb=best, max_boxes=120, k_greedy=max(30, k_tune), seed=seed)

    if method == "mRMR":
        cands = [1e-4, 1e-3, 1e-2, 0.1]
        best = tune_grid(cands, lambda x, y, c: run_mrmr_selector(x, y, k_max=max(100, k_tune), reg_eps=c, seed=seed))
        return run_mrmr_selector(X_tr, y_tr, k_max=max(100, k_tune), reg_eps=best, seed=seed)

    if method == "ReliefF":
        cands = [3, 5, 10, 20]
        best = tune_grid(cands, lambda x, y, c: run_relieff_selector(x, y, n_samples=800, k_nn=c, seed=seed))
        return run_relieff_selector(X_tr, y_tr, n_samples=800, k_nn=best, seed=seed)

    if method == "CatBoost":
        cands = [3, 4, 5, 6]
        best = tune_grid(cands, lambda x, y, c: run_catboost_selector(x, y, num_classes, depth=c, iterations=50, seed=seed))
        return run_catboost_selector(X_tr, y_tr, num_classes, depth=best, iterations=100, seed=seed)

    if method == "LightGBM":
        cands = [(4, 0.10), (6, 0.10), (-1, 0.08), (-1, 0.12)]
        best = tune_grid(cands, lambda x, y, c: run_lightgbm_selector(x, y, max_depth=c[0], lr=c[1], n_estimators=60, seed=seed))
        return run_lightgbm_selector(X_tr, y_tr, max_depth=best[0], lr=best[1], n_estimators=120, seed=seed)

    if method == "L1-LR":
        cands = [0.05, 0.1, 0.5, 2.0]
        best = tune_grid(cands, lambda x, y, c: run_l1_lr_selector(x, y, C=c, seed=seed))
        return run_l1_lr_selector(X_tr, y_tr, C=best, seed=seed)

    if method == "MI":
        return run_mi_selector(X_tr, y_tr, seed=seed)

    raise ValueError(method)


def run_step1_descriptors():
    desc_path = os.path.join(RESULTS_DIR, "tkde_dataset_descriptors.csv")
    if os.path.exists(desc_path):
        df = pd.read_csv(desc_path)
        if len(df) == 11:
            print("\n=== Step 1: Loaded cached 11 Dataset Descriptors ===")
            return df
    print("\n=== Step 1: Computing Domain-Agnostic Dataset Descriptors (11 Benchmarks) ===")
    rows = []
    for ds in CORE_10_DATASETS + ["20News-Multi-100k"]:
        X, y, sp, tag = load_benchmark_dataset(ds)
        desc = compute_dataset_descriptors(ds, X, y, sp)
        desc["Regime"] = tag
        rows.append(desc)
    df = pd.DataFrame(rows)
    df.to_csv(desc_path, index=False)
    return df


def run_step2_main_5fold():
    print("\n=== Step 2: 5-Fold Nested CV across 10 Core Benchmarks x 13 Methods (k=20 + Threshold Verification + Curves) ===")
    fold_csv = os.path.join(RESULTS_DIR, "tkde_main_folds.csv")
    sum_csv = os.path.join(RESULTS_DIR, "tkde_main_summary.csv")
    curve_csv = os.path.join(RESULTS_DIR, "tkde_sparsity_curves.csv")

    curve_datasets = {"HAR", "Gisette", "Madelon-UCI", "20News-Pol"}
    fold_rows = []
    curve_rows = []
    done_pairs = set()
    if os.path.exists(fold_csv):
        prev = pd.read_csv(fold_csv)
        fold_rows = prev.to_dict("records")
        for r in fold_rows:
            done_pairs.add((r["Dataset"], r["Method"], int(r["Fold"])))
    if os.path.exists(curve_csv):
        curve_rows = pd.read_csv(curve_csv).to_dict("records")

    for ds in CORE_10_DATASETS:
        X, y, sp, tag = load_benchmark_dataset(ds)
        N, D = X.shape
        Kc = int(y.max() + 1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(N), y))
        k_list = [5, 10, 20, 35, 50] if D < 100 else [5, 10, 20, 50, 100]

        for m in ALL_13_METHODS:
            if all((ds, m, f) in done_pairs for f in range(5)):
                print(f"  [Skip cached] {ds} | {m}")
                continue
            t_start_m = time.perf_counter()
            for f, (tr, te) in enumerate(splits):
                if (ds, m, f) in done_pairs:
                    continue
                X_tr_f, y_tr_f = X[tr], y[tr]
                X_te_f, y_te_f = X[te], y[te]
                res = select_with_inner_cv(m, X_tr_f, y_tr_f, Kc, k_tune=20, seed=42 + f)
                ranks = res["ranks"]
                s20 = ranks[:20]
                nat_sel = res.get("natural_sel", [])
                nat_k = len(nat_sel)
                ov_20 = (len(set(s20) & set(nat_sel)) / 20.0) if nat_k > 0 else 0.0

                ev20, best_cfgs = evaluate_subset_tuned(X_tr_f, y_tr_f, X_te_f, y_te_f, s20, sp, seed=42 + f, return_cfgs=True)
                rho20 = compute_subset_redundancy(X_te_f, s20, sp, seed=42 + f)
                gam20 = compute_heldout_fr_dependency(X_tr_f, y_tr_f, X_te_f, y_te_f, s20, sp, seed=42 + f)

                lgbm_nat, lsvm_nat = np.nan, np.nan
                if m in ("Diff-FRS-Landmark", "CE+L0"):
                    s_nat = nat_sel if nat_k > 0 else [ranks[0]]
                    if len(s_nat) > 150:
                        s_nat = ranks[:150]
                    ev_nat = evaluate_subset_tuned(X_tr_f, y_tr_f, X_te_f, y_te_f, s_nat, sp, seed=42 + f, tuned_cfgs=best_cfgs)
                    lgbm_nat, lsvm_nat = ev_nat["LGBM"], ev_nat["LSVM"]

                fold_rows.append({
                    "Dataset": ds, "Regime": tag, "Method": m, "Fold": f, "k": 20,
                    "Subset_Indices": json.dumps(s20),
                    "Natural_k": nat_k, "Gate_Overlap_k20": ov_20,
                    "Selected_Metric": res.get("selected_metric", "n/a"),
                    "Selected_Lambda_CE": res.get("selected_lambda_ce", np.nan),
                    "Ortho_Drift": res.get("ortho_drift", np.nan),
                    "LGBM_Nat": lgbm_nat, "LSVM_Nat": lsvm_nat,
                    "Time_s": res["time_s"], "GFLOPs": res["gflops"],
                    "RF": ev20["RF"], "LGBM": ev20["LGBM"], "LSVM": ev20["LSVM"], "LR": ev20["LR"],
                    "Redundancy_rho": rho20, "HeldOut_Gamma": gam20,
                })

                if ds in curve_datasets:
                    for kv in k_list:
                        if kv == 20:
                            evk, rhok, gamk = ev20, rho20, gam20
                        else:
                            sk = ranks[:min(kv, D)]
                            evk = evaluate_subset_tuned(X_tr_f, y_tr_f, X_te_f, y_te_f, sk, sp, seed=42 + f, tuned_cfgs=best_cfgs)
                            rhok = compute_subset_redundancy(X_te_f, sk, sp, seed=42 + f)
                            gamk = compute_heldout_fr_dependency(X_tr_f, y_tr_f, X_te_f, y_te_f, sk, sp, seed=42 + f)
                        curve_rows.append({
                            "Dataset": ds, "Method": m, "Fold": f, "k": min(kv, D),
                            "RF": evk["RF"], "LGBM": evk["LGBM"], "LSVM": evk["LSVM"], "LR": evk["LR"],
                            "Redundancy_rho": rhok, "HeldOut_Gamma": gamk,
                        })
                del X_tr_f, y_tr_f, X_te_f, y_te_f, res
                gc.collect()

            pd.DataFrame(fold_rows).drop_duplicates(subset=["Dataset", "Method", "Fold"]).to_csv(fold_csv, index=False)
            if curve_rows:
                pd.DataFrame(curve_rows).drop_duplicates(subset=["Dataset", "Method", "Fold", "k"]).to_csv(curve_csv, index=False)
            sub_df = pd.DataFrame([r for r in fold_rows if r["Dataset"] == ds and r["Method"] == m])
            print("  %-14s %-18s | LGBM=%.2f+-%.2f RF=%.2f LSVM=%.2f LR=%.2f | rho=%.3f | %.2fs" % (
                ds, m, sub_df["LGBM"].mean(), sub_df["LGBM"].std(),
                sub_df["RF"].mean(), sub_df["LSVM"].mean(), sub_df["LR"].mean(),
                sub_df["Redundancy_rho"].mean(), time.perf_counter() - t_start_m
            ), flush=True)
            gc.collect()
        del X, y, splits
        gc.collect()

    df_f = pd.DataFrame(fold_rows)
    desc_df = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_dataset_descriptors.csv"))
    sum_rows = []
    for ds in CORE_10_DATASETS:
        D_val = int(desc_df.loc[desc_df["Dataset"] == ds, "D"].iloc[0])
        for m in ALL_13_METHODS:
            g = df_f[(df_f["Dataset"] == ds) & (df_f["Method"] == m)]
            subsets = [json.loads(s) for s in g["Subset_Indices"].tolist()]
            phi, ci95 = compute_nogueira_stability(subsets, D_val)
            sum_rows.append({
                "Dataset": ds, "Method": m, "k": 20,
                "RF_mean": g["RF"].mean(), "RF_std": g["RF"].std(),
                "LGBM_mean": g["LGBM"].mean(), "LGBM_std": g["LGBM"].std(),
                "LSVM_mean": g["LSVM"].mean(), "LSVM_std": g["LSVM"].std(),
                "LR_mean": g["LR"].mean(), "LR_std": g["LR"].std(),
                "Phi": phi, "Phi_CI95": ci95,
                "Redundancy_mean": g["Redundancy_rho"].mean(), "Redundancy_std": g["Redundancy_rho"].std(),
                "Gamma_mean": g["HeldOut_Gamma"].mean(), "Gamma_std": g["HeldOut_Gamma"].std(),
                "Natural_k_mean": g["Natural_k"].mean(),
                "Gate_Overlap_mean": g["Gate_Overlap_k20"].mean(),
                "LGBM_Nat_mean": g["LGBM_Nat"].mean(),
                "Time_mean_s": g["Time_s"].mean(), "Time_std_s": g["Time_s"].std(),
                "GFLOPs_mean": g["GFLOPs"].mean(),
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(sum_csv, index=False)
    print("Saved 10-benchmark summary ->", sum_csv)
    return df_f, df_sum


def _profile_method_subprocess(dataset_name: str, method: str, k_tune: int, is_100k: bool):
    """Spawns isolated python subprocess to measure exact OS Peak RSS & tracemalloc Peak Heap."""
    code = f"""
import ctypes, json, tracemalloc, sys, warnings
from ctypes import wintypes
warnings.filterwarnings("ignore")
sys.path.insert(0, r"{_ROOT}")
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import numpy as np
from benchmarks.tkde_selectors import load_benchmark_dataset
from benchmarks.run_tkde_overhaul_suite import select_with_inner_cv

class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

def peak_rss():
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    p = PMC(); p.cb = ctypes.sizeof(p)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.PeakWorkingSetSize / (1024.0 * 1024.0)

X, y, sp, _ = load_benchmark_dataset("{dataset_name}")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(skf.split(np.zeros(X.shape[0]), y))
tracemalloc.start()
res = select_with_inner_cv("{method}", X[tr], y[tr], int(y.max()+1), k_tune={k_tune}, seed=42, is_100k={is_100k})
_, tm_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(json.dumps({{"Method": "{method}", "Tracemalloc_MB": round(tm_peak/(1024**2), 2), "Host_Peak_RSS_MB": round(peak_rss(), 2), "Fold0_Time_s": round(res["time_s"], 2), "GFLOPs": round(res["gflops"], 2)}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    for line in p.stdout.strip().splitlines()[::-1]:
        if line.strip().startswith("{"):
            return json.loads(line.strip())
    raise RuntimeError(p.stderr)


def run_step3_d100k_and_largen():
    print("\n=== Step 3: D=100,000 (20News-Multi-100k) 5-Fold CV + Large-N Profiling across all 13 Methods ===")
    X, y, sp, _ = load_benchmark_dataset("20News-Multi-100k")
    N, D = X.shape
    Kc = int(y.max() + 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(N), y))

    fold_csv = os.path.join(RESULTS_DIR, "tkde_d100k_folds.csv")
    sum_csv = os.path.join(RESULTS_DIR, "tkde_d100k_summary.csv")
    mem_json = os.path.join(RESULTS_DIR, "tkde_d100k_mem_profiles.json")

    rows = pd.read_csv(fold_csv).to_dict("records") if os.path.exists(fold_csv) else []
    done = {(r["Method"], int(r["Fold"])) for r in rows}
    mem_map = json.load(open(mem_json)) if os.path.exists(mem_json) else {}

    for m in ALL_13_METHODS:
        if m not in mem_map:
            mem_map[m] = _profile_method_subprocess("20News-Multi-100k", m, k_tune=100, is_100k=True)
            with open(mem_json, "w") as f:
                json.dump(mem_map, f, indent=2)
            print("  [Mem D=100k] %-18s | HostRSS=%.1f MB | Tracemalloc=%.1f MB | GFLOPs=%.2f" % (
                m, mem_map[m]["Host_Peak_RSS_MB"], mem_map[m]["Tracemalloc_MB"], mem_map[m]["GFLOPs"]
            ), flush=True)

        if all((m, f) in done for f in range(5)):
            continue
        for f, (tr, te) in enumerate(splits):
            if (m, f) in done:
                continue
            res = select_with_inner_cv(m, X[tr], y[tr], Kc, k_tune=100, seed=42 + f, is_100k=True)
            s100 = res["ranks"][:100]
            ev = evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], s100, sp, seed=42 + f)
            rho = compute_subset_redundancy(X[te], s100, sp, seed=42 + f)
            gam = compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], s100, sp, seed=42 + f)
            rows.append({
                "Method": m, "Fold": f, "k": 100, "Subset_Indices": json.dumps(s100),
                "Time_s": res["time_s"], "GFLOPs": res["gflops"],
                "RF": ev["RF"], "LGBM": ev["LGBM"], "LSVM": ev["LSVM"], "LR": ev["LR"],
                "Redundancy_rho": rho, "HeldOut_Gamma": gam,
            })
        pd.DataFrame(rows).to_csv(fold_csv, index=False)
        sub = pd.DataFrame([r for r in rows if r["Method"] == m])
        print("  [5-Fold D=100k] %-18s | LSVM=%.2f+-%.2f LR=%.2f LGBM=%.2f RF=%.2f Time=%.2fs" % (
            m, sub["LSVM"].mean(), sub["LSVM"].std(), sub["LR"].mean(), sub["LGBM"].mean(), sub["RF"].mean(), sub["Time_s"].mean()
        ), flush=True)

    df_d100k = pd.DataFrame(rows)
    s_rows = []
    for m in ALL_13_METHODS:
        g = df_d100k[df_d100k["Method"] == m]
        subsets = [json.loads(s) for s in g["Subset_Indices"].tolist()]
        phi, ci95 = compute_nogueira_stability(subsets, D)
        mm = mem_map[m]
        s_rows.append({
            "Method": m, "k": 100,
            "RF_mean": g["RF"].mean(), "RF_std": g["RF"].std(),
            "LGBM_mean": g["LGBM"].mean(), "LGBM_std": g["LGBM"].std(),
            "LSVM_mean": g["LSVM"].mean(), "LSVM_std": g["LSVM"].std(),
            "LR_mean": g["LR"].mean(), "LR_std": g["LR"].std(),
            "Phi": phi, "Phi_CI95": ci95,
            "Redundancy_mean": g["Redundancy_rho"].mean(),
            "Gamma_mean": g["HeldOut_Gamma"].mean(),
            "Time_mean_s": g["Time_s"].mean(), "Time_std_s": g["Time_s"].std(),
            "GFLOPs_mean": g["GFLOPs"].mean(),
            "Host_RSS_MB": mm["Host_Peak_RSS_MB"], "Tracemalloc_MB": mm["Tracemalloc_MB"],
        })
    pd.DataFrame(s_rows).to_csv(sum_csv, index=False)

    # Large-N Profiling (Covertype & KDDCup99) + Covertype BalAcc / Macro-F1 across all 13 methods
    largen_csv = os.path.join(RESULTS_DIR, "tkde_largen_profiles.csv")
    ln_rows = pd.read_csv(largen_csv).to_dict("records") if os.path.exists(largen_csv) else []
    done_ln = {(r["Dataset"], r["Method"]) for r in ln_rows}
    for ds_ln in ["Covertype", "KDDCup99"]:
        for m in ALL_13_METHODS:
            if (ds_ln, m) in done_ln:
                continue
            prof = _profile_method_subprocess(ds_ln, m, k_tune=20, is_100k=False)
            prof["Dataset"] = ds_ln
            ln_rows.append(prof)
            pd.DataFrame(ln_rows).to_csv(largen_csv, index=False)
            print("  [Large-N Mem] %-10s %-18s | RSS=%.1f MB | TM=%.1f MB | Time=%.2fs" % (
                ds_ln, m, prof["Host_Peak_RSS_MB"], prof["Tracemalloc_MB"], prof["Fold0_Time_s"]
            ), flush=True)

    df_main_folds = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_main_folds.csv"))
    X_cov, y_cov, _, _ = load_benchmark_dataset("Covertype")
    skf_cov = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cov_splits = list(skf_cov.split(np.zeros(len(y_cov)), y_cov))
    cov_imb_rows = []
    for m in ALL_13_METHODS:
        bacs, f1s = [], []
        for f, (tr, te) in enumerate(cov_splits):
            sub_s = json.loads(df_main_folds[(df_main_folds["Dataset"] == "Covertype") & (df_main_folds["Method"] == m) & (df_main_folds["Fold"] == f)]["Subset_Indices"].iloc[0])
            clf = lgb.LGBMClassifier(n_estimators=60, max_depth=-1, learning_rate=0.12, n_jobs=8, verbose=-1, random_state=42 + f)
            clf.fit(X_cov[tr][:, sub_s], y_cov[tr])
            yp = clf.predict(X_cov[te][:, sub_s])
            bacs.append(balanced_accuracy_score(y_cov[te], yp) * 100.0)
            f1s.append(f1_score(y_cov[te], yp, average="macro") * 100.0)
        cov_imb_rows.append({
            "Method": m, "CovType_BalAcc_mean": np.mean(bacs), "CovType_BalAcc_std": np.std(bacs),
            "CovType_MacroF1_mean": np.mean(f1s), "CovType_MacroF1_std": np.std(f1s),
        })
    pd.DataFrame(cov_imb_rows).to_csv(os.path.join(RESULTS_DIR, "tkde_covertype_imbalance.csv"), index=False)


def _holm_adjust(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, (m - rank_i) * float(p_vals[idx]))
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return adj


def _worker_init():
    os.environ["TKDE_WORKER_PROCESS"] = "1"
    os.environ["PYTHONWARNINGS"] = "ignore"
    torch.set_num_threads(1)


def _ablation_variant_worker(task):
    ds, vname, kw = task
    _worker_init()
    X, y, sp, _ = load_benchmark_dataset(ds)
    N, D = X.shape
    Kc = int(y.max() + 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(N), y))
    kp_u = 10 if (Kc == 2 and D >= 500) else 5
    bs_u = 64 if N < 400 else 128

    fold_ev, subsets, rhos, gams, drifts = [], [], [], [], []
    for f, (tr, te) in enumerate(splits):
        res = run_diff_frs_selector(X[tr], y[tr], Kc, kp=kp_u, num_epochs=25, batch_size=bs_u, seed=42 + f, **kw)
        s20 = res["ranks"][:20]
        subsets.append(s20)
        fold_ev.append(evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
        rhos.append(compute_subset_redundancy(X[te], s20, sp, seed=42 + f))
        gams.append(compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
        drifts.append(res.get("ortho_drift", 0.0))
    phi, ci95 = compute_nogueira_stability(subsets, D)
    ev_df = pd.DataFrame(fold_ev)
    return {
        "Dataset": ds, "Variant": vname,
        "RF_mean": ev_df["RF"].mean(), "RF_std": ev_df["RF"].std(),
        "LGBM_mean": ev_df["LGBM"].mean(), "LGBM_std": ev_df["LGBM"].std(),
        "LSVM_mean": ev_df["LSVM"].mean(), "LSVM_std": ev_df["LSVM"].std(),
        "LR_mean": ev_df["LR"].mean(), "LR_std": ev_df["LR"].std(),
        "Phi": phi, "Phi_CI95": ci95,
        "Redundancy_mean": np.mean(rhos), "Gamma_mean": np.mean(gams),
        "Ortho_Drift": np.mean(drifts),
    }


def _noise_task_worker(task):
    ds, eta, nm = task
    _worker_init()
    X, y, sp = load_epistatic_benchmark(ds)
    N, D = X.shape
    Kc = int(y.max() + 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(N), y))
    accs_lgb, accs_rf, subs = [], [], []
    for f, (tr, te) in enumerate(splits):
        rng = np.random.default_rng(100 + f)
        Xtr_corrupt = X[tr].copy()
        ytr_corrupt = y[tr].copy()
        if eta > 0.0:
            col_std = np.maximum(Xtr_corrupt.std(axis=0), 1e-4)
            norms = np.linalg.norm((Xtr_corrupt - Xtr_corrupt.mean(axis=0)) / col_std, axis=1)
            w_inst = np.exp(-0.5 * norms / max(1e-4, float(np.median(norms))))
            w_asym = np.where(ytr_corrupt == 0, 1.35, 0.65)
            p_raw = w_inst * w_asym
            p_flip = np.clip(eta * p_raw / max(1e-6, float(np.mean(p_raw))), 0.0, 0.85)
            flip_mask = rng.random(len(ytr_corrupt)) < p_flip
            ytr_corrupt[flip_mask] = 1 - ytr_corrupt[flip_mask]
            Xtr_corrupt = (Xtr_corrupt + rng.normal(0.0, eta, Xtr_corrupt.shape).astype(np.float32) * col_std).astype(np.float32)

        res = select_with_inner_cv(nm, Xtr_corrupt, ytr_corrupt, Kc, k_tune=20, seed=42 + f)
        s20 = res["ranks"][:20]
        subs.append(s20)
        ev = evaluate_subset_tuned(Xtr_corrupt, ytr_corrupt, X[te], y[te], s20, sp, seed=42 + f)
        accs_lgb.append(ev["LGBM"]); accs_rf.append(ev["RF"])
    phi, ci95 = compute_nogueira_stability(subs, D)
    return {
        "Dataset": ds, "Noise_Rate": eta, "Method": nm,
        "LGBM_mean": np.mean(accs_lgb), "LGBM_std": np.std(accs_lgb),
        "RF_mean": np.mean(accs_rf), "RF_std": np.std(accs_rf),
        "Phi": phi, "Phi_CI95": ci95,
    }


def run_step4_ablation_noise_and_beta():
    from concurrent.futures import as_completed
    n_workers = min(3, max(1, (os.cpu_count() or 2) - 1))
    print(f"\n=== Step 4: Parallelized Mechanistic Ablation, 6-Dataset Epistatic Noise Suite & Beta Sweep (workers={n_workers}) ===")
    abl_datasets = ["HAR", "Gisette", "Madelon-UCI", "20News-Pol"]
    variants = [
        ("Unified (Frozen V + Dedup)",   dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode=None)),
        ("CE+L0 (lambda_FR=0)",         dict(lambda_ce=1.00, lambda_fr=0.0, lambda_0=0.25, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=False, similarity_mode="cosine", eta_stab=0.0)),
        ("Standalone (lambda_CE=0)",    dict(lambda_ce=0.00, lambda_fr=1.0, lambda_0=0.02, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode=None)),
        ("Joint (lambda_CE=0.10)",      dict(lambda_ce=0.10, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode=None)),
        ("Learnable V (No Freeze)",     dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=False, group_dedup=True,  similarity_mode=None)),
        ("No Group Dedup",              dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=False, similarity_mode=None)),
        ("Live Omega_t (L2 No Det.)",   dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=False, use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode="euclidean")),
        ("No Corr-Laplacian (eta=0)",   dict(lambda_ce=0.00, lambda_fr=1.0, lambda_0=0.02, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode=None, eta_stab=0.0)),
        ("Fixed Global beta",           dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=True,  adaptive_beta=False, freeze_V=True,  group_dedup=True,  similarity_mode=None)),
        ("Unmasked LogSumExp",          dict(lambda_ce=0.05, lambda_fr=1.0, lambda_0=0.05, beta=10.0, detach_omega=True,  use_masked_lse=False, adaptive_beta=True,  freeze_V=True,  group_dedup=True,  similarity_mode=None)),
    ]
    abl_csv = os.path.join(RESULTS_DIR, "tkde_ablation.csv")
    abl_rows = pd.read_csv(abl_csv).to_dict("records") if os.path.exists(abl_csv) else []
    done_abl = {(r["Dataset"], r["Variant"]) for r in abl_rows}
    abl_tasks = [(ds, vname, kw) for ds in abl_datasets for vname, kw in variants if (ds, vname) not in done_abl]
    if abl_tasks:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
            futs = [pool.submit(_ablation_variant_worker, t) for t in abl_tasks]
            for fut in as_completed(futs):
                row = fut.result()
                abl_rows.append(row)
                done_abl.add((row["Dataset"], row["Variant"]))
                pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)
                print("  [Ablation] %-12s %-26s | LGBM=%.2f RF=%.2f Phi=%.3f rho=%.3f drift=%.2e" % (
                    row["Dataset"], row["Variant"], row["LGBM_mean"], row["RF_mean"], row["Phi"], row["Redundancy_mean"], row["Ortho_Drift"]
                ), flush=True)
    pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)

    # Expanded 6-Dataset Epistatic & Corrupted Noise Suite (0%, 10%, 20%, 30% asymmetric/instance-dependent label noise + feature corruption)
    noise_datasets = ["Madelon-UCI", "Arcene", "Epi-3Way-XOR", "Epi-PairSum", "Epi-CosXOR", "Epi-Ring-6D"]
    noise_levels = [0.00, 0.10, 0.20, 0.30]
    noise_methods = ["Diff-FRS-Landmark", "CE+L0", "FMMNN-FRFS", "mRMR", "ReliefF", "CatBoost", "LightGBM", "L1-LR"]
    noise_csv = os.path.join(RESULTS_DIR, "tkde_label_noise.csv")
    noise_rows = pd.read_csv(noise_csv).to_dict("records") if os.path.exists(noise_csv) else []
    done_noise = {(r["Dataset"], round(float(r["Noise_Rate"]), 2), r["Method"]) for r in noise_rows}
    noise_tasks = [
        (ds, eta, nm)
        for ds in noise_datasets for eta in noise_levels for nm in noise_methods
        if (ds, round(eta, 2), nm) not in done_noise
    ]
    if noise_tasks:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
            futs = [pool.submit(_noise_task_worker, t) for t in noise_tasks]
            for fut in as_completed(futs):
                row = fut.result()
                noise_rows.append(row)
                done_noise.add((row["Dataset"], round(float(row["Noise_Rate"]), 2), row["Method"]))
                pd.DataFrame(noise_rows).to_csv(noise_csv, index=False)
                print("  [EpiNoise %.0f%%] %-13s %-18s | RF=%.2f LGBM=%.2f Phi=%.3f" % (
                    row["Noise_Rate"] * 100, row["Dataset"], row["Method"], row["RF_mean"], row["LGBM_mean"], row["Phi"]
                ), flush=True)
    df_noise = pd.DataFrame(noise_rows)
    df_noise.to_csv(noise_csv, index=False)

    # Compute Holm-Bonferroni corrected Wilcoxon tests over all 24 (Dataset x Noise_Rate) & 18 noisy regimes
    noise_stats = {}
    comps = [m for m in noise_methods if m != "Diff-FRS-Landmark"]
    for subset_lbl, df_sub in [("all_24", df_noise), ("noisy_18", df_noise[df_noise["Noise_Rate"] > 0.0])]:
        piv_rf = df_sub.pivot(index=["Dataset", "Noise_Rate"], columns="Method", values="RF_mean")
        piv_lgb = df_sub.pivot(index=["Dataset", "Noise_Rate"], columns="Method", values="LGBM_mean")
        piv_phi = df_sub.pivot(index=["Dataset", "Noise_Rate"], columns="Method", values="Phi")
        for met_k, piv in [("RF_mean", piv_rf), ("LGBM_mean", piv_lgb), ("Phi", piv_phi)]:
            raw_p, diffs, wins = [], [], []
            for cm in comps:
                d_arr = piv["Diff-FRS-Landmark"].values - piv[cm].values
                diffs.append(float(np.mean(d_arr)))
                wins.append(int(np.sum(d_arr > 0)))
                try:
                    _, pv = wilcoxon(piv["Diff-FRS-Landmark"].values, piv[cm].values, alternative="greater")
                except Exception:
                    pv = 1.0
                raw_p.append(float(pv))
            holm_p = _holm_adjust(raw_p)
            noise_stats[f"{subset_lbl}_{met_k}"] = {
                cm: {
                    "mean_diff": diffs[i], "wins": wins[i], "n_conds": int(len(piv)),
                    "p_raw": raw_p[i], "p_holm": float(holm_p[i]),
                }
                for i, cm in enumerate(comps)
            }
    with open(os.path.join(RESULTS_DIR, "tkde_noise_holm.json"), "w") as f:
        json.dump(noise_stats, f, indent=2)

    # Temperature beta sensitivity sweep on HAR & Arcene (with clamped beta_max <= 15)
    beta_rows = []
    for ds in ["HAR", "Arcene"]:
        X, y, sp, _ = load_benchmark_dataset(ds)
        N, D = X.shape
        Kc = int(y.max() + 1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(N), y))
        for beta_v in [2.0, 5.0, 10.0, 12.0, 15.0]:
            for mode_lbl, lce, lam0 in [("Joint", 0.10, 0.05), ("Standalone", 0.0, 0.02)]:
                evs, subs, gams = [], [], []
                for f, (tr, te) in enumerate(splits):
                    res = run_diff_frs_selector(
                        X[tr], y[tr], Kc, lambda_ce=lce, lambda_fr=1.0, lambda_0=lam0, beta=beta_v,
                        adaptive_beta=False, freeze_V=True, group_dedup=True, kp=5, num_epochs=25, batch_size=(64 if N < 400 else 128), seed=42 + f
                    )
                    s20 = res["ranks"][:20]
                    subs.append(s20)
                    evs.append(evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
                    gams.append(compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
                phi, ci95 = compute_nogueira_stability(subs, D)
                ev_df = pd.DataFrame(evs)
                beta_rows.append({
                    "Dataset": ds, "Mode": mode_lbl, "beta": beta_v,
                    "LGBM_mean": ev_df["LGBM"].mean(), "LGBM_std": ev_df["LGBM"].std(),
                    "RF_mean": ev_df["RF"].mean(), "RF_std": ev_df["RF"].std(),
                    "Phi": phi, "Phi_CI95": ci95, "Gamma_mean": np.mean(gams),
                })
    pd.DataFrame(beta_rows).to_csv(os.path.join(RESULTS_DIR, "tkde_beta_sweep.csv"), index=False)


def run_step5_statistics():
    print("\n=== Step 5: Computing Friedman, Iman-Davenport, Nemenyi CD, Holm-Bonferroni & Wilcoxon Tests ===")
    df_sum = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_main_summary.csv"))
    ds_list = CORE_10_DATASETS
    m_list = ALL_13_METHODS
    n_ds, k_m = len(ds_list), len(m_list)

    stats_out = {"n_datasets": n_ds, "k_methods": k_m, "methods": m_list}
    for metric, higher_better in [("LGBM_mean", True), ("RF_mean", True), ("LSVM_mean", True), ("LR_mean", True), ("Phi", True), ("Gamma_mean", True)]:
        mat = np.zeros((n_ds, k_m))
        for i, ds in enumerate(ds_list):
            for j, m in enumerate(m_list):
                mat[i, j] = float(df_sum.loc[(df_sum["Dataset"] == ds) & (df_sum["Method"] == m), metric].iloc[0])
        chi2, p_fri = friedmanchisquare(*[mat[:, j] for j in range(k_m)])
        ranks = np.array([rankdata(-row if higher_better else row) for row in mat])
        mean_ranks = ranks.mean(axis=0)
        f_f = ((n_ds - 1) * chi2) / max(1e-12, n_ds * (k_m - 1) - chi2)
        q_alpha = studentized_range.ppf(0.95, k_m, np.inf) / np.sqrt(2.0)
        cd = float(q_alpha * np.sqrt(k_m * (k_m + 1) / (6.0 * n_ds)))

        wil_diff = {}
        raw_ps, cmp_names = [], []
        for j, m in enumerate(m_list):
            if j != 0:
                try:
                    _, p_w = wilcoxon(mat[:, 0], mat[:, j])
                except Exception:
                    p_w = 1.0
                wil_diff[m] = {"diff_mean": float((mat[:, 0] - mat[:, j]).mean()), "p_value": float(p_w)}
                raw_ps.append(float(p_w)); cmp_names.append(m)
        holm_ps = _holm_adjust(raw_ps)
        for idx, m in enumerate(cmp_names):
            wil_diff[m]["p_holm"] = float(holm_ps[idx])

        stats_out[metric] = {
            "friedman_chi2": float(chi2), "friedman_p": float(p_fri),
            "iman_davenport_F": float(f_f), "nemenyi_CD_005": cd,
            "mean_ranks": {m_list[j]: float(mean_ranks[j]) for j in range(k_m)},
            "wilcoxon_unified": wil_diff,
        }
        print("  Metric=%-10s chi2=%.2f p=%.2e CD=%.3f | UnifiedRank=%.2f CE+L0Rank=%.2f" % (
            metric, chi2, p_fri, cd, mean_ranks[0], mean_ranks[1]
        ))

    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    return stats_out


def _prepare_cache_lookup(recompute_baselines: bool, refresh_proposed: bool):
    """
    Default behavior: preserve all 12 immutable baseline entries already present on disk
    (in results/ or saved_models/baseline_cache/, including summary & fold CSVs), skipping
    static baselines unless --recompute-baselines is passed.
    """
    base_cache = os.path.join(_ROOT, "saved_models", "baseline_cache")
    all_target_files = [
        "tkde_dataset_descriptors.csv", "tkde_main_folds.csv", "tkde_main_summary.csv",
        "tkde_sparsity_curves.csv", "tkde_d100k_folds.csv", "tkde_d100k_summary.csv",
        "tkde_100k_summary.csv", "tkde_d100k_mem_profiles.json", "tkde_largen_profiles.csv",
        "tkde_largen_summary.csv", "tkde_label_noise.csv", "tkde_noise_summary.csv",
    ]
    if recompute_baselines:
        for fn in all_target_files:
            p = os.path.join(RESULTS_DIR, fn)
            if os.path.exists(p) and fn != "tkde_dataset_descriptors.csv":
                os.remove(p)
        print("=== [--recompute-baselines] Cleared cached results; running all 13 methods from scratch ===")
        return

    for fn in all_target_files:
        dst = os.path.join(RESULTS_DIR, fn)
        src = os.path.join(base_cache, fn)
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copy2(src, dst)

    if refresh_proposed:
        for csv_name in ["tkde_main_folds.csv", "tkde_sparsity_curves.csv", "tkde_d100k_folds.csv", "tkde_largen_profiles.csv", "tkde_label_noise.csv"]:
            p = os.path.join(RESULTS_DIR, csv_name)
            if os.path.exists(p):
                df_c = pd.read_csv(p)
                if "Method" in df_c.columns:
                    df_c[df_c["Method"] != "Diff-FRS-Landmark"].to_csv(p, index=False)
        mem_p = os.path.join(RESULTS_DIR, "tkde_d100k_mem_profiles.json")
        if os.path.exists(mem_p):
            with open(mem_p) as f:
                mm = json.load(f)
            mm.pop("Diff-FRS-Landmark", None)
            with open(mem_p, "w") as f:
                json.dump(mm, f, indent=2)
        abl_p = os.path.join(RESULTS_DIR, "tkde_ablation.csv")
        if os.path.exists(abl_p):
            os.remove(abl_p)
        print("=== [Default --only-proposed + --refresh-proposed] Kept cached 12 baselines; refreshing Diff-FRS-Landmark ===")
    else:
        print("=== [Default --only-proposed cache lookup] Preserving cached baselines from results/ ===")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="IEEE TKDE Overhaul Benchmark Suite")
    parser.add_argument("--recompute-baselines", action="store_true",
                        help="Explicitly recompute all 12 static baselines instead of reusing cached results.")
    parser.add_argument("--only-proposed", action="store_true",
                        help="Invalidate only Diff-FRS-Landmark rows while preserving all 12 cached baselines (default cache lookup).")
    parser.add_argument("--refresh-proposed", action="store_true",
                        help="Re-run Diff-FRS-Landmark & ablations while keeping all 12 cached baselines.")
    args = parser.parse_args()
    _prepare_cache_lookup(
        recompute_baselines=args.recompute_baselines,
        refresh_proposed=(args.refresh_proposed or args.only_proposed),
    )

    run_step1_descriptors()
    run_step2_main_5fold()
    run_step3_d100k_and_largen()
    run_step4_ablation_noise_and_beta()
    run_step5_statistics()
    print("\n=== ALL 13-METHOD UNIFIED TKDE OVERHAUL BENCHMARKS COMPLETE ===")


if __name__ == "__main__":
    main()
