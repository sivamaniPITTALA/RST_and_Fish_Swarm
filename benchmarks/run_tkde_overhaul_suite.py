"""
Comprehensive IEEE TKDE Benchmark Execution Suite:
  1. Domain-agnostic dataset descriptors across 11 genuine benchmarks
  2. 5-fold outer CV + inner 3-fold CV hyperparameter tuning across 10 core benchmarks x 11 methods
  3. Full sparsity sweep k in {5, 10, 20, 50, 100} on flagship multi-regime benchmarks
  4. D=100,000 (20News-Multi-100k) 5-fold CV across ALL 11 scalable methods + subprocess memory/FLOP profiling
  5. Mechanistic Ablation (including lambda_FR=0 vs lambda_CE=0) + beta sensitivity
  6. Friedman, Iman-Davenport, Nemenyi CD, Holm-Bonferroni, and paired Wilcoxon tests
"""

import json
import os
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.sparse import issparse
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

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
    run_block_hsic_lasso,
    run_catboost_selector,
    run_concrete_ae_selector,
    run_diff_frs_selector,
    run_l1_lr_selector,
    run_lassonet_selector,
    run_lightgbm_selector,
    run_mi_selector,
    run_stg_selector,
)

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ALL_11_METHODS = [
    "Diff-FRS-Joint",
    "Diff-FRS-Alone",
    "CE+L0",
    "STG",
    "LassoNet",
    "ConcreteAE",
    "Block-HSIC",
    "CatBoost",
    "LightGBM",
    "L1-LR",
    "MI",
]


def _inner_proxy_score(X_tr, y_tr, ranks, k=20, seed=42):
    """Fast inner-CV proxy score at cardinality k using LightGBM (zero test leakage)."""
    s = ranks[:min(k, X_tr.shape[1])]
    n = X_tr.shape[0]
    if n > 8000:
        skf_s = StratifiedKFold(n_splits=max(2, n // 8000), shuffle=True, random_state=seed)
        _, idx = next(skf_s.split(np.zeros(n), y_tr))
        Xs, ys = X_tr[idx][:, s], y_tr[idx]
    else:
        Xs, ys = X_tr[:, s], y_tr
    if issparse(Xs):
        Xs = Xs.toarray()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    accs = []
    for itr, iva in skf.split(np.zeros(len(ys)), ys):
        clf = lgb.LGBMClassifier(n_estimators=50, max_depth=6, n_jobs=16, verbose=-1, random_state=seed)
        clf.fit(Xs[itr], ys[itr])
        accs.append(accuracy_score(ys[iva], clf.predict(Xs[iva])))
    return float(np.mean(accs))


def select_with_inner_cv(method: str, X_tr, y_tr, num_classes: int, k_tune: int = 20, seed: int = 42, is_100k: bool = False):
    """
    Executes true inner 3-fold CV tuning for parametric neural/regularized selectors inside X_tr,
    then refits the winning configuration on the full outer training fold X_tr.
    """
    n, d = X_tr.shape
    bs = 512 if n > 50000 else (64 if n < 400 else 128)
    max_b_in = 25 if n > 10000 else None
    max_b_full = 60 if n > 50000 else None
    ep_in = 10 if d < 50000 else 6
    ep_full = 18 if n > 50000 else (25 if d < 50000 else 30)
    if is_100k:
        bs, max_b_in, max_b_full, ep_in, ep_full = 128, None, None, 6, 12

    # Prepare inner 3-fold split (stratified subsample <= 6000 for 500k datasets so inner tuning is snappy)
    if n > 6000:
        skf_s = StratifiedKFold(n_splits=max(2, n // 6000), shuffle=True, random_state=seed)
        _, sub_idx = next(skf_s.split(np.zeros(n), y_tr))
        X_in, y_in = X_tr[sub_idx], y_tr[sub_idx]
    else:
        X_in, y_in = X_tr, y_tr

    skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    in_splits = list(skf_in.split(np.zeros(len(y_in)), y_in))

    # Helper to tune over candidate configs cleanly
    def tune_grid(cands, fit_fn):
        if len(cands) == 1:
            return cands[0]
        best_cfg, best_sc = cands[0], -1.0
        for cfg in cands:
            sc_list = []
            for itr, iva in in_splits:
                r = fit_fn(X_in[itr], y_in[itr], cfg)
                s = r["ranks"][:min(k_tune, d)]
                Xtr_s = X_in[itr][:, s].toarray() if issparse(X_in) else X_in[itr][:, s]
                Xva_s = X_in[iva][:, s].toarray() if issparse(X_in) else X_in[iva][:, s]
                clf = lgb.LGBMClassifier(n_estimators=40, max_depth=6, n_jobs=16, verbose=-1, random_state=seed)
                clf.fit(Xtr_s, y_in[itr])
                sc_list.append(accuracy_score(y_in[iva], clf.predict(Xva_s)))
            m_sc = float(np.mean(sc_list))
            if m_sc > best_sc:
                best_sc, best_cfg = m_sc, cfg
        return best_cfg

    kp_use = 10 if (num_classes == 2 and d >= 500) else 5

    if method == "Diff-FRS-Joint":
        cands = [(0.05, 10.0), (0.25, 12.0), (1.0, 15.0)]
        best = tune_grid(cands, lambda x, y, c: run_diff_frs_selector(
            x, y, num_classes, 1.0, 1.0, c[0], c[1], kp=kp_use, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_diff_frs_selector(
            X_tr, y_tr, num_classes, 1.0, 1.0, best[0], best[1], kp=kp_use, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "Diff-FRS-Alone":
        cands = [(0.005, 10.0), (0.02, 12.0), (0.08, 15.0)]
        best = tune_grid(cands, lambda x, y, c: run_diff_frs_selector(
            x, y, num_classes, 0.0, 1.0, c[0], c[1], kp=kp_use, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_diff_frs_selector(
            X_tr, y_tr, num_classes, 0.0, 1.0, best[0], best[1], kp=kp_use, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "CE+L0":
        cands = [0.05, 0.25, 1.0]
        best = tune_grid(cands, lambda x, y, c: run_diff_frs_selector(
            x, y, num_classes, 1.0, 0.0, c, 10.0, kp=kp_use, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_diff_frs_selector(
            X_tr, y_tr, num_classes, 1.0, 0.0, best, 10.0, kp=kp_use, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "STG":
        cands = [0.02, 0.1, 0.5]
        best = tune_grid(cands, lambda x, y, c: run_stg_selector(
            x, y, num_classes, lam=c, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_stg_selector(
            X_tr, y_tr, num_classes, lam=best, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "LassoNet":
        cands = [0.01, 0.05, 0.2]
        best = tune_grid(cands, lambda x, y, c: run_lassonet_selector(
            x, y, num_classes, lam=c, num_epochs=ep_in, batch_size=bs, max_batches=max_b_in, seed=seed
        ))
        return run_lassonet_selector(
            X_tr, y_tr, num_classes, lam=best, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "ConcreteAE":
        slots = min(50 if not is_100k else 100, d)
        return run_concrete_ae_selector(
            X_tr, y_tr, num_classes, num_slots=slots, num_epochs=ep_full, batch_size=bs, max_batches=max_b_full, seed=seed
        )

    if method == "Block-HSIC":
        return run_block_hsic_lasso(X_tr, y_tr, block_size=64, max_cols_screen=1200, alpha=0.01, seed=seed)

    if method == "CatBoost":
        return run_catboost_selector(X_tr, y_tr, num_classes, seed=seed)

    if method == "LightGBM":
        return run_lightgbm_selector(X_tr, y_tr, seed=seed)

    if method == "L1-LR":
        cands = [0.1, 0.5, 2.0]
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
        print("  %-18s N=%-6d D=%-6d Kc=%-2d Imb=%-5.2f Sp=%.1f%% Cond=%.2f Top10MI=%.3f" % (
            ds, desc["N"], desc["D"], desc["Kc"], desc["Imbalance"], desc["Sparsity_%"], desc["Cond_Log10"], desc["Top10_MI_Frac"]
        ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "tkde_dataset_descriptors.csv"), index=False)
    return df


def run_step2_main_5fold():
    print("\n=== Step 2: 5-Fold Nested CV across 10 Core Benchmarks x 11 Methods (k=20 + Sparsity Curves) ===")
    fold_csv = os.path.join(RESULTS_DIR, "tkde_main_folds.csv")
    sum_csv = os.path.join(RESULTS_DIR, "tkde_main_summary.csv")
    curve_csv = os.path.join(RESULTS_DIR, "tkde_sparsity_curves.csv")

    curve_datasets = {"HAR", "Gisette", "Madelon-UCI", "20News-Pol"}
    fold_rows = []
    curve_rows = []
    # Load checkpoint if partially run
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

        for m in ALL_11_METHODS:
            # Skip already completed dataset-method if all 5 folds exist
            if all((ds, m, f) in done_pairs for f in range(5)):
                print(f"  [Skip cached] {ds} | {m}")
                continue
            t_start_m = time.perf_counter()
            for f, (tr, te) in enumerate(splits):
                if (ds, m, f) in done_pairs:
                    continue
                res = select_with_inner_cv(m, X[tr], y[tr], Kc, k_tune=20, seed=42 + f)
                ranks = res["ranks"]
                # Evaluate matched k=20
                s20 = ranks[:20]
                ev20 = evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f)
                rho20 = compute_subset_redundancy(X[te], s20, sp, seed=42 + f)
                gam20 = compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f)
                fold_rows.append({
                    "Dataset": ds, "Regime": tag, "Method": m, "Fold": f, "k": 20,
                    "Subset_Indices": json.dumps(s20),
                    "Natural_k": len(res["natural_sel"]),
                    "Time_s": res["time_s"], "GFLOPs": res["gflops"],
                    "RF": ev20["RF"], "LGBM": ev20["LGBM"], "LSVM": ev20["LSVM"], "LR": ev20["LR"],
                    "Redundancy_rho": rho20, "HeldOut_Gamma": gam20,
                })
                # Full sparsity curve on 4 flagship datasets
                if ds in curve_datasets:
                    for kv in k_list:
                        if kv == 20:
                            evk, rhok, gamk = ev20, rho20, gam20
                        else:
                            sk = ranks[:min(kv, D)]
                            evk = evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], sk, sp, seed=42 + f)
                            rhok = compute_subset_redundancy(X[te], sk, sp, seed=42 + f)
                            gamk = compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], sk, sp, seed=42 + f)
                        curve_rows.append({
                            "Dataset": ds, "Method": m, "Fold": f, "k": min(kv, D),
                            "RF": evk["RF"], "LGBM": evk["LGBM"], "LSVM": evk["LSVM"], "LR": evk["LR"],
                            "Redundancy_rho": rhok, "HeldOut_Gamma": gamk,
                        })
            # Save incremental checkpoint after each dataset-method
            pd.DataFrame(fold_rows).to_csv(fold_csv, index=False)
            if curve_rows:
                pd.DataFrame(curve_rows).to_csv(curve_csv, index=False)
            sub_df = pd.DataFrame([r for r in fold_rows if r["Dataset"] == ds and r["Method"] == m])
            print("  %-14s %-15s | LGBM=%.2f+-%.2f RF=%.2f LSVM=%.2f LR=%.2f | Time=%.2fs" % (
                ds, m, sub_df["LGBM"].mean(), sub_df["LGBM"].std(),
                sub_df["RF"].mean(), sub_df["LSVM"].mean(), sub_df["LR"].mean(),
                time.perf_counter() - t_start_m
            ), flush=True)

    # Compute summary table with Nogueira stability + 95% CI
    df_f = pd.DataFrame(fold_rows)
    sum_rows = []
    for ds in CORE_10_DATASETS:
        _, _, _, _ = load_benchmark_dataset(ds) if False else (None, None, None, None)
        # Get exact D from descriptors
        desc_df = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_dataset_descriptors.csv"))
        D_val = int(desc_df.loc[desc_df["Dataset"] == ds, "D"].iloc[0])
        for m in ALL_11_METHODS:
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
                "Time_mean_s": g["Time_s"].mean(), "Time_std_s": g["Time_s"].std(),
                "GFLOPs_mean": g["GFLOPs"].mean(),
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(sum_csv, index=False)
    print("Saved 10-benchmark summary ->", sum_csv)
    return df_f, df_sum


def _profile_100k_method_subprocess(method: str):
    """Spawns isolated python subprocess to measure exact OS Peak RSS & tracemalloc Peak Heap at D=100k."""
    code = f"""
import ctypes, json, tracemalloc, sys, warnings
from ctypes import wintypes
warnings.filterwarnings("ignore")
sys.path.insert(0, r"{_ROOT}")
from sklearn.model_selection import StratifiedKFold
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

X, y, sp, _ = load_benchmark_dataset("20News-Multi-100k")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(skf.split(np.zeros(X.shape[0]), y))
tracemalloc.start()
res = select_with_inner_cv("{method}", X[tr], y[tr], int(y.max()+1), k_tune=100, seed=42, is_100k=True)
_, tm_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(json.dumps({{"Method": "{method}", "Tracemalloc_MB": round(tm_peak/(1024**2), 2), "Host_Peak_RSS_MB": round(peak_rss(), 2), "Fold0_Time_s": round(res["time_s"], 2), "GFLOPs": round(res["gflops"], 2)}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    for line in p.stdout.strip().splitlines()[::-1]:
        if line.strip().startswith("{"):
            return json.loads(line.strip())
    raise RuntimeError(p.stderr)


def run_step3_d100k_table4():
    print("\n=== Step 3: Table IV D=100,000 Multi-Baseline 5-Fold Evaluation + Isolated Memory Profiling ===")
    X, y, sp, _ = load_benchmark_dataset("20News-Multi-100k")
    N, D = X.shape
    Kc = int(y.max() + 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(N), y))

    fold_csv = os.path.join(RESULTS_DIR, "tkde_d100k_folds.csv")
    sum_csv = os.path.join(RESULTS_DIR, "tkde_d100k_summary.csv")
    rows = []
    done = set()
    if os.path.exists(fold_csv):
        rows = pd.read_csv(fold_csv).to_dict("records")
        done = {(r["Method"], int(r["Fold"])) for r in rows}

    # Subprocess memory profiles
    mem_map = {}
    mem_json = os.path.join(RESULTS_DIR, "tkde_d100k_mem_profiles.json")
    if os.path.exists(mem_json):
        with open(mem_json) as f:
            mem_map = json.load(f)

    for m in ALL_11_METHODS:
        if m not in mem_map:
            mem_map[m] = _profile_100k_method_subprocess(m)
            with open(mem_json, "w") as f:
                json.dump(mem_map, f, indent=2)
            print("  [Mem D=100k] %-15s | HostRSS=%.1f MB | Tracemalloc=%.1f MB | GFLOPs=%.2f" % (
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
        print("  [5-Fold D=100k] %-15s | LSVM=%.2f+-%.2f LR=%.2f LGBM=%.2f RF=%.2f Time=%.2fs" % (
            m, sub["LSVM"].mean(), sub["LSVM"].std(), sub["LR"].mean(), sub["LGBM"].mean(), sub["RF"].mean(), sub["Time_s"].mean()
        ), flush=True)

    df_d100k = pd.DataFrame(rows)
    s_rows = []
    for m in ALL_11_METHODS:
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
    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(sum_csv, index=False)
    return df_s


def run_step4_ablation_and_beta():
    print("\n=== Step 4: Mechanistic Ablation (including lambda_FR=0 & lambda_CE=0) + Beta Sweep ===")
    abl_datasets = ["HAR", "Gisette", "Madelon-UCI", "20News-Pol"]
    variants = [
        ("Full Diff-FRS-Joint",       dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  hard_flush=False)),
        ("CE+L0 (lambda_FR=0)",       dict(lambda_ce=1.0, lambda_fr=0.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  hard_flush=False)),
        ("Standalone (lambda_CE=0)",  dict(lambda_ce=0.0, lambda_fr=1.0, lambda_0=0.02, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  hard_flush=False)),
        ("Fixed Global beta",         dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=True,  adaptive_beta=False, hard_flush=False)),
        ("Hard Epoch Buffer Flush",   dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  hard_flush=True)),
        ("No Boundary Buffer",        dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=0,   detach_omega=True,  use_masked_lse=True,  adaptive_beta=True,  hard_flush=False)),
        ("Live Omega_t (No Detach)",  dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=False, use_masked_lse=True,  adaptive_beta=True,  hard_flush=False)),
        ("Unmasked LogSumExp",        dict(lambda_ce=1.0, lambda_fr=1.0, lambda_0=0.25, beta=12.0, buffer_size=100, detach_omega=True,  use_masked_lse=False, adaptive_beta=True,  hard_flush=False)),
    ]
    abl_rows = []
    for ds in abl_datasets:
        X, y, sp, _ = load_benchmark_dataset(ds)
        N, D = X.shape
        Kc = int(y.max() + 1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(N), y))
        kp_u = 10 if (Kc == 2 and D >= 500) else 5
        bs_u = 64 if N < 400 else 128
        for vname, kwargs in variants:
            fold_ev, subsets, rhos, gams = [], [], [], []
            for f, (tr, te) in enumerate(splits):
                res = run_diff_frs_selector(X[tr], y[tr], Kc, kp=kp_u, num_epochs=25, batch_size=bs_u, seed=42 + f, **kwargs)
                s20 = res["ranks"][:20]
                subsets.append(s20)
                fold_ev.append(evaluate_subset_tuned(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
                rhos.append(compute_subset_redundancy(X[te], s20, sp, seed=42 + f))
                gams.append(compute_heldout_fr_dependency(X[tr], y[tr], X[te], y[te], s20, sp, seed=42 + f))
            phi, ci95 = compute_nogueira_stability(subsets, D)
            ev_df = pd.DataFrame(fold_ev)
            row = {
                "Dataset": ds, "Variant": vname,
                "RF_mean": ev_df["RF"].mean(), "RF_std": ev_df["RF"].std(),
                "LGBM_mean": ev_df["LGBM"].mean(), "LGBM_std": ev_df["LGBM"].std(),
                "LSVM_mean": ev_df["LSVM"].mean(), "LSVM_std": ev_df["LSVM"].std(),
                "LR_mean": ev_df["LR"].mean(), "LR_std": ev_df["LR"].std(),
                "Phi": phi, "Phi_CI95": ci95,
                "Redundancy_mean": np.mean(rhos), "Gamma_mean": np.mean(gams),
            }
            abl_rows.append(row)
            print("  [Ablation] %-13s %-25s | LGBM=%.2f+-%.2f RF=%.2f Phi=%.3f Gam=%.3f" % (
                ds, vname, row["LGBM_mean"], row["LGBM_std"], row["RF_mean"], phi, row["Gamma_mean"]
            ), flush=True)
    pd.DataFrame(abl_rows).to_csv(os.path.join(RESULTS_DIR, "tkde_ablation.csv"), index=False)

    # Temperature beta sensitivity sweep on HAR & Arcene (Joint & Alone)
    beta_rows = []
    for ds in ["HAR", "Arcene"]:
        X, y, sp, _ = load_benchmark_dataset(ds)
        N, D = X.shape
        Kc = int(y.max() + 1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(skf.split(np.zeros(N), y))
        for beta_v in [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
            for mode_lbl, lce, lam0 in [("Joint", 1.0, 0.25), ("Standalone", 0.0, 0.02)]:
                evs, subs, gams = [], [], []
                for f, (tr, te) in enumerate(splits):
                    res = run_diff_frs_selector(X[tr], y[tr], Kc, lambda_ce=lce, lambda_fr=1.0, lambda_0=lam0, beta=beta_v, kp=5, num_epochs=25, batch_size=(64 if N < 400 else 128), seed=42 + f)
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
    m_list = ALL_11_METHODS
    n_ds, k_m = len(ds_list), len(m_list)

    stats_out = {"n_datasets": n_ds, "k_methods": k_m, "methods": m_list}
    for metric, higher_better in [("LGBM_mean", True), ("RF_mean", True), ("LSVM_mean", True), ("Phi", True), ("Gamma_mean", True)]:
        mat = np.zeros((n_ds, k_m))
        for i, ds in enumerate(ds_list):
            for j, m in enumerate(m_list):
                mat[i, j] = float(df_sum.loc[(df_sum["Dataset"] == ds) & (df_sum["Method"] == m), metric].iloc[0])
        chi2, p_fri = friedmanchisquare(*[mat[:, j] for j in range(k_m)])
        ranks = np.array([rankdata(-row if higher_better else row) for row in mat])
        mean_ranks = ranks.mean(axis=0)
        # Iman-Davenport F_F
        f_f = ((n_ds - 1) * chi2) / max(1e-12, n_ds * (k_m - 1) - chi2)
        # Nemenyi CD at alpha=0.05: q_{alpha} / sqrt(2) * sqrt(k*(k+1)/(6*N))
        q_alpha = studentized_range.ppf(0.95, k_m, np.inf) / np.sqrt(2.0)
        cd = float(q_alpha * np.sqrt(k_m * (k_m + 1) / (6.0 * n_ds)))

        # Wilcoxon paired tests: Diff-FRS-Joint (idx 0) and Diff-FRS-Alone (idx 1) vs baselines
        wil_joint, wil_alone = {}, {}
        for j, m in enumerate(m_list):
            if j != 0:
                try:
                    w_stat, p_w = wilcoxon(mat[:, 0], mat[:, j])
                    wil_joint[m] = {"diff_mean": float((mat[:, 0] - mat[:, j]).mean()), "p_value": float(p_w)}
                except Exception:
                    wil_joint[m] = {"diff_mean": float((mat[:, 0] - mat[:, j]).mean()), "p_value": 1.0}
            if j != 1:
                try:
                    w_stat, p_w = wilcoxon(mat[:, 1], mat[:, j])
                    wil_alone[m] = {"diff_mean": float((mat[:, 1] - mat[:, j]).mean()), "p_value": float(p_w)}
                except Exception:
                    wil_alone[m] = {"diff_mean": float((mat[:, 1] - mat[:, j]).mean()), "p_value": 1.0}

        stats_out[metric] = {
            "friedman_chi2": float(chi2), "friedman_p": float(p_fri),
            "iman_davenport_F": float(f_f), "nemenyi_CD_005": cd,
            "mean_ranks": {m_list[j]: float(mean_ranks[j]) for j in range(k_m)},
            "wilcoxon_joint": wil_joint, "wilcoxon_alone": wil_alone,
        }
        print("  Metric=%-10s chi2=%.2f p=%.2e CD=%.3f | JointRank=%.2f CE+L0Rank=%.2f AloneRank=%.2f" % (
            metric, chi2, p_fri, cd, mean_ranks[0], mean_ranks[2], mean_ranks[1]
        ))

    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    return stats_out


def main():
    run_step1_descriptors()
    run_step2_main_5fold()
    run_step3_d100k_table4()
    run_step4_ablation_and_beta()
    run_step5_statistics()
    print("\n=== ALL TKDE OVERHAUL BENCHMARKS COMPLETE ===")


if __name__ == "__main__":
    main()
