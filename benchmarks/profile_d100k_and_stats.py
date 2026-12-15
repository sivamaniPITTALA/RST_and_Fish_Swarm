"""
Cleans PSO-RST / uncited NSB-FSA out of main baseline tables,
profiles D=100,000 systems metrics (OS Peak RSS, Tracemalloc, Wall-Clock Breakdown, GFLOPs)
in isolated subprocesses, regenerates Friedman/Nemenyi/Wilcoxon stats, and updates figures.
"""

import ctypes
from ctypes import wintypes
import json
import os
import subprocess
import sys
import time
import tracemalloc
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import DiffFRSLandmark, scipy_to_torch_coo

RESULTS_DIR = os.path.join(_ROOT, "results")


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


def get_peak_rss_mb():
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)


def profile_single_batch(B: int):
    ng = fetch_20newsgroups(
        subset="train",
        categories=["alt.atheism", "soc.religion.christian", "sci.space", "rec.autos"],
        remove=("headers", "footers", "quotes"),
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(skf.split(np.zeros(len(ng.target)), ng.target))
    vec = CountVectorizer(binary=True, ngram_range=(1, 3), max_features=100000, stop_words="english")
    X_tr_sp = vec.fit_transform([ng.data[i] for i in tr])
    X_te_sp = vec.transform([ng.data[i] for i in te])
    y_tr = ng.target[tr].astype(np.int64)
    y_te = ng.target[te].astype(np.int64)

    torch.manual_seed(42)
    np.random.seed(42)
    n_samples, D = X_tr_sp.shape
    mu_train = np.asarray(X_tr_sp.mean(axis=0)).ravel().astype(np.float32)
    ex2 = np.asarray(X_tr_sp.power(2).mean(axis=0)).ravel().astype(np.float32)
    std_train = np.sqrt(np.maximum(ex2 - mu_train ** 2, 1e-6)).astype(np.float32)
    mu_t = torch.tensor(mu_train)
    std_t = torch.tensor(std_train)
    y_t = torch.tensor(y_tr, dtype=torch.long)
    X_csr = X_tr_sp.tocsr()

    model = DiffFRSLandmark(num_features=D, num_classes=4, kp_per_class=5, buffer_size=30)
    model.initialize_prototypes_from_train(X_tr_sp, y_tr, mu_train=mu_train, std_train=std_train)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(42)

    tracemalloc.start()
    t_slice_s, t_fwd_s, t_bwd_s, t_buf_s = [], [], [], []
    for _ in range(3):
        tb0 = time.perf_counter()
        model.reset_epoch_boundary_buffer()
        model.train()
        s_slice = s_fwd = s_bwd = 0.0
        s_buf = time.perf_counter() - tb0
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, B):
            bi = perm[start:start + B]
            if len(bi) <= 1:
                continue
            t0 = time.perf_counter()
            bx = (scipy_to_torch_coo(X_csr[bi]).to_dense() - mu_t) / std_t
            by = y_t[bi]
            t1 = time.perf_counter()
            opt.zero_grad()
            logits, l_fr, l_0, _ = model(bx, by, std_t)
            loss = ce(logits, by) + 0.5 * l_fr + 0.005 * l_0
            t2 = time.perf_counter()
            loss.backward()
            opt.step()
            t3 = time.perf_counter()
            s_slice += (t1 - t0)
            s_fwd += (t2 - t1)
            s_bwd += (t3 - t2)
        t_slice_s.append(s_slice)
        t_fwd_s.append(s_fwd)
        t_bwd_s.append(s_bwd)
        t_buf_s.append(s_buf)

    _, heap_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_peak = get_peak_rss_mb()

    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(model.gates.log_alpha)
        zd = torch.clamp(s * (model.gates.zeta - model.gates.gamma) + model.gates.gamma, 0.0, 1.0).numpy()
    sel = np.where(zd > 0.5)[0].tolist()
    if not sel:
        sel = np.argsort(zd)[::-1][:5000].tolist()
    elif len(sel) > 5000:
        sel = sorted(sel, key=lambda j: -zd[j])[:5000]
    lr_acc = accuracy_score(y_te, LogisticRegression(max_iter=300).fit(X_tr_sp[:, sel], y_tr).predict(X_te_sp[:, sel])) * 100.0
    svm_acc = accuracy_score(y_te, LinearSVC(max_iter=1000, random_state=42).fit(X_tr_sp[:, sel], y_tr).predict(X_te_sp[:, sel])) * 100.0

    sec_ep = float(np.mean(np.array(t_slice_s) + np.array(t_fwd_s) + np.array(t_bwd_s) + np.array(t_buf_s)))
    # Analytical FLOPs per epoch:
    # Forward per sample: 2*K_eff*D (2D distance matmul) + 2*64*D (MLP layer1) + ~12*D (gating/norms)
    K_eff = 50
    fwd_flops_ep = n_samples * (2 * (K_eff * D + 64 * D) + 12 * D)
    tot_gflops_ep = 3.0 * fwd_flops_ep / 1e9  # Fwd + ~2x Backward

    print(json.dumps({
        "N_train": n_samples,
        "D": D,
        "Batch_Size": B,
        "Sec_Per_Epoch": round(sec_ep, 2),
        "Slice_Std_s": round(float(np.mean(t_slice_s)), 2),
        "Forward_s": round(float(np.mean(t_fwd_s)), 2),
        "Backward_Opt_s": round(float(np.mean(t_bwd_s)), 2),
        "Samples_Per_Sec": round(n_samples / sec_ep, 1),
        "Theor_2D_MB": round((B * D + 50 * D + 2 * B * 50) * 4 / 1e6, 2),
        "Tracemalloc_Peak_MB": round(heap_peak / (1024 * 1024), 2),
        "OS_Host_Peak_RSS_MB": round(rss_peak, 2),
        "GFLOPs_Per_Epoch": round(tot_gflops_ep, 2),
        "|S*|": len(sel),
        "LR_Acc_%": round(lr_acc, 2),
        "SVM_Acc_%": round(svm_acc, 2),
    }))


def clean_tables_and_recompute_stats():
    df_main = pd.read_csv(os.path.join(RESULTS_DIR, "ieee_tx_main_baselines.csv"))
    df_folds = pd.read_csv(os.path.join(RESULTS_DIR, "ieee_tx_nested_cv_folds.csv"))
    df_hd = pd.read_csv(os.path.join(RESULTS_DIR, "ieee_tx_hd_benchmarks.csv"))

    # Keep strictly the 7 published methods in main 10-fold CV and 4 scalable published methods in HD
    methods_7 = ["Diff-FRS-Landmark", "STG", "LassoNet", "CatBoost", "mRMR", "JMI", "MOEA/D-FRFS"]
    methods_4 = ["Diff-FRS-Landmark", "STG", "LassoNet", "CatBoost"]

    df_main = df_main[df_main["Method"].isin(methods_7)].copy()
    df_folds = df_folds[df_folds["Method"].isin(methods_7)].copy()
    df_hd = df_hd[df_hd["Method"].isin(methods_4)].copy()

    ds_order = ["Wine", "Breast Cancer", "SPECT Heart", "Madelon"]
    df_main["Dataset"] = pd.Categorical(df_main["Dataset"], categories=ds_order, ordered=True)
    df_main["Method"] = pd.Categorical(df_main["Method"], categories=methods_7, ordered=True)
    df_main = df_main.sort_values(["Dataset", "Method"]).reset_index(drop=True)

    df_main.to_csv(os.path.join(RESULTS_DIR, "ieee_tx_main_baselines.csv"), index=False)
    df_folds.to_csv(os.path.join(RESULTS_DIR, "ieee_tx_nested_cv_folds.csv"), index=False)
    df_hd.to_csv(os.path.join(RESULTS_DIR, "ieee_tx_hd_benchmarks.csv"), index=False)

    # Stats A: 7 published methods across N=4 core datasets
    mat7_rf = np.zeros((len(ds_order), len(methods_7)))
    mat7_ik = np.zeros((len(ds_order), len(methods_7)))
    for i, ds in enumerate(ds_order):
        for j, m in enumerate(methods_7):
            r = df_main[(df_main["Dataset"] == ds) & (df_main["Method"] == m)].iloc[0]
            mat7_rf[i, j] = r["RF_Acc_%"]
            mat7_ik[i, j] = r["Kuncheva"]

    f7_rf, p7_rf = friedmanchisquare(*[mat7_rf[:, j] for j in range(len(methods_7))])
    f7_ik, p7_ik = friedmanchisquare(*[mat7_ik[:, j] for j in range(len(methods_7))])
    rk7_rf = {methods_7[j]: round(float(np.mean(np.array([rankdata(-r) for r in mat7_rf])[:, j])), 3) for j in range(len(methods_7))}
    rk7_ik = {methods_7[j]: round(float(np.mean(np.array([rankdata(-r) for r in mat7_ik])[:, j])), 3) for j in range(len(methods_7))}
    # Nemenyi q_0.05 for k=7 is 2.949
    cd7 = 2.949 * np.sqrt(7 * 8 / (6.0 * len(ds_order)))

    # Stats B: 4 published scalable methods across ALL N=8 datasets
    comb_rows = []
    for _, r in df_main[df_main["Method"].isin(methods_4)].iterrows():
        comb_rows.append({"Dataset": r["Dataset"], "Method": r["Method"], "RF": r["RF_Acc_%"], "SVM": r["SVM_Acc_%"], "HGB": r["HistGB_Acc_%"]})
    for _, r in df_hd[df_hd["Method"].isin(methods_4)].iterrows():
        comb_rows.append({"Dataset": r["Dataset"], "Method": r["Method"], "RF": r["RF_Mean"], "SVM": r["SVM_Mean"], "HGB": r["HGB_Mean"]})
    df_comb = pd.DataFrame(comb_rows)
    ds_8 = ["Wine", "Breast Cancer", "SPECT Heart", "Madelon", "20News-Sci-1k", "20News-Comp-2k", "20News-Pol-4k", "Arcene-10k"]

    mat4_rf = np.zeros((len(ds_8), 4))
    mat4_svm = np.zeros((len(ds_8), 4))
    mat4_hgb = np.zeros((len(ds_8), 4))
    for i, ds in enumerate(ds_8):
        for j, m in enumerate(methods_4):
            r = df_comb[(df_comb["Dataset"] == ds) & (df_comb["Method"] == m)].iloc[0]
            mat4_rf[i, j] = r["RF"]
            mat4_svm[i, j] = r["SVM"]
            mat4_hgb[i, j] = r["HGB"]

    f4_rf, p4_rf = friedmanchisquare(*[mat4_rf[:, j] for j in range(4)])
    f4_svm, p4_svm = friedmanchisquare(*[mat4_svm[:, j] for j in range(4)])
    f4_hgb, p4_hgb = friedmanchisquare(*[mat4_hgb[:, j] for j in range(4)])
    rk4_rf = {methods_4[j]: round(float(np.mean(np.array([rankdata(-r) for r in mat4_rf])[:, j])), 3) for j in range(4)}
    rk4_svm = {methods_4[j]: round(float(np.mean(np.array([rankdata(-r) for r in mat4_svm])[:, j])), 3) for j in range(4)}
    rk4_hgb = {methods_4[j]: round(float(np.mean(np.array([rankdata(-r) for r in mat4_hgb])[:, j])), 3) for j in range(4)}
    # Nemenyi q_0.05 for k=4 is 2.569
    cd4 = 2.569 * np.sqrt(4 * 5 / (6.0 * len(ds_8)))

    mad_frs = df_folds[(df_folds["Dataset"] == "Madelon") & (df_folds["Method"] == "Diff-FRS-Landmark")].sort_values("Fold")["RF_Acc"].to_numpy()
    mad_wilcoxon = {}
    for m in ["MOEA/D-FRFS", "mRMR", "CatBoost", "STG", "LassoNet", "JMI"]:
        other = df_folds[(df_folds["Dataset"] == "Madelon") & (df_folds["Method"] == m)].sort_values("Fold")["RF_Acc"].to_numpy()
        stat, pv = wilcoxon(mad_frs, other)
        mad_wilcoxon[m] = {"W_stat": float(stat), "p_value": round(float(pv), 6), "Mean_Diff_%": round(float(np.mean(mad_frs - other)), 2)}

    stats_out = {
        "core_7methods_N4": {
            "Friedman_RF_stat": round(float(f7_rf), 4),
            "Friedman_RF_p": round(float(p7_rf), 4),
            "Ranks_RF": rk7_rf,
            "Friedman_IK_stat": round(float(f7_ik), 4),
            "Friedman_IK_p": round(float(p7_ik), 4),
            "Ranks_IK": rk7_ik,
            "CD_0.05": round(float(cd7), 3),
        },
        "all_4methods_N8": {
            "Datasets": ds_8,
            "Friedman_RF_stat": round(float(f4_rf), 4),
            "Friedman_RF_p": round(float(p4_rf), 4),
            "Ranks_RF": rk4_rf,
            "Friedman_SVM_stat": round(float(f4_svm), 4),
            "Friedman_SVM_p": round(float(p4_svm), 4),
            "Ranks_SVM": rk4_svm,
            "Friedman_HGB_stat": round(float(f4_hgb), 4),
            "Friedman_HGB_p": round(float(p4_hgb), 4),
            "Ranks_HGB": rk4_hgb,
            "CD_0.05": round(float(cd4), 3),
        },
        "Madelon_10fold_Wilcoxon_RF": mad_wilcoxon,
    }
    with open(os.path.join(RESULTS_DIR, "ieee_tx_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(json.dumps(stats_out, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        profile_single_batch(int(sys.argv[2]))
    else:
        rows = []
        for B in [64, 128, 256]:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(B)],
                cwd=_ROOT, capture_output=True, text=True, check=True,
            )
            rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
        df_sys = pd.DataFrame(rows)
        df_sys.to_csv(os.path.join(RESULTS_DIR, "ieee_tx_d100k_scaling.csv"), index=False)
        print("D=100,000 SYSTEMS PROFILING:")
        print(df_sys.to_string(index=False), flush=True)
        clean_tables_and_recompute_stats()
