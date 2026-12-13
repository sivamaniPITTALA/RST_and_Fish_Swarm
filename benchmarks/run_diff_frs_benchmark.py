"""
Diff-FRS-Landmark End-to-End Benchmark Suite
-----------------------------------------------
1. Leak-free 10-fold Nested CV (Wine, Breast Cancer, SPECT Heart, Madelon):
   Reports |S*|, Time_ms, Kuncheva Stability (with 95% bootstrap CI),
   and decoupled downstream RF, Linear SVM, and HistGB accuracy.
2. D = 100,000 Sparse Text Scaling (20Newsgroups, B=128, sparse_coo_tensor):
   Reports sec/epoch, tracemalloc peak MB, |S*|, and 5-fold LR accuracy.
"""

import os
import sys
import time
import tracemalloc
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_breast_cancer, fetch_20newsgroups, make_classification
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import fit_diff_frs_fold
from DIPC_SR.datasets import load_spect


def kuncheva_pairs_and_ci(subsets, d, n_boot=500, seed=42):
    vals = []
    k = len(subsets)
    for i in range(k):
        for j in range(i + 1, k):
            si, sj = set(subsets[i]), set(subsets[j])
            ri, rj = len(si), len(sj)
            if ri == 0 or rj == 0 or ri == d or rj == d:
                continue
            r = len(si & sj)
            denom = min(ri, rj) - (ri * rj) / d
            if abs(denom) < 1e-12:
                continue
            vals.append((r - (ri * rj) / d) / denom)
    if not vals:
        return 0.0, 0.0, 0.0
    arr = np.array(vals)
    rng = np.random.default_rng(seed)
    boots = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.mean(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_nested_cv_v6():
    print("=" * 85, flush=True)
    print("1. DIFF-FRS-LANDMARK: 10-FOLD LEAK-FREE NESTED CV", flush=True)
    print("=" * 85, flush=True)

    w = load_wine()
    bc = load_breast_cancer()
    sp = load_spect()
    Xm, ym = make_classification(
        n_samples=600, n_features=500, n_informative=5, n_redundant=15,
        n_clusters_per_class=2, flip_y=0.01, random_state=42
    )
    datasets = [
        ("Wine", w.data.astype(np.float32), w.target.astype(np.int32), 6),
        ("Breast Cancer", bc.data.astype(np.float32), bc.target.astype(np.int32), 8),
        ("SPECT Heart", sp.X.astype(np.float32), sp.y.astype(np.int32), 16),
        ("Madelon", Xm.astype(np.float32), ym.astype(np.int32), 10),
    ]

    rows = []
    for ds_name, X, y, target_k in datasets:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        subs, times, rf_accs, svm_accs, hgb_accs = [], [], [], [], []
        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            res = fit_diff_frs_fold(
                X[tr], y[tr],
                num_epochs=30,
                batch_size=64,
                lr=0.04,
                lambda_fr=1.0,
                lambda_0=0.02,
                kp_per_class=5,
                buffer_size=100,
                target_k=target_k,
                seed=42 + fold_idx,
            )
            sel = res["selected"]
            subs.append(sel)
            times.append(res["time_ms"])

            sc = StandardScaler().fit(X[tr][:, sel])
            Xtr_s = sc.transform(X[tr][:, sel])
            Xte_s = sc.transform(X[te][:, sel])

            rf_accs.append(accuracy_score(y[te], RandomForestClassifier(n_estimators=100, random_state=42).fit(X[tr][:, sel], y[tr]).predict(X[te][:, sel])) * 100.0)
            svm_accs.append(accuracy_score(y[te], LinearSVC(max_iter=2000, random_state=42).fit(Xtr_s, y[tr]).predict(Xte_s)) * 100.0)
            hgb_accs.append(accuracy_score(y[te], HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(X[tr][:, sel], y[tr]).predict(X[te][:, sel])) * 100.0)

        ik, ci_lo, ci_hi = kuncheva_pairs_and_ci(subs, X.shape[1])
        rows.append({
            "Dataset": ds_name,
            "Method": "Diff-FRS-Landmark",
            "Mean_|S*|": round(float(np.mean([len(s) for s in subs])), 2),
            "Time_ms": round(float(np.mean(times)), 2),
            "Kuncheva": round(ik, 4),
            "IK_95CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "RF_Acc_%": round(float(np.mean(rf_accs)), 2),
            "LinearSVM_Acc_%": round(float(np.mean(svm_accs)), 2),
            "HistGB_Acc_%": round(float(np.mean(hgb_accs)), 2),
        })
        print(f"  -> Finished {ds_name}: |S*|={rows[-1]['Mean_|S*|']}, RF={rows[-1]['RF_Acc_%']}%, HistGB={rows[-1]['HistGB_Acc_%']}%, IK={ik:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "diff_frs_nested_cv.csv"), index=False)
    print(df.to_string(index=False), flush=True)


def run_d100k_sparse_v6():
    print("\n" + "=" * 85, flush=True)
    print("2. DIFF-FRS-LANDMARK: D = 100,000 SPARSE TEXT (torch.sparse_coo_tensor)", flush=True)
    print("=" * 85, flush=True)
    ng = fetch_20newsgroups(
        subset="train",
        categories=["alt.atheism", "soc.religion.christian", "sci.space", "rec.autos"],
        remove=("headers", "footers", "quotes"),
    )
    vec = CountVectorizer(binary=True, ngram_range=(1, 3), max_features=100000, stop_words="english")
    X_sp = vec.fit_transform(ng.data)
    y = ng.target.astype(np.int32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(skf.split(X_sp, y))

    tracemalloc.start()
    res = fit_diff_frs_fold(
        X_sp[tr], y[tr],
        num_epochs=3,
        batch_size=128,
        lr=0.02,
        lambda_fr=0.5,
        lambda_0=0.005,
        kp_per_class=5,
        buffer_size=30,
        target_k=5000,
        seed=42,
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sel = res["selected"]
    lr_acc = accuracy_score(y[te], LogisticRegression(max_iter=300).fit(X_sp[tr][:, sel], y[tr]).predict(X_sp[te][:, sel])) * 100.0
    df = pd.DataFrame([{
        "Dataset": f"20News-4Class ({X_sp.shape[0]}x{X_sp.shape[1]})",
        "Sec_Per_Epoch": round(res["sec_per_epoch"], 2),
        "Peak_RAM_MB": round(peak_bytes / (1024 * 1024), 2),
        "|S*|": len(sel),
        "LR_Acc_%": round(lr_acc, 2),
    }])
    df.to_csv(os.path.join(_ROOT, "results", "diff_frs_d100k.csv"), index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    run_nested_cv_v6()
    run_d100k_sparse_v6()
    print("\nDIFF-FRS-LANDMARK BENCHMARKS COMPLETE.", flush=True)
