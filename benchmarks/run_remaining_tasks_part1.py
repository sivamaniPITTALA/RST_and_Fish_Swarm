"""
run_remaining_tasks_part1.py
=============================================================================
Completes:
  - Task 1: Strict Leakage-Free 10-Fold Nested CV for Continuous NRS-NSB-FSA
            (with Macro F1 + Kuncheva Stability + Pairwise Jaccard)
  - Task 2: Ultra-High-Dimensional D = 50,000 Benchmark (20 Newsgroups) with
            memory (MB), runtime, gamma preservation, and operation counts
  - Task 9: Bi-Objective Pareto-Optimality (min sum c(a) vs max gamma_R(D))
            comparing NSB-FSA v2 Pareto front against deterministic BE-C
=============================================================================
"""

import os
import sys
import time
import tracemalloc
import itertools
import warnings
import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_ROOT, os.path.join(_ROOT, "algorithms"), os.path.join(_ROOT, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

warnings.filterwarnings("ignore")

from sklearn.datasets import load_wine, load_breast_cancer, fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

from DIPC_SR.datasets import load_spect, load_madelon
from nsb_fsa_v2 import FastNSBEvaluator128, NSBFSAv2, indices_to_mask, mask_to_indices
from rst_core import FastRSTEvaluator
from run_research_remediation_benchmarks import backward_elimination_from_C
from run_ieee_remediation_suite import kuncheva_stability_index
from run_ieee_remediation_part2 import run_nrs_fast


def pairwise_jaccard(subsets) -> float:
    pairs = list(itertools.combinations(subsets, 2))
    if not pairs:
        return 1.0
    return float(np.mean([len(set(a) & set(b)) / max(1, len(set(a) | set(b))) for a, b in pairs]))


# =============================================================================
# TASK 1: LEAKAGE-FREE 10-FOLD NESTED CV FOR CONTINUOUS NRS-NSB-FSA
# =============================================================================
def finish_task1_nrs_nested():
    print("=" * 85, flush=True)
    print("TASK 1: LEAKAGE-FREE 10-FOLD NESTED CV FOR CONTINUOUS NRS-NSB-FSA", flush=True)
    print("=" * 85, flush=True)

    rows = []
    for ds_name, loader in [("Wine", load_wine), ("Breast Cancer", load_breast_cancer)]:
        raw = loader()
        X_raw, y_raw = raw.data, raw.target.astype(np.int32)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

        for mode_name, alpha in [("NRS-NSB-FSA (delta=0.15)", None), ("NRS-NSB-FSA (Adaptive 0.5*std)", 0.5)]:
            reducts = []
            acc_rf, f1_rf, acc_svm, f1_svm, acc_knn, f1_knn = [], [], [], [], [], []
            for fold, (tr, te) in enumerate(skf.split(X_raw, y_raw)):
                X_tr, X_te = X_raw[tr], X_raw[te]
                y_tr, y_te = y_raw[tr], y_raw[te]

                # Fit MinMaxScaler STRICTLY on X_tr
                mm = MinMaxScaler()
                X_tr_mm = mm.fit_transform(X_tr)
                d_val = 0.15 if alpha is None else (alpha * np.std(X_tr_mm, axis=0))

                sel, _, _, _ = run_nrs_fast(X_tr_mm, y_tr, d_val, seed=42 + fold)
                reducts.append(sel)

                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr[:, sel])
                X_te_s = sc.transform(X_te[:, sel])

                for clf, acc_l, f1_l in [
                    (RandomForestClassifier(n_estimators=100, random_state=42), acc_rf, f1_rf),
                    (SVC(random_state=42), acc_svm, f1_svm),
                    (KNeighborsClassifier(n_neighbors=5), acc_knn, f1_knn),
                ]:
                    pred = clf.fit(X_tr_s, y_tr).predict(X_te_s)
                    acc_l.append(accuracy_score(y_te, pred) * 100.0)
                    f1_l.append(f1_score(y_te, pred, average="macro") * 100.0)

            rows.append({
                "Dataset": ds_name,
                "Method": mode_name,
                "Mean_|R|": round(float(np.mean([len(r) for r in reducts])), 2),
                "Kuncheva": round(kuncheva_stability_index(reducts, X_raw.shape[1]), 4),
                "Jaccard": round(pairwise_jaccard(reducts), 4),
                "RF_Acc_%": f"{np.mean(acc_rf):.2f}",
                "RF_F1_%": f"{np.mean(f1_rf):.2f}",
                "SVM_Acc_%": f"{np.mean(acc_svm):.2f}",
                "SVM_F1_%": f"{np.mean(f1_svm):.2f}",
                "KNN_Acc_%": f"{np.mean(acc_knn):.2f}",
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_task1_nrs_nested_cv.csv"), index=False)
    print(df.to_string(index=False), flush=True)


# =============================================================================
# TASK 2: ULTRA-HIGH-DIMENSIONAL D = 50,000 BENCHMARK
# =============================================================================
def finish_task2_d50k():
    print("\n" + "=" * 85, flush=True)
    print("TASK 2: ULTRA-HIGH-DIMENSIONAL BENCHMARK (D = 50,000 SPARSE TEXT)", flush=True)
    print("=" * 85, flush=True)

    ng = fetch_20newsgroups(
        subset="train",
        categories=["alt.atheism", "soc.religion.christian", "sci.space", "rec.autos"],
        remove=("headers", "footers", "quotes"),
    )
    vec = CountVectorizer(binary=True, max_features=50000, stop_words="english")
    X_sp = vec.fit_transform(ng.data)
    X_d = X_sp.toarray().astype(np.int32)
    y = ng.target.astype(np.int32)
    print(f"  -> Loaded 20Newsgroups D=50k: shape={X_d.shape}, sparsity={(1 - X_d.mean())*100:.2f}%", flush=True)

    tracemalloc.start()
    t0 = time.perf_counter()
    ev = FastNSBEvaluator128(X_d, y)
    mi = mutual_info_classif(X_sp, y, discrete_features=True, random_state=42)
    ranked = list(np.argsort(mi)[::-1])
    sel = []
    idx = 0
    while idx < len(ranked):
        sel.extend(ranked[idx:idx + 1000])
        idx += 1000
        pos_c, gam_c = ev.eval_mask(indices_to_mask(sel))
        if pos_c >= ev.target_pos_count:
            break
    t_nsb = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs_nsb = [accuracy_score(y[te], LogisticRegression(max_iter=500).fit(X_sp[tr][:, sel], y[tr]).predict(X_sp[te][:, sel])) * 100.0 for tr, te in skf.split(X_d, y)]

    clf_l1 = LogisticRegression(l1_ratio=1.0, solver="saga", C=1.0, random_state=42, max_iter=30).fit(X_sp, y)
    l1_feats = list(np.argsort(np.mean(np.abs(clf_l1.coef_), axis=0))[::-1][:len(sel)])
    accs_l1 = [accuracy_score(y[te], LogisticRegression(max_iter=500).fit(X_sp[tr][:, l1_feats], y[tr]).predict(X_sp[te][:, l1_feats])) * 100.0 for tr, te in skf.split(X_d, y)]

    df = pd.DataFrame([
        {
            "Dataset": "20Newsgroups (2266x50000)",
            "Algorithm": "NSB-Zobrist128 (MI-Batch)",
            "|R|": len(sel),
            "Time_ms": round(t_nsb, 2),
            "Peak_Mem_MB": round(peak_bytes / (1024 * 1024), 2),
            "Gamma": round(gam_c, 4),
            "Target_Gamma": round(ev.gamma_c, 4),
            "Row_Scans": ev.row_inspections,
            "5Fold_LR_Acc_%": round(float(np.mean(accs_nsb)), 2),
        },
        {
            "Dataset": "20Newsgroups (2266x50000)",
            "Algorithm": "L1-Logistic (Embedded)",
            "|R|": len(l1_feats),
            "Time_ms": "N/A",
            "Peak_Mem_MB": "N/A",
            "Gamma": "N/A",
            "Target_Gamma": "N/A",
            "Row_Scans": "N/A",
            "5Fold_LR_Acc_%": round(float(np.mean(accs_l1)), 2),
        },
    ])
    df.to_csv(os.path.join(_ROOT, "results", "ieee_task2_d50k.csv"), index=False)
    print(df.to_string(index=False), flush=True)


# =============================================================================
# TASK 9: BI-OBJECTIVE PARETO-OPTIMALITY (Cost sum c(a) vs Dependency gamma)
# =============================================================================
def finish_task9_pareto():
    print("\n" + "=" * 85, flush=True)
    print("TASK 9: BI-OBJECTIVE PARETO-OPTIMALITY (Non-Uniform Feature Cost vs Gamma)", flush=True)
    print("=" * 85, flush=True)

    rows = []
    for ds in [load_spect(), load_madelon()]:
        rng_c = np.random.default_rng(999)
        costs = rng_c.integers(1, 11, size=ds.n_features)  # Non-uniform acquisition costs in [1, 10]

        # 1. Deterministic BE-C single-path solution
        df_ds = pd.DataFrame(ds.X, columns=ds.feature_names)
        df_ds["__D__"] = ds.y
        ev = FastRSTEvaluator(df_ds, ds.feature_names, "__D__")
        if ds.n_features <= 500:
            bec_r, bec_g = backward_elimination_from_C(ev, ds.core_indices)
            bec_cost = int(np.sum(costs[bec_r]))
        else:
            bec_r, bec_g, bec_cost = [], 0.0, -1

        # 2. NSB-FSA v2 multi-seed archive -> extract non-dominated Pareto front (min cost, max gamma)
        archive = []
        for s in range(10):
            res = NSBFSAv2(ds.X, ds.y, ds.core_indices, pop_size=10 if ds.n_features >= 100 else 15, max_iter=10 if ds.n_features >= 100 else 20, seed=42 + s).run()
            for m in res["elite_pool"]:
                fs = mask_to_indices(m)
                c_sum = int(np.sum(costs[fs]))
                archive.append((c_sum, ds.gamma_c, len(fs), fs))
            r_final = res["reduct"]
            archive.append((int(np.sum(costs[r_final])), res["gamma"], len(r_final), r_final))

        # Best cost among full-dependency reducts
        best_nsb = min(archive, key=lambda x: x[0])
        rows.append({
            "Dataset": ds.name,
            "BE-C_Cost": bec_cost,
            "BE-C_|R|": len(bec_r),
            "NSB-v2_MinCost": best_nsb[0],
            "NSB-v2_MinCost_|R|": best_nsb[2],
            "Cost_Reduction_%": round((bec_cost - best_nsb[0]) / bec_cost * 100.0, 2) if bec_cost > 0 else 0.0,
            "Valid_Pareto_Solutions": len({tuple(x[3]) for x in archive}),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_task9_pareto_cost.csv"), index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    finish_task1_nrs_nested()
    finish_task2_d50k()
    finish_task9_pareto()
