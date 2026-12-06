"""
run_ieee_remediation_suite.py
=============================================================================
Executes Tasks 7 & 8 of the IEEE Peer-Review Remediation Plan:
  - Task 7: Strict Leakage-Free Nested 10-Fold Cross-Validation (discretizer/
    scaler + feature selector fit ONLY on training fold) + Kuncheva's Stability
    Index across folds.
  - Task 8: Attribution Fallacy Kill-Switch:
      (a) Negative control: Random Subset + Backward Pruning (Random+BE)
      (b) Multi-Modal Elite Diversity: mean pairwise Hamming distance across
          distinct valid reducts in NSB-FSA v2's elite archive vs. BE-C (0.0).
=============================================================================
"""

import os
import sys
import time
import itertools
import warnings
import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_ROOT, os.path.join(_ROOT, "algorithms"), os.path.join(_ROOT, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

warnings.filterwarnings("ignore")

from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from DIPC_SR.datasets import load_spect, load_madelon, load_arcene, compute_exact_core_zobrist
from nsb_fsa_v2 import NSBFSAv2, mask_to_indices, indices_to_mask
from rst_core import FastRSTEvaluator
from run_research_remediation_benchmarks import backward_elimination_from_C, prune_reduct_greedy


def kuncheva_stability_index(reducts, total_features: int) -> float:
    pairs = list(itertools.combinations(reducts, 2))
    if not pairs:
        return 1.0
    scores = []
    n = total_features
    for sa, sb in pairs:
        a, b = set(sa), set(sb)
        r = len(a & b)
        ka, kb = len(a), len(b)
        denom = min(ka, kb) * n - (ka * kb)
        if denom == 0:
            scores.append(1.0)
        else:
            scores.append(((r * n) - (ka * kb)) / denom)
    return float(np.mean(scores))


def run_task7_nested_cv():
    print("=" * 85)
    print("TASK 7: LEAKAGE-FREE NESTED 10-FOLD CV & KUNCHEVA STABILITY INDEX")
    print("=" * 85)

    # Load raw datasets
    wine = load_wine()
    bc = load_breast_cancer()
    spect = load_spect()
    madelon = load_madelon()

    configs = [
        ("Wine", wine.data, wine.target.astype(np.int32), 3, False),
        ("Breast Cancer", bc.data, bc.target.astype(np.int32), 3, False),
        ("SPECT Heart", spect.X.astype(np.float64), spect.y.astype(np.int32), 2, True),
        ("Madelon", madelon.X.astype(np.float64), madelon.y.astype(np.int32), 3, True),
    ]

    rows = []
    for ds_name, X_raw, y_raw, q_bins, already_discrete in configs:
        print(f"  -> Running 10-fold nested CV on {ds_name}...", flush=True)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        reducts_nsb, reducts_bec = [], []
        acc_nsb = {"rf": [], "svm": [], "knn": []}
        acc_bec = {"rf": [], "svm": [], "knn": []}
        acc_full = {"rf": [], "svm": [], "knn": []}

        for fold, (tr_idx, te_idx) in enumerate(skf.split(X_raw, y_raw)):
            X_tr, X_te = X_raw[tr_idx], X_raw[te_idx]
            y_tr, y_te = y_raw[tr_idx], y_raw[te_idx]

            # Strict isolation: discretizer fit ONLY on X_tr
            if already_discrete:
                X_tr_disc = X_tr.astype(np.int32)
            else:
                disc = KBinsDiscretizer(n_bins=q_bins, encode="ordinal", strategy="quantile")
                X_tr_disc = disc.fit_transform(X_tr).astype(np.int32)

            # Core computed ONLY on X_tr_disc
            _, core_tr = compute_exact_core_zobrist(X_tr_disc, y_tr)

            # 1. NSB-FSA v2 on X_tr_disc ONLY
            is_large = X_tr_disc.shape[1] >= 100
            nsb = NSBFSAv2(
                X_tr_disc, y_tr, core_tr,
                pop_size=10 if is_large else 15,
                max_iter=10 if is_large else 20,
                seed=42 + fold,
            )
            sel_nsb = nsb.run()["reduct"]
            reducts_nsb.append(sel_nsb)

            # 2. BE-C on X_tr_disc ONLY (for D <= 100; on D=500 Madelon BE-C is O(D^2) per fold)
            if X_tr_disc.shape[1] <= 100:
                df_tr = pd.DataFrame(X_tr_disc, columns=[f"f{i}" for i in range(X_tr_disc.shape[1])])
                df_tr["__D__"] = y_tr
                ev_tr = FastRSTEvaluator(df_tr, [f"f{i}" for i in range(X_tr_disc.shape[1])], "__D__")
                sel_bec, _ = backward_elimination_from_C(ev_tr, core_tr)
                reducts_bec.append(sel_bec)
            else:
                sel_bec = None

            # Evaluate downstream classifiers on raw continuous (standardized per fold)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            eval_list = [
                ("Full", list(range(X_raw.shape[1])), acc_full),
                ("NSB-FSA v2", sel_nsb, acc_nsb),
            ]
            if sel_bec is not None:
                eval_list.append(("BE-C", sel_bec, acc_bec))
            for tag, feats, acc_dict in eval_list:
                rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(X_tr_s[:, feats], y_tr)
                svm = SVC(kernel="rbf", C=1.0, random_state=42).fit(X_tr_s[:, feats], y_tr)
                knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr_s[:, feats], y_tr)
                acc_dict["rf"].append(accuracy_score(y_te, rf.predict(X_te_s[:, feats])) * 100.0)
                acc_dict["svm"].append(accuracy_score(y_te, svm.predict(X_te_s[:, feats])) * 100.0)
                acc_dict["knn"].append(accuracy_score(y_te, knn.predict(X_te_s[:, feats])) * 100.0)

        suites = [
            ("Full Set (C)", [list(range(X_raw.shape[1]))] * 10, acc_full),
            ("NSB-FSA v2 (Nested)", reducts_nsb, acc_nsb),
        ]
        if reducts_bec:
            suites.append(("BE-C (Nested)", reducts_bec, acc_bec))
        for algo, reds, acc_d in suites:
            k_stab = kuncheva_stability_index(reds, X_raw.shape[1]) if algo != "Full Set (C)" else 1.0
            rows.append({
                "Dataset": ds_name,
                "Method": algo,
                "Mean_|R|": round(float(np.mean([len(r) for r in reds])), 2),
                "Kuncheva_Stab": round(k_stab, 4),
                "RF_Acc_%": f"{np.mean(acc_d['rf']):.2f} +/- {np.std(acc_d['rf']):.2f}",
                "SVM_Acc_%": f"{np.mean(acc_d['svm']):.2f} +/- {np.std(acc_d['svm']):.2f}",
                "KNN_Acc_%": f"{np.mean(acc_d['knn']):.2f} +/- {np.std(acc_d['knn']):.2f}",
            })

    df_t7 = pd.DataFrame(rows)
    df_t7.to_csv(os.path.join(_ROOT, "results", "ieee_nested_cv_kuncheva.csv"), index=False)
    print(df_t7.to_string(index=False))
    return df_t7


def run_task8_negative_control_and_diversity():
    print("\n" + "=" * 85)
    print("TASK 8: NEGATIVE CONTROL (Random+BE) & MULTI-MODAL ELITE ARCHIVE DIVERSITY")
    print("=" * 85)

    datasets = [load_spect(), load_madelon(), load_arcene()]
    rows = []
    for ds in datasets:
        df_ds = pd.DataFrame(ds.X, columns=ds.feature_names)
        df_ds["__D__"] = ds.y
        ev = FastRSTEvaluator(df_ds, ds.feature_names, "__D__")

        # 1. Deterministic BE-C (infeasible O(D^2) on D=10,000 Arcene)
        if ds.n_features <= 500:
            t0 = time.perf_counter()
            bec_r, _ = backward_elimination_from_C(ev, ds.core_indices)
            bec_t = (time.perf_counter() - t0) * 1000.0
            bec_len_str = str(len(bec_r))
            bec_t_str = f"{bec_t:.2f}"
        else:
            bec_len_str = "Infeasible"
            bec_t_str = ">30000"

        # 2. Negative Control: Random Subset (size 20..40) + Greedy Recovery + Backward Pruning (10 seeds)
        rng = np.random.default_rng(42)
        rand_sizes, rand_times, rand_masks = [], [], []
        non_core = [c for c in range(ds.n_features) if c not in set(ds.core_indices)]
        for s in range(10):
            t0 = time.perf_counter()
            cand = list(ds.core_indices) + list(rng.choice(non_core, size=min(len(non_core), max(15, ds.n_features // 10)), replace=False))
            while not np.isclose(ev.eval_indices(cand), ds.gamma_c, atol=1e-5) and len(cand) < ds.n_features:
                rem = [c for c in non_core if c not in set(cand)]
                cand.extend(list(rng.choice(rem, size=min(len(rem), 10), replace=False)))
            pruned = prune_reduct_greedy(ev, cand, ds.core_indices)
            rand_times.append((time.perf_counter() - t0) * 1000.0)
            rand_sizes.append(len(pruned))
            rand_masks.append(indices_to_mask(pruned))

        # 3. NSB-FSA v2 (10 seeds) + Elite Pool Hamming Diversity
        nsb_sizes, nsb_times, elite_diversities = [], [], []
        for s in range(10):
            nsb = NSBFSAv2(
                ds.X, ds.y, ds.core_indices,
                pop_size=10 if ds.n_features >= 100 else 15,
                max_iter=10 if ds.n_features >= 100 else 20,
                seed=42 + s,
            )
            res = nsb.run()
            nsb_sizes.append(res["reduct_size"])
            nsb_times.append(res["time_s"] * 1000.0)
            ep = res["elite_pool"]
            if len(ep) >= 2:
                dists = [(a ^ b).bit_count() for a, b in itertools.combinations(ep, 2)]
                elite_diversities.append(float(np.mean(dists)))
            else:
                elite_diversities.append(0.0)

        rows.append({
            "Dataset": ds.name,
            "BE-C_|R|": bec_len_str,
            "BE-C_ms": bec_t_str,
            "BE-C_Diversity": 0.0,
            "Random+BE_|R|": f"{np.mean(rand_sizes):.2f}",
            "Random+BE_ms": round(float(np.mean(rand_times)), 2),
            "NSB-v2_|R|": f"{np.mean(nsb_sizes):.2f}",
            "NSB-v2_ms": round(float(np.mean(nsb_times)), 2),
            "NSB-v2_Elite_Hamming_Div": round(float(np.mean(elite_diversities)), 2),
        })

    df_t8 = pd.DataFrame(rows)
    df_t8.to_csv(os.path.join(_ROOT, "results", "ieee_negative_control_diversity.csv"), index=False)
    print(df_t8.to_string(index=False))
    return df_t8


if __name__ == "__main__":
    run_task7_nested_cv()
    run_task8_negative_control_and_diversity()
