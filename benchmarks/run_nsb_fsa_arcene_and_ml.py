"""
run_nsb_fsa_arcene_and_ml.py
Executes Task 2 (NSB-FSA on Arcene 10,000 features) and
Task 3 (10-fold Stratified CV downstream ML across all 6 datasets).
"""

import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from nsb_fsa import NegativeStateBoundaryFSA
from DIPC_SR.datasets import (
    load_iris_rst,
    load_zoo,
    load_wine_rst,
    load_spect,
    load_madelon,
    load_arcene,
)

warnings.filterwarnings("ignore")


def eval_cv(X, y, dataset_name, subset_name, n_feats):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scoring = ["accuracy", "f1_macro"]

    rf = cross_validate(
        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        X, y, cv=skf, scoring=scoring
    )
    svm = cross_validate(
        SVC(kernel="rbf", random_state=42),
        X, y, cv=skf, scoring=scoring
    )
    knn = cross_validate(
        KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        X, y, cv=skf, scoring=scoring
    )

    return {
        "Dataset": dataset_name,
        "Feature Subset": subset_name,
        "Feature Count": n_feats,
        "SVM Accuracy (%)": f"{svm['test_accuracy'].mean()*100:.2f}%",
        "SVM Macro F1 (%)": f"{svm['test_f1_macro'].mean()*100:.2f}%",
        "Random Forest Acc (%)": f"{rf['test_accuracy'].mean()*100:.2f}%",
        "RF Macro F1 (%)": f"{rf['test_f1_macro'].mean()*100:.2f}%",
        "KNN Accuracy (%)": f"{knn['test_accuracy'].mean()*100:.2f}%",
        "KNN Macro F1 (%)": f"{knn['test_f1_macro'].mean()*100:.2f}%",
    }


def main():
    print("=" * 80)
    print("TASK 2: NSB-FSA ON ARCENE (200 x 10,000) OVER 10 TRIALS (SEEDS 42..51)")
    print("=" * 80)
    ds_arc = load_arcene()
    arc_trials = []
    for seed in range(42, 52):
        opt = NegativeStateBoundaryFSA(
            ds_arc.X, ds_arc.y, core_indices=ds_arc.core_indices,
            pop_size=20, max_iter=30, seed=seed
        )
        res = opt.run()
        arc_trials.append(res)

    df_arc = pd.DataFrame([
        {
            "size": r["reduct_size"],
            "time": r["time_s"],
            "gamma": r["gamma"],
            "valid": r["is_valid"],
            "hits": r["cache_hits"],
            "misses": r["cache_misses"],
        }
        for r in arc_trials
    ])
    total_evals = (df_arc["hits"] + df_arc["misses"]).mean()
    hit_rate = (df_arc["hits"].mean() / total_evals * 100.0) if total_evals > 0 else 0.0
    print(f"Arcene NSB-FSA | Size: {df_arc['size'].mean():.2f} +/- {df_arc['size'].std():.2f} "
          f"| Time: {df_arc['time'].mean():.4f} +/- {df_arc['time'].std():.4f} s "
          f"| Gamma: {df_arc['gamma'].mean():.4f} | Validity: {df_arc['valid'].mean()*100:.1f}% "
          f"| Cache Hit Rate: {hit_rate:.1f}%")
    df_arc.to_csv("nsb_fsa_arcene_trials.csv", index=False)

    print("\n" + "=" * 80)
    print("TASK 3: 10-FOLD STRATIFIED CV DOWNSTREAM ML FOR NSB-FSA REDUCTS")
    print("=" * 80)

    datasets = [
        ("Iris", load_iris_rst(), None),
        ("Zoo", load_zoo(), None),
        ("Wine", load_wine_rst(), None),
        ("SPECT Heart", load_spect(), None),
        ("Madelon", load_madelon(), "DIPC_SR/data_cache/madelon.npz"),
        ("Arcene", ds_arc, "DIPC_SR/data_cache/arcene.npz"),
    ]

    ml_rows = []
    for name, ds, raw_npz in datasets:
        pop_size = 20 if ds.X.shape[1] >= 500 else 15
        max_iter = 30 if ds.X.shape[1] >= 500 else 25
        opt = NegativeStateBoundaryFSA(
            ds.X, ds.y, core_indices=ds.core_indices,
            pop_size=pop_size, max_iter=max_iter, seed=42
        )
        res = opt.run()
        reduct = res["reduct"]

        if raw_npz is not None:
            raw = np.load(raw_npz, allow_pickle=True)
            X_eval, y_eval = raw["X"], raw["y"]
        else:
            X_eval, y_eval = ds.X, ds.y

        row = eval_cv(X_eval[:, reduct], y_eval, name, "NSB-FSA (Seed 42)", len(reduct))
        ml_rows.append(row)
        print(f"| {row['Dataset']} | {row['Feature Subset']} | {row['Feature Count']} | "
              f"{row['SVM Accuracy (%)']} | {row['SVM Macro F1 (%)']} | "
              f"{row['Random Forest Acc (%)']} | {row['RF Macro F1 (%)']} | "
              f"{row['KNN Accuracy (%)']} | {row['KNN Macro F1 (%)']} |")

    pd.DataFrame(ml_rows).to_csv("nsb_fsa_downstream_ml.csv", index=False)
    print("\nSaved nsb_fsa_arcene_trials.csv and nsb_fsa_downstream_ml.csv")


if __name__ == "__main__":
    main()
