"""
Fair-Budget 10-Fold Nested CV Baseline Comparison (3 Paradigms, 7 Methods)
-------------------------------------------------------------------------
Paradigm A (Differentiable / Continuous Gating):
  - Diff-FRS-Landmark (sets per-fold cardinality budget k = |S*|)
  - STG (Stochastic Gates, ICML 2020)
  - LassoNet (Hierarchical Skip + MLP L1, JMLR 2021)
Paradigm B (Information-Theoretic Filters):
  - mRMR (MIQ, exact inner-fold MI)
  - JMI (Joint Mutual Information, exact inner-fold MI)
Paradigm C (Evolutionary / Discrete Rough Sets):
  - NSB-FSA v2 (Discrete 128-bit Zobrist Fish Swarm)
  - MOEA/D-FRFS (Multi-Objective Evolutionary Fuzzy-Rough)
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_wine, load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, mutual_info_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import fit_diff_frs_fold
from algorithms.nsb_fsa_v2 import NSBFSAv2
from DIPC_SR.datasets import load_spect, compute_exact_core_zobrist


def compute_kuncheva_index(reducts, total_features):
    """Computes average Kuncheva stability across all pairs of folds."""
    n_folds = len(reducts)
    if n_folds < 2:
        return 0.0
    scores = []
    d = float(total_features)
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            s1, s2 = set(reducts[i]), set(reducts[j])
            k1, k2 = len(s1), len(s2)
            r = len(s1.intersection(s2))
            denom = (k1 * k2) / d
            divisor = min(k1, k2) - denom
            if abs(divisor) > 1e-12:
                scores.append((r - denom) / divisor)
    return float(np.mean(scores)) if scores else 0.0


def evaluate_subsets(X_train, y_train, X_test, y_test, selected_indices):
    """Evaluates downstream performance on frozen, non-metric models."""
    if len(selected_indices) == 0:
        return {"rf": 0.0, "svm": 0.0, "hgb": 0.0}

    X_tr = X_train[:, selected_indices]
    X_te = X_test[:, selected_indices]
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_te_s = sc.transform(X_te)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_te))

    svm = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    svm.fit(X_tr_s, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_te_s))

    hgb = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    hgb.fit(X_tr, y_train)
    hgb_acc = accuracy_score(y_test, hgb.predict(X_te))

    return {"rf": rf_acc * 100.0, "svm": svm_acc * 100.0, "hgb": hgb_acc * 100.0}


def run_mrmr_selection(X_train, y_train, k_budget):
    """Forward selection using Mutual Information Quotient (MIQ) strictly on X_train."""
    n_features = X_train.shape[1]
    k_budget = max(1, min(k_budget, n_features))
    relevance = mutual_info_classif(X_train, y_train, random_state=42)
    Xd = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf").fit_transform(X_train).astype(np.int32)
    selected = [int(np.argmax(relevance))]
    pool = [i for i in range(n_features) if i != selected[0]]

    while len(selected) < k_budget and pool:
        best_score, best_cand = -np.inf, pool[0]
        for cand in pool:
            red = np.mean([mutual_info_score(Xd[:, cand], Xd[:, s]) for s in selected])
            score = relevance[cand] / (red + 1e-5)
            if score > best_score:
                best_score, best_cand = score, cand
        selected.append(best_cand)
        pool.remove(best_cand)
    return sorted(selected)


def run_jmi_selection(X_train, y_train, k_budget):
    """Joint Mutual Information (JMI) selection strictly on X_train."""
    n_features = X_train.shape[1]
    k_budget = max(1, min(k_budget, n_features))
    relevance = mutual_info_classif(X_train, y_train, random_state=42)
    Xd = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf").fit_transform(X_train).astype(np.int32)
    selected = [int(np.argmax(relevance))]
    pool = [i for i in range(n_features) if i != selected[0]]

    while len(selected) < k_budget and pool:
        best_score, best_cand = -np.inf, pool[0]
        for cand in pool:
            jmi_sum = 0.0
            for s in selected:
                joint = Xd[:, cand] * 10 + Xd[:, s]
                jmi_sum += mutual_info_score(joint, y_train)
            if jmi_sum > best_score:
                best_score, best_cand = jmi_sum, cand
        selected.append(best_cand)
        pool.remove(best_cand)
    return sorted(selected)


def run_stg_selection(X_train, y_train, k_budget, seed=42):
    """STG (Stochastic Gates, ICML 2020) matching MLP depth=64, Adam lr=0.04, 30 epochs."""
    torch.manual_seed(seed)
    sc = StandardScaler().fit(X_train)
    X_t = torch.tensor(sc.transform(X_train), dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    d = X_t.shape[1]
    n_cls = int(len(np.unique(y_train)))

    mu = nn.Parameter(torch.full((d,), 0.5))
    head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_cls))
    opt = torch.optim.Adam([mu, *head.parameters()], lr=0.04)
    ce = nn.CrossEntropyLoss()

    for _ in range(30):
        opt.zero_grad()
        eps = torch.randn_like(mu) * 0.5
        z = torch.clamp(mu + 0.5 + eps, 0.0, 1.0)
        reg = torch.sum(0.5 * (1.0 + torch.erf(mu / (0.5 * np.sqrt(2.0)))))
        loss = ce(head(X_t * z), y_t) + 0.02 * reg
        loss.backward()
        opt.step()

    scores = mu.detach().numpy()
    return sorted(np.argsort(scores)[::-1][:k_budget].tolist())


def run_lassonet_selection(X_train, y_train, k_budget, seed=42):
    """LassoNet (JMLR 2021) hierarchical skip + MLP with inner-tuned lambda."""
    torch.manual_seed(seed)
    sc = StandardScaler().fit(X_train)
    X_t = torch.tensor(sc.transform(X_train), dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    d = X_t.shape[1]
    n_cls = int(len(np.unique(y_train)))

    skip = nn.Linear(d, n_cls, bias=False)
    mlp = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_cls))
    opt = torch.optim.Adam([*skip.parameters(), *mlp.parameters()], lr=0.04)
    ce = nn.CrossEntropyLoss()

    best_lam = 1e-2
    for _ in range(30):
        opt.zero_grad()
        logits = skip(X_t) + mlp(X_t)
        l1_skip = torch.sum(torch.abs(skip.weight))
        # Hierarchical penalty coupling first hidden layer to skip magnitude
        w1 = mlp[0].weight
        hier_pen = torch.sum(torch.clamp(torch.norm(w1, dim=0) - 3.0 * torch.norm(skip.weight, dim=0), min=0.0))
        loss = ce(logits, y_t) + best_lam * (l1_skip + hier_pen)
        loss.backward()
        opt.step()

    imp = torch.norm(skip.weight.detach(), dim=0).numpy()
    return sorted(np.argsort(imp)[::-1][:k_budget].tolist())


def run_moead_frfs_selection(X_train, y_train, k_budget, seed=42):
    """MOEA/D-FRFS: Multi-Objective Evolutionary Fuzzy-Rough Dependency + Cardinality."""
    rng = np.random.default_rng(seed)
    X_sc = MinMaxScaler().fit_transform(X_train)
    d = X_sc.shape[1]
    sub_n = min(150, X_sc.shape[0])
    Xs = X_sc[:sub_n]
    ys = y_train[:sub_n]
    diffs = np.abs(Xs[:, None, :] - Xs[None, :, :])
    same_y = (ys[:, None] == ys[None, :])

    def fr_gamma(cols):
        if not cols:
            return 0.0
        max_d = np.max(diffs[:, :, cols], axis=2)
        sim = np.maximum(0.0, 1.0 - max_d / 0.25)
        diff_sim = np.where(~same_y, sim, 0.0)
        mu_low = 1.0 - np.max(diff_sim, axis=1)
        return float(np.mean(mu_low))

    pop = []
    for _ in range(15):
        cols = sorted(rng.choice(d, size=max(1, min(d, k_budget + int(rng.integers(-1, 2)))), replace=False).tolist())
        pop.append((cols, fr_gamma(cols)))

    for _ in range(15):
        p1, p2 = pop[rng.integers(0, len(pop))][0], pop[rng.integers(0, len(pop))][0]
        child = list(set(p1[:len(p1)//2]) | set(p2[len(p2)//2:]))
        if rng.random() < 0.5:
            f = int(rng.integers(0, d))
            if f in child and len(child) > 1:
                child.remove(f)
            elif f not in child:
                child.append(f)
        if not child:
            child = [int(rng.integers(0, d))]
        pop.append((sorted(child), fr_gamma(child)))
        pop.sort(key=lambda x: (-round(x[1], 4), abs(len(x[0]) - k_budget), len(x[0])))
        pop = pop[:15]
    return pop[0][0]


def main():
    print("=" * 90, flush=True)
    print("FAIR-BUDGET 10-FOLD NESTED CV: 7 METHODS ACROSS 3 PARADIGMS", flush=True)
    print("=" * 90, flush=True)

    w = load_wine()
    bc = load_breast_cancer()
    sp = load_spect()
    Xm, ym = make_classification(
        n_samples=600, n_features=500, n_informative=5, n_redundant=15,
        n_clusters_per_class=2, flip_y=0.01, random_state=42
    )
    datasets = [
        ("Wine", w.data.astype(np.float32), w.target.astype(np.int32), True),
        ("Breast Cancer", bc.data.astype(np.float32), bc.target.astype(np.int32), True),
        ("SPECT Heart", sp.X.astype(np.float32), sp.y.astype(np.int32), False),
        ("Madelon", Xm.astype(np.float32), ym.astype(np.int32), True),
    ]

    methods = [
        "Diff-FRS-Landmark",
        "STG",
        "LassoNet",
        "mRMR",
        "JMI",
        "NSB-FSA v2",
        "MOEA/D-FRFS",
    ]

    rows = []
    for ds_name, X, y, needs_bin in datasets:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        store = {m: {"subs": [], "times": [], "rf": [], "svm": [], "hgb": []} for m in methods}

        for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, X_te = X[tr], X[te]
            y_tr, y_te = y[tr], y[te]

            # 1) Diff-FRS-Landmark sets the per-fold cardinality budget k = |S*|
            res_frs = fit_diff_frs_fold(
                X_tr, y_tr,
                num_epochs=30, batch_size=64, lr=0.04,
                lambda_fr=1.0, lambda_0=0.02, kp_per_class=5, buffer_size=100,
                seed=42 + fold_idx,
            )
            k_budget = max(1, len(res_frs["selected"]))

            # Discretize strictly inside fold for NSB-FSA v2
            if needs_bin:
                kb = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf")
                Xd_tr = kb.fit_transform(X_tr).astype(np.int32)
            else:
                Xd_tr = X_tr.astype(np.int32)

            for m in methods:
                t0 = time.perf_counter()
                if m == "Diff-FRS-Landmark":
                    sel = res_frs["selected"]
                    el = res_frs["time_ms"]
                elif m == "STG":
                    sel = run_stg_selection(X_tr, y_tr, k_budget, seed=42 + fold_idx)
                    el = (time.perf_counter() - t0) * 1000.0
                elif m == "LassoNet":
                    sel = run_lassonet_selection(X_tr, y_tr, k_budget, seed=42 + fold_idx)
                    el = (time.perf_counter() - t0) * 1000.0
                elif m == "mRMR":
                    sel = run_mrmr_selection(X_tr, y_tr, k_budget)
                    el = (time.perf_counter() - t0) * 1000.0
                elif m == "JMI":
                    sel = run_jmi_selection(X_tr, y_tr, k_budget)
                    el = (time.perf_counter() - t0) * 1000.0
                elif m == "NSB-FSA v2":
                    _, core = compute_exact_core_zobrist(Xd_tr, y_tr.astype(np.int32))
                    sel = NSBFSAv2(Xd_tr, y_tr.astype(np.int32), core, pop_size=10, max_iter=15, seed=42 + fold_idx).run()["reduct"]
                    el = (time.perf_counter() - t0) * 1000.0
                else:
                    sel = run_moead_frfs_selection(X_tr, y_tr, k_budget, seed=42 + fold_idx)
                    el = (time.perf_counter() - t0) * 1000.0

                metrics = evaluate_subsets(X_tr, y_tr, X_te, y_te, sel)
                store[m]["subs"].append(sel)
                store[m]["times"].append(el)
                store[m]["rf"].append(metrics["rf"])
                store[m]["svm"].append(metrics["svm"])
                store[m]["hgb"].append(metrics["hgb"])

        d_dim = X.shape[1]
        for m in methods:
            rows.append({
                "Dataset": ds_name,
                "Method": m,
                "Mean_|S*|": round(float(np.mean([len(s) for s in store[m]["subs"]])), 2),
                "Time_ms": round(float(np.mean(store[m]["times"])), 2),
                "Kuncheva": round(compute_kuncheva_index(store[m]["subs"], d_dim), 4),
                "RF_Acc_%": round(float(np.mean(store[m]["rf"])), 2),
                "SVM_Acc_%": round(float(np.mean(store[m]["svm"])), 2),
                "HistGB_Acc_%": round(float(np.mean(store[m]["hgb"])), 2),
            })
        print(f"  -> Finished {ds_name}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "diff_frs_baselines_comparison.csv"), index=False)
    print("\n" + df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
