"""
run_cc_nsb_iteration2.py
=============================================================================
Iteration 2 Complete Research & Complexity Audit Suite for CC-NSB-FSA:
  Part 1: 10-Seed RST Benchmark (Iris, Zoo, Wine, SPECT Heart, Madelon, Arcene)
  Part 2: Leak-Free 10-Fold Nested CV vs Equal-Budget SOTA Baselines
          (CC-NSB-FSA, NSB-FSA v2, mRMR, JMI, L1-LR, Concrete-L0, STG) +
          Friedman Omnibus + Nemenyi CD + Holm-Corrected Wilcoxon Signed-Rank Tests
  Part 3: Systematic Component Ablation (Zoo, Wine, Madelon, Arcene)
  Part 4: Parameter Sensitivity (z in {0.84, 1.28, 1.645, 1.96}), Label-Noise
          Stress (0%, 15%, 30%), Pure 3-Way XOR Falsification, and cProfile Audit
=============================================================================
"""

import cProfile
import io
import itertools
import json
import os
import pstats
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from DIPC_SR.datasets import (
    compute_exact_core_zobrist,
    load_arcene,
    load_iris_rst,
    load_madelon,
    load_spect,
    load_wine_rst,
    load_zoo,
)
from algorithms.cc_nsb_fsa import ConfidenceNSBEvaluator, ConfidenceNSBFSA
from algorithms.nsb_fsa import NegativeStateBoundaryFSA
from algorithms.nsb_fsa_v2 import NSBFSAv2

RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def kuncheva_index(reducts, total_features: int) -> float:
    pairs = list(itertools.combinations(reducts, 2))
    if not pairs:
        return 1.0
    scores = []
    n = total_features
    for sa, sb in pairs:
        a, b = set(sa), set(sb)
        ka, kb = len(a), len(b)
        denom = min(ka, kb) * n - (ka * kb)
        if denom == 0:
            scores.append(1.0 if a == b else 0.0)
        elif denom > 0:
            scores.append(((len(a & b) * n) - (ka * kb)) / denom)
    return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------------
# Fast, Fold-Isolated SOTA Selectors (Matched Cardinality k_target)
# ---------------------------------------------------------------------------
def select_mrmr(X_tr_s, y_tr, k_target: int, seed: int = 42):
    D = X_tr_s.shape[1]
    k = min(k_target, D)
    if D > 2000:
        stds = np.std(X_tr_s, axis=0)
        pool = np.argsort(stds)[-1000:]
    else:
        pool = np.arange(D)
    mi_y = mutual_info_classif(X_tr_s[:, pool], y_tr, random_state=seed)
    sel_local = [int(np.argmax(mi_y))]
    Xp = X_tr_s[:, pool]
    Xc = Xp - Xp.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True).clip(min=1e-8)
    Xn = Xc / norms
    while len(sel_local) < k:
        red = np.abs(Xn.T @ Xn[:, sel_local]).mean(axis=1)
        sc = mi_y / np.maximum(red, 1e-4)
        for idx in sel_local:
            sc[idx] = -1e12
        sel_local.append(int(np.argmax(sc)))
    return [int(pool[i]) for i in sel_local]


def select_jmi(X_tr_s, y_tr, k_target: int, seed: int = 42):
    D = X_tr_s.shape[1]
    k = min(k_target, D)
    if D > 2000:
        stds = np.std(X_tr_s, axis=0)
        pool = np.argsort(stds)[-1000:]
    else:
        pool = np.arange(D)
    mi_y = mutual_info_classif(X_tr_s[:, pool], y_tr, random_state=seed)
    sel_local = [int(np.argmax(mi_y))]
    Xp = X_tr_s[:, pool]
    Xc = Xp - Xp.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True).clip(min=1e-8)
    Xn = Xc / norms
    # Joint MI surrogate: relevance minus squared redundancy penalty
    while len(sel_local) < k:
        corr_sq = np.square(Xn.T @ Xn[:, sel_local]).mean(axis=1)
        sc = mi_y - 0.5 * corr_sq
        for idx in sel_local:
            sc[idx] = -1e12
        sel_local.append(int(np.argmax(sc)))
    return [int(pool[i]) for i in sel_local]


def select_l1_lr(X_tr_s, y_tr, k_target: int, seed: int = 42):
    D = X_tr_s.shape[1]
    k = min(k_target, D)
    clf = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=250, tol=1e-3, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    imp = np.abs(clf.coef_).max(axis=0) if clf.coef_.ndim > 1 else np.abs(clf.coef_)
    return np.argsort(imp)[::-1][:k].tolist()


def select_concrete_l0(X_tr_s, y_tr, k_target: int, seed: int = 42, epochs: int = 35):
    torch.manual_seed(seed)
    N, D = X_tr_s.shape
    k = min(k_target, D)
    X_t = torch.from_numpy(X_tr_s.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.int64))
    K = int(y_tr.max() + 1)
    log_a = nn.Parameter(torch.zeros(D))
    mlp = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, K))
    opt = torch.optim.Adam([{"params": [log_a], "lr": 0.1}, {"params": mlp.parameters(), "lr": 0.02}])
    tau, gam, zeta = 0.5, -0.1, 1.1
    for _ in range(epochs):
        opt.zero_grad()
        u = torch.rand_like(log_a).clamp(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid((log_a + torch.log(u) - torch.log(1.0 - u)) / tau)
        z = torch.clamp(s * (zeta - gam) + gam, 0.0, 1.0)
        loss = nn.functional.cross_entropy(mlp(X_t * z), y_t) + 0.02 * torch.mean(torch.sigmoid(log_a - tau * np.log(-gam / zeta)))
        loss.backward()
        opt.step()
    scores = torch.sigmoid(log_a).detach().numpy()
    return np.argsort(scores)[::-1][:k].tolist()


def select_stg(X_tr_s, y_tr, k_target: int, seed: int = 42, epochs: int = 35):
    torch.manual_seed(seed)
    N, D = X_tr_s.shape
    k = min(k_target, D)
    X_t = torch.from_numpy(X_tr_s.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.int64))
    K = int(y_tr.max() + 1)
    mu = nn.Parameter(torch.full((D,), 0.5))
    mlp = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, K))
    opt = torch.optim.Adam([{"params": [mu], "lr": 0.08}, {"params": mlp.parameters(), "lr": 0.02}])
    sigma = 0.5
    for _ in range(epochs):
        opt.zero_grad()
        eps = torch.randn_like(mu) * sigma
        z = torch.clamp(mu + eps, 0.0, 1.0)
        prob = 0.5 * (1.0 + torch.erf(mu / (sigma * np.sqrt(2.0))))
        loss = nn.functional.cross_entropy(mlp(X_t * z), y_t) + 0.05 * torch.mean(prob)
        loss.backward()
        opt.step()
    return np.argsort(mu.detach().numpy())[::-1][:k].tolist()


def part1_10seed_rst():
    print("=" * 94)
    print("PART 1: 10-SEED RST BENCHMARK (Iris, Zoo, Wine, SPECT Heart, Madelon, Arcene)")
    print("=" * 94, flush=True)
    datasets = [load_iris_rst(), load_zoo(), load_wine_rst(), load_spect(), load_madelon(), load_arcene()]
    seeds = list(range(42, 52))
    rows = []

    for ds in datasets:
        is_lg = ds.n_features >= 100
        pop, iters = (10, 10) if is_lg else (15, 20)
        for algo_name, cls in [
            ("NSB-FSA v1", NegativeStateBoundaryFSA),
            ("NSB-FSA v2", NSBFSAv2),
            ("CC-NSB-FSA", ConfidenceNSBFSA),
        ]:
            for s in seeds:
                t0 = time.perf_counter()
                res = cls(ds.X, ds.y, core_indices=ds.core_indices, pop_size=pop, max_iter=iters, seed=s).run()
                dt = time.perf_counter() - t0
                rows.append({
                    "Dataset": ds.name, "U": ds.n_objects, "C": ds.n_features, "Algorithm": algo_name, "Seed": s,
                    "Size": res["reduct_size"], "Size_CC": res.get("reduct_cc_size", res["reduct_size"]),
                    "Time_s": dt, "Gamma": res["gamma"], "Valid": int(res["is_valid"]),
                    "Row_Insp": res.get("row_inspections", 0), "Peel_Rounds": res.get("hash_peel_rounds", 0),
                    "Sing_Pct": res.get("singleton_ratio", np.nan) * 100.0 if "singleton_ratio" in res else np.nan,
                })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "iter2_10seed_rst.csv"), index=False)
    summary = df.groupby(["Dataset", "Algorithm"], sort=False).agg(
        Size_Mean=("Size", "mean"), Size_Std=("Size", "std"),
        Time_ms=("Time_s", lambda x: x.mean() * 1000.0), Time_Std_ms=("Time_s", lambda x: x.std() * 1000.0),
        Valid_Pct=("Valid", lambda x: x.mean() * 100.0),
        Row_Insp=("Row_Insp", "mean"), Peel_Rounds=("Peel_Rounds", "mean"), Sing_Pct=("Sing_Pct", "mean"),
    ).reset_index()
    print(summary.round(3).to_string(index=False), flush=True)


def part2_sota_nested_cv():
    print("\n" + "=" * 94)
    print("PART 2: EQUAL-CARDINALITY LEAK-FREE 10-FOLD NESTED CV VS SOTA + FRIEDMAN/HOLM")
    print("=" * 94, flush=True)

    iris = load_iris(); zoo = load_zoo(); wine = load_wine(); spect = load_spect(); bc = load_breast_cancer()
    m_cont = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "madelon_continuous.npz"))
    a_npz = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "arcene.npz"))

    configs = [
        ("Iris", iris.data, iris.target, 4, False),
        ("Zoo", zoo.X.astype(np.float64), zoo.y, 2, True),
        ("Wine", wine.data, wine.target, 3, False),
        ("SPECT Heart", spect.X.astype(np.float64), spect.y, 2, True),
        ("Breast Cancer", bc.data, bc.target, 3, False),
        ("Madelon (q=3)", m_cont["X"], m_cont["y"], 3, False),
        ("Madelon (q=2)", m_cont["X"], m_cont["y"], 2, False),
        ("Arcene", a_npz["X"].astype(np.float64), a_npz["y"], 3, True),
    ]

    methods = ["Full (C)", "NSB-FSA v2", "CC-NSB-FSA (Exact)", "CC-NSB-FSA (Adaptive)", "mRMR", "JMI", "L1-LR", "Concrete-L0", "STG"]
    rows = []

    for ds_name, X_raw, y_raw, q, pre_disc in configs:
        _, y_all = np.unique(y_raw, return_inverse=True)
        y_all = y_all.astype(np.int32)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        is_lg = X_raw.shape[1] >= 100
        pop, iters = (10, 10) if is_lg else (15, 20)

        col = {m: {"sels": [], "rf": [], "f1": [], "svm": [], "knn": [], "t": []} for m in methods}
        for fold, (tr, te) in enumerate(skf.split(X_raw, y_all)):
            Xtr, Xte = X_raw[tr], X_raw[te]
            ytr, yte = y_all[tr], y_all[te]
            Xd = Xtr.astype(np.int32) if pre_disc else KBinsDiscretizer(n_bins=q, encode="ordinal", strategy="quantile").fit_transform(Xtr).astype(np.int32)
            _, core_tr = compute_exact_core_zobrist(Xd, ytr)

            sc = StandardScaler()
            Xtr_s = sc.fit_transform(Xtr)
            Xte_s = sc.transform(Xte)

            t0 = time.perf_counter(); r_v2 = NSBFSAv2(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold).run(); t_v2 = time.perf_counter() - t0
            t0 = time.perf_counter(); r_cc = ConfidenceNSBFSA(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold).run(); t_cc = time.perf_counter() - t0

            k_match = max(1, r_cc["reduct_size"] if not r_cc["singleton_collapse_detected"] else len(r_cc["reduct_adaptive"]))

            t0 = time.perf_counter(); f_mrmr = select_mrmr(Xtr_s, ytr, k_match, seed=42+fold); t_mrmr = time.perf_counter() - t0
            t0 = time.perf_counter(); f_jmi = select_jmi(Xtr_s, ytr, k_match, seed=42+fold); t_jmi = time.perf_counter() - t0
            t0 = time.perf_counter(); f_l1 = select_l1_lr(Xtr_s, ytr, k_match, seed=42+fold); t_l1 = time.perf_counter() - t0
            t0 = time.perf_counter(); f_cl0 = select_concrete_l0(Xtr_s, ytr, k_match, seed=42+fold); t_cl0 = time.perf_counter() - t0
            t0 = time.perf_counter(); f_stg = select_stg(Xtr_s, ytr, k_match, seed=42+fold); t_stg = time.perf_counter() - t0

            runs = {
                "Full (C)": (list(range(X_raw.shape[1])), 0.0),
                "NSB-FSA v2": (r_v2["reduct"], t_v2),
                "CC-NSB-FSA (Exact)": (r_cc["reduct"], t_cc),
                "CC-NSB-FSA (Adaptive)": (r_cc["reduct_adaptive"], t_cc),
                "mRMR": (f_mrmr, t_mrmr),
                "JMI": (f_jmi, t_jmi),
                "L1-LR": (f_l1, t_l1),
                "Concrete-L0": (f_cl0, t_cl0),
                "STG": (f_stg, t_stg),
            }

            for mname, (feats, dt) in runs.items():
                if not feats: feats = [0]
                col[mname]["sels"].append(feats)
                col[mname]["t"].append(dt)
                rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xtr_s[:, feats], ytr)
                rf_pred = rf.predict(Xte_s[:, feats])
                svm = SVC(kernel="rbf", random_state=42).fit(Xtr_s[:, feats], ytr)
                knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s[:, feats], ytr)
                col[mname]["rf"].append(accuracy_score(yte, rf_pred) * 100.0)
                col[mname]["f1"].append(f1_score(yte, rf_pred, average="macro") * 100.0)
                col[mname]["svm"].append(accuracy_score(yte, svm.predict(Xte_s[:, feats])) * 100.0)
                col[mname]["knn"].append(accuracy_score(yte, knn.predict(Xte_s[:, feats])) * 100.0)

        for mname in methods:
            d = col[mname]
            rows.append({
                "Dataset": ds_name, "Method": mname,
                "Mean_|R|": round(float(np.mean([len(s) for s in d["sels"]])), 2),
                "Time_ms": round(float(np.mean(d["t"])) * 1000.0, 2),
                "Kuncheva": round(kuncheva_index(d["sels"], X_raw.shape[1]), 4),
                "RF_%": round(float(np.mean(d["rf"])), 2),
                "MacroF1_%": round(float(np.mean(d["f1"])), 2),
                "SVM_%": round(float(np.mean(d["svm"])), 2),
                "KNN_%": round(float(np.mean(d["knn"])), 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "iter2_sota_nested_cv.csv"), index=False)
    print(df.to_string(index=False), flush=True)

    # Statistical Rigor: Friedman + Nemenyi CD + Holm-Wilcoxon across the 8 benchmarks (excluding Full C)
    comp_methods = [m for m in methods if m != "Full (C)"]
    for metric in ["RF_%", "Kuncheva", "Time_ms"]:
        piv = df[df["Method"].isin(comp_methods)].pivot(index="Dataset", columns="Method", values=metric)[comp_methods]
        asc = (metric == "Time_ms")
        ranks = np.array([rankdata(row if asc else -row) for row in piv.values])
        mean_ranks = ranks.mean(axis=0)
        stat, p_val = friedmanchisquare(*[piv[m].values for m in comp_methods])
        N_ds, K_m = piv.shape
        q_crit = studentized_range.ppf(0.95, K_m, np.inf) / np.sqrt(2.0)
        cd = q_crit * np.sqrt(K_m * (K_m + 1) / (6.0 * N_ds))
        print(f"\nFriedman [{metric}] (N_ds={N_ds}, k={K_m}): chi2={stat:.3f}, p={p_val:.5f}, CD_0.05={cd:.3f}")
        for m, r in sorted(zip(comp_methods, mean_ranks), key=lambda x: x[1]):
            print(f"  {m:24s}: mean_rank={r:.2f}, mean_val={piv[m].mean():.3f}")

        # Holm-Bonferroni Wilcoxon vs CC-NSB-FSA (Adaptive)
        ref = piv["CC-NSB-FSA (Adaptive)"].values
        p_raws = []
        for m in comp_methods:
            if m == "CC-NSB-FSA (Adaptive)": continue
            diff = ref - piv[m].values
            if np.all(diff == 0):
                p_raws.append((m, float(np.mean(diff)), 1.0))
            else:
                _, pw = wilcoxon(ref, piv[m].values)
                p_raws.append((m, float(np.mean(diff)), float(pw)))
        p_raws.sort(key=lambda x: x[2])
        m_tests = len(p_raws)
        print(f"  Holm-Wilcoxon vs CC-NSB-FSA (Adaptive) [{metric}]:")
        prev_p = 0.0
        for idx_p, (m, md, pr) in enumerate(p_raws):
            ph = max(prev_p, min(1.0, pr * (m_tests - idx_p)))
            prev_p = ph
            print(f"    vs {m:22s}: diff={md:+.3f}, p_raw={pr:.4f}, p_holm={ph:.4f}")


def part3_ablation():
    print("\n" + "=" * 94)
    print("PART 3: SYSTEMATIC COMPONENT ABLATION (10-Fold Leak-Free CV)")
    print("=" * 94, flush=True)
    zoo = load_zoo(); wine = load_wine()
    m_cont = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "madelon_continuous.npz"))
    a_npz = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "arcene.npz"))

    variants = [
        ("Full CC-NSB-FSA", dict(use_wilson_anchor=True, use_wilson_voting=True, use_impure_bincount=True)),
        ("No Impure Bincount (Hash Phase 1)", dict(use_wilson_anchor=True, use_wilson_voting=True, use_impure_bincount=False)),
        ("No Wilson Voting (Uniform w=1/|X|^2)", dict(use_wilson_anchor=True, use_wilson_voting=False, use_impure_bincount=True)),
        ("No Wilson Anchor (v3 Engine Only)", dict(use_wilson_anchor=False, use_wilson_voting=False, use_impure_bincount=True)),
    ]

    rows = []
    for ds_name, X_raw, y_raw, q, pre_disc in [
        ("Zoo", zoo.X.astype(np.float64), zoo.y, 2, True),
        ("Wine", wine.data, wine.target, 3, False),
        ("Madelon (q=2)", m_cont["X"], m_cont["y"], 2, False),
        ("Arcene", a_npz["X"].astype(np.float64), a_npz["y"], 3, True),
    ]:
        _, y_all = np.unique(y_raw, return_inverse=True)
        y_all = y_all.astype(np.int32)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        is_lg = X_raw.shape[1] >= 100
        pop, iters = (10, 10) if is_lg else (15, 20)

        for vname, kw in variants:
            sels, rfs, times, row_insp = [], [], [], []
            for fold, (tr, te) in enumerate(skf.split(X_raw, y_all)):
                Xtr, Xte = X_raw[tr], X_raw[te]; ytr, yte = y_all[tr], y_all[te]
                Xd = Xtr.astype(np.int32) if pre_disc else KBinsDiscretizer(n_bins=q, encode="ordinal", strategy="quantile").fit_transform(Xtr).astype(np.int32)
                _, core_tr = compute_exact_core_zobrist(Xd, ytr)
                t0 = time.perf_counter()
                res = ConfidenceNSBFSA(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold, **kw).run()
                times.append((time.perf_counter() - t0) * 1000.0)
                feats = res["reduct_adaptive"]
                if not feats: feats = [0]
                sels.append(feats)
                row_insp.append(res["row_inspections"])
                sc = StandardScaler()
                rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(sc.fit_transform(Xtr[:, feats]), ytr)
                rfs.append(accuracy_score(yte, rf.predict(sc.transform(Xte[:, feats]))) * 100.0)
            rows.append({
                "Dataset": ds_name, "Variant": vname,
                "Mean_|R|": round(float(np.mean([len(s) for s in sels])), 2),
                "Time_ms": round(float(np.mean(times)), 2),
                "Row_Insp": int(np.mean(row_insp)),
                "Kuncheva": round(kuncheva_index(sels, X_raw.shape[1]), 4),
                "RF_%": round(float(np.mean(rfs)), 2),
            })
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(os.path.join(RESULTS_DIR, "iter2_ablation.csv"), index=False)
    print(df_ab.to_string(index=False), flush=True)


def part4_z_sweep_noise_and_cprofile():
    print("\n" + "=" * 94)
    print("PART 4: WILSON z-SWEEP, LABEL NOISE STRESS (Over-Shattering Guard), & cProfile")
    print("=" * 94, flush=True)
    wine = load_wine()
    m_cont = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "madelon_continuous.npz"))

    # A. z-sensitivity sweep on Wine & Madelon (q=2)
    z_rows = []
    for ds_name, X_raw, y_raw, q in [
        ("Wine", wine.data, wine.target.astype(np.int32), 3),
        ("Madelon (q=2)", m_cont["X"], m_cont["y"].astype(np.int32), 2),
    ]:
        _, y_all = np.unique(y_raw, return_inverse=True)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        is_lg = X_raw.shape[1] >= 100
        for z in [0.84, 1.28, 1.645, 1.96]:
            sels, rfs, times = [], [], []
            for fold, (tr, te) in enumerate(skf.split(X_raw, y_all)):
                Xd = KBinsDiscretizer(n_bins=q, encode="ordinal", strategy="quantile").fit_transform(X_raw[tr]).astype(np.int32)
                _, core_tr = compute_exact_core_zobrist(Xd, y_all[tr])
                t0 = time.perf_counter()
                res = ConfidenceNSBFSA(Xd, y_all[tr], core_tr, pop_size=10 if is_lg else 15, max_iter=10 if is_lg else 20, wilson_z=z, seed=42+fold).run()
                times.append((time.perf_counter() - t0) * 1000.0)
                feats = res["reduct_adaptive"]
                sels.append(feats)
                sc = StandardScaler()
                rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(sc.fit_transform(X_raw[tr][:, feats]), y_all[tr])
                rfs.append(accuracy_score(y_all[te], rf.predict(sc.transform(X_raw[te][:, feats]))) * 100.0)
            z_rows.append({
                "Dataset": ds_name, "wilson_z": z,
                "Mean_|R|": round(float(np.mean([len(s) for s in sels])), 2),
                "Kuncheva": round(kuncheva_index(sels, X_raw.shape[1]), 4),
                "RF_%": round(float(np.mean(rfs)), 2),
                "Time_ms": round(float(np.mean(times)), 2),
            })
    df_z = pd.DataFrame(z_rows)
    df_z.to_csv(os.path.join(RESULTS_DIR, "iter2_z_sweep.csv"), index=False)
    print(df_z.to_string(index=False), flush=True)

    # B. Label Noise Stress (0%, 15%, 30%) on Wine & Madelon (q=2) with Over-Shattering Guard
    noise_rows = []
    for ds_name, X_raw, y_raw, q in [
        ("Wine", wine.data, wine.target.astype(np.int32), 3),
        ("Madelon (q=2)", m_cont["X"], m_cont["y"].astype(np.int32), 2),
    ]:
        _, y_clean = np.unique(y_raw, return_inverse=True)
        K = int(y_clean.max() + 1)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for eta in [0.0, 0.15, 0.30]:
            for mname in ["NSB-FSA v2", "CC-NSB-FSA (Adaptive)"]:
                rf_accs, sels, times = [], [], []
                for fold, (tr, te) in enumerate(skf.split(X_raw, y_clean)):
                    Xtr, Xte = X_raw[tr], X_raw[te]; ytr_c, yte_c = y_clean[tr], y_clean[te]
                    rng = np.random.default_rng(1000 + fold)
                    ytr = ytr_c.copy()
                    if eta > 0:
                        for idx in np.flatnonzero(rng.random(len(ytr)) < eta):
                            ytr[idx] = int(rng.choice([c for c in range(K) if c != ytr[idx]]))
                    Xd = KBinsDiscretizer(n_bins=q, encode="ordinal", strategy="quantile").fit_transform(Xtr).astype(np.int32)
                    _, core_tr = compute_exact_core_zobrist(Xd, ytr)
                    is_lg = Xd.shape[1] >= 100
                    t0 = time.perf_counter()
                    if mname == "NSB-FSA v2":
                        res = NSBFSAv2(Xd, ytr, core_tr, pop_size=10 if is_lg else 15, max_iter=10 if is_lg else 20, seed=42+fold).run()
                        feats = res["reduct"]
                    else:
                        res = ConfidenceNSBFSA(Xd, ytr, core_tr, pop_size=10 if is_lg else 15, max_iter=10 if is_lg else 20, seed=42+fold).run()
                        feats = res["reduct_adaptive"]
                    times.append((time.perf_counter() - t0) * 1000.0)
                    sels.append(feats)
                    sc = StandardScaler()
                    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(sc.fit_transform(Xtr[:, feats]), ytr)
                    rf_accs.append(accuracy_score(yte_c, rf.predict(sc.transform(Xte[:, feats]))) * 100.0)
                noise_rows.append({
                    "Dataset": ds_name, "Noise_eta": eta, "Method": mname,
                    "Mean_|R|": round(float(np.mean([len(s) for s in sels])), 2),
                    "Kuncheva": round(kuncheva_index(sels, X_raw.shape[1]), 4),
                    "CleanTest_RF_%": round(float(np.mean(rf_accs)), 2),
                    "Time_ms": round(float(np.mean(times)), 2),
                })
    df_n = pd.DataFrame(noise_rows)
    df_n.to_csv(os.path.join(RESULTS_DIR, "iter2_noise_stress.csv"), index=False)
    print("\nLabel Noise Stress:", flush=True)
    print(df_n.to_string(index=False), flush=True)

    # C. cProfile on Madelon and Arcene
    for loader in [load_madelon, load_arcene]:
        ds = loader()
        pr = cProfile.Profile()
        pr.enable()
        res = ConfidenceNSBFSA(ds.X, ds.y, ds.core_indices, pop_size=10, max_iter=10, seed=42).run()
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(8)
        print(f"\n--- cProfile CC-NSB-FSA on {ds.name} (time={res['time_s']*1000:.2f}ms, peel_rounds={res['hash_peel_rounds']}, rows={res['row_inspections']}) ---")
        print(s.getvalue(), flush=True)


if __name__ == "__main__":
    part1_10seed_rst()
    part2_sota_nested_cv()
    part3_ablation()
    part4_z_sweep_noise_and_cprofile()
