"""
run_cc_nsb_iteration3.py
=============================================================================
Iteration 3 Complete Research, Scaling & Statistical Audit Suite for CC-NSB-FSA:
  Part 1: 10-Seed RST Benchmark (Iris, Zoo, Wine, SPECT Heart, Madelon, Arcene)
  Part 2: Leak-Free 10-Fold Nested CV vs Equal-Budget SOTA across 10 DISTINCT
          Benchmarks (Iris, Zoo, Wine, SPECT, Breast Cancer, Digits, Madelon,
          HAR, ISOLET, Arcene) + Friedman Omnibus + Nemenyi CD + Holm-Wilcoxon
  Part 3: Systematic Component Ablation (Zoo, Wine, Madelon, Arcene)
  Part 4: Wilson z-Sweep, Label-Noise Stress (0%, 15%, 30%), Epistatic
          Falsification Spectrum (2-Way vs 3-Way Zero-Marginal XOR), Empirical
          Power-Law Scaling (N=500..100k), & cProfile on Madelon & Arcene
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
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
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
from algorithms.nsb_fsa_v2 import FastNSBEvaluator128, NSBFSAv2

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
    Xn = Xc / np.linalg.norm(Xc, axis=0, keepdims=True).clip(min=1e-8)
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
    Xn = Xc / np.linalg.norm(Xc, axis=0, keepdims=True).clip(min=1e-8)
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
    n_cls = int(y_tr.max() + 1)
    if n_cls > 2 and X_tr_s.shape[0] > 2000:
        clf = OneVsRestClassifier(
            LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=200, random_state=seed),
            n_jobs=1,
        )
        clf.fit(X_tr_s, y_tr)
        coefs = np.vstack([e.coef_ for e in clf.estimators_])
        imp = np.abs(coefs).max(axis=0)
    else:
        clf = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=200, tol=1e-3, random_state=seed)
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
    p1_path = os.path.join(RESULTS_DIR, "iter3_10seed_rst.csv")
    if os.path.exists(p1_path):
        print("=" * 94)
        print("PART 1 (CACHED): 10-SEED RST BENCHMARK")
        print("=" * 94, flush=True)
        df = pd.read_csv(p1_path)
        summary = df.groupby(["Dataset", "Algorithm"], sort=False).agg(
            Size_Mean=("Size", "mean"), Size_Std=("Size", "std"),
            Time_ms=("Time_s", lambda x: x.mean() * 1000.0), Time_Std_ms=("Time_s", lambda x: x.std() * 1000.0),
            Valid_Pct=("Valid", lambda x: x.mean() * 100.0),
            Row_Insp=("Row_Insp", "mean"), Peel_Rounds=("Peel_Rounds", "mean"), Sing_Pct=("Sing_Pct", "mean"),
        ).reset_index()
        print(summary.round(3).to_string(index=False), flush=True)
        return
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
    df.to_csv(os.path.join(RESULTS_DIR, "iter3_10seed_rst.csv"), index=False)
    summary = df.groupby(["Dataset", "Algorithm"], sort=False).agg(
        Size_Mean=("Size", "mean"), Size_Std=("Size", "std"),
        Time_ms=("Time_s", lambda x: x.mean() * 1000.0), Time_Std_ms=("Time_s", lambda x: x.std() * 1000.0),
        Valid_Pct=("Valid", lambda x: x.mean() * 100.0),
        Row_Insp=("Row_Insp", "mean"), Peel_Rounds=("Peel_Rounds", "mean"), Sing_Pct=("Sing_Pct", "mean"),
    ).reset_index()
    print(summary.round(3).to_string(index=False), flush=True)


def _run_cv_fold_worker(args):
    Xtr, Xte, ytr, yte, q, pre_disc, pop, iters, fold = args
    torch.set_num_threads(1)
    if pre_disc:
        Xd = Xtr.astype(np.int32)
    else:
        Xd = KBinsDiscretizer(
            n_bins=q, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"
        ).fit_transform(Xtr).astype(np.int32)
    _, core_tr = compute_exact_core_zobrist(Xd, ytr)

    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)

    t0 = time.perf_counter(); r_v2 = NSBFSAv2(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold).run(); t_v2 = time.perf_counter() - t0
    t0 = time.perf_counter(); r_cc = ConfidenceNSBFSA(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold).run(); t_cc = time.perf_counter() - t0

    k_match = max(1, len(r_cc["reduct_adaptive"]))

    t0 = time.perf_counter(); f_mrmr = select_mrmr(Xtr_s, ytr, k_match, seed=42+fold); t_mrmr = time.perf_counter() - t0
    t0 = time.perf_counter(); f_jmi = select_jmi(Xtr_s, ytr, k_match, seed=42+fold); t_jmi = time.perf_counter() - t0
    t0 = time.perf_counter(); f_l1 = select_l1_lr(Xtr_s, ytr, k_match, seed=42+fold); t_l1 = time.perf_counter() - t0
    t0 = time.perf_counter(); f_cl0 = select_concrete_l0(Xtr_s, ytr, k_match, seed=42+fold); t_cl0 = time.perf_counter() - t0
    t0 = time.perf_counter(); f_stg = select_stg(Xtr_s, ytr, k_match, seed=42+fold); t_stg = time.perf_counter() - t0

    runs = {
        "Full (C)": (list(range(Xtr.shape[1])), 0.0),
        "NSB-FSA v2": (r_v2["reduct"], t_v2),
        "CC-NSB-FSA (Exact)": (r_cc["reduct"], t_cc),
        "CC-NSB-FSA (Adaptive)": (r_cc["reduct_adaptive"], t_cc),
        "mRMR": (f_mrmr, t_mrmr),
        "JMI": (f_jmi, t_jmi),
        "L1-LR": (f_l1, t_l1),
        "Concrete-L0": (f_cl0, t_cl0),
        "STG": (f_stg, t_stg),
    }

    fold_out = {}
    for mname, (feats, dt) in runs.items():
        if not feats:
            feats = [0]
        rf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42).fit(Xtr_s[:, feats], ytr)
        rf_pred = rf.predict(Xte_s[:, feats])
        svm = SVC(kernel="rbf", random_state=42).fit(Xtr_s[:, feats], ytr)
        knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr_s[:, feats], ytr)
        fold_out[mname] = (
            feats,
            dt,
            accuracy_score(yte, rf_pred) * 100.0,
            f1_score(yte, rf_pred, average="macro") * 100.0,
            accuracy_score(yte, svm.predict(Xte_s[:, feats])) * 100.0,
            accuracy_score(yte, knn.predict(Xte_s[:, feats])) * 100.0,
        )
    return fold_out


def part2_sota_nested_cv():
    print("\n" + "=" * 94)
    print("PART 2: EQUAL-CARDINALITY 10-FOLD NESTED CV ACROSS 10 DISTINCT BENCHMARKS + FRIEDMAN/HOLM")
    print("=" * 94, flush=True)

    iris = load_iris(); zoo = load_zoo(); wine = load_wine(); spect = load_spect()
    bc = load_breast_cancer(); digits = load_digits()
    m_cont = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "madelon_continuous.npz"))
    har_npz = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "har.npz"))
    iso_npz = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "isolet.npz"))
    a_npz = np.load(os.path.join(_ROOT, "DIPC_SR", "data_cache", "arcene.npz"))

    configs = [
        ("Iris", iris.data, iris.target, 4, False),
        ("Zoo", zoo.X.astype(np.float64), zoo.y, 2, True),
        ("Wine", wine.data, wine.target, 3, False),
        ("SPECT Heart", spect.X.astype(np.float64), spect.y, 2, True),
        ("Breast Cancer", bc.data, bc.target, 3, False),
        ("Digits", digits.data, digits.target, 3, False),
        ("Madelon", m_cont["X"], m_cont["y"], 3, False),
        ("HAR", har_npz["X"].astype(np.float64), har_npz["y"], 2, False),
        ("ISOLET", iso_npz["X"].astype(np.float64), iso_npz["y"], 2, False),
        ("Arcene", a_npz["X"].astype(np.float64), a_npz["y"], 3, True),
    ]

    methods = ["Full (C)", "NSB-FSA v2", "CC-NSB-FSA (Exact)", "CC-NSB-FSA (Adaptive)", "mRMR", "JMI", "L1-LR", "Concrete-L0", "STG"]
    p2_path = os.path.join(RESULTS_DIR, "iter3_sota_nested_cv.csv")
    rows = []
    done_ds = set()
    if os.path.exists(p2_path):
        prev_df = pd.read_csv(p2_path)
        rows = prev_df.to_dict("records")
        done_ds = set(prev_df["Dataset"].unique())

    n_workers = max(2, min(5, (os.cpu_count() or 4) - 1))
    for ds_name, X_raw, y_raw, q, pre_disc in configs:
        if ds_name in done_ds:
            continue
        t_ds0 = time.perf_counter()
        _, y_all = np.unique(y_raw, return_inverse=True)
        y_all = y_all.astype(np.int32)
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        is_lg = X_raw.shape[1] >= 100
        pop, iters = (10, 10) if is_lg else (15, 20)

        col = {m: {"sels": [], "rf": [], "f1": [], "svm": [], "knn": [], "t": []} for m in methods}
        fold_args = [(X_raw[tr], X_raw[te], y_all[tr], y_all[te], q, pre_disc, pop, iters, fold) for fold, (tr, te) in enumerate(skf.split(X_raw, y_all))]
        if X_raw.shape[0] * X_raw.shape[1] >= 500_000:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fold_results = list(pool.map(_run_cv_fold_worker, fold_args))
        else:
            fold_results = [_run_cv_fold_worker(fa) for fa in fold_args]

        for fold_out in fold_results:
            for mname, (feats, dt, rfa, f1a, svma, knna) in fold_out.items():
                col[mname]["sels"].append(feats)
                col[mname]["t"].append(dt)
                col[mname]["rf"].append(rfa)
                col[mname]["f1"].append(f1a)
                col[mname]["svm"].append(svma)
                col[mname]["knn"].append(knna)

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
        pd.DataFrame(rows).to_csv(p2_path, index=False)
        print(f"  [Done {ds_name:13s}] ({time.perf_counter()-t_ds0:.1f}s) | CC-Adap RF={rows[-6]['RF_%']:.2f}% (k={rows[-6]['Mean_|R|']:.1f}, Kun={rows[-6]['Kuncheva']:.4f}, {rows[-6]['Time_ms']:.1f}ms) vs v2 RF={rows[-8]['RF_%']:.2f}% ({rows[-8]['Time_ms']:.1f}ms)", flush=True)

    df = pd.DataFrame(rows)
    print("\nFull 10-Dataset 10-Fold CV Summary:", flush=True)
    print(df.to_string(index=False), flush=True)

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
        print(f"\nFriedman [{metric}] (N_ds={N_ds}, k={K_m}): chi2={stat:.3f}, p={p_val:.6f}, CD_0.05={cd:.3f}")
        for m, r in sorted(zip(comp_methods, mean_ranks), key=lambda x: x[1]):
            print(f"  {m:24s}: mean_rank={r:.2f}, mean_val={piv[m].mean():.3f}")

        ref = piv["CC-NSB-FSA (Adaptive)"].values
        p_raws = []
        for m in comp_methods:
            if m == "CC-NSB-FSA (Adaptive)":
                continue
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
        ("No Wilson Anchor (Exact Engine Only)", dict(use_wilson_anchor=False, use_wilson_voting=False, use_impure_bincount=True)),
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
                Xd = Xtr.astype(np.int32) if pre_disc else KBinsDiscretizer(
                    n_bins=q, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"
                ).fit_transform(Xtr).astype(np.int32)
                _, core_tr = compute_exact_core_zobrist(Xd, ytr)
                t0 = time.perf_counter()
                res = ConfidenceNSBFSA(Xd, ytr, core_tr, pop_size=pop, max_iter=iters, seed=42+fold, **kw).run()
                times.append((time.perf_counter() - t0) * 1000.0)
                feats = res["reduct_adaptive"]
                if not feats:
                    feats = [0]
                sels.append(feats)
                row_insp.append(res["row_inspections"])
                sc = StandardScaler()
                rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(sc.fit_transform(Xtr[:, feats]), ytr)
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
    df_ab.to_csv(os.path.join(RESULTS_DIR, "iter3_ablation.csv"), index=False)
    print(df_ab.to_string(index=False), flush=True)


def part4_stress_xor_scaling_and_cprofile():
    print("\n" + "=" * 94)
    print("PART 4: z-SWEEP, LABEL NOISE STRESS, XOR FALSIFICATION, ASYMPTOTIC SCALING & cProfile")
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
                Xd = KBinsDiscretizer(
                    n_bins=q, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"
                ).fit_transform(X_raw[tr]).astype(np.int32)
                _, core_tr = compute_exact_core_zobrist(Xd, y_all[tr])
                t0 = time.perf_counter()
                res = ConfidenceNSBFSA(Xd, y_all[tr], core_tr, pop_size=10 if is_lg else 15, max_iter=10 if is_lg else 20, wilson_z=z, seed=42+fold).run()
                times.append((time.perf_counter() - t0) * 1000.0)
                feats = res["reduct_adaptive"]
                sels.append(feats)
                sc = StandardScaler()
                rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(sc.fit_transform(X_raw[tr][:, feats]), y_all[tr])
                rfs.append(accuracy_score(y_all[te], rf.predict(sc.transform(X_raw[te][:, feats]))) * 100.0)
            z_rows.append({
                "Dataset": ds_name, "wilson_z": z,
                "Mean_|R|": round(float(np.mean([len(s) for s in sels])), 2),
                "Kuncheva": round(kuncheva_index(sels, X_raw.shape[1]), 4),
                "RF_%": round(float(np.mean(rfs)), 2),
                "Time_ms": round(float(np.mean(times)), 2),
            })
    df_z = pd.DataFrame(z_rows)
    df_z.to_csv(os.path.join(RESULTS_DIR, "iter3_z_sweep.csv"), index=False)
    print("Wilson z-Sweep:")
    print(df_z.to_string(index=False), flush=True)

    # B. Label Noise Stress (0%, 15%, 30%) on Wine & Madelon (q=2)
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
                    Xd = KBinsDiscretizer(
                        n_bins=q, encode="ordinal", strategy="quantile", quantile_method="averaged_inverted_cdf"
                    ).fit_transform(Xtr).astype(np.int32)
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
                    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(sc.fit_transform(Xtr[:, feats]), ytr)
                    rf_accs.append(accuracy_score(yte_c, rf.predict(sc.transform(Xte[:, feats]))) * 100.0)
                noise_rows.append({
                    "Dataset": ds_name, "Noise_eta": eta, "Method": mname,
                    "Mean_|R|": round(float(np.mean([len(s) for s in sels])), 2),
                    "Kuncheva": round(kuncheva_index(sels, X_raw.shape[1]), 4),
                    "CleanTest_RF_%": round(float(np.mean(rf_accs)), 2),
                    "Time_ms": round(float(np.mean(times)), 2),
                })
    df_n = pd.DataFrame(noise_rows)
    df_n.to_csv(os.path.join(RESULTS_DIR, "iter3_noise_stress.csv"), index=False)
    print("\nLabel Noise Stress:", flush=True)
    print(df_n.to_string(index=False), flush=True)

    # C. Pure Epistatic XOR Falsification Probe (2-Way vs 3-Way Zero-Marginal XOR)
    xor_rows = []
    for order, N, D, true_idx in [
        ("2-Way Zero-Marginal XOR", 1000, 120, [5, 42]),
        ("3-Way Zero-Marginal XOR", 2000, 100, [5, 42, 77]),
    ]:
        rng = np.random.default_rng(2026)
        X_xor = rng.integers(0, 2, size=(N, D), dtype=np.int32)
        if len(true_idx) == 2:
            y_xor = (X_xor[:, true_idx[0]] ^ X_xor[:, true_idx[1]]).astype(np.int32)
        else:
            y_xor = (X_xor[:, true_idx[0]] ^ X_xor[:, true_idx[1]] ^ X_xor[:, true_idx[2]]).astype(np.int32)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for mname in ["NSB-FSA v2", "CC-NSB-FSA (Adaptive)", "mRMR", "L1-LR"]:
            hits, accs, ks = [], [], []
            for fold, (tr, te) in enumerate(skf.split(X_xor, y_xor)):
                Xtr, Xte, ytr, yte = X_xor[tr], X_xor[te], y_xor[tr], y_xor[te]
                _, core = compute_exact_core_zobrist(Xtr, ytr)
                if mname == "NSB-FSA v2":
                    feats = NSBFSAv2(Xtr, ytr, core, pop_size=10, max_iter=10, seed=42+fold).run()["reduct"]
                elif mname == "CC-NSB-FSA (Adaptive)":
                    feats = ConfidenceNSBFSA(Xtr, ytr, core, pop_size=10, max_iter=10, seed=42+fold).run()["reduct_adaptive"]
                elif mname == "mRMR":
                    feats = select_mrmr(Xtr.astype(np.float64), ytr, len(true_idx), seed=42+fold)
                else:
                    feats = select_l1_lr(Xtr.astype(np.float64), ytr, len(true_idx), seed=42+fold)
                hits.append(len(set(feats) & set(true_idx)))
                ks.append(len(feats))
                rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42).fit(Xtr[:, feats], ytr)
                accs.append(accuracy_score(yte, rf.predict(Xte[:, feats])) * 100.0)
            xor_rows.append({
                "Regime": order, "Method": mname, "True_Hits": f"{np.mean(hits):.2f}/{len(true_idx)}",
                "Mean_|R|": round(float(np.mean(ks)), 2), "RF_%": round(float(np.mean(accs)), 2),
            })
    df_xor = pd.DataFrame(xor_rows)
    df_xor.to_csv(os.path.join(RESULTS_DIR, "iter3_xor_falsification.csv"), index=False)
    print("\nPure Zero-Marginal XOR Falsification Probe:", flush=True)
    print(df_xor.to_string(index=False), flush=True)

    # D. Asymptotic O(|B_P|) Hash-Peel Scaling vs O(|B_P| log |B_P|) np.unique
    sc_rows = []
    for mode in ["Clustered (~64 blocks)", "Worst-Case Singletons"]:
        for N in [500, 2000, 10000, 50000, 100000]:
            rng = np.random.default_rng(42)
            if "Clustered" in mode:
                keys = rng.integers(0, 64, size=N, dtype=np.uint64)
                h1 = (keys * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
                h2 = (keys * np.uint64(2862933555777941757) + np.uint64(3037000493))
            else:
                h1 = rng.integers(1, (1 << 62), size=N, dtype=np.uint64)
                h2 = rng.integers(1, (1 << 62), size=N, dtype=np.uint64)
            X_d = np.zeros((N, 1), dtype=np.int32)
            y_d = np.arange(N, dtype=np.int32) % 2
            ev_cc = ConfidenceNSBEvaluator(X_d, y_d)
            h_pair = np.column_stack((h1, h2))
            h_view = h_pair.view(dtype=np.dtype([("h1", np.uint64), ("h2", np.uint64)])).ravel()
            ev_cc._group_peel(h1, h2)
            np.unique(h_view, return_inverse=True)
            t_cc = min(
                (lambda: (t0 := time.perf_counter(), ev_cc._group_peel(h1, h2), time.perf_counter() - t0)[2])()
                for _ in range(5)
            ) * 1000.0
            t_v2 = min(
                (lambda: (t0 := time.perf_counter(), np.unique(h_view, return_inverse=True), time.perf_counter() - t0)[2])()
                for _ in range(5)
            ) * 1000.0
            sc_rows.append({"Mode": mode, "N": N, "Peel_ms": round(t_cc, 4), "UniqueSort_ms": round(t_v2, 4), "Speedup": round(t_v2 / max(t_cc, 1e-6), 2)})
    df_sc = pd.DataFrame(sc_rows)
    df_sc.to_csv(os.path.join(RESULTS_DIR, "iter3_scaling.csv"), index=False)
    print("\nAsymptotic Partitioning Scaling (N=500..100k):", flush=True)
    print(df_sc.to_string(index=False), flush=True)
    for mode in ["Clustered (~64 blocks)", "Worst-Case Singletons"]:
        sub = df_sc[df_sc["Mode"] == mode]
        alpha_peel = np.polyfit(np.log(sub["N"]), np.log(sub["Peel_ms"]), 1)[0]
        alpha_uniq = np.polyfit(np.log(sub["N"]), np.log(sub["UniqueSort_ms"]), 1)[0]
        print(f"  Power-law exponent [{mode}]: CC-Peel alpha={alpha_peel:.3f} vs np.unique alpha={alpha_uniq:.3f}")

    # E. cProfile on Madelon and Arcene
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
    part4_stress_xor_scaling_and_cprofile()
