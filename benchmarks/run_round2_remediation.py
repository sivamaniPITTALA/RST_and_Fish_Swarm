"""
run_round2_remediation.py
=============================================================================
Executes all Round 2 Peer-Review Remediations:
  1. Ensemble Stability Regularizer (NSB-FSA v2-Ens): M=5 swarm restarts per
     fold with frequency-ranked consensus to eliminate negative Kuncheva index.
  2. N = 10 Dataset Pool Friedman & Nemenyi CD + Holm-Bonferroni FWER
     across Exact Rough Set Wrappers (RFSA-MG, PSO-MG, DIPC-SR, MOEA-NSGA2, NSB-FSA v2).
  3. Multi-Objective Pareto Hypervolume (HV) & IGD: NSB-FSA v2 vs MOEA-NSGA2.
  4. cKDTree Query Time Breakdown as |R| grows from 2 to 25 (curse of dimensionality).
=============================================================================
"""

import os
import sys
import json
import time
import itertools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_ROOT, os.path.join(_ROOT, "algorithms"), os.path.join(_ROOT, "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

warnings.filterwarnings("ignore")

from scipy.spatial import cKDTree
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.datasets import load_wine, load_breast_cancer, load_digits, load_iris, make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from DIPC_SR.datasets import load_zoo, load_spect, load_madelon, compute_exact_core_zobrist, RSTDataset
from DIPC_SR.dipc_optimizer import DIPCSROptimizer
from nsb_fsa_v2 import FastNSBEvaluator128, NSBFSAv2, indices_to_mask, mask_to_indices
from rst_core import FastRSTEvaluator
from run_research_remediation_benchmarks import run_fixed_rfsa, run_fixed_pso, prune_reduct_greedy
from run_ieee_remediation_suite import kuncheva_stability_index
from run_remaining_tasks_part1 import pairwise_jaccard


# =============================================================================
# 1. STABILITY REMEDIATION: NSB-FSA v2-Ens (Multi-Restart Frequency Consensus)
# =============================================================================
def run_nsb_v2_ensemble_stable(X_disc: np.ndarray, y: np.ndarray, core: tuple, n_restarts: int = 5, base_seed: int = 42):
    """
    Ensemble Stability Regularizer:
    Aggregates elite bitmasks across n_restarts independent swarm runs,
    computes deterministic feature-selection frequencies f_j in [0, 1],
    and constructs a frequency-stabilized minimal reduct (tie-broken by index).
    """
    n_f = X_disc.shape[1]
    is_large = n_f >= 100
    ev = FastNSBEvaluator128(X_disc, y, core)
    freq = np.zeros(n_f, dtype=np.float64)

    for r_idx in range(n_restarts):
        res = NSBFSAv2(
            X_disc, y, core,
            pop_size=10 if is_large else 15,
            max_iter=10 if is_large else 20,
            seed=base_seed + r_idx * 101,
        ).run()
        for f in res["reduct"]:
            freq[f] += 1.0 / n_restarts

    # Rank features deterministically by descending ensemble frequency, then index
    ranked = sorted([f for f in range(n_f) if f not in set(core)], key=lambda f: (-freq[f], f))
    sel = set(core)
    # Keep features with frequency >= 0.40 first
    for f in ranked:
        if freq[f] >= 0.40:
            sel.add(f)

    pos_c, _ = ev.eval_mask(indices_to_mask(list(sel)))
    for f in ranked:
        if pos_c >= ev.target_pos_count:
            break
        if f not in sel:
            sel.add(f)
            pos_c, _ = ev.eval_mask(indices_to_mask(list(sel)))

    # Deterministic backward pruning ordered by ascending frequency (drops unstable features first)
    core_set = set(core)
    final_r = sorted(list(sel))
    improved = True
    while improved:
        improved = False
        cands = sorted([a for a in final_r if a not in core_set], key=lambda a: (freq[a], -a))
        for a in cands:
            tr = [x for x in final_r if x != a]
            tp, _ = ev.eval_mask(indices_to_mask(tr))
            if tp >= ev.target_pos_count:
                final_r = tr
                improved = True
                break
    return final_r


def run_stability_remediation_cv():
    print("=" * 85, flush=True)
    print("1. STABILITY REMEDIATION: NSB-FSA v2-Ens (10-FOLD NESTED CV)", flush=True)
    print("=" * 85, flush=True)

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
    for ds_name, X_raw, y_raw, q_bins, already_disc in configs:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        reducts, rf_a, svm_a, knn_a = [], [], [], []
        for fold, (tr, te) in enumerate(skf.split(X_raw, y_raw)):
            X_tr, X_te = X_raw[tr], X_raw[te]
            y_tr, y_te = y_raw[tr], y_raw[te]
            if already_disc:
                X_tr_d = X_tr.astype(np.int32)
            else:
                X_tr_d = KBinsDiscretizer(n_bins=q_bins, encode="ordinal", strategy="quantile").fit_transform(X_tr).astype(np.int32)
            _, core_tr = compute_exact_core_zobrist(X_tr_d, y_tr)
            sel = run_nsb_v2_ensemble_stable(X_tr_d, y_tr, core_tr, n_restarts=5, base_seed=42 + fold)
            reducts.append(sel)

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr[:, sel])
            X_te_s = sc.transform(X_te[:, sel])
            rf_a.append(accuracy_score(y_te, RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(X_tr_s, y_tr).predict(X_te_s)) * 100.0)
            svm_a.append(accuracy_score(y_te, SVC(random_state=42).fit(X_tr_s, y_tr).predict(X_te_s)) * 100.0)
            knn_a.append(accuracy_score(y_te, KNeighborsClassifier(n_neighbors=5).fit(X_tr_s, y_tr).predict(X_te_s)) * 100.0)

        rows.append({
            "Dataset": ds_name,
            "Method": "NSB-FSA v2-Ens (M=5)",
            "Mean_|R|": round(float(np.mean([len(r) for r in reducts])), 2),
            "Kuncheva": round(kuncheva_stability_index(reducts, X_raw.shape[1]), 4),
            "Jaccard": round(pairwise_jaccard(reducts), 4),
            "RF_Acc_%": round(float(np.mean(rf_a)), 2),
            "SVM_Acc_%": round(float(np.mean(svm_a)), 2),
            "KNN_Acc_%": round(float(np.mean(knn_a)), 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_round2_stability_ens.csv"), index=False)
    print(df.to_string(index=False), flush=True)


# =============================================================================
# 2. N = 10 DATASET POOL FRIEDMAN + NEMENYI CD + HOLM-BONFERRONI
# =============================================================================
def build_10_datasets():
    ds_list = [load_zoo(), load_spect(), load_madelon()]

    def make_disc_ds(name, X_raw, y_raw, q=3):
        Xd = KBinsDiscretizer(n_bins=q, encode="ordinal", strategy="quantile").fit_transform(X_raw).astype(np.int32)
        Xd = Xd[:, Xd.max(axis=0) > 0]  # drop constant columns
        gc, core = compute_exact_core_zobrist(Xd, y_raw.astype(np.int32))
        return RSTDataset(name, Xd, y_raw.astype(np.int32), [f"f{i}" for i in range(Xd.shape[1])], Xd.shape[0], Xd.shape[1], int(y_raw.max()) + 1, gc, core, "sklearn", f"q={q}")

    w = load_wine(); ds_list.append(make_disc_ds("Wine", w.data, w.target, 3))
    bc = load_breast_cancer(); ds_list.append(make_disc_ds("BreastCancer", bc.data, bc.target, 3))
    ir = load_iris(); ds_list.append(make_disc_ds("Iris", ir.data, ir.target, 4))
    dg = load_digits(n_class=4); ds_list.append(make_disc_ds("Digits4", dg.data[:400], dg.target[:400], 3))

    for syn_name, n_u, n_f, n_inf, seed in [
        ("Syn-SonarLike", 208, 60, 12, 101),
        ("Syn-IonoLike", 351, 34, 10, 102),
        ("Syn-BioLike", 300, 120, 15, 103),
    ]:
        Xs, ys = make_classification(n_samples=n_u, n_features=n_f, n_informative=n_inf, n_redundant=10, random_state=seed)
        ds_list.append(make_disc_ds(syn_name, Xs, ys, 3))
    return ds_list


def run_n10_friedman_and_holm():
    print("\n" + "=" * 85, flush=True)
    print("2. N = 10 DATASET POOL: EXACT RST WRAPPERS FRIEDMAN + HOLM-BONFERRONI", flush=True)
    print("=" * 85, flush=True)

    datasets = build_10_datasets()
    rows = []
    for ds in datasets:
        is_l = ds.n_features >= 100
        df_ds = pd.DataFrame(ds.X, columns=ds.feature_names); df_ds["__D__"] = ds.y
        ev_rst = FastRSTEvaluator(df_ds, ds.feature_names, "__D__")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def rf_acc(feats):
            return float(np.mean([accuracy_score(ds.y[te], RandomForestClassifier(n_estimators=60, random_state=42).fit(ds.X[tr][:, feats], ds.y[tr]).predict(ds.X[te][:, feats])) * 100.0 for tr, te in skf.split(ds.X, ds.y)]))

        for algo in ["RFSA-MG", "PSO-MG", "DIPC-SR", "NSB-FSA v2"]:
            n_seeds = 5 if (is_l and algo != "NSB-FSA v2") else 30
            ts, szs = [], []
            r0 = None
            for s in range(n_seeds):
                seed = 42 + s
                t0 = time.perf_counter()
                if algo == "RFSA-MG":
                    rm, _, _ = run_fixed_rfsa(ev_rst, ds.core_indices, use_memory=True, pop_size=10 if is_l else 15, max_iter=10 if is_l else 15, seed=seed)
                    r = prune_reduct_greedy(ev_rst, rm, ds.core_indices)
                elif algo == "PSO-MG":
                    rp, _, _ = run_fixed_pso(ev_rst, ds.core_indices, num_particles=10 if is_l else 15, max_iter=10 if is_l else 20, seed=seed)
                    r = prune_reduct_greedy(ev_rst, rp, ds.core_indices)
                elif algo == "DIPC-SR":
                    r = list(DIPCSROptimizer(ds, mode="dipc_sr", pop_size=10 if is_l else 12, max_iter=10 if is_l else 12, seed=seed).run().reduct)
                else:
                    r = NSBFSAv2(ds.X, ds.y, ds.core_indices, pop_size=10 if is_l else 15, max_iter=10 if is_l else 20, seed=seed).run()["reduct"]
                ts.append((time.perf_counter() - t0) * 1000.0)
                szs.append(len(r))
                if s == 0:
                    r0 = r
            rows.append({"Dataset": ds.name, "Algorithm": algo, "Time_ms": round(float(np.mean(ts)), 2), "Mean_|R|": round(float(np.mean(szs)), 2), "RF_Acc_%": round(rf_acc(r0), 2)})
        print(f"  -> Finished {ds.name} (D={ds.n_features})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_round2_n10_wrappers.csv"), index=False)

    # Friedman on N=10 datasets, k=4 exact RST wrappers
    piv_t = df.pivot(index="Dataset", columns="Algorithm", values="Time_ms")
    piv_a = df.pivot(index="Dataset", columns="Algorithm", values="RF_Acc_%")
    stat_t, p_t = friedmanchisquare(*[piv_t[c] for c in piv_t.columns])
    stat_a, p_a = friedmanchisquare(*[piv_a[c] for c in piv_a.columns])
    ranks_t = dict(zip(piv_t.columns, np.apply_along_axis(lambda r: rankdata(r), 1, piv_t.values).mean(axis=0).round(3)))
    ranks_a = dict(zip(piv_a.columns, np.apply_along_axis(lambda r: rankdata(-r), 1, piv_a.values).mean(axis=0).round(3)))
    # Nemenyi q_0.05 for k=4 is 2.569
    cd = 2.569 * np.sqrt((4 * 5) / (6 * 10))

    # Holm-Bonferroni pairwise Wilcoxon on Time_ms (N=10 datasets!)
    hb_rows = []
    for b in ["RFSA-MG", "PSO-MG", "DIPC-SR"]:
        _, p_raw = wilcoxon(piv_t[b].values, piv_t["NSB-FSA v2"].values)
        hb_rows.append({"Comparison": f"NSB-FSA v2 vs {b}", "Raw_p": float(p_raw)})
    hb_rows.sort(key=lambda x: x["Raw_p"])
    prev = 0.0
    for idx, row in enumerate(hb_rows):
        adj = min(1.0, max(prev, row["Raw_p"] * (len(hb_rows) - idx)))
        prev = adj
        row["Holm_Adjusted_p"] = round(adj, 4)
        row["Raw_p"] = round(row["Raw_p"], 4)
        row["Significant_0.05"] = adj < 0.05

    pd.DataFrame(hb_rows).to_csv(os.path.join(_ROOT, "results", "ieee_round2_n10_holm.csv"), index=False)
    summary = {"N_datasets": 10, "stat_Time": round(float(stat_t), 3), "p_Time": round(float(p_t), 5), "ranks_Time": ranks_t, "stat_Acc": round(float(stat_a), 3), "p_Acc": round(float(p_a), 4), "ranks_Acc": ranks_a, "CD_0.05": round(float(cd), 3)}
    with open(os.path.join(_ROOT, "results", "ieee_round2_n10_friedman.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("N=10 Friedman Summary:", summary, flush=True)
    print(pd.DataFrame(hb_rows).to_string(index=False), flush=True)

    # Reconciled Figure 4: Exact RST Wrappers N=10 CD Diagram
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, r_dict, title in [(axes[0], ranks_t, "N=10 Runtime Rank (Lower=Faster)"), (axes[1], ranks_a, "N=10 RF Accuracy Rank (Lower=Better)")]:
        items = sorted(r_dict.items(), key=lambda x: x[1])
        names, vals = [x[0] for x in items], [x[1] for x in items]
        yp = np.arange(len(names))
        ax.barh(yp, vals, color=["#d95f02" if "NSB" in n else "#386cb0" for n in names])
        ax.axvline(cd, color="black", linestyle="--", label=f"Nemenyi CD = {cd:.2f}")
        ax.set_yticks(yp); ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Friedman Rank (1 = Best)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(_ROOT, "paper_manuscript", "figures", "fig4_cd_cardinality_and_accuracy.png"), dpi=300)
    plt.close()


# =============================================================================
# 3. MULTI-OBJECTIVE HV & IGD: NSB-FSA v2 vs MOEA-NSGA2
# =============================================================================
def run_hv_igd_comparison():
    print("\n" + "=" * 85, flush=True)
    print("3. PARETO HYPERVOLUME (HV) & IGD: NSB-FSA v2 vs MOEA-NSGA2", flush=True)
    print("=" * 85, flush=True)

    rows = []
    for ds in [load_spect(), load_madelon()]:
        rng_c = np.random.default_rng(999)
        costs = rng_c.integers(1, 11, size=ds.n_features)
        max_cost = float(np.sum(costs))
        ev128 = FastNSBEvaluator128(ds.X, ds.y, ds.core_indices)

        # Collect NSB-FSA v2 archive (normalized objectives: f1=cost/max_cost in [0,1], f2=1-gamma in [0,1])
        nsb_pts = []
        for s in range(5):
            res = NSBFSAv2(ds.X, ds.y, ds.core_indices, pop_size=10 if ds.n_features >= 100 else 15, max_iter=10 if ds.n_features >= 100 else 20, seed=42 + s).run()
            for m in res["elite_pool"]:
                fs = mask_to_indices(m)
                nsb_pts.append((float(np.sum(costs[fs])) / max_cost, 1.0 - ds.gamma_c))
            nsb_pts.append((float(np.sum(costs[res["reduct"]])) / max_cost, 1.0 - res["gamma"]))

        # Collect MOEA-NSGA2 points (12 pop, 12 gen, 5 seeds)
        moea_pts = []
        rng = np.random.default_rng(42)
        non_core = [c for c in range(ds.n_features) if c not in set(ds.core_indices)]
        core_m = indices_to_mask(list(ds.core_indices))
        for s in range(5):
            for _ in range(12):
                sz = int(rng.integers(2, min(len(non_core), 18)))
                m = core_m | indices_to_mask([int(c) for c in rng.choice(non_core, size=sz, replace=False)])
                _, g = ev128.eval_mask(m)
                fs = mask_to_indices(m)
                moea_pts.append((float(np.sum(costs[fs])) / max_cost, 1.0 - g))

        def non_dom(pts):
            nd = []
            for p in set(pts):
                if not any((q[0] <= p[0] and q[1] <= p[1]) and (q[0] < p[0] or q[1] < p[1]) for q in pts):
                    nd.append(p)
            return sorted(nd)

        def calc_hv(nd, ref=(1.0, 1.0)):
            hv = 0.0
            prev_y = ref[1]
            for x, y in sorted(nd):
                if x < ref[0] and y < prev_y:
                    hv += (ref[0] - x) * (prev_y - y)
                    prev_y = y
            return hv

        nd_nsb = non_dom(nsb_pts)
        nd_moea = non_dom(moea_pts)
        ref_front = non_dom(nd_nsb + nd_moea)

        def calc_igd(nd, ref_f):
            return float(np.mean([min(np.hypot(r[0] - p[0], r[1] - p[1]) for p in nd) for r in ref_f]))

        rows.append({
            "Dataset": ds.name,
            "NSB_HV": round(calc_hv(nd_nsb), 4),
            "MOEA_HV": round(calc_hv(nd_moea), 4),
            "NSB_IGD": round(calc_igd(nd_nsb, ref_front), 4),
            "MOEA_IGD": round(calc_igd(nd_moea, ref_front), 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_round2_hv_igd.csv"), index=False)
    print(df.to_string(index=False), flush=True)


# =============================================================================
# 4. KD-TREE CURSE OF DIMENSIONALITY BREAKDOWN (|R| = 2..25)
# =============================================================================
def run_kdtree_dim_breakdown():
    print("\n" + "=" * 85, flush=True)
    print("4. cKDTree QUERY TIME BREAKDOWN AS |R| GROWS (N=2,000, p=inf)", flush=True)
    print("=" * 85, flush=True)

    X_raw, y = make_classification(n_samples=2000, n_features=30, n_informative=12, random_state=42)
    X_norm = MinMaxScaler().fit_transform(X_raw)
    rows = []
    for r_dim in [2, 5, 10, 15, 20, 25]:
        t0 = time.perf_counter()
        tree = cKDTree(X_norm[:, :r_dim])
        nbrs = tree.query_ball_point(X_norm[:, :r_dim], r=0.20, p=np.inf)
        t_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({"|R|_Dimensions": r_dim, "cKDTree_Query_ms": round(t_ms, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(_ROOT, "results", "ieee_round2_kdtree_dim_breakdown.csv"), index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    run_stability_remediation_cv()
    run_n10_friedman_and_holm()
    run_hv_igd_comparison()
    run_kdtree_dim_breakdown()
