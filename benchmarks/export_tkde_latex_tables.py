"""
Auto-formats exact verified CSV/JSON outputs from run_tkde_overhaul_suite.py
into clean, zero-typo IEEE Computer Society LaTeX tables stored in results/tkde_tables.tex.
"""

import json
import os
import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(_ROOT, "results")


def fmt_pm(m, s, dec=2):
    return f"{m:.{dec}f}$\\pm${s:.{dec}f}"


def generate_all_tables():
    df_main = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_main_summary.csv"))
    df_100k = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_d100k_summary.csv"))
    df_abl = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_ablation.csv"))
    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json")) as f:
        stats = json.load(f)

    out = []

    # -------------------------------------------------------------------------
    # Table III: Per-Dataset Summary Across All 10 Core Benchmarks (Part 1: Large-N & Med, Part 2: High-D)
    # Show key metrics cleanly: LGBM (%), RF (%), LSVM (%), Nogueira Phi+-CI, Redundancy rho, Gamma, Time(s)
    # Wait: 10 datasets x 11 methods = 110 rows is too tall for 14 pages!
    # So we present TWO clean compact tables:
    #   Table III-A: 10-Dataset Mean Summary Across All 11 Methods (mean LGBM, RF, LSVM, LR, Mean Phi, Mean rho, Mean Gamma, Mean Rank)
    #   Table III-B: Dataset-Specific Accuracy (LGBM % mean+-std) Across All 10 Benchmarks x 11 Methods (compact 10-col matrix!)
    # -------------------------------------------------------------------------
    ds_short = {
        "Covertype": "CovType", "KDDCup99": "KDD99", "HAR": "HAR",
        "ISOLET": "ISOLET", "Gisette": "Gisette", "Madelon-UCI": "Madelon",
        "Arcene": "Arcene", "20News-Sci": "20N-Sci", "20News-Comp": "20N-Cmp", "20News-Pol": "20N-Pol"
    }
    ds_order = list(ds_short.keys())
    methods_order = df_main["Method"].drop_duplicates().tolist()

    # Table III: Aggregate Multi-Benchmark Performance Across All 10 Datasets
    out.append(r"% === TABLE III: AGGREGATE 10-BENCHMARK SUMMARY ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Aggregate Five-Fold Nested CV Performance Across All 10 Benchmarks at Matched Sparsity ($k = 20$)}")
    out.append(r"\label{tab:main_agg}")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{3.5pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}lrrrrrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Selector} & \textbf{LGBM (\%)} & \textbf{RF (\%)} & \textbf{LSVM (\%)} & \textbf{LR (\%)} & \textbf{Nogueira $\hat{\Phi}$} & \textbf{Redund. $\bar{\rho}$ ($\downarrow$)} & \textbf{Dep. $\hat{\gamma}_{S^*}$ ($\uparrow$)} & \textbf{Rank$_{\mathrm{Acc}}$} & \textbf{Rank$_{\Phi}$} & \textbf{Med. Time (s)} \\")
    out.append(r"\midrule")

    best_lgbm = df_main.groupby("Method")["LGBM_mean"].mean().max()
    best_phi = df_main.groupby("Method")["Phi"].mean().max()
    for m in methods_order:
        g = df_main[df_main["Method"] == m]
        lgbm_m = g["LGBM_mean"].mean()
        rf_m = g["RF_mean"].mean()
        lsvm_m = g["LSVM_mean"].mean()
        lr_m = g["LR_mean"].mean()
        phi_m = g["Phi"].mean()
        ci_m = g["Phi_CI95"].mean()
        rho_m = g["Redundancy_mean"].mean()
        gam_m = g["Gamma_mean"].mean()
        rk_acc = stats["LGBM_mean"]["mean_ranks"][m]
        rk_phi = stats["Phi"]["mean_ranks"][m]
        med_t = g["Time_mean_s"].median()

        m_tex = rf"\textbf{{{m}}}" if "Diff-FRS" in m else m
        lgbm_str = rf"\textbf{{{lgbm_m:.2f}}}" if abs(lgbm_m - best_lgbm) < 1e-6 else f"{lgbm_m:.2f}"
        phi_str = rf"\textbf{{{phi_m:.3f}}}$\pm${ci_m:.3f}" if abs(phi_m - best_phi) < 1e-6 else f"{phi_m:.3f}$\\pm${ci_m:.3f}"
        out.append(
            f"{m_tex} & {lgbm_str} & {rf_m:.2f} & {lsvm_m:.2f} & {lr_m:.2f} & {phi_str} & {rho_m:.3f} & {gam_m:.3f} & {rk_acc:.2f} & {rk_phi:.2f} & {med_t:.2f} \\\\"
        )
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table*}")
    out.append("")

    # Table IV: Per-Dataset Breakdown Matrix (LGBM % mean+-std across 10 datasets)
    out.append(r"% === TABLE IV: PER-DATASET DOWNSTREAM LGBM ACCURACY MATRIX ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Per-Dataset Tuned LightGBM Accuracy (\% $\pm$ std) Across Five Nested CV Folds ($k = 20$)}")
    out.append(r"\label{tab:per_ds_matrix}")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{2.5pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}l" + "c" * len(ds_order) + "@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Selector} & " + " & ".join([rf"\textbf{{{ds_short[d]}}}" for d in ds_order]) + r" \\")
    out.append(r"\midrule")

    col_max = {d: df_main[df_main["Dataset"] == d]["LGBM_mean"].max() for d in ds_order}
    for m in methods_order:
        cells = []
        for d in ds_order:
            row = df_main[(df_main["Dataset"] == d) & (df_main["Method"] == m)].iloc[0]
            txt = f"{row['LGBM_mean']:.2f}$\\pm${row['LGBM_std']:.2f}"
            if abs(row["LGBM_mean"] - col_max[d]) < 0.015:
                txt = rf"\textbf{{{row['LGBM_mean']:.2f}}}$\pm${row['LGBM_std']:.2f}"
            cells.append(txt)
        m_tex = rf"\textbf{{{m}}}" if "Diff-FRS" in m else m
        out.append(f"{m_tex} & " + " & ".join(cells) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table*}")
    out.append("")

    # Table V: D=100,000 5-Fold Multi-Baseline Evaluation (20News-Multi-100k, k=100)
    out.append(r"% === TABLE V: D=100,000 MULTI-BASELINE 5-FOLD EVALUATION ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Ultra-High-Dimensional ($D = 100{,}000$, \texttt{20News-Multi-100k}) Five-Fold Comparison at $k = 100$}")
    out.append(r"\label{tab:d100k}")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{3.0pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}lrrrrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Method} & \textbf{LSVM (\%)} & \textbf{LR (\%)} & \textbf{LGBM (\%)} & \textbf{RF (\%)} & \textbf{Nogueira $\hat{\Phi}$} & \textbf{Dep. $\hat{\gamma}_{S^*}$} & \textbf{Time (s)} & \textbf{GFLOPs} & \textbf{Host RSS (MB)} \\")
    out.append(r"\midrule")

    b_lsvm = df_100k["LSVM_mean"].max()
    for _, r in df_100k.iterrows():
        m_tex = rf"\textbf{{{r['Method']}}}" if "Diff-FRS" in r["Method"] else r["Method"]
        lsvm_s = fmt_pm(r["LSVM_mean"], r["LSVM_std"], 2)
        if abs(r["LSVM_mean"] - b_lsvm) < 0.015:
            lsvm_s = rf"\textbf{{{r['LSVM_mean']:.2f}}}$\pm${r['LSVM_std']:.2f}"
        lr_s = fmt_pm(r["LR_mean"], r["LR_std"], 2)
        lgb_s = fmt_pm(r["LGBM_mean"], r["LGBM_std"], 2)
        rf_s = fmt_pm(r["RF_mean"], r["RF_std"], 2)
        phi_s = f"{r['Phi']:.3f}$\\pm${r['Phi_CI95']:.3f}"
        t_s = fmt_pm(r["Time_mean_s"], r["Time_std_s"], 2)
        out.append(
            f"{m_tex} & {lsvm_s} & {lr_s} & {lgb_s} & {rf_s} & {phi_s} & {r['Gamma_mean']:.3f} & {t_s} & {r['GFLOPs_mean']:.2f} & {r['Host_RSS_MB']:.1f} \\\\"
        )
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table*}")
    out.append("")

    # Table VI: Mechanistic Ablation (including lambda_FR=0 & lambda_CE=0)
    out.append(r"% === TABLE VI: MECHANISTIC ABLATION ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Five-Fold Mechanistic Ablation: Isolating Fuzzy-Rough Loss ($\lambda_{\mathrm{CE}}=0$) vs.\ Cross-Entropy Gating ($\lambda_{\mathrm{FR}}=0$)}")
    out.append(r"\label{tab:ablation}")
    out.append(r"\scriptsize")
    out.append(r"\setlength{\tabcolsep}{3.0pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}llrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Dataset} & \textbf{Variant} & \textbf{LGBM (\%)} & \textbf{RF (\%)} & \textbf{LSVM (\%)} & \textbf{Nogueira $\hat{\Phi}$} & \textbf{Redund. $\bar{\rho}$} & \textbf{Dep. $\hat{\gamma}_{S^*}$} \\")
    out.append(r"\midrule")
    abl_ds = df_abl["Dataset"].drop_duplicates().tolist()
    for d_idx, ds in enumerate(abl_ds):
        sub = df_abl[df_abl["Dataset"] == ds]
        for v_idx, (_, r) in enumerate(sub.iterrows()):
            ds_col = ds if v_idx == 0 else ""
            out.append(
                f"{ds_col} & {r['Variant'].replace('_', r'\_')} & {fmt_pm(r['LGBM_mean'], r['LGBM_std'], 2)} & {fmt_pm(r['RF_mean'], r['RF_std'], 2)} & {fmt_pm(r['LSVM_mean'], r['LSVM_std'], 2)} & {r['Phi']:.3f}$\\pm${r['Phi_CI95']:.3f} & {r['Redundancy_mean']:.3f} & {r['Gamma_mean']:.3f} \\\\"
            )
        if d_idx < len(abl_ds) - 1:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table*}")

    tex_path = os.path.join(RESULTS_DIR, "tkde_tables.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(out))
    print("Generated clean LaTeX tables ->", tex_path)


if __name__ == "__main__":
    generate_all_tables()
