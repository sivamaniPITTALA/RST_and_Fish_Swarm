"""
Auto-formats exact verified CSV/JSON outputs from run_tkde_overhaul_suite.py
into clean, zero-typo IEEE Computer Society LaTeX tables stored in results/tkde_tables.tex.
"""

import json
import os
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

    ds_short = {
        "Covertype": "CovType", "KDDCup99": "KDD99", "HAR": "HAR",
        "ISOLET": "ISOLET", "Gisette": "Gisette", "Madelon-UCI": "Madelon",
        "Arcene": "Arcene", "20News-Sci": "20N-Sci", "20News-Comp": "20N-Cmp", "20News-Pol": "20N-Pol"
    }
    ds_order = list(ds_short.keys())
    methods_order = df_main["Method"].drop_duplicates().tolist()

    # Table III: Aggregate 10-Benchmark Performance Across All 14 Selectors
    out.append(r"% === TABLE III: AGGREGATE 10-BENCHMARK SUMMARY ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Aggregate Five-Fold Nested CV Performance Across All $10$ Benchmarks at Matched Sparsity ($k = 20$)}")
    out.append(r"\label{tab:main_agg}")
    out.append(r"\scriptsize")
    out.append(r"\renewcommand{\arraystretch}{0.92}")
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
    out.append(r"\renewcommand{\arraystretch}{0.92}")
    out.append(r"\setlength{\tabcolsep}{3.0pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}l" + "r" * len(ds_order) + "@{}}")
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
    out.append(r"\caption{Ultra-High-Dimensional ($D = 100{,}000$, \texttt{20News-Multi-100k}) Five-Fold Comparison at $k = 100$ With Total Host RSS}")
    out.append(r"\label{tab:d100k}")
    out.append(r"\scriptsize")
    out.append(r"\renewcommand{\arraystretch}{0.92}")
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

    # Table VI: Large-N Runtime/Memory Profiling + Covertype Imbalance Metrics
    ln_path = os.path.join(RESULTS_DIR, "tkde_largen_profiles.csv")
    cov_path = os.path.join(RESULTS_DIR, "tkde_covertype_imbalance.csv")
    if os.path.exists(ln_path) and os.path.exists(cov_path):
        df_ln = pd.read_csv(ln_path)
        df_cov = pd.read_csv(cov_path).set_index("Method")
        out.append(r"% === TABLE VI: LARGE-N RUNTIME/MEMORY & IMBALANCE METRICS ===")
        out.append(r"\begin{table*}[!t]")
        out.append(r"\centering")
        out.append(r"\caption{Large-$N$ Isolated Runtime/Host Memory Profiling (\texttt{Covertype} $N=581\text{k}$, \texttt{KDDCup99} $N=494\text{k}$) and \texttt{Covertype} Balanced Accuracy / Macro-F1}")
        out.append(r"\label{tab:largen_prof}")
        out.append(r"\scriptsize")
        out.append(r"\renewcommand{\arraystretch}{0.92}")
        out.append(r"\setlength{\tabcolsep}{3.0pt}")
        out.append(r"\resizebox{\textwidth}{!}{%")
        out.append(r"\begin{tabular}{@{}lrrrrrrrr@{}}")
        out.append(r"\toprule")
        out.append(r"\textbf{Method} & \textbf{CovType Time (s)} & \textbf{CovType RSS (MB)} & \textbf{CovType BalAcc (\%)} & \textbf{CovType Macro-F1 (\%)} & \textbf{KDD99 Time (s)} & \textbf{KDD99 RSS (MB)} & \textbf{CovType TM (MB)} & \textbf{KDD99 TM (MB)} \\")
        out.append(r"\midrule")
        for m in methods_order:
            r_c = df_ln[(df_ln["Dataset"] == "Covertype") & (df_ln["Method"] == m)].iloc[0]
            r_k = df_ln[(df_ln["Dataset"] == "KDDCup99") & (df_ln["Method"] == m)].iloc[0]
            rcov = df_cov.loc[m]
            m_tex = rf"\textbf{{{m}}}" if "Diff-FRS" in m else m
            out.append(
                f"{m_tex} & {r_c['Fold0_Time_s']:.2f} & {r_c['Host_Peak_RSS_MB']:.1f} & {fmt_pm(rcov['CovType_BalAcc_mean'], rcov['CovType_BalAcc_std'], 2)} & {fmt_pm(rcov['CovType_MacroF1_mean'], rcov['CovType_MacroF1_std'], 2)} & {r_k['Fold0_Time_s']:.2f} & {r_k['Host_Peak_RSS_MB']:.1f} & {r_c['Tracemalloc_MB']:.1f} & {r_k['Tracemalloc_MB']:.1f} \\\\"
            )
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}}")
        out.append(r"\end{table*}")
        out.append("")

    # Table VII: Mechanistic Ablation (Unified Model, Frozen V Drift, Group Dedup, Live Omega_t)
    out.append(r"% === TABLE VII: MECHANISTIC ABLATION ===")
    out.append(r"\begin{table*}[!t]")
    out.append(r"\centering")
    out.append(r"\caption{Five-Fold Mechanistic Ablation: Frozen vs.\ Learnable $V$, Active-Gate Group Deduplication, $\lambda_{\mathrm{CE}}$ Modes, and Detached $\tilde{\Omega}_t$}")
    out.append(r"\label{tab:ablation}")
    out.append(r"\scriptsize")
    out.append(r"\renewcommand{\arraystretch}{0.86}")
    out.append(r"\setlength{\tabcolsep}{3.5pt}")
    out.append(r"\resizebox{\textwidth}{!}{%")
    out.append(r"\begin{tabular}{@{}llrrrrrrr@{}}")
    out.append(r"\toprule")
    out.append(r"\textbf{Dataset} & \textbf{Variant} & \textbf{LGBM (\%)} & \textbf{RF (\%)} & \textbf{LSVM (\%)} & \textbf{Nogueira $\hat{\Phi}$} & \textbf{Redund. $\bar{\rho}$} & \textbf{Dep. $\hat{\gamma}_{S^*}$} & \textbf{Ortho.\ Drift} \\")
    out.append(r"\midrule")
    var_map = {
        "Unified (Frozen V + Dedup)": r"\textbf{Unified (Frozen $V$ + Dedup)}",
        "CE+L0 (lambda_FR=0)": r"\texttt{CE+$L_0$} ($\lambda_{\mathrm{FR}}=0$)",
        "Standalone (lambda_CE=0)": r"Standalone ($\lambda_{\mathrm{CE}}=0$)",
        "Joint (lambda_CE=0.10)": r"Joint ($\lambda_{\mathrm{CE}}=0.10$)",
        "Learnable V (No Freeze)": r"Learnable $V$ (No Freeze)",
        "No Group Dedup": r"No Group Dedup",
        "Live Omega_t (L2 No Det.)": r"Live $\Omega_t$ ($\ell_2$, No Detach)",
        "No Corr-Laplacian (eta=0)": r"No Corr-Laplacian ($\eta_{\mathrm{stab}}=0$)",
        "Fixed Global beta": r"Fixed Global $\beta$",
        "Unmasked LogSumExp": r"Unmasked LogSumExp",
    }
    abl_ds = df_abl["Dataset"].drop_duplicates().tolist()
    for d_idx, ds in enumerate(abl_ds):
        sub = df_abl[df_abl["Dataset"] == ds]
        for v_idx, (_, r) in enumerate(sub.iterrows()):
            ds_col = ds if v_idx == 0 else ""
            v_tex = var_map.get(r["Variant"], r["Variant"].replace("_", r"\_"))
            drift_val = float(r.get("Ortho_Drift", 0.0))
            drift_s = f"{drift_val:.1e}" if drift_val > 1e-3 else f"{drift_val:.1e}"
            out.append(
                f"{ds_col} & {v_tex} & {fmt_pm(r['LGBM_mean'], r['LGBM_std'], 2)} & {fmt_pm(r['RF_mean'], r['RF_std'], 2)} & {fmt_pm(r['LSVM_mean'], r['LSVM_std'], 2)} & {r['Phi']:.3f}$\\pm${r['Phi_CI95']:.3f} & {r['Redundancy_mean']:.3f} & {r['Gamma_mean']:.3f} & {drift_s} \\\\"
            )
        if d_idx < len(abl_ds) - 1:
            out.append(r"\midrule")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    out.append(r"\end{table*}")
    out.append("")

    # Table VIII: Expanded 6-Benchmark Epistatic & Corrupted Noise Matrix (0%, 10%, 20%, 30%) + Holm Wilcoxon
    noise_path = os.path.join(RESULTS_DIR, "tkde_label_noise.csv")
    holm_noise_path = os.path.join(RESULTS_DIR, "tkde_noise_holm.json")
    if os.path.exists(noise_path):
        df_n = pd.read_csv(noise_path)
        n_methods = ["Diff-FRS-Landmark", "CE+L0", "FMMNN-FRFS", "mRMR", "ReliefF", "CatBoost", "LightGBM", "L1-LR"]
        n_hdr = ["Diff-FRS", r"CE+$L_0$", "FMMNN", "mRMR", "ReliefF", "CatB", "LGBM", "L1-LR"]
        out.append(r"% === TABLE VIII: 6-DATASET x 4-NOISE-LEVEL EPISTATIC ROBUSTNESS ===")
        out.append(r"\begin{table*}[!t]")
        out.append(r"\centering")
        out.append(r"\caption{High-Order Epistatic & HDLSS Signal Recovery Across Asymmetric Instance-Dependent Label + Feature Noise ($k = 20$, Five-Fold \texttt{RF} Accuracy \%)}")
        out.append(r"\label{tab:label_noise}")
        out.append(r"\scriptsize")
        out.append(r"\renewcommand{\arraystretch}{0.86}")
        out.append(r"\setlength{\tabcolsep}{3.5pt}")
        out.append(r"\resizebox{\textwidth}{!}{%")
        out.append(r"\begin{tabular}{@{}lr" + "r" * len(n_methods) + "@{}}")
        out.append(r"\toprule")
        out.append(r"\textbf{Dataset} & \textbf{$\eta$} & " + " & ".join([rf"\textbf{{{h}}}" for h in n_hdr]) + r" \\")
        out.append(r"\midrule")
        noise_ds_order = df_n["Dataset"].drop_duplicates().tolist()
        for d_idx, ds in enumerate(noise_ds_order):
            etas = sorted(df_n[df_n["Dataset"] == ds]["Noise_Rate"].unique())
            for e_idx, eta in enumerate(etas):
                sub = df_n[(df_n["Dataset"] == ds) & (df_n["Noise_Rate"] == eta)]
                best_rf = sub["RF_mean"].max()
                vals = []
                for nm in n_methods:
                    rm = sub[sub["Method"] == nm].iloc[0]
                    s = f"{rm['RF_mean']:.2f}"
                    if abs(rm["RF_mean"] - best_rf) < 0.015:
                        s = rf"\textbf{{{s}}}"
                    vals.append(s)
                ds_col = ds if e_idx == 0 else ""
                out.append(f"{ds_col} & {int(round(eta * 100))}\\% & " + " & ".join(vals) + r" \\")
            if d_idx < len(noise_ds_order) - 1:
                out.append(r"\midrule")
        if os.path.exists(holm_noise_path):
            with open(holm_noise_path) as hf:
                nh = json.load(hf)
            out.append(r"\midrule")
            for lbl, key in [(r"Noisy-18 $\Delta$RF / $p_{\mathrm{Holm}}$", "noisy_18_RF_mean"), (r"All-24 $\Delta$RF / $p_{\mathrm{Holm}}$", "all_24_RF_mean")]:
                st_d = nh[key]
                cells = [r"\textbf{Ref.}"]
                for nm in n_methods[1:]:
                    d_v = st_d[nm]["mean_diff"]
                    p_v = st_d[nm]["p_holm"]
                    p_s = f"{p_v:.1e}" if p_v < 0.001 else f"{p_v:.3f}"
                    cells.append(f"+{d_v:.1f} ({p_s})" if d_v >= 0 else f"{d_v:.1f} ({p_s})")
                out.append(f"{lbl} & -- & " + " & ".join(cells) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}}")
        out.append(r"\end{table*}")

    tex_path = os.path.join(RESULTS_DIR, "tkde_tables.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(out))
    print("Generated clean LaTeX tables ->", tex_path)


if __name__ == "__main__":
    generate_all_tables()
