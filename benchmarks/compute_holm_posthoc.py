"""
Computes exact Holm-Bonferroni step-down adjusted p-values (Demšar 2006)
from Friedman mean ranks across all 10 benchmarks and 11 methods,
plus pairwise Wilcoxon signed-rank comparisons (Diff-FRS-Joint & Diff-FRS-Alone vs CE+L0).
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(_ROOT, "results")


def main():
    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json")) as f:
        st = json.load(f)
    df_main = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_main_summary.csv"))

    n_ds = st["n_datasets"]
    k_m = st["k_methods"]
    se = np.sqrt(k_m * (k_m + 1) / (6.0 * n_ds))

    holm_results = {}
    for metric in ["LGBM_mean", "RF_mean", "LSVM_mean", "Phi", "Gamma_mean"]:
        ranks = st[metric]["mean_ranks"]
        best_m = min(ranks, key=ranks.get)
        best_r = ranks[best_m]
        others = [(m, r) for m, r in ranks.items() if m != best_m]
        pairs = []
        for m, r in others:
            z = abs(r - best_r) / se
            p_raw = float(2.0 * (1.0 - norm.cdf(z)))
            pairs.append((m, r, z, p_raw))
        pairs.sort(key=lambda x: x[3])
        m_cnt = len(pairs)
        running_max = 0.0
        table = []
        for idx, (m, r, z, p_raw) in enumerate(pairs):
            p_holm = min(1.0, max(running_max, p_raw * (m_cnt - idx)))
            running_max = p_holm
            table.append({
                "comparator": m, "rank": r, "z_stat": z,
                "p_unadjusted": p_raw, "p_holm": p_holm,
                "sig_005": bool(p_holm < 0.05)
            })
        holm_results[metric] = {"control_method": best_m, "control_rank": best_r, "comparisons": table}

    # Explicit Diff-FRS-Joint & Diff-FRS-Alone vs CE+L0 (Louizos 2018) paired Wilcoxon across 10 datasets
    ablation_wilcoxon = {}
    for metric in ["LGBM_mean", "RF_mean", "LSVM_mean", "LR_mean", "Phi", "Gamma_mean", "Redundancy_mean"]:
        v_joint = []
        v_alone = []
        v_ce = []
        for ds in df_main["Dataset"].drop_duplicates():
            sub = df_main[df_main["Dataset"] == ds].set_index("Method")
            v_joint.append(float(sub.loc["Diff-FRS-Joint", metric]))
            v_alone.append(float(sub.loc["Diff-FRS-Alone", metric]))
            v_ce.append(float(sub.loc["CE+L0", metric]))
        v_joint, v_alone, v_ce = np.array(v_joint), np.array(v_alone), np.array(v_ce)
        _, p_j_ce = wilcoxon(v_joint, v_ce) if np.any(v_joint != v_ce) else (0.0, 1.0)
        _, p_a_ce = wilcoxon(v_alone, v_ce) if np.any(v_alone != v_ce) else (0.0, 1.0)
        ablation_wilcoxon[metric] = {
            "joint_minus_ce_mean": float((v_joint - v_ce).mean()), "p_joint_vs_ce": float(p_j_ce),
            "alone_minus_ce_mean": float((v_alone - v_ce).mean()), "p_alone_vs_ce": float(p_a_ce),
        }

    out = {"holm_bonferroni": holm_results, "fr_vs_ce_wilcoxon": ablation_wilcoxon}
    out_path = os.path.join(RESULTS_DIR, "tkde_holm_posthoc.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved Holm-Bonferroni & Wilcoxon summary ->", out_path)


if __name__ == "__main__":
    main()
