"""
Step 2 & 3: Non-Parametric Statistics (Friedman + Wilcoxon/Holm-Bonferroni)
and Manuscript Figures (Nemenyi CD Diagram + Kuncheva vs Sparsity Pareto Frontier)
for Diff-FRS-Landmark.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def plot_cd_ax(ax, ranks_dict, cd, title):
    items = sorted(ranks_dict.items(), key=lambda x: x[1])
    k = len(items)
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.6, k + 0.9)
    ax.invert_xaxis()
    ax.set_yticks([])
    ax.set_xlabel("Mean Friedman Rank (Lower is Better)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.plot([1, k], [k + 0.4, k + 0.4], color="black", lw=1.2)
    for r in range(1, k + 1):
        ax.plot([r, r], [k + 0.3, k + 0.5], color="black", lw=1.0)
        ax.text(r, k + 0.6, str(r), ha="center", va="bottom", fontsize=8)

    ax.plot([k, max(1.0, k - cd)], [k + 0.08, k + 0.08], color="#d62728", lw=2.5)
    ax.text((k + max(1.0, k - cd)) / 2, k + 0.14, f"CD = {cd:.2f}", color="#d62728",
            ha="center", va="bottom", fontsize=8, fontweight="bold")

    for idx, (name, rk) in enumerate(items):
        y = k - 0.5 - idx * 0.72
        color = "#d62728" if "Diff-FRS" in name else "#1f77b4"
        ax.plot([rk, rk], [k + 0.4, y], color=color, lw=1.1, ls="--", alpha=0.65)
        ax.scatter([rk], [y], color=color, s=45, zorder=5)
        ax.text(rk - 0.08 if rk > k / 2 else rk + 0.08, y,
                f"{name} ({rk:.2f})",
                ha="left" if rk > k / 2 else "right", va="center",
                fontsize=8.5, fontweight="bold" if "Diff-FRS" in name else "normal")


def main():
    df = pd.read_csv(os.path.join(_ROOT, "results", "diff_frs_baselines_comparison.csv"))
    methods = ["Diff-FRS-Landmark", "STG", "LassoNet", "mRMR", "JMI", "NSB-FSA v2", "MOEA/D-FRFS"]
    datasets = df["Dataset"].unique().tolist()
    d_dims = {"Wine": 13.0, "Breast Cancer": 30.0, "SPECT Heart": 22.0, "Madelon": 500.0}

    mat_rf = np.zeros((len(datasets), len(methods)))
    mat_ik = np.zeros((len(datasets), len(methods)))
    for i, ds in enumerate(datasets):
        for j, m in enumerate(methods):
            row = df[(df["Dataset"] == ds) & (df["Method"] == m)].iloc[0]
            mat_rf[i, j] = row["RF_Acc_%"]
            mat_ik[i, j] = row["Kuncheva"]

    stat_rf, p_rf = friedmanchisquare(*[mat_rf[:, j] for j in range(len(methods))])
    stat_ik, p_ik = friedmanchisquare(*[mat_ik[:, j] for j in range(len(methods))])

    ranks_rf = {methods[j]: float(np.mean(np.array([rankdata(-r) for r in mat_rf])[:, j])) for j in range(len(methods))}
    ranks_ik = {methods[j]: float(np.mean(np.array([rankdata(-r) for r in mat_ik])[:, j])) for j in range(len(methods))}

    k = len(methods)
    n_ds = len(datasets)
    # Nemenyi q_alpha=0.05 for k=7 is 2.949
    cd = 2.949 * np.sqrt(k * (k + 1) / (6.0 * n_ds))

    # Pairwise Wilcoxon + Holm-Bonferroni on Kuncheva Stability vs Diff-FRS-Landmark
    pairs = []
    for j in range(1, len(methods)):
        try:
            _, pw = wilcoxon(mat_ik[:, 0], mat_ik[:, j])
        except Exception:
            pw = 1.0
        pairs.append((f"Diff-FRS vs {methods[j]}", float(pw)))
    pairs.sort(key=lambda x: x[1])
    holm = []
    for idx, (comp, raw_p) in enumerate(pairs):
        adj_p = min(1.0, raw_p * (len(pairs) - idx))
        holm.append({"Comparison": comp, "Raw_p": round(raw_p, 4), "Holm_Adjusted_p": round(adj_p, 4)})

    summary = {
        "N_datasets": n_ds,
        "Friedman_RF_stat": round(float(stat_rf), 4),
        "Friedman_RF_p": round(float(p_rf), 4),
        "Ranks_RF": ranks_rf,
        "Friedman_IK_stat": round(float(stat_ik), 4),
        "Friedman_IK_p": round(float(p_ik), 4),
        "Ranks_IK": ranks_ik,
        "CD_0.05": round(float(cd), 3),
        "Holm_IK": holm,
    }
    with open(os.path.join(_ROOT, "results", "diff_frs_friedman_holm.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    # 1. Nemenyi CD Diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    plot_cd_ax(ax1, ranks_rf, cd, f"(a) RF Accuracy Ranks (p={p_rf:.3f}, CD={cd:.2f})")
    plot_cd_ax(ax2, ranks_ik, cd, f"(b) Kuncheva Stability Ranks (p={p_ik:.3f}, CD={cd:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(_ROOT, "paper_manuscript", "figures", "diff_frs_cd_diagram.png"), dpi=300)
    plt.close()

    # 2. Kuncheva Stability vs Sparsity Pareto Frontier
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    markers = {
        "Diff-FRS-Landmark": ("*", "#d62728", 180),
        "STG": ("o", "#1f77b4", 70),
        "LassoNet": ("s", "#2ca02c", 70),
        "mRMR": ("^", "#ff7f0e", 70),
        "JMI": ("D", "#9467bd", 65),
        "NSB-FSA v2": ("X", "#8c564b", 80),
        "MOEA/D-FRFS": ("v", "#7f7f7f", 70),
    }
    for m in methods:
        sub = df[df["Method"] == m]
        xs = [row["Mean_|S*|"] / d_dims[row["Dataset"]] for _, row in sub.iterrows()]
        ys = sub["Kuncheva"].tolist()
        mk, col, sz = markers[m]
        ax.scatter(xs, ys, marker=mk, color=col, s=sz, label=m, alpha=0.9, edgecolors="black" if m == "Diff-FRS-Landmark" else "none", zorder=10 if m == "Diff-FRS-Landmark" else 5)

    # Highlight upper-left sweet spot
    ax.axvspan(0.0, 0.25, ymin=0.55, ymax=1.0, color="#d62728", alpha=0.06, label="High-Stability / Sparse Sweet Spot")
    ax.set_xlabel(r"Sparsity Ratio $|S^*| / D$ (Lower is More Compact)", fontsize=10)
    ax.set_ylabel(r"Kuncheva Stability Index $I_K$ (Higher is More Stable)", fontsize=10)
    ax.set_title("Kuncheva Stability vs. Sparsity Pareto Frontier (10-Fold Nested CV)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(_ROOT, "paper_manuscript", "figures", "diff_frs_pareto_stability.png"), dpi=300)
    plt.close()
    print("Saved diff_frs_cd_diagram.png and diff_frs_pareto_stability.png", flush=True)


if __name__ == "__main__":
    main()
