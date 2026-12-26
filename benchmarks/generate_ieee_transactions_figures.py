"""
Publication-Grade IEEE TKDE Figure Suite Generator (Overhauled Edition, 5 figures):
  1. fig1_architecture.{png,pdf}     - Streamlined 2D Matrix-Factorized Diff-FRS-Landmark architecture schematic
  2. fig2_theory_verify.{png,pdf}    - Theorem 2 (subspace covering eps_{P,r} + projection residual eps_proj + MAE) & Theorem 3 (Standalone FR XOR window)
  3. fig3_memory_scaling.{png,pdf}   - 2D vs 3D broadcast tensor scaling (D=10^3..10^5)
  4. fig4_sparsity_curves.{png,pdf}  - Matched sparsity curves k in {5,10,20,50,100} across HAR, Gisette, Madelon-UCI, 20News-Pol
  5. fig5_stats_and_beta.{png,pdf}   - Nemenyi CD diagrams (10 datasets x 14 methods) + LogSumExp temperature sensitivity (beta <= 15)
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(_ROOT, "results")
FIG_DIR = os.path.join(_ROOT, "paper_manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "font.size": 9,
})


def save_fig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_architecture_schematic():
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#1E3A8A", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9.4, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=8.4, color="#1E293B")

    def arrow(x1, y1, x2, y2, label="", color="#334155", rad=0.0, lx=None, ly=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.4, color=color, shrinkA=2, shrinkB=2,
                            connectionstyle=f"arc3,rad={rad}"),
        )
        if label:
            px = (x1 + x2) / 2 if lx is None else lx
            py = (y1 + y2) / 2 + 1.1 if ly is None else ly
            ax.text(px, py, label, ha="center", va="center", fontsize=7.8, color=color)

    ax.text(50, 42.8, "Diff-FRS-Landmark: Unified Subspace-Factorized Fuzzy-Rough Pipeline",
            ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0F172A")

    box(2, 22, 18, 15, "Sparse COO + rSVD",
        "CSR-to-COO Slices\n" r"Frozen $V \in \mathbb{R}^{D\times r}$ ($V^\top V=I_r$)" "\n" r"Zero $(B, D)$ Densification",
        fc="#EFF6FF", ec="#1D4ED8")

    box(24, 22, 19, 15, r"Correlated $L_0$ Gate",
        r"$z \in [0, 1]^D$, $\mathcal{L}_0 + \mathcal{R}_{\mathrm{stab}}$" "\n" r"Active-Gate Canonical Dedup" "\n" r"Detached EMA $\tilde{\Omega}_t$",
        fc="#FEF3C7", ec="#B45309")

    box(48, 22, 25, 15, "2D Subspace Distances",
        r"$Q_{\mathrm{FR}} = \mathrm{spmm}(X_{\mathrm{coo}}, V_z)$" "\n" r"Regime Rule: $d_z^{\cos}$ vs Centered $D_z^2$" "\n" r"$r\times r$ Gram Prototype Norms",
        fc="#ECFDF5", ec="#047857")

    box(77, 22, 21, 15, r"Adaptive $\beta(x_i)$ + FR Loss",
        r"$\beta(x_i) \in [\beta_{\min}, 15]$" "\n" r"$-10^4$ Masked LogSumExp" "\n" r"Empirical Margin $\mathcal{L}_{\mathrm{FR}}$",
        fc="#F3E8FF", ec="#7E22CE")

    box(21, 3, 25, 12, "Subspace MLP Head",
        r"Inner-CV Selected $\lambda_{\mathrm{CE}} \in \{0, 0.10\}$" "\n" r"$W_1 = U_{\mathrm{head}} V^\top$ via $\mathrm{spmm}$",
        fc="#FFE4E6", ec="#BE123C")

    box(50, 3, 25, 12, "Factorized Prototypes",
        r"$P_{\mathrm{base}} = U_{\mathrm{proto}} V^\top$" "\n" r"$K$-Means Init in $\mathbb{R}^r$, $\Vert u_k\Vert_2 \leq R_p,\, \Vert v_j\Vert_2 \leq 1$",
        fc="#F1F5F9", ec="#475569")

    arrow(20, 29.5, 24, 29.5, r"$X_{\mathrm{coo}}$", ly=31.5)
    arrow(43, 29.5, 48, 29.5, r"$z$", ly=31.5)
    arrow(73, 29.5, 77, 29.5, r"$A_{ik}$", ly=31.5)
    arrow(62.5, 15.6, 62.5, 21.4, r"$P_{\mathrm{base}}$", lx=66.2, ly=18.5)
    arrow(33.5, 21.4, 33.5, 15.6, r"$X_{\mathrm{coo}}, z$", color="#BE123C", lx=38.2, ly=18.5)

    save_fig(fig, "fig1_architecture")


def generate_theory_figures():
    with open(os.path.join(RESULTS_DIR, "tkde_theory_verification.json")) as f:
        th = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))

    # Panel (a): Theorem 2 subspace covering eps_{P,r} + eps_proj vs Kp & approx MAE
    ax = axes[0]
    approx = pd.DataFrame(th["theorem1_2"]["approximation_errors"])
    a64 = approx[approx["rank_r"] == 64].sort_values("Kp")
    l1, = ax.plot(a64["Kp"], a64["eps_P_r"], "o-", color="#1D4ED8", lw=1.7, label=r"Subspace $\epsilon_{P,r}$ ($r=64$)")
    l2, = ax.plot(a64["Kp"], a64["total_eps"], "s--", color="#047857", lw=1.7, label=r"$\epsilon_{P,r} + \epsilon_{\mathrm{proj}}$")
    ax.set_xlabel(r"Base Prototypes per Class ($K_p$)")
    ax.set_ylabel(r"Normalized Radius ($\epsilon$)")
    ax.grid(alpha=0.25, linestyle="--")

    ax2 = ax.twinx()
    l3, = ax2.plot(a64["Kp"], a64["approx_MAE"], "^:", color="#DC2626", lw=1.7, label=r"Approx. MAE")
    ax2.set_ylabel(r"Approx. MAE", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(0.0, max(0.08, float(a64["approx_MAE"].max()) * 1.4))

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", bbox_to_anchor=(0.98, 0.42), fontsize=7.0, frameon=True)
    ax.set_title("(a) Thm. 2: Subspace Covering", fontsize=9.2, fontweight="bold")

    # Panel (b): Frozen-V vs Learnable-V Orthogonality Drift + Algorithm 1 Convergence
    axm = axes[1]
    dr = th["theorem1_2"]["ortho_drift"]
    pct_dr = np.linspace(4.0, 100.0, len(dr[0]["trace"]))
    d_free = [max(v, 1e-8) for v in dr[1]["trace"]]
    d_frz = [max(v, 1e-8) for v in dr[0]["trace"]]
    ld1, = axm.semilogy(pct_dr, d_free, "s--", color="#DC2626", lw=1.7, markersize=3.5, label=r"Learnable $V$ Drift $\Vert I_r - V_t^\top V_t \Vert_2$")
    ld2, = axm.semilogy(pct_dr, d_frz, "o-", color="#047857", lw=1.7, markersize=3.5, label=r"Frozen $V$ Drift ($2.5\times 10^{-7}$)")
    axm.set_xlabel("Optimization Progress (% of 25 Epochs)")
    axm.set_ylabel(r"Orthogonality Drift $\Vert I_r - V_t^\top V_t\Vert_2$", color="#111827")
    axm.grid(alpha=0.25, linestyle="--")
    axm2 = axm.twinx()
    conv = th["convergence"]
    pct_cv = np.linspace(0.25, 100.0, len(conv["steps"]))
    ld3, = axm2.semilogy(pct_cv, conv["min_grad_norm_sq"], "-", color="#1D4ED8", lw=1.6, label=r"Alg. 1 $\min_{s \leq t} \Vert \nabla \mathcal{L} \Vert_2^2$ ($T=400$)")
    axm2.set_ylabel(r"Min $\|\nabla \mathcal{L}\|_2^2$", color="#1D4ED8")
    axm2.tick_params(axis="y", colors="#1D4ED8")
    axm.legend([ld1, ld2, ld3], [l.get_label() for l in (ld1, ld2, ld3)], loc="center right", bbox_to_anchor=(0.98, 0.35), fontsize=6.7, frameon=True)
    axm.set_title("(b) Orthogonality & $O(1/\\sqrt{T})$ Rate", fontsize=9.2, fontweight="bold")

    # Panel (c): Theorem 3 Standalone FR (lambda_CE=0) lambda_0 sweep
    axb = axes[2]
    sw = pd.DataFrame(th["theorem3"]["lambda_sweep"])
    for dval, col, mkr in [(20, "#1D4ED8", "o-"), (100, "#B45309", "s--")]:
        sub = sw[sw["D"] == dval]
        sig = 0.5 * (sub["z0"] + sub["z1"])
        axb.plot(sub["lambda_0"], sig, mkr, color=col, lw=1.7, label=rf"Signal Gate $\bar{{z}}_{{\mathrm{{XOR}}}}$ ($D={dval}$)")
    ex100 = sw[(sw["D"] == 100) & (sw["exact_xor"] == True)]["lambda_0"]
    if len(ex100) > 0:
        axb.axvspan(float(ex100.min()) * 0.8, float(ex100.max()) * 1.25, color="#FDE68A", alpha=0.45,
                    label=r"Exact XOR Window ($D=100$)")
    axb.set_xscale("symlog", linthresh=0.002)
    axb.set_xlabel(r"Normalized Sparsity $\lambda_0$ ($\lambda_{\mathrm{CE}}=0$)")
    axb.set_ylabel(r"Mean XOR Gate $\frac{1}{2}(z_0 + z_1)$")
    axb.set_ylim(-0.08, 1.12)
    axb.grid(alpha=0.25, linestyle="--")
    axb.legend(loc="lower left", fontsize=6.8, frameon=True)
    axb.set_title(r"(c) Thm. 3: XOR Recovery Window", fontsize=9.2, fontweight="bold")

    plt.tight_layout()
    save_fig(fig, "fig2_theory_verify")


def generate_memory_scaling_figure():
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    D_grid = np.array([1000, 5000, 10000, 25000, 50000, 100000], dtype=np.float64)
    K_tot = 50
    for B, ls in [(128, "-"), (64, "--")]:
        mem_3d = (B * K_tot * D_grid * 4.0) / 1e6
        mem_2d = ((B * D_grid + K_tot * D_grid + 2.0 * B * K_tot) * 4.0) / 1e6
        ax.loglog(D_grid, mem_3d, f"o{ls}", color="#DC2626", lw=1.8, label=rf"3D Broadcast ($B={B}$)")
        ax.loglog(D_grid, mem_2d, f"s{ls}", color="#047857", lw=1.8, label=rf"2D Ambient ($B={B}$)")

    ax.plot([100000], [54.74], marker="*", markersize=9, color="#1D4ED8", zorder=5,
            label="Subspace + Sparse COO (Autograd)")
    ax.annotate("2,560.0 MB\n(3D Forward)", xy=(100000, 2560), xytext=(32000, 1750),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=7.6, color="#DC2626", fontweight="bold")
    ax.annotate("54.74 MB Saved\n(46.8x lower)", xy=(100000, 54.74), xytext=(22000, 2.0),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8"), fontsize=7.6, color="#1D4ED8", fontweight="bold")
    ax.set_xlabel(r"Feature Dimension $D$ (log scale)")
    ax.set_ylabel("Distance Tensor Allocation (MB, log scale)")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=6.6, ncol=1, frameon=True)
    ax.set_title(r"Distance Tensor Footprint ($K_{\mathrm{base}}=50$)", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig3_memory_scaling")


def generate_sparsity_curves():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_sparsity_curves.csv"))
    datasets = ["HAR", "Gisette", "Madelon-UCI", "20News-Pol"]
    methods = [
        ("Diff-FRS-Landmark", "#1D4ED8", "o-", 2.3),
        ("CE+L0",             "#6B7280", "d--", 1.5),
        ("STG",               "#9333EA", "^--", 1.4),
        ("LassoNet",          "#047857", "s--", 1.4),
        ("ConcreteAE",        "#0891B2", "P:", 1.4),
        ("Block-HSIC",        "#BE123C", "X-.", 1.5),
        ("FMMNN-FRFS",        "#EA580C", "h-.", 1.5),
        ("mRMR",              "#0F766E", ">:", 1.4),
        ("ReliefF",           "#A16207", "<--", 1.4),
        ("CatBoost",          "#111827", "*--", 1.5),
        ("LightGBM",          "#D97706", "D--", 1.4),
        ("L1-LR",             "#65A30D", "v:", 1.4),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
    for ax, ds in zip(axes.ravel(), datasets):
        sub_d = df[df["Dataset"] == ds]
        for m, col, sty, lw in methods:
            g = sub_d[sub_d["Method"] == m].groupby("k")["LGBM"].agg(["mean", "std"]).reset_index()
            if len(g) == 0:
                continue
            ax.plot(g["k"], g["mean"], sty, color=col, lw=lw, markersize=4.5, label=m)
        ax.set_title(ds, fontsize=9.8, fontweight="bold")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.grid(alpha=0.25, linestyle="--")
        ax.set_ylabel("Tuned LightGBM Acc. (%)")
    axes[1, 0].set_xlabel(r"Selected Cardinality Budget $k$")
    axes[1, 1].set_xlabel(r"Selected Cardinality Budget $k$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(r"Matched Cardinality Paths $k \in \{5, 10, 20, 50, 100\}$ Across Diverse Data Regimes", fontsize=10.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    save_fig(fig, "fig4_sparsity_curves")


def _draw_cd_panel(ax, mean_ranks, cd, title):
    items = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    row_step = 0.62
    top_y = k * row_step * 0.56 + 1.25
    ax.set_xlim(-4.2, k + 5.2)
    ax.set_ylim(-0.45, top_y + 1.35)
    ax.axis("off")

    ax.plot([1, k], [top_y, top_y], color="#111827", lw=1.2)
    for r in range(1, k + 1):
        ax.plot([r, r], [top_y - 0.11, top_y + 0.11], color="#111827", lw=1.0)
        ax.text(r, top_y + 0.18, str(r), ha="center", va="bottom", fontsize=7.2)

    ax.plot([1, 1 + cd], [top_y + 0.66, top_y + 0.66], color="#DC2626", lw=2.0)
    ax.plot([1, 1], [top_y + 0.55, top_y + 0.77], color="#DC2626", lw=1.6)
    ax.plot([1 + cd, 1 + cd], [top_y + 0.55, top_y + 0.77], color="#DC2626", lw=1.6)
    ax.text(1 + cd / 2, top_y + 0.82, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.8, color="#DC2626", fontweight="bold")

    cliques = []
    for i in range(k):
        clique = [j for j in range(i, k) if items[j][1] - items[i][1] <= cd + 1e-9]
        if len(clique) > 1:
            cset = (clique[0], clique[-1])
            if not any(c0 <= cset[0] and cset[1] <= c1 for c0, c1 in cliques):
                cliques.append(cset)
    n_cliques = min(4, len(cliques))
    for c_idx, (i0, i1) in enumerate(cliques[:4]):
        yc = top_y - 0.20 - 0.13 * c_idx
        ax.plot([items[i0][1], items[i1][1]], [yc, yc], color="#111827", lw=2.2)

    row_top = top_y - (0.34 + 0.13 * max(1, n_cliques) + 0.28)
    half = (k + 1) // 2
    for idx, (m, rk) in enumerate(items):
        if idx < half:
            y_pos = row_top - row_step * idx
            ax.plot([rk, rk, 0.30], [top_y, y_pos, y_pos], color="#374151", lw=0.85)
            ax.text(0.15, y_pos, f"{m} ({rk:.2f})", ha="right", va="center", fontsize=7.5,
                    fontweight="bold" if "Diff-FRS" in m else "normal",
                    color="#1D4ED8" if "Diff-FRS" in m else "#111827")
        else:
            ridx = k - 1 - idx
            y_pos = row_top - row_step * ridx
            ax.plot([rk, rk, k + 0.70], [top_y, y_pos, y_pos], color="#374151", lw=0.85)
            ax.text(k + 0.85, y_pos, f"{m} ({rk:.2f})", ha="left", va="center", fontsize=7.5,
                    fontweight="bold" if "Diff-FRS" in m else "normal",
                    color="#1D4ED8" if "Diff-FRS" in m else "#111827")

    ax.set_title(title, fontsize=9.4, fontweight="bold", pad=12)


def generate_stats_and_beta():
    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json")) as f:
        st = json.load(f)
    df_b = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_beta_sweep.csv"))

    fig = plt.figure(figsize=(12.8, 5.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.90])

    ax1 = fig.add_subplot(gs[0])
    _draw_cd_panel(ax1, st["LGBM_mean"]["mean_ranks"], st["LGBM_mean"]["nemenyi_CD_005"],
                   rf"(a) Accuracy Rank ($\chi_F^2={st['LGBM_mean']['friedman_chi2']:.1f}$)")

    ax2 = fig.add_subplot(gs[1])
    _draw_cd_panel(ax2, st["Phi"]["mean_ranks"], st["Phi"]["nemenyi_CD_005"],
                   rf"(b) Nogueira Stability $\hat{{\Phi}}$ ($\chi_F^2={st['Phi']['friedman_chi2']:.1f}$)")

    ax3 = fig.add_subplot(gs[2])
    har_j = df_b[(df_b["Dataset"] == "HAR") & (df_b["Mode"] == "Joint")]
    har_a = df_b[(df_b["Dataset"] == "HAR") & (df_b["Mode"] == "Standalone")]
    ax3.plot(har_j["beta"], har_j["LGBM_mean"], "o-", color="#1D4ED8", lw=1.7, label="HAR Joint Acc (%)")
    ax3.plot(har_a["beta"], har_a["LGBM_mean"], "s--", color="#047857", lw=1.7, label="HAR Standalone Acc (%)")
    ax3b = ax3.twinx()
    ax3b.plot(har_a["beta"], har_a["Gamma_mean"], "^:", color="#D97706", lw=1.6, label=r"Held-out $\hat{\gamma}_{S^*}$")
    ax3.set_xscale("log")
    ax3.set_xticks([2, 5, 10, 12, 15])
    ax3.set_xticklabels(["2", "5", "10", "12", "15"])
    ax3.minorticks_off()
    y_lo = min(float(har_j["LGBM_mean"].min()), float(har_a["LGBM_mean"].min()))
    y_hi = max(float(har_j["LGBM_mean"].max()), float(har_a["LGBM_mean"].max()))
    ax3.set_ylim(y_lo - 0.55, y_hi + 0.18)
    ax3.set_xlabel(r"Inverse Temperature $\beta \leq 15$ (log)")
    ax3.set_ylabel("LGBM Acc. (%)")
    ax3b.set_ylabel(r"Dependency $\hat{\gamma}_{S^*}$", color="#B45309", fontsize=9.2, labelpad=5)
    ax3b.tick_params(axis="y", colors="#B45309")
    ax3.grid(alpha=0.25, linestyle="--")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.4, frameon=True)
    ax3.set_title(r"(c) Clamped Temperature $\beta$ Sensitivity", fontsize=9.0, fontweight="bold")

    plt.tight_layout(pad=0.8)
    save_fig(fig, "fig5_stats_and_beta")


def main():
    generate_architecture_schematic()
    generate_theory_figures()
    generate_memory_scaling_figure()
    generate_sparsity_curves()
    generate_stats_and_beta()
    print("Generated all 5 non-redundant TKDE figures in", FIG_DIR)


if __name__ == "__main__":
    main()
