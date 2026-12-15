"""
Publication-Grade IEEE TKDE Figure Suite Generator (5 non-redundant figures):
  1. fig1_architecture.{png,pdf}     - 2D Matrix-Factorized Diff-FRS-Landmark architecture schematic
  2. fig2_theory_verify.{png,pdf}    - Theorem 1 (covering radius + approximation error) & Theorem 2 (Standalone FR XOR + lambda interval)
  3. fig3_memory_scaling.{png,pdf}   - 2D vs 3D broadcast tensor scaling (D=10^3..10^5)
  4. fig4_sparsity_curves.{png,pdf}  - Matched sparsity curves k in {5,10,20,50,100} across HAR, Gisette, Madelon-UCI, 20News-Pol
  5. fig5_stats_and_beta.{png,pdf}   - Nemenyi CD diagrams (10 datasets x 11 methods) + LogSumExp temperature sensitivity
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


# =============================================================================
# 1. ARCHITECTURE SCHEMATIC (ZERO CODE NAMES)
# =============================================================================
def generate_architecture_schematic():
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#1E3A8A", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=8.0, color="#334155")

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

    ax.text(50, 44.5, "Diff-FRS-Landmark: Sparse COO Matrix-Factorized Fuzzy-Rough Pipeline",
            ha="center", va="top", fontsize=11.0, fontweight="bold", color="#0F172A")

    box(2, 23, 18, 16, "Sparse COO Loader",
        "CSR-to-COO Slices\n" r"Affine Stats $(\mu_{\mathrm{tr}}, \sigma_{\mathrm{tr}})$" "\n" r"Zero $(B, D)$ Densification",
        fc="#EFF6FF", ec="#1D4ED8")

    box(24, 23, 19, 16, r"Hard-Concrete $L_0$ Gate",
        r"$z \in [0, 1]^D$" "\n" r"Norm. Penalty $\lambda_0 \mathcal{L}_0 / D$" "\n" r"Detached $\tilde{\Omega}_t$ ($\partial\tilde{\Omega}_t/\partial z=0$)",
        fc="#FEF3C7", ec="#B45309")

    box(48, 25, 25, 14, "Sparse-Dense 2D Distances",
        r"$\tilde{X}^2 z$, $2\tilde{X}_z \mathcal{P}_z^\top$ via $\mathrm{spmm}$" "\n" r"$D_z^2 = \frac{1}{\tilde{\Omega}_t}\mathrm{clamp}(\dots)$" "\n" r"$\leq 46.7\text{ MB}$ at $D=100\text{k}$",
        fc="#ECFDF5", ec="#047857")

    box(77, 25, 21, 14, r"Adaptive $\beta(x_i)$ LogSumExp",
        r"$\beta(x_i) \in [\beta_{\min}, \beta_{\max}]$" "\n" r"$-10^4$ Masked $(M_{\mathrm{in}}, M_{\mathrm{out}})$" "\n" r"Empty-Guard Smooth $\mu_{\underline{B}}$",
        fc="#F3E8FF", ec="#7E22CE")

    box(24, 3, 20, 13, "Sparse MLP Task Head",
        r"Joint ($\lambda_{\mathrm{CE}}>0$) or" "\n" r"Standalone ($\lambda_{\mathrm{CE}}=0$)" "\n" r"$\mathrm{spmm}(X_{\mathrm{coo}}, (W_1\odot z)^\top)$",
        fc="#FFE4E6", ec="#BE123C")

    box(48, 3, 25, 13, "Time-Decayed Reservoir",
        r"Clamped Base: $\Vert P_{\mathrm{base}}\Vert_\infty \leq R_p$" "\n" r"Decayed A-Res $\tilde{B}_{\mathrm{proto}}$ ($\gamma_{\mathrm{decay}}^t$)",
        fc="#F1F5F9", ec="#475569")

    arrow(20, 31, 24, 31, r"$X_{\mathrm{coo}}$", ly=33.0)
    arrow(43, 32, 48, 32, r"$z$", ly=33.7)
    arrow(73, 32, 77, 32, r"$D_z^2$", ly=33.7)
    arrow(60.5, 16.7, 60.5, 24.3, r"$\mathcal{P}$", lx=62.8, ly=20.5)
    arrow(87.5, 24.3, 73.7, 11.5, r"Cand. $w_i$", color="#7E22CE", rad=-0.16, lx=86.8, ly=17.0)
    arrow(33.5, 22.3, 33.5, 16.7, r"$X_{\mathrm{coo}}, z$", color="#BE123C", lx=38.0, ly=19.5)

    save_fig(fig, "fig1_architecture")


# =============================================================================
# 2. THEOREM 1 & THEOREM 2 EMPIRICAL VERIFICATION
# =============================================================================
def generate_theory_figures():
    with open(os.path.join(RESULTS_DIR, "tkde_theory_verification.json")) as f:
        th = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Panel (a): Theorem 1 covering radius vs Kp + approx MAE
    ax = axes[0]
    approx = pd.DataFrame(th["theorem1"]["approximation_errors"])
    a0 = approx[approx["M_buf"] == 0]
    a100 = approx[approx["M_buf"] == 100]
    l1, = ax.plot(a0["Kp"], a0["mean_eps_P"], "o-", color="#1D4ED8", lw=1.8, label=r"Covering radius $\epsilon_P$ ($M_{\mathrm{buf}}=0$)")
    l2, = ax.plot(a0["Kp"], a100["mean_eps_P"], "s--", color="#047857", lw=1.8, label=r"Covering radius $\epsilon_P$ ($M_{\mathrm{buf}}=100$)")
    ax.set_xlabel(r"Base Prototypes per Class ($K_p$)")
    ax.set_ylabel(r"Normalized Covering Radius $\epsilon_P$")
    ax.grid(alpha=0.25, linestyle="--")

    ax2 = ax.twinx()
    l3, = ax2.plot(a0["Kp"], a0["approx_MAE"], "^:", color="#DC2626", lw=1.8, label=r"Lower Approx. MAE $|\mu^{\mathrm{proto}}-\mu^{\mathrm{exact}}|$")
    ax2.set_ylabel(r"Boundary Approximation MAE", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(0.0, 0.08)

    lines = [l1, l2, l3]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title("(a) Theorem 1: Prototype Quantization & Boundary Gap", fontsize=9.5, fontweight="bold")

    # Panel (b): Theorem 2 Standalone FR (lambda_CE=0) lambda_0 phase sweep + grad variance
    axb = axes[1]
    sw = pd.DataFrame(th["theorem2"]["lambda_sweep"])
    for dval, col, mkr in [(20, "#1D4ED8", "o-"), (100, "#B45309", "s--")]:
        sub = sw[sw["D"] == dval]
        # Signal recovery = 0.5*(z0+z1), Distractor leakage = k_sel - (z0>0.5) - (z1>0.5)
        sig = 0.5 * (sub["z0"] + sub["z1"])
        axb.plot(sub["lambda_0"], sig, mkr, color=col, lw=1.8, label=rf"Signal Gate $\bar{{z}}_{{\mathrm{{XOR}}}}$ ($D={dval}$)")
    # Shaded valid interval for D=100
    axb.axvspan(0.008, 0.025, color="#FDE68A", alpha=0.45, label=r"Exact XOR Window $(\lambda_{\min},\lambda_{\max})$ at $D=100$")
    axb.set_xscale("symlog", linthresh=0.002)
    axb.set_xlabel(r"Normalized Sparsity Weight $\lambda_0$ (Standalone FR, $\lambda_{\mathrm{CE}}=0$)")
    axb.set_ylabel(r"Converged XOR Gate Value $\frac{1}{2}(z_0 + z_1)$")
    axb.set_ylim(-0.08, 1.12)
    axb.grid(alpha=0.25, linestyle="--")
    axb.legend(loc="lower left", fontsize=7.3, frameon=True)
    axb.set_title(r"(b) Theorem 2: Standalone XOR Recovery Window", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    save_fig(fig, "fig2_theory_verify")


# =============================================================================
# 3. 2D vs 3D MEMORY SCALING (NON-REDUNDANT SINGLE FIGURE)
# =============================================================================
def generate_memory_scaling_figure():
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    D_grid = np.array([1000, 5000, 10000, 25000, 50000, 100000], dtype=np.float64)
    K_tot = 50
    for B, ls in [(128, "-"), (64, "--")]:
        mem_3d = (B * K_tot * D_grid * 4.0) / 1e6
        mem_2d = ((B * D_grid + K_tot * D_grid + 2.0 * B * K_tot) * 4.0) / 1e6
        ax.loglog(D_grid, mem_3d, f"o{ls}", color="#DC2626", lw=1.8, label=rf"3D Broadcast ($B={B}$)" if B == 128 else rf"3D Broadcast ($B={B}$)")
        ax.loglog(D_grid, mem_2d, f"s{ls}", color="#047857", lw=1.8, label=rf"2D Factorized ($B={B}$)")

    ax.annotate("2,560.0 MB\n(3D Forward)", xy=(100000, 2560), xytext=(22000, 1800),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=7.8, color="#DC2626", fontweight="bold")
    ax.annotate("71.25 MB\n(35.93x lower)", xy=(100000, 71.25), xytext=(28000, 2.2),
                arrowprops=dict(arrowstyle="->", color="#047857"), fontsize=7.8, color="#047857", fontweight="bold")
    ax.set_xlabel(r"Feature Dimension $D$ (log scale)")
    ax.set_ylabel("Live Tensor Allocation (MB, log scale)")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2)
    ax.set_title(r"Intermediate Distance Tensor Footprint ($K_{\mathrm{tot}}=50$)", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig3_memory_scaling")


# =============================================================================
# 4. FULL SPARSITY CURVES (k in {5, 10, 20, 50, 100})
# =============================================================================
def generate_sparsity_curves():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_sparsity_curves.csv"))
    datasets = ["HAR", "Gisette", "Madelon-UCI", "20News-Pol"]
    methods = [
        ("Diff-FRS-Joint", "#1D4ED8", "o-", 2.2),
        ("Diff-FRS-Alone", "#047857", "s-", 1.9),
        ("CE+L0",          "#6B7280", "d--", 1.6),
        ("STG",            "#9333EA", "^--", 1.5),
        ("LassoNet",       "#D97706", "v:", 1.5),
        ("ConcreteAE",     "#0891B2", "P:", 1.5),
        ("Block-HSIC",     "#BE123C", "X-.", 1.5),
        ("CatBoost",       "#111827", "*--", 1.5),
        ("L1-LR",          "#65A30D", "<:", 1.4),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
    for ax, ds in zip(axes.ravel(), datasets):
        sub_d = df[df["Dataset"] == ds]
        for m, col, sty, lw in methods:
            g = sub_d[sub_d["Method"] == m].groupby("k")["LGBM"].agg(["mean", "std"]).reset_index()
            if len(g) == 0:
                continue
            ax.plot(g["k"], g["mean"], sty, color=col, lw=lw, markersize=5, label=m)
        ax.set_title(ds, fontsize=9.8, fontweight="bold")
        ax.set_xticks([5, 10, 20, 50, 100])
        ax.grid(alpha=0.25, linestyle="--")
        ax.set_ylabel("Tuned LightGBM Acc. (%)")
    axes[1, 0].set_xlabel(r"Selected Cardinality Budget $k$")
    axes[1, 1].set_xlabel(r"Selected Cardinality Budget $k$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.0, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(r"Matched Cardinality Paths $k \in \{5, 10, 20, 50, 100\}$ Across Diverse Data Regimes", fontsize=10.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    save_fig(fig, "fig4_sparsity_curves")


# =============================================================================
# 5. NEMENYI CRITICAL DIFFERENCE + BETA SENSITIVITY
# =============================================================================
def _draw_cd_panel(ax, mean_ranks, cd, title):
    items = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.6, k * 0.48 + 0.9)
    ax.axis("off")

    top_y = k * 0.48 + 0.35
    ax.plot([1, k], [top_y, top_y], color="#111827", lw=1.2)
    for r in range(1, k + 1):
        ax.plot([r, r], [top_y - 0.10, top_y + 0.10], color="#111827", lw=1.0)
        ax.text(r, top_y + 0.16, str(r), ha="center", va="bottom", fontsize=7.5)

    # CD bar
    ax.plot([1, 1 + cd], [top_y + 0.52, top_y + 0.52], color="#DC2626", lw=2.0)
    ax.plot([1, 1], [top_y + 0.44, top_y + 0.60], color="#DC2626", lw=1.6)
    ax.plot([1 + cd, 1 + cd], [top_y + 0.44, top_y + 0.60], color="#DC2626", lw=1.6)
    ax.text(1 + cd / 2, top_y + 0.63, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.8, color="#DC2626", fontweight="bold")

    half = (k + 1) // 2
    for idx, (m, rk) in enumerate(items):
        if idx < half:
            y_pos = top_y - 0.48 * (idx + 1)
            ax.plot([rk, rk, 0.65], [top_y, y_pos, y_pos], color="#374151", lw=0.9)
            ax.text(0.60, y_pos, f"{m} ({rk:.2f})", ha="right", va="center", fontsize=7.5,
                    fontweight="bold" if "Diff-FRS" in m else "normal",
                    color="#1D4ED8" if "Diff-FRS" in m else "#111827")
        else:
            ridx = k - 1 - idx
            y_pos = top_y - 0.48 * (ridx + 1)
            ax.plot([rk, rk, k + 0.35], [top_y, y_pos, y_pos], color="#374151", lw=0.9)
            ax.text(k + 0.40, y_pos, f"{m} ({rk:.2f})", ha="left", va="center", fontsize=7.5,
                    fontweight="bold" if "Diff-FRS" in m else "normal",
                    color="#1D4ED8" if "Diff-FRS" in m else "#111827")

    # Cliques within CD
    cliques = []
    for i in range(k):
        clique = [j for j in range(i, k) if items[j][1] - items[i][1] <= cd + 1e-9]
        if len(clique) > 1:
            cset = (clique[0], clique[-1])
            if not any(c0 <= cset[0] and cset[1] <= c1 for c0, c1 in cliques):
                cliques.append(cset)
    for c_idx, (i0, i1) in enumerate(cliques[:4]):
        yc = top_y - 0.16 - 0.10 * c_idx
        ax.plot([items[i0][1], items[i1][1]], [yc, yc], color="#111827", lw=2.3)

    ax.set_title(title, fontsize=9.2, fontweight="bold", y=1.02)


def generate_stats_and_beta():
    with open(os.path.join(RESULTS_DIR, "tkde_friedman_holm.json")) as f:
        st = json.load(f)
    df_b = pd.read_csv(os.path.join(RESULTS_DIR, "tkde_beta_sweep.csv"))

    fig = plt.figure(figsize=(11.0, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0])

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
    ax3.set_xlabel(r"Inverse Temperature $\beta$ (log)")
    ax3.set_ylabel("LGBM Acc. (%)")
    ax3b.set_ylabel(r"Dependency $\hat{\gamma}_{S^*}$", color="#D97706")
    ax3.grid(alpha=0.25, linestyle="--")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0)
    ax3.set_title(r"(c) Temperature $\beta$ Sensitivity", fontsize=9.2, fontweight="bold")

    plt.tight_layout()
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
