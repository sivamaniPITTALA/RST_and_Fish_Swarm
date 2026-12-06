"""
visualizations.py
=============================================================================
Publication-grade Matplotlib/Seaborn charts for DIPC-SR evaluation:
  1. fig1_execution_time_vs_dataset_size.png
     - Left: 6 UCI Benchmark Execution Time (Baseline vs Phase 2 vs DIPC-SR)
     - Right: Controlled Synthetic |U| Scaling Curve (Baseline vs Phase 2 vs DIPC-SR)
  2. fig2_crossover_point_curves.png
     - Left: Feature-Swap Crossover Ratio (T_inc / T_full vs rho_H = k_swap / |P|)
     - Right: Object-Perturbation Crossover Ratio (T_inc / T_full vs rho_obj = |dU| / |U|)
  3. fig3_lru_cache_hit_miss_rates.png
     - Per-iteration Cache Hit % vs Miss % curves across swarm iterations for
       Zoo, Wine, SPECT Heart, Madelon, Arcene + Resolution Breakdown Panel
  4. fig4_memory_and_operation_ablation.png
     - Left: Peak Python Heap Memory (tracemalloc MB) across all phases
     - Right: Effective Partition Ops & Row-Scan Reduction (%)
=============================================================================
"""

import os
from typing import List, Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .profiler import PhaseProfileRecord


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.fontsize": 8.5,
    })


PALETTE = {
    "baseline": "#C0392B",     # Deep Crimson
    "phase2_inc": "#E67E22",   # Warm Amber
    "dipc_sr": "#1B6CA8",      # Research Cobalt Blue
    "hit": "#16A085",          # Teal Emerald
    "miss": "#E74C3C",         # Soft Red
    "trie": "#8E44AD",         # Royal Purple
    "inc": "#2980B9",          # Blue
    "fallback": "#7F8C8D",     # Slate Gray
}


def plot_execution_time_vs_dataset_size(
    records: List[PhaseProfileRecord],
    scaling_rows: List[Dict[str, Any]],
    out_path: str,
) -> None:
    """
    Fig 1: Execution Time vs. Dataset Size (Baseline vs Phase 2 vs DIPC-SR)
    across UCI benchmarks (ordered by matrix scale |U|*|C|) & synthetic |U| sweep.
    """
    _set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8))

    # --- Panel A: UCI Benchmarks ---
    by_ds: Dict[str, Dict[str, PhaseProfileRecord]] = {}
    for rec in records:
        by_ds.setdefault(rec.dataset_name, {})[rec.mode] = rec

    ordered_names = sorted(
        by_ds.keys(),
        key=lambda n: (by_ds[n]["baseline"].n_objects * by_ds[n]["baseline"].n_features),
    )

    x = np.arange(len(ordered_names))
    w = 0.25
    modes = ["baseline", "phase2_inc", "dipc_sr"]
    labels = ["Baseline (Static U/R)", "Phase 2 (Incremental + Fallback)", "DIPC-SR (Phase 2 + Trie + LRU)"]

    # Use milliseconds with small floor (0.5 ms) so Iris Core=C 0.000s renders cleanly on log scale
    for m_idx, (mode, label) in enumerate(zip(modes, labels)):
        vals_ms = [max(0.5, by_ds[name][mode].wall_time_s * 1000.0) for name in ordered_names]
        offset = (m_idx - 1) * w
        bars = ax1.bar(
            x + offset,
            vals_ms,
            width=w,
            color=PALETTE[mode],
            edgecolor="#222222",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
        for b_idx, bar in enumerate(bars):
            rec = by_ds[ordered_names[b_idx]][mode]
            raw_s = rec.wall_time_s
            h = bar.get_height()
            txt = f"{raw_s*1000:.1f}ms" if raw_s < 0.05 else (f"{raw_s:.2f}s" if raw_s < 10 else f"{raw_s:.1f}s")
            if mode == "dipc_sr":
                base_s = by_ds[ordered_names[b_idx]]["baseline"].wall_time_s
                if base_s > 0.002 and raw_s > 0:
                    sp = base_s / raw_s
                    txt = f"{txt}\n({sp:.1f}x)"
                elif ordered_names[b_idx] == "Iris":
                    txt = f"{txt}\n(Core=C)"
            y_mult = 1.45 if (ordered_names[b_idx] == "Iris" and mode == "phase2_inc") else 1.18
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * y_mult,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.9 if ordered_names[b_idx] == "Iris" else 7.3,
                fontweight="bold" if mode == "dipc_sr" else "normal",
                color=PALETTE[mode],
            )

    xtick_lbls = [
        f"{n}\n({by_ds[n]['baseline'].n_objects}x{by_ds[n]['baseline'].n_features})"
        for n in ordered_names
    ]
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 220000.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_lbls)
    ax1.set_ylabel("Wall-Clock Execution Time (ms, log scale)")
    ax1.set_xlabel("UCI Benchmark Datasets (Ordered by Decision Table Cells |U| x |C|)")
    ax1.set_title("A. UCI Benchmark Execution Time (with DIPC-SR Speedups)")
    ax1.grid(True, axis="y", which="both", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper left")

    # --- Panel B: Controlled Universe Size |U| Scaling ---
    for mode, label, marker in [
        ("baseline", "Baseline (Static U/R)", "s"),
        ("phase2_inc", "Phase 2 (Incremental + Fallback)", "^"),
        ("dipc_sr", "DIPC-SR (Phase 2 + Trie + LRU)", "o"),
    ]:
        pts = sorted([r for r in scaling_rows if r["mode"] == mode], key=lambda r: r["n_objects"])
        if not pts:
            continue
        xs = [p["n_objects"] for p in pts]
        ys = [max(1.0, p["wall_time_s"] * 1000.0) for p in pts]
        ax2.plot(
            xs,
            ys,
            marker=marker,
            markersize=6.5,
            linewidth=2.3,
            color=PALETTE[mode],
            label=label,
            zorder=4,
        )
        if mode in ("baseline", "dipc_sr"):
            for xi, yi in zip(xs, ys):
                dy = 1.25 if mode == "baseline" else 0.72
                va = "bottom" if mode == "baseline" else "top"
                ax2.text(
                    xi,
                    yi * dy,
                    f"{yi/1000:.2f}s" if yi >= 1000 else f"{yi:.0f}ms",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                    color=PALETTE[mode],
                    fontweight="bold",
                )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    u_ticks = sorted({r["n_objects"] for r in scaling_rows})
    ax2.set_xticks(u_ticks)
    ax2.set_xticklabels([f"{u:,}" for u in u_ticks])
    ax2.set_ylim(ax2.get_ylim()[0] * 0.55, ax2.get_ylim()[1] * 2.2)
    ax2.set_xlabel("Universe Size |U| (objects, |C|=24, Core=empty, log scale)")
    ax2.set_ylabel("Swarm Execution Time (ms, log scale)")
    ax2.set_title("B. Swarm Runtime Scaling vs. Universe Size |U|")
    ax2.grid(True, which="both", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Execution Time vs. Dataset Size: Classical Static Baseline vs. DIPC-SR",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_crossover_point_curves(
    crossover_data: Dict[str, Any],
    out_path: str,
) -> None:
    """
    Fig 2: Empirical Crossover Point Curves identifying where incremental updates
    become slower than full vectorized static scans (T_inc / T_full >= 1.0).
    """
    _set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    size_colors = {500: "#2E86AB", 2000: "#8E44AD", 8000: "#E67E22", 16000: "#C0392B"}
    size_markers = {500: "o", 2000: "s", 8000: "^", 16000: "D"}

    # --- Panel A: Feature-Swap Perturbation Crossover (Phase 2 Swarm Movement) ---
    f_rows = crossover_data["feature_crossover"]["rows"]
    f_cross = {c["n_objects"]: c["crossover_rho_feature_swap"] for c in crossover_data["feature_crossover"]["crossovers"]}
    sizes_f = sorted({r["n_objects"] for r in f_rows})

    for sz in sizes_f:
        pts = sorted([r for r in f_rows if r["n_objects"] == sz], key=lambda r: r["perturbation_rate"])
        xs = [p["perturbation_rate"] * 100.0 for p in pts]
        ys = [p["swap_cost_ratio"] for p in pts]
        c_rho = f_cross.get(sz, float("nan"))
        lbl = f"|U| = {sz:,} (rho_H* = {c_rho*100:.1f}%)" if not np.isnan(c_rho) else f"|U| = {sz:,}"
        ax1.plot(
            xs,
            ys,
            marker=size_markers.get(sz, "o"),
            linewidth=2.1,
            color=size_colors.get(sz, "#333333"),
            label=lbl,
        )
        if not np.isnan(c_rho):
            ax1.scatter([c_rho * 100.0], [1.0], color=size_colors.get(sz, "#333333"), s=70, edgecolor="black", zorder=6)

    # Also plot Pure Addition Boundary Refinement mean curve across |U| to show gap
    mean_add = []
    add_rhos = sorted({r["perturbation_rate"] for r in f_rows})
    for rho in add_rhos:
        sub = [r["add_cost_ratio"] for r in f_rows if abs(r["perturbation_rate"] - rho) < 1e-6]
        mean_add.append(float(np.mean(sub)))
    ax1.plot(
        [r * 100.0 for r in add_rhos],
        mean_add,
        linestyle="--",
        linewidth=2.0,
        color="#16A085",
        label="Pure Superset Refine (0 removals, mean)",
    )

    ax1.axhline(1.0, color="#111111", linestyle="--", linewidth=1.4, label="Break-Even Threshold (T_inc = T_full)")
    ax1.axhspan(0.0, 1.0, color="#16A085", alpha=0.06)
    ax1.axhspan(1.0, 3.2, color="#C0392B", alpha=0.05)
    ax1.text(72, 0.25, "Incremental Faster Zone\n(T_inc < T_full)", fontsize=8.5, color="#0E6655", fontweight="bold", ha="center")
    ax1.text(68, 2.35, "Full-Scan Fallback Zone\n(T_inc > T_full)", fontsize=8.5, color="#922B21", fontweight="bold", ha="center")

    ax1.set_ylim(0.0, 3.0)
    ax1.set_xlim(5, 95)
    ax1.set_xlabel("Feature Swap Perturbation Rate rho_H = k_swap / |P| (%)")
    ax1.set_ylabel("Cost Ratio (T_incremental / T_full_scan)")
    ax1.set_title("A. Swarm Feature-Perturbation Crossover Curves (Two-Step Quotient)")
    ax1.legend(loc="upper left", fontsize=8.0)

    # --- Panel B: Streaming Object Perturbation Crossover ---
    o_rows = crossover_data["object_crossover"]["rows"]
    o_cross = {c["n_objects"]: c["crossover_rho_obj"] for c in crossover_data["object_crossover"]["crossovers"]}
    sizes_o = sorted({r["n_objects"] for r in o_rows})

    for sz in sizes_o:
        pts = sorted([r for r in o_rows if r["n_objects"] == sz], key=lambda r: r["perturbation_rate"])
        xs = [p["perturbation_rate"] * 100.0 for p in pts]
        ys = [min(7.5, p["cost_ratio"]) for p in pts]
        c_rho = o_cross.get(sz, float("nan"))
        lbl = f"|U| = {sz:,} (rho_obj* = {c_rho*100:.1f}%)" if not np.isnan(c_rho) else f"|U| = {sz:,}"
        ax2.plot(
            xs,
            ys,
            marker=size_markers.get(sz, "o"),
            linewidth=2.1,
            color=size_colors.get(sz, "#333333"),
            label=lbl,
        )
        if not np.isnan(c_rho):
            ax2.scatter([c_rho * 100.0], [1.0], color=size_colors.get(sz, "#333333"), s=70, edgecolor="black", zorder=6)

    ax2.axhline(1.0, color="#111111", linestyle="--", linewidth=1.4, label="Break-Even Threshold (T_inc = T_full)")
    ax2.axhspan(0.0, 1.0, color="#16A085", alpha=0.06)
    ax2.axhspan(1.0, 8.8, color="#C0392B", alpha=0.05)
    ax2.text(68, 0.38, "Hash-Bucket Update Faster\n(T_inc < T_full)", fontsize=8.3, color="#0E6655", fontweight="bold", ha="center")
    ax2.text(66, 8.05, "Vectorized Full Scan Faster (T_inc > T_full)", fontsize=8.3, color="#922B21", fontweight="bold", ha="center")

    ax2.set_ylim(0.0, 8.6)
    ax2.set_xlim(0, 95)
    ax2.set_xlabel("Object Perturbation Rate rho_obj = |Delta U| / |U| (%)")
    ax2.set_ylabel("Cost Ratio (T_incremental / T_full_scan)")
    ax2.set_title("B. Object-Perturbation Crossover Curves (Dynamic Hash Buckets)")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Phase 1 Empirical Crossover Analysis: Incremental Maintenance Efficiency Boundaries",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_lru_cache_hit_miss_rates(
    records: List[PhaseProfileRecord],
    out_path: str,
) -> None:
    """
    Fig 3: LRU Cache & Trie Hit vs Miss Rates across swarm iterations for each
    iterative benchmark dataset + overall evaluation resolution mix across all 6 datasets.
    """
    _set_style()
    dipc_recs = {r.dataset_name: r for r in records if r.mode == "dipc_sr"}
    iter_order = [n for n in ("Zoo", "Wine", "SPECT Heart", "Madelon", "Arcene") if n in dipc_recs]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    axes_flat = axes.flatten()

    for idx, ds_name in enumerate(iter_order):
        ax = axes_flat[idx]
        rec = dipc_recs[ds_name]
        trace = rec.iteration_trace
        iters = [t["iteration"] for t in trace]
        hits = [t["hit_rate_pct"] for t in trace]
        misses = [t["miss_rate_pct"] for t in trace]

        ax.plot(iters, hits, color=PALETTE["hit"], linewidth=2.2, marker="o", markersize=3.5, label="Cache Hit Rate (%)")
        ax.plot(iters, misses, color=PALETTE["miss"], linewidth=1.8, linestyle="--", marker="x", markersize=3.5, label="Cache Miss Rate (%)")
        ax.fill_between(iters, 0, hits, color=PALETTE["hit"], alpha=0.10)
        ax.fill_between(iters, hits, 100, color=PALETTE["miss"], alpha=0.06)

        # Mark cardinality transitions cleanly (limit annotations if many iterations)
        prev_m = None
        last_ann_x = -999
        for t in trace:
            m = t["cardinality_m"]
            if prev_m is not None and m != prev_m:
                ax.axvline(t["iteration"], color="#7F8C8D", linestyle=":", linewidth=1.0, alpha=0.7)
                if t["iteration"] - last_ann_x >= max(2, len(iters) // 8):
                    ax.text(t["iteration"], 101.5, f"m={m}", fontsize=7.0, color="#555555", ha="center")
                    last_ann_x = t["iteration"]
            prev_m = m

        ax.set_ylim(-3, 112)
        ax.set_title(f"{ds_name} ({rec.n_objects}x{rec.n_features}) | Mean Hit: {rec.cache_hit_rate_pct:.1f}%")
        ax.set_xlabel("Swarm Iteration")
        ax.set_ylabel("Rate (%)")
        ax.legend(loc="center right", fontsize=7.8)

    # Panel 6: Overall Evaluation Resolution Breakdown across all 6 UCI datasets
    ax6 = axes_flat[5]
    all_order = [n for n in ("Zoo", "Iris", "Wine", "SPECT Heart", "Madelon", "Arcene") if n in dipc_recs]
    y_pos = np.arange(len(all_order))
    lru_pct = []
    trie_pct = []
    inc_pct = []
    fb_pct = []
    for n in all_order:
        r = dipc_recs[n]
        tot = max(1, r.eval_requests)
        lru_pct.append((r.lru_hits + r.zero_scan_inherits) / tot * 100.0)
        trie_pct.append((r.trie_exact_hits + r.trie_mono_hits) / tot * 100.0)
        inc_pct.append((r.inc_refine_ops + r.inc_swap_ops) / tot * 100.0)
        fb_pct.append((r.fallback_full_scans + r.direct_full_scans) / tot * 100.0)

    lru_a = np.array(lru_pct)
    trie_a = np.array(trie_pct)
    inc_a = np.array(inc_pct)
    fb_a = np.array(fb_pct)

    ax6.barh(y_pos, lru_a, color=PALETTE["hit"], label="LRU Cache Hits")
    ax6.barh(y_pos, trie_a, left=lru_a, color=PALETTE["trie"], label="Trie Exact/Mono Hits")
    ax6.barh(y_pos, inc_a, left=lru_a + trie_a, color=PALETTE["inc"], label="Incremental Refine/Swap")
    ax6.barh(y_pos, fb_a, left=lru_a + trie_a + inc_a, color=PALETTE["fallback"], label="Full / Fallback Scans")

    ax6.set_yticks(y_pos)
    ax6.set_yticklabels(all_order)
    ax6.set_xlim(0, 100)
    ax6.set_ylim(-0.6, len(all_order) + 0.55)
    ax6.set_xlabel("Share of Total Fitness Requests (%)")
    ax6.set_title("All 6 Datasets: Request Resolution Mix (DIPC-SR)")
    ax6.legend(loc="upper center", ncol=2, fontsize=7.2, framealpha=0.95)

    for idx_b, n in enumerate(all_order):
        r = dipc_recs[n]
        if n == "Iris":
            ax6.text(50, idx_b, "100% Cold Core (Core = C, 1 scan)", va="center", ha="center", color="white", fontsize=7.8, fontweight="bold")
        elif lru_a[idx_b] >= 22:
            ax6.text(lru_a[idx_b] / 2.0, idx_b, f"{lru_a[idx_b]:.1f}%", va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")

    fig.suptitle(
        "Phase 3 Telemetry: Per-Iteration LRU Cache Hit/Miss Dynamics & Request Resolution Mix",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_memory_and_operation_ablation(
    records: List[PhaseProfileRecord],
    out_path: str,
) -> None:
    """
    Fig 4: Peak Heap Memory (MB) and Partition Operation / Row-Scan Reduction (%)
    comparing Baseline, Phase 2, and DIPC-SR across all 6 benchmark datasets.
    """
    _set_style()
    by_ds: Dict[str, Dict[str, PhaseProfileRecord]] = {}
    for rec in records:
        by_ds.setdefault(rec.dataset_name, {})[rec.mode] = rec

    ordered_names = [n for n in ("Zoo", "Iris", "Wine", "SPECT Heart", "Madelon", "Arcene") if n in by_ds]
    x = np.arange(len(ordered_names))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))

    # --- Panel A: Peak Python Heap Memory (tracemalloc MB) ---
    for m_idx, (mode, label) in enumerate([
        ("baseline", "Baseline (Static U/R)"),
        ("phase2_inc", "Phase 2 (Incremental + Fallback)"),
        ("dipc_sr", "DIPC-SR (Phase 2 + Trie + LRU)"),
    ]):
        heaps = [by_ds[n][mode].peak_heap_mb for n in ordered_names]
        bars = ax1.bar(x + (m_idx - 1) * w, heaps, width=w, color=PALETTE[mode], edgecolor="#222222", linewidth=0.6, label=label)
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.22, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax1.axhline(8.0, color="#16A085", linestyle="--", linewidth=1.2, label="Bounded LRU Byte Cap (8.0 MB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ordered_names)
    ax1.set_ylim(0, max(by_ds[n][m].peak_heap_mb for n in ordered_names for m in ("baseline", "phase2_inc", "dipc_sr")) * 1.2)
    ax1.set_ylabel("Peak Traced Python Heap (MB)")
    ax1.set_xlabel("Benchmark Dataset")
    ax1.set_title("A. Peak Heap Allocation & Bounded LRU Footprint")
    ax1.legend(loc="upper left", fontsize=8.0)

    # --- Panel B: Partition Scan Reduction (%) & Row-Scan Reduction (%) ---
    eval_red_pct = []
    row_red_pct = []
    for n in ordered_names:
        b_rec = by_ds[n]["baseline"]
        d_rec = by_ds[n]["dipc_sr"]
        op_red = (1.0 - d_rec.actual_partition_ops / max(1, b_rec.actual_partition_ops)) * 100.0
        eval_red_pct.append(op_red)
        row_red_pct.append(d_rec.row_scan_reduction_pct)

    w2 = 0.34
    bars1 = ax2.bar(x - w2 / 2, eval_red_pct, width=w2, color="#1B6CA8", edgecolor="#222222", linewidth=0.6, label="Partition Ops Avoided (%) [LRU+Trie]")
    bars2 = ax2.bar(x + w2 / 2, row_red_pct, width=w2, color="#16A085", edgecolor="#222222", linewidth=0.6, label="Matrix Row-Scans Saved (%) [Phase 2+3]")

    for bars in (bars1, bars2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, hv + 1.5, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ordered_names)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Computational Reduction vs. Static Baseline (%)")
    ax2.set_xlabel("Benchmark Dataset")
    ax2.set_title("B. Avoided Partition Operations & Row Scans (DIPC-SR vs. Baseline)")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Phase 5 Memory & Efficiency Audit Across All 6 Benchmark Datasets",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    records: List[PhaseProfileRecord],
    crossover_data: Dict[str, Any],
    scaling_rows: List[Dict[str, Any]],
    figures_dir: str,
) -> Dict[str, str]:
    os.makedirs(figures_dir, exist_ok=True)
    paths = {
        "fig1": os.path.join(figures_dir, "fig1_execution_time_vs_dataset_size.png"),
        "fig2": os.path.join(figures_dir, "fig2_crossover_point_curves.png"),
        "fig3": os.path.join(figures_dir, "fig3_lru_cache_hit_miss_rates.png"),
        "fig4": os.path.join(figures_dir, "fig4_memory_and_operation_ablation.png"),
    }
    plot_execution_time_vs_dataset_size(records, scaling_rows, paths["fig1"])
    plot_crossover_point_curves(crossover_data, paths["fig2"])
    plot_lru_cache_hit_miss_rates(records, paths["fig3"])
    plot_memory_and_operation_ablation(records, paths["fig4"])
    return paths
