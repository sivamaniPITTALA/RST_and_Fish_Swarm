"""
Saves trained Diff-FRS-Landmark model weights, preprocessing statistics,
orthogonality drift diagnostics, and baseline reference snapshots under saved_models/.
"""

import json
import os
import shutil
import sys
import numpy as np
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import fit_diff_frs_fold, select_regime_metric
from benchmarks.tkde_selectors import load_benchmark_dataset

SAVE_DIR = os.path.join(_ROOT, "saved_models")
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(SAVE_DIR, exist_ok=True)


def save_reference_models():
    configs = [
        ("Madelon-UCI", dict(lambda_ce=0.0, lambda_0=0.02, beta=10.0, eta_stab=0.5, kp=10, num_epochs=25, batch_size=128)),
        ("HAR",         dict(lambda_ce=0.10, lambda_0=0.05, beta=10.0, eta_stab=0.5, kp=5, num_epochs=25, batch_size=128)),
        ("Gisette",     dict(lambda_ce=0.10, lambda_0=0.05, beta=10.0, eta_stab=0.0, kp=10, num_epochs=25, batch_size=128)),
        ("Arcene",      dict(lambda_ce=0.10, lambda_0=0.05, beta=10.0, eta_stab=0.0, kp=10, num_epochs=25, batch_size=64)),
    ]
    manifest = {}
    for ds, cfg in configs:
        X, y, sp, tag = load_benchmark_dataset(ds)
        Kc = int(y.max() + 1)
        sim_mode = select_regime_metric(X)
        res = fit_diff_frs_fold(
            X, y,
            lambda_ce=cfg["lambda_ce"], lambda_fr=1.0, lambda_0=cfg["lambda_0"],
            beta=cfg["beta"], eta_stab=cfg["eta_stab"], kp_per_class=cfg["kp"],
            similarity_mode=sim_mode, freeze_V=True, group_dedup=True,
            num_epochs=cfg["num_epochs"], batch_size=cfg["batch_size"], seed=42,
        )
        m = res["model"]
        ckpt_path = os.path.join(SAVE_DIR, f"{ds.lower().replace('-', '_')}_diff_frs.pt")
        payload = {
            "dataset": ds,
            "regime": tag,
            "num_classes": Kc,
            "dim": int(X.shape[1]),
            "similarity_mode": sim_mode,
            "state_dict": m.state_dict(),
            "mu_train": res["mu_t"].cpu(),
            "std_train": res["std_t"].cpu(),
            "top20_indices": res["ranks"][:20],
            "natural_selected": res["selected"],
            "ortho_drift": float(res["ortho_drift"]),
            "time_ms": float(res["time_ms"]),
        }
        torch.save(payload, ckpt_path)
        manifest[ds] = {
            "checkpoint": os.path.relpath(ckpt_path, _ROOT).replace("\\", "/"),
            "dim": int(X.shape[1]),
            "num_classes": Kc,
            "similarity_mode": sim_mode,
            "natural_k": int(len(res["selected"])),
            "top20_indices": [int(i) for i in res["ranks"][:20]],
            "ortho_drift": float(res["ortho_drift"]),
            "time_s": round(float(res["time_ms"]) / 1000.0, 3),
        }
        print(f"  Saved model checkpoint {ds} -> {manifest[ds]['checkpoint']} (drift={manifest[ds]['ortho_drift']:.2e})")

    # Snapshot baseline/benchmark artifacts for --only-proposed caching
    base_dir = os.path.join(SAVE_DIR, "baseline_cache")
    os.makedirs(base_dir, exist_ok=True)
    for fname in [
        "tkde_dataset_descriptors.csv", "tkde_main_folds.csv", "tkde_main_summary.csv",
        "tkde_sparsity_curves.csv", "tkde_d100k_folds.csv", "tkde_d100k_summary.csv",
        "tkde_d100k_mem_profiles.json", "tkde_largen_profiles.csv", "tkde_covertype_imbalance.csv",
        "tkde_ablation.csv", "tkde_label_noise.csv", "tkde_noise_holm.json",
        "tkde_beta_sweep.csv", "tkde_friedman_holm.json", "tkde_theory_verification.json",
    ]:
        src = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(base_dir, fname))

    diag_path = os.path.join(SAVE_DIR, "model_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Saved model diagnostics & baseline cache snapshot ->", SAVE_DIR)


if __name__ == "__main__":
    save_reference_models()
