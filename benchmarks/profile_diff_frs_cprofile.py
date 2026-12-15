"""
Dedicated runtime profiler script for Diff-FRS-Joint and Diff-FRS-Alone.
Usage:
  .venv\\Scripts\\python.exe -m cProfile -s cumtime benchmarks\\profile_diff_frs_cprofile.py
"""

import cProfile
import io
import os
import pstats
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.tkde_selectors import load_benchmark_dataset, run_diff_frs_selector


def profile_models():
    for ds in ["HAR", "20News-Sci", "20News-Multi-100k"]:
        X, y, _, _ = load_benchmark_dataset(ds)
        kc = int(y.max() + 1)
        n_sub = min(1500, X.shape[0])
        for name, lce, lam0 in [("Diff-FRS-Joint", 1.0, 0.25), ("Diff-FRS-Alone", 0.0, 0.02)]:
            pr = cProfile.Profile()
            pr.enable()
            res = run_diff_frs_selector(
                X[:n_sub], y[:n_sub], kc,
                lambda_ce=lce, lambda_fr=1.0, lambda_0=lam0,
                num_epochs=6, batch_size=128, seed=42,
            )
            pr.disable()
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats("cumtime").print_stats(12)
            print(f"=== cProfile: {ds} | {name} (fit={res['time_s']:.3f}s) ===")
            print(buf.getvalue())


if __name__ == "__main__":
    profile_models()
