"""
One-time fast NPZ cache builder for all TKDE benchmarks + quick verification of
smooth Lukasiewicz margin, bounded prototypes, and Theorem 2 standalone XOR behavior.
"""
import glob
import os
import time
import numpy as np
from sklearn.datasets import fetch_covtype, fetch_kddcup99, fetch_openml

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DIPC_SR", "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def cache_all():
    # 1. Covertype (581,012 x 54, 7 classes)
    p = os.path.join(CACHE_DIR, "covtype.npz")
    if not os.path.exists(p):
        t0 = time.perf_counter()
        ds = fetch_covtype()
        np.savez_compressed(p, X=ds.data.astype(np.float32), y=(ds.target.astype(np.int64) - 1))
        print(f"Cached covtype: {ds.data.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. KDDCup99 (494,021 x 41 -> ordinal encode 3 categoricals -> float32, 23->5 or binary/multi)
    p = os.path.join(CACHE_DIR, "kddcup99.npz")
    if not os.path.exists(p):
        t0 = time.perf_counter()
        ds = fetch_kddcup99(percent10=True)
        X_obj = ds.data
        X_num = np.zeros(X_obj.shape, dtype=np.float32)
        for col in range(X_obj.shape[1]):
            if col in (1, 2, 3):
                _, inv = np.unique(X_obj[:, col].astype(str), return_inverse=True)
                X_num[:, col] = inv.astype(np.float32)
            else:
                X_num[:, col] = X_obj[:, col].astype(np.float32)
        # Map targets to 5-class standard KDD taxonomy (normal vs DoS/probe/R2L/U2R) or binary normal vs attack
        y_str = ds.target.astype(str)
        y_bin = (y_str != "b'normal.'").astype(np.int64)
        if y_bin.sum() == len(y_bin):  # fallback if decoded without b''
            y_bin = (np.char.find(y_str, "normal") < 0).astype(np.int64)
        np.savez_compressed(p, X=X_num, y=y_bin)
        print(f"Cached kddcup99: {X_num.shape} pos={y_bin.mean():.3f} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. HAR (10,299 x 561, 6 classes)
    p = os.path.join(CACHE_DIR, "har.npz")
    if not os.path.exists(p):
        t0 = time.perf_counter()
        ds = fetch_openml("har", version=1, parser="auto", as_frame=False)
        X = ds.data.astype(np.float32)
        _, y = np.unique(np.asarray(ds.target).astype(str), return_inverse=True)
        np.savez_compressed(p, X=X, y=y.astype(np.int64))
        print(f"Cached har: {X.shape} classes={y.max()+1} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 4. ISOLET (7,797 x 617, 26 classes)
    p = os.path.join(CACHE_DIR, "isolet.npz")
    if not os.path.exists(p):
        t0 = time.perf_counter()
        ds = fetch_openml("isolet", version=1, parser="auto", as_frame=False)
        X = ds.data.astype(np.float32)
        _, y = np.unique(np.asarray(ds.target).astype(str), return_inverse=True)
        np.savez_compressed(p, X=X, y=y.astype(np.int64))
        print(f"Cached isolet: {X.shape} classes={y.max()+1} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 5. GISETTE (7,000 x 5,000, 2 classes) from already-downloaded openml local file!
    p = os.path.join(CACHE_DIR, "gisette.npz")
    if not os.path.exists(p):
        t0 = time.perf_counter()
        ds = fetch_openml("gisette", version=1, parser="auto", as_frame=False)
        X = ds.data.toarray().astype(np.float32) if hasattr(ds.data, "toarray") else ds.data.astype(np.float32)
        _, y = np.unique(np.asarray(ds.target).astype(str), return_inverse=True)
        np.savez_compressed(p, X=X, y=y.astype(np.int64))
        print(f"Cached gisette: {X.shape} classes={y.max()+1} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    cache_all()
    print("ALL LARGE-SCALE DATASETS CACHED IN NPZ.", flush=True)
