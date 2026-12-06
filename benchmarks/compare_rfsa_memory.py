
import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import time
import numpy as np
from fsa_rst import RFSA_RST
from fsa_memory_rst import RFSA_Memory_RST
from test_benchmark_comparison import load_datasets

datasets = load_datasets()
print("=" * 80)
print(f"{'Dataset':<20} | {'Standard RFSA':<15} | {'RFSA-Memory':<15} | {'Speedup':<10} | {'Hit Rate':<10}")
print("-" * 80)

for ds_name in ['Zoo', 'SPECT Heart', 'Wine (Discretized)']:
    ds = [d for d in datasets if d[0] == ds_name][0]
    _, df, cond, dec = ds
    
    np.random.seed(42)
    t0 = time.time()
    res1 = RFSA_RST(df, cond, dec, pop_size=15, max_iter=15).run()
    t_std = time.time() - t0
    
    np.random.seed(42)
    t0 = time.time()
    res2 = RFSA_Memory_RST(df, cond, dec, pop_size=15, max_iter=15).run()
    t_mem = time.time() - t0
    
    speedup = t_std / t_mem if t_mem > 0 else 1.0
    hit_rate = res2.get('hit_rate', 0.0)
    
    print(f"{ds_name:<20} | {t_std:<15.3f} | {t_mem:<15.3f} | {speedup:<9.2f}x | {hit_rate:<9.1f}%")

print("=" * 80)

