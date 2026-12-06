"""
test_benchmark_comparison.py
=============================================================================
Comparative benchmarking suite for Rough Set Theory (RST) Feature Selection:
- RFSA-RST (Su & Guo, 2017)
- RGA-RST (Wroblewski, 1995; Das et al., 2012)
- PSO-RST (Wang et al., 2007)
- ASO-RST / ACO-RST (Chen et al., 2010; Forsati et al., 2014)

Evaluated across UCI standard benchmark datasets:
1. Zoo Dataset (16 condition features)
2. SPECT Heart (22 condition features)
3. Iris Dataset (4 features, discretized/labeled)
4. Wine Dataset (13 features, discretized/labeled)
=============================================================================
"""

import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import time
import pandas as pd
import numpy as np
from typing import List, Dict, Any

from rst_core import calculate_dependency, find_core_attributes, FastRSTEvaluator
from fsa_rst import RFSA_RST
from ga_rst import RGA_RST
from pso_rst import PSO_RST
from aso_rst import ASO_RST


def load_datasets():
    """Loads benchmark datasets from UCI repository or creates offline fallbacks."""
    datasets = []
    
    # 1. Zoo Dataset
    try:
        url_zoo = "https://archive.ics.uci.edu/ml/machine-learning-databases/zoo/zoo.data"
        zoo_cols = ['name', 'hair', 'feathers', 'eggs', 'milk', 'airborne', 'aquatic', 'predator',
                    'toothed', 'backbone', 'breathes', 'venomous', 'fins', 'legs', 'tail', 'domestic', 'catsize', 'type']
        df_zoo = pd.read_csv(url_zoo, names=zoo_cols)
        datasets.append(("Zoo", df_zoo, zoo_cols[1:-1], 'type'))
    except Exception as e:
        print(f"Note: could not pull online Zoo: {e}")

    # 2. SPECT Heart Dataset
    try:
        url_spect = "https://archive.ics.uci.edu/ml/machine-learning-databases/spect/SPECT.train"
        spect_cols = ['DIAGNOSIS'] + [f'F{i}' for i in range(1, 23)]
        df_spect = pd.read_csv(url_spect, names=spect_cols)
        datasets.append(("SPECT Heart", df_spect, spect_cols[1:], 'DIAGNOSIS'))
    except Exception as e:
        print(f"Note: could not pull online SPECT Heart: {e}")

    # 3. Iris (discretized for classical equivalence classes)
    try:
        url_iris = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
        df_iris = pd.read_csv(url_iris, names=['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid', 'species'])
        for col in ['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid']:
            df_iris[col] = pd.qcut(df_iris[col], q=4, labels=False, duplicates='drop')
        datasets.append(("Iris (Discretized)", df_iris, ['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid'], 'species'))
    except Exception as e:
        print(f"Note: could not pull online Iris: {e}")

    # 4. Wine (discretized)
    try:
        url_wine = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
        wine_cols = ['class', 'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium',
                     'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins',
                     'color_intensity', 'hue', 'od280_od315_of_diluted_wines', 'proline']
        df_wine = pd.read_csv(url_wine, names=wine_cols)
        for col in wine_cols[1:]:
            df_wine[col] = pd.qcut(df_wine[col], q=3, labels=False, duplicates='drop')
        datasets.append(("Wine (Discretized)", df_wine, wine_cols[1:], 'class'))
    except Exception as e:
        print(f"Note: could not pull online Wine: {e}")

    return datasets


def run_benchmark():
    datasets = load_datasets()
    if not datasets:
        print("No datasets loaded, aborting.")
        return

    algorithms = [
        ("RFSA-RST (Su & Guo 2017)", lambda df, c, d: RFSA_RST(df, c, d, pop_size=15, max_iter=20).run()),
        ("RGA-RST (Das et al. 2012)", lambda df, c, d: RGA_RST(df, c, d, pop_size=20, max_iter=25).run()),
        ("PSO-RST (Wang et al. 2007)", lambda df, c, d: PSO_RST(df, c, d, num_particles=25, max_iter=35).run()),
        ("ASO-RST (Chen et al. 2010)", lambda df, c, d: ASO_RST(df, c, d, num_ants=20, max_iter=25).run())
    ]

    print("=" * 80)
    print("ROUGH SET THEORY METAHEURISTIC FEATURE SELECTION COMPARISON")
    print("=" * 80)

    all_results = []

    for ds_name, df, cond_attrs, dec_attr in datasets:
        evaluator = FastRSTEvaluator(df, cond_attrs, dec_attr)
        gamma_c = evaluator.gamma_c
        core = find_core_attributes(df, cond_attrs, dec_attr, gamma_c, evaluator)
        
        print(f"\n>>> Dataset: {ds_name}")
        print(f"    Objects: {len(df)} | Condition Features: {len(cond_attrs)} | Target gamma_C: {gamma_c:.4f}")
        print(f"    Core Features ({len(core)}): {core}")
        print("-" * 80)
        print(f"{'Algorithm':<28} | {'Reduct Size':<11} | {'Dependency':<10} | {'Time (s)':<9} | {'Reduct Features'}")
        print("-" * 80)

        for alg_name, alg_runner in algorithms:
            t0 = time.time()
            res = alg_runner(df, cond_attrs, dec_attr)
            elapsed = time.time() - t0

            reduct = res['reduct']
            card = res['cardinality']
            dep = res['dependency']

            all_results.append({
                'dataset': ds_name,
                'algorithm': alg_name,
                'reduct_size': card,
                'dependency': dep,
                'time_sec': elapsed,
                'reduct': reduct
            })

            reduct_str = str(reduct)
            if len(reduct_str) > 35:
                reduct_str = reduct_str[:32] + "..."

            print(f"{alg_name:<28} | {card:<11} | {dep:<10.4f} | {elapsed:<9.3f} | {reduct_str}")

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
