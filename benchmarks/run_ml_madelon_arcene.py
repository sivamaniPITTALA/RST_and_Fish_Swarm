
import os, sys
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for _p in (_ROOT, os.path.join(_ROOT, 'algorithms'), os.path.join(_ROOT, 'benchmarks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from DIPC_SR.datasets import load_madelon, load_arcene
from DIPC_SR.dipc_optimizer import DIPCSROptimizer
from benchmark_high_dimensional_rfsa_dipc import run_high_dim_rfsa_mg, HighDimRFSAMemory

warnings.filterwarnings('ignore')

def eval_cv(X, y, name, subset_name, n_feats):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scoring = ['accuracy', 'f1_macro']
    
    rf = cross_validate(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), X, y, cv=skf, scoring=scoring)
    svm = cross_validate(SVC(kernel='rbf', random_state=42), X, y, cv=skf, scoring=scoring)
    knn = cross_validate(KNeighborsClassifier(n_neighbors=5, n_jobs=-1), X, y, cv=skf, scoring=scoring)
    
    rec = {
        'Dataset': name,
        'Feature Subset': subset_name,
        'Feature Count': n_feats,
        'SVM Accuracy (%)': f"{svm['test_accuracy'].mean()*100:.2f}%",
        'SVM Macro F1 (%)': f"{svm['test_f1_macro'].mean()*100:.2f}%",
        'Random Forest Acc (%)': f"{rf['test_accuracy'].mean()*100:.2f}%",
        'RF Macro F1 (%)': f"{rf['test_f1_macro'].mean()*100:.2f}%",
        'KNN Accuracy (%)': f"{knn['test_accuracy'].mean()*100:.2f}%",
        'KNN Macro F1 (%)': f"{knn['test_f1_macro'].mean()*100:.2f}%"
    }
    print(f"| {name} | {subset_name} | {n_feats} | {rec['SVM Accuracy (%)']} | {rec['SVM Macro F1 (%)']} | {rec['Random Forest Acc (%)']} | {rec['RF Macro F1 (%)']} | {rec['KNN Accuracy (%)']} | {rec['KNN Macro F1 (%)']} |")
    return rec

results = []

# ==========================================
# 1. MADELON (2,600 x 500)
# ==========================================
print("\n>>> EVALUATING MADELON (N=2600, |C|=500)...")
madelon = np.load('DIPC_SR/data_cache/madelon.npz', allow_pickle=True)
X_m, y_m = madelon['X'], madelon['y']
fnames_m = [str(i) for i in range(500)]

# Full C
results.append(eval_cv(X_m, y_m, 'Madelon', 'Full Condition Set (C)', 500))

# DIPC-SR
ds_m = load_madelon()
opt_m = DIPCSROptimizer(ds_m, mode='dipc_sr', seed=42)
rec_m = opt_m.run()
red_m_dipc = list(rec_m.reduct)
print("Madelon DIPC-SR reduct features:", red_m_dipc)
results.append(eval_cv(X_m[:, red_m_dipc], y_m, 'Madelon', 'DIPC-SR (Advanced)', len(red_m_dipc)))

# RFSA-MG
r_m_mg, _, _ = run_high_dim_rfsa_mg(X_m, y_m, fnames_m, (), 1.0, seed=42)
red_m_mg = [int(x) for x in r_m_mg]
print("Madelon RFSA-MG reduct features:", red_m_mg)
results.append(eval_cv(X_m[:, red_m_mg], y_m, 'Madelon', 'RFSA-MG (Proposed)', len(red_m_mg)))

# ==========================================
# 2. ARCENE (200 x 10,000)
# ==========================================
print("\n>>> EVALUATING ARCENE (N=200, |C|=10,000)...")
arcene = np.load('DIPC_SR/data_cache/arcene.npz', allow_pickle=True)
X_a, y_a = arcene['X'], arcene['y']
fnames_a = [str(i) for i in range(10000)]

# Full C
results.append(eval_cv(X_a, y_a, 'Arcene', 'Full Condition Set (C)', 10000))

# DIPC-SR
ds_a = load_arcene()
opt_a = DIPCSROptimizer(ds_a, mode='dipc_sr', seed=42)
rec_a = opt_a.run()
red_a_dipc = list(rec_a.reduct)
print("Arcene DIPC-SR reduct features:", red_a_dipc)
results.append(eval_cv(X_a[:, red_a_dipc], y_a, 'Arcene', 'DIPC-SR (Advanced)', len(red_a_dipc)))

# RFSA-MG / Memory
r_a_mg, _, _ = run_high_dim_rfsa_mg(X_a, y_a, fnames_a, (), 1.0, seed=42)
red_a_mg = [int(x) for x in r_a_mg]
print("Arcene RFSA-MG reduct features:", red_a_mg)
results.append(eval_cv(X_a[:, red_a_mg], y_a, 'Arcene', 'RFSA-MG (Proposed)', len(red_a_mg)))

df = pd.DataFrame(results)
print("\n" + "="*80)
print("FINAL CROSS-VALIDATION GENERALIZATION TABLE (MADELON & ARCENE)")
print("="*80)
print(df.to_markdown(index=False))

with open("downstream_ml_madelon_arcene.csv", "w", encoding="utf-8") as f:
    df.to_csv(f, index=False)
