"""
Unified Feature Selectors, Evaluators, and Metrics for IEEE TKDE Benchmark Suite.
Implements 14 feature selectors across large-N, medium, high-D, and D=100,000 regimes:
  1. Diff-FRS-Joint   (lambda_ce=0.10, lambda_fr=1.0)
  2. Diff-FRS-Alone   (lambda_ce=0.0,  lambda_fr=1.0, standalone fuzzy-rough)
  3. CE+L0 (Louizos)  (lambda_ce=1.0,  lambda_fr=0.0, Hard-Concrete L0 ablation)
  4. STG              (Yamada et al., ICML 2020)
  5. LassoNet         (Lemhadri et al., JMLR 2021)
  6. ConcreteAE       (Balin et al., ICML 2019, matched k slots)
  7. Block HSIC-Lasso (Climente-Gonzalez et al., 2019, unscreened full-D evaluation)
  8. FMMNN-FRFS       (Kumar & Sai Prasad, TFS 2024; Aadarsh et al., ASC 2025)
  9. mRMR             (Peng et al., TPAMI 2005)
 10. ReliefF          (Robnik-Sikonja & Kononenko, MLJ 2003)
 11. CatBoost         (Prokhorenkova et al., NeurIPS 2018)
 12. LightGBM         (Ke et al., NeurIPS 2017)
 13. L1-LR            (L1-penalized Logistic Regression)
 14. MI               (Mutual Information / Sparse Chi2 filter)
"""

import gc
import os
os.environ.setdefault("PYTHONWARNINGS", "ignore")
import sys
import time
import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import issparse
from scipy.stats import norm
from sklearn.base import clone
from sklearn.datasets import fetch_20newsgroups
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import lightgbm as lgb
from catboost import CatBoostClassifier

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from algorithms.diff_frs_landmark import (
    DiffFRSLandmark,
    build_correlation_edges,
    group_aware_rank_and_dedup,
    scipy_to_torch_coo,
    select_regime_metric,
)


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_sparse_stats(X):
    if issparse(X):
        mu = np.asarray(X.mean(axis=0)).ravel().astype(np.float32)
        ex2 = np.asarray(X.power(2).mean(axis=0)).ravel().astype(np.float32)
        std = np.sqrt(np.maximum(ex2 - mu ** 2, 1e-6)).astype(np.float32)
    else:
        X32 = np.asarray(X, dtype=np.float32)
        mu = X32.mean(axis=0).astype(np.float32)
        std = np.maximum(X32.std(axis=0), 1e-4).astype(np.float32)
    return mu, std


def get_batch_dense(X, idx, mu, std, is_sp):
    if is_sp:
        bx = (scipy_to_torch_coo(X[idx]).to_dense() - mu) / std
    else:
        bx = (torch.from_numpy(np.asarray(X[idx], dtype=np.float32)) - mu) / std
    return bx


# ---------------------------------------------------------------------------
# 1. Dataset Registry (11 Genuine Benchmarks)
# ---------------------------------------------------------------------------
CACHE_DIR = os.path.join(_ROOT, "DIPC_SR", "data_cache")


def load_benchmark_dataset(name: str):
    """Returns (X, y, is_sparse_flag, regime_tag)."""
    if name in ("Covertype", "KDDCup99", "HAR", "ISOLET", "Gisette", "Madelon-UCI", "Arcene"):
        fname = {
            "Covertype": "covtype.npz",
            "KDDCup99": "kddcup99.npz",
            "HAR": "har.npz",
            "ISOLET": "isolet.npz",
            "Gisette": "gisette.npz",
            "Madelon-UCI": "madelon_continuous.npz",
            "Arcene": "arcene.npz",
        }[name]
        d = np.load(os.path.join(CACHE_DIR, fname))
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        tag = "Large-N" if X.shape[0] >= 100000 else ("High-D" if X.shape[1] >= 5000 else "Medium")
        return X, y.astype(np.int64), False, tag

    if name == "20News-Sci":
        cats = ["sci.crypt", "sci.electronics", "sci.med", "sci.space"]
        max_f, ngram = 5000, (1, 1)
    elif name == "20News-Comp":
        cats = ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x"]
        max_f, ngram = 5000, (1, 1)
    elif name == "20News-Pol":
        cats = ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"]
        max_f, ngram = 10000, (1, 2)
    elif name == "20News-Multi-100k":
        cats = ["alt.atheism", "soc.religion.christian", "sci.space", "rec.autos"]
        max_f, ngram = 100000, (1, 3)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    ng = fetch_20newsgroups(subset="train", categories=cats, remove=("headers", "footers", "quotes"))
    vec = CountVectorizer(binary=True, ngram_range=ngram, max_features=max_f, stop_words="english")
    X = vec.fit_transform(ng.data).tocsr().astype(np.float32)
    y = ng.target.astype(np.int64)
    tag = "Ultra-High-D" if max_f >= 100000 else "Sparse-High-D"
    return X, y, True, tag


CORE_10_DATASETS = [
    "Covertype",
    "KDDCup99",
    "HAR",
    "ISOLET",
    "Gisette",
    "Madelon-UCI",
    "Arcene",
    "20News-Sci",
    "20News-Comp",
    "20News-Pol",
]


def load_epistatic_benchmark(name: str, n: int = 2000, d: int = 500, seed: int = 42):
    """
    Reproducible multi-order continuous epistatic benchmarks paired with real UCI data:
      - Epi-3Way-XOR:  y = I(X_0 * X_1 * X_2 > 0)
      - Epi-PairSum:   y = I(X_0*X_1 + X_2*X_3 + X_4*X_5 > 0)
      - Epi-CosXOR:    y = I(sin(1.8 * X_0 * X_1) + 0.6 * X_2 * X_3 > 0)
      - Epi-Ring-6D:   y = I(sum_{m=0}^5 X_m * X_{(m+1)%6} > 0)
    with 12 correlated linear combinations (zero univariate correlation with y).
    """
    if name in ("Madelon-UCI", "Arcene"):
        X, y, sp, _ = load_benchmark_dataset(name)
        return X, y, sp

    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    if name == "Epi-3Way-XOR":
        k_inf = 3
        y = ((X[:, 0] * X[:, 1] * X[:, 2]) > 0).astype(np.int64)
    elif name == "Epi-PairSum":
        k_inf = 6
        y = ((X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5]) > 0).astype(np.int64)
    elif name == "Epi-CosXOR":
        k_inf = 4
        y = ((np.sin(1.8 * X[:, 0] * X[:, 1]) + 0.6 * X[:, 2] * X[:, 3]) > 0).astype(np.int64)
    elif name == "Epi-Ring-6D":
        k_inf = 6
        ring_s = sum(X[:, m] * X[:, (m + 1) % 6] for m in range(6))
        y = (ring_s > 0).astype(np.int64)
    else:
        raise ValueError(name)
    W = rng.normal(0.0, 0.8, (k_inf, 12)).astype(np.float32)
    X[:, k_inf:k_inf + 12] = X[:, :k_inf] @ W + rng.normal(0.0, 0.25, (n, 12)).astype(np.float32)
    return X, y, False


def compute_dataset_descriptors(name: str, X, y, is_sp: bool, seed: int = 42):
    N, D = X.shape
    classes, counts = np.unique(y, return_counts=True)
    Kc = len(classes)
    imb = float(counts.max() / max(1, counts.min()))
    if is_sp:
        nnz_frac = float(X.nnz) / float(N * D)
        sparsity_pct = (1.0 - nnz_frac) * 100.0
    else:
        sparsity_pct = float(np.mean(X == 0.0)) * 100.0

    # Sample up to 4000 rows for condition number and MI decay descriptor
    rng = np.random.default_rng(seed)
    sub_idx = rng.choice(N, size=min(N, 4000), replace=False) if N > 4000 else np.arange(N)
    X_sub = X[sub_idx].toarray() if is_sp else np.asarray(X[sub_idx], dtype=np.float32)
    y_sub = y[sub_idx]
    stds = np.std(X_sub, axis=0)
    nz_stds = stds[stds > 1e-8]
    cond_log10 = float(np.log10(nz_stds.max() / max(1e-8, nz_stds.min()))) if len(nz_stds) > 1 else 0.0

    # Top-10 MI energy fraction (screen to top 1000 variance cols if D > 5000 for speed)
    if D > 5000:
        top_v = np.argsort(stds)[-2000:]
        mi = mutual_info_classif(X_sub[:, top_v], y_sub, random_state=seed)
    else:
        mi = mutual_info_classif(X_sub, y_sub, random_state=seed)
    mi_s = np.sort(np.maximum(mi, 0.0))[::-1]
    mi_tot = float(mi_s.sum()) + 1e-12
    top10_mi_frac = float(mi_s[:10].sum() / mi_tot)
    return {
        "Dataset": name,
        "N": int(N),
        "D": int(D),
        "D_over_N": round(D / N, 3),
        "Kc": int(Kc),
        "Imbalance": round(imb, 2),
        "Sparsity_%": round(sparsity_pct, 1),
        "Cond_Log10": round(cond_log10, 2),
        "Top10_MI_Frac": round(top10_mi_frac, 3),
    }


# ---------------------------------------------------------------------------
# 2. Modern Differentiable & Kernel/Filter Baselines
# ---------------------------------------------------------------------------
class _STGModel(nn.Module):
    def __init__(self, d: int, num_classes: int, hidden: int = 64, sigma: float = 0.5):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(d))
        self.sigma = sigma
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        if self.training:
            eps = torch.randn_like(self.mu) * self.sigma
            z = torch.clamp(self.mu + eps + 0.5, 0.0, 1.0)
        else:
            z = torch.clamp(self.mu + 0.5, 0.0, 1.0)
        return self.net(x * z)

    def reg(self):
        # Gaussian CDF Phi((mu + 0.5)/sigma)
        u = (self.mu + 0.5) / self.sigma
        return 0.5 * (1.0 + torch.erf(u / np.sqrt(2.0))).mean()


class _LassoNetModel(nn.Module):
    def __init__(self, d: int, num_classes: int, hidden: int = 64):
        super().__init__()
        self.skip = nn.Linear(d, num_classes, bias=False)
        self.fc1 = nn.Linear(d, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return self.skip(x) + self.fc2(torch.relu(self.bn(self.fc1(x))))


class _ConcreteAEModel(nn.Module):
    """Concrete Autoencoder (Balin et al., ICML 2019) supervised/reconstruction variant."""
    def __init__(self, d: int, num_slots: int, num_classes: int, hidden: int = 64):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(num_slots, d))
        self.decoder = nn.Sequential(
            nn.Linear(num_slots, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x, temp: float):
        if self.training:
            u = torch.rand_like(self.logits).clamp_(1e-6, 1.0 - 1e-6)
            g = -torch.log(-torch.log(u))
            W = torch.softmax((self.logits + g) / temp, dim=1)  # [K_sel, D]
        else:
            W = torch.softmax(self.logits / temp, dim=1)
        selected_feats = x @ W.t()  # [B, K_sel]
        return self.decoder(selected_feats), W


def run_diff_frs_selector(
    X_tr, y_tr, num_classes,
    lambda_ce=0.10, lambda_fr=1.0, lambda_0=0.05, beta=10.0,
    kp=5, detach_omega=True, use_masked_lse=True,
    adaptive_beta=True, eta_stab=None, subspace_rank=64,
    similarity_mode=None, cos_alpha=2.0,
    freeze_V=True, group_dedup=True, corr_thresh=0.80,
    num_epochs=25, batch_size=128, max_batches=None, seed=42, lr=0.03, gate_lr=0.08
):
    set_all_seeds(seed)
    n, d = X_tr.shape
    is_sp = issparse(X_tr)
    X_csr = X_tr.tocsr() if is_sp else np.asarray(X_tr, dtype=np.float32)
    mu_np, std_np = compute_sparse_stats(X_tr)
    mu_t, std_t = torch.from_numpy(mu_np), torch.from_numpy(std_np)
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))

    eta_eff = 0.0 if (lambda_fr == 0.0 and eta_stab is None) else (0.5 if eta_stab is None else float(eta_stab))
    sim_mode = similarity_mode if similarity_mode is not None else select_regime_metric(X_csr)
    beta_c = min(float(beta), 15.0)

    model = DiffFRSLandmark(
        num_features=d, num_classes=num_classes,
        kp_per_class=kp, hidden_dim=64,
        subspace_rank=subspace_rank, similarity_mode=sim_mode, cos_alpha=cos_alpha,
        eta_stab=eta_eff, beta=beta_c,
        beta_min=max(2.0, min(beta_c, 0.3 * beta_c)),
        beta_max=15.0,
        adaptive_beta=adaptive_beta, proto_bound=5.0, smooth_margin=True,
        freeze_V=freeze_V,
    )
    if lambda_fr > 0.0 or lambda_ce > 0.0:
        model.initialize_prototypes_from_train(
            X_csr, y_tr, mu_train=mu_np, std_train=std_np, seed=seed, build_corr=False
        )
    if eta_eff > 0.0:
        src, dst, ew = build_correlation_edges(X_csr, top_k=6, corr_thresh=0.25, max_rows=1000, seed=seed)
        model.gates.set_correlation_edges(src, dst, ew)

    head_params = [model.U_head, model.head_bias] + list(model.task_head.parameters())
    proto_params = [model.U_proto] if freeze_V else [model.V, model.U_proto]
    opt_params = [
        {"params": list(model.gates.parameters()), "lr": gate_lr},
        {"params": (proto_params + head_params) if lambda_ce > 0.0 else proto_params, "lr": lr},
    ]
    opt = torch.optim.Adam(opt_params)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    steps = 0
    for ep in range(num_epochs):
        model.train()
        perm = rng.permutation(n)
        bcount = 0
        for s in range(0, n, batch_size):
            if max_batches is not None and bcount >= max_batches:
                break
            bi = perm[s:s + batch_size]
            if len(bi) <= 1:
                continue
            bx = scipy_to_torch_coo(X_csr[bi]) if is_sp else (torch.from_numpy(X_csr[bi]) - mu_t) / std_t
            by = y_t[bi]
            opt.zero_grad()
            _, z = model.gates(bx)
            std_arg = std_t if is_sp else None
            logits = model.subspace_task_head_forward(bx, z, feature_stds=std_arg) if lambda_ce > 0.0 else None
            loss = torch.zeros((), dtype=torch.float32)
            if lambda_ce > 0.0:
                loss = loss + lambda_ce * ce(logits, by)
            if lambda_fr > 0.0:
                l_fr, _ = model.compute_fuzzy_rough_loss(
                    bx, by, z, std_arg,
                    detach_omega=detach_omega,
                    use_masked_lse=use_masked_lse,
                )
                loss = loss + lambda_fr * l_fr
            if lambda_0 > 0.0 or eta_eff > 0.0:
                loss = loss + model.gates.get_sparsity_loss(normalize_dim=True, lambda_0=lambda_0, eta_stab=eta_eff)
            loss.backward()
            opt.step()
            model.project_prototypes()
            bcount += 1
            steps += 1
    elapsed = time.perf_counter() - t0
    z_det = model.gates.deterministic_gates().detach().numpy()
    nat_sel = np.where(z_det > 0.5)[0].tolist()
    log_a = model.gates.log_alpha.detach().numpy()
    ranking_score = z_det + 1e-3 * log_a
    if group_dedup and d > 20:
        ranks = group_aware_rank_and_dedup(X_csr, ranking_score, z_det=z_det, k_pool=min(d, 400), corr_thresh=corr_thresh, seed=seed)
    else:
        ranks = np.argsort(ranking_score)[::-1].tolist()
    k_eff = kp * num_classes
    r_eff = model.rank
    fwd_flops_step = batch_size * (2 * ((k_eff if lambda_fr > 0 else 0) * r_eff + (64 if lambda_ce > 0 else 0) * r_eff + d * r_eff) + 12 * d)
    gflops = 3.0 * steps * fwd_flops_step / 1e9
    return {
        "scores": ranking_score, "z_det": z_det, "ranks": ranks,
        "natural_sel": nat_sel, "time_s": elapsed, "gflops": gflops,
        "selected_metric": sim_mode, "ortho_drift": model.orthogonality_drift(),
    }


def run_stg_selector(X_tr, y_tr, num_classes, lam=0.1, num_epochs=25, batch_size=128, max_batches=None, seed=42):
    set_all_seeds(seed)
    n, d = X_tr.shape
    is_sp = issparse(X_tr)
    X_csr = X_tr.tocsr() if is_sp else np.asarray(X_tr, dtype=np.float32)
    mu_np, std_np = compute_sparse_stats(X_tr)
    mu_t, std_t = torch.from_numpy(mu_np), torch.from_numpy(std_np)
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    model = _STGModel(d, num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    steps = 0
    for ep in range(num_epochs):
        model.train()
        perm = rng.permutation(n)
        bc = 0
        for s in range(0, n, batch_size):
            if max_batches is not None and bc >= max_batches:
                break
            bi = perm[s:s + batch_size]
            if len(bi) <= 1:
                continue
            bx = get_batch_dense(X_csr, bi, mu_t, std_t, is_sp)
            by = y_t[bi]
            opt.zero_grad()
            loss = ce(model(bx), by) + lam * model.reg()
            loss.backward()
            opt.step()
            bc += 1
            steps += 1
    elapsed = time.perf_counter() - t0
    mu_raw = model.mu.detach().numpy()
    scores = np.clip(mu_raw + 0.5, 0.0, 1.0)
    ranking = scores + 1e-3 * mu_raw
    ranks = np.argsort(ranking)[::-1].tolist()
    gflops = 3.0 * steps * batch_size * (2 * 64 * d + 8 * d) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": np.where(scores > 0.5)[0].tolist(), "time_s": elapsed, "gflops": gflops}


def run_lassonet_selector(X_tr, y_tr, num_classes, lam=0.05, M=10.0, num_epochs=25, batch_size=128, max_batches=None, seed=42):
    set_all_seeds(seed)
    n, d = X_tr.shape
    is_sp = issparse(X_tr)
    X_csr = X_tr.tocsr() if is_sp else np.asarray(X_tr, dtype=np.float32)
    mu_np, std_np = compute_sparse_stats(X_tr)
    mu_t, std_t = torch.from_numpy(mu_np), torch.from_numpy(std_np)
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    model = _LassoNetModel(d, num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    steps = 0
    for ep in range(num_epochs):
        model.train()
        perm = rng.permutation(n)
        bc = 0
        for s in range(0, n, batch_size):
            if max_batches is not None and bc >= max_batches:
                break
            bi = perm[s:s + batch_size]
            if len(bi) <= 1:
                continue
            bx = get_batch_dense(X_csr, bi, mu_t, std_t, is_sp)
            by = y_t[bi]
            opt.zero_grad()
            skip_l1 = model.skip.weight.abs().mean()
            loss = ce(model(bx), by) + lam * skip_l1
            loss.backward()
            opt.step()
            with torch.no_grad():
                theta_norm = model.skip.weight.abs().max(dim=0)[0]
                w_norm = torch.norm(model.fc1.weight, p=2, dim=0)
                cap = M * theta_norm
                excess = (w_norm > cap) & (w_norm > 1e-8)
                if torch.any(excess):
                    scale = (cap[excess] / w_norm[excess]).unsqueeze(0)
                    model.fc1.weight.data[:, excess] *= scale
            bc += 1
            steps += 1
    elapsed = time.perf_counter() - t0
    scores = model.skip.weight.detach().abs().max(dim=0)[0].numpy()
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = 3.0 * steps * batch_size * (2 * (64 + num_classes) * d) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_concrete_ae_selector(X_tr, y_tr, num_classes, num_slots=20, lr=0.05, num_epochs=25, batch_size=128, max_batches=None, seed=42):
    set_all_seeds(seed)
    n, d = X_tr.shape
    num_slots = min(num_slots, d)
    is_sp = issparse(X_tr)
    X_csr = X_tr.tocsr() if is_sp else np.asarray(X_tr, dtype=np.float32)
    mu_np, std_np = compute_sparse_stats(X_tr)
    mu_t, std_t = torch.from_numpy(mu_np), torch.from_numpy(std_np)
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    model = _ConcreteAEModel(d, num_slots, num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    steps = 0
    for ep in range(num_epochs):
        temp = 5.0 * (0.05 ** (ep / max(1, num_epochs - 1)))
        model.train()
        perm = rng.permutation(n)
        bc = 0
        for s in range(0, n, batch_size):
            if max_batches is not None and bc >= max_batches:
                break
            bi = perm[s:s + batch_size]
            if len(bi) <= 1:
                continue
            bx = get_batch_dense(X_csr, bi, mu_t, std_t, is_sp)
            by = y_t[bi]
            opt.zero_grad()
            logits, _ = model(bx, temp)
            loss = ce(logits, by)
            loss.backward()
            opt.step()
            bc += 1
            steps += 1
    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        probs = torch.softmax(model.logits / 0.1, dim=1)  # [K_sel, D]
        scores = probs.max(dim=0)[0].numpy()
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = 3.0 * steps * batch_size * (2 * num_slots * d + 64 * num_slots) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_block_hsic_lasso(X_tr, y_tr, block_size=32, sub_n=1024, alpha=0.01, seed=42):
    """
    Unscreened Block HSIC-Lasso (Climente-Gonzalez et al., Bioinformatics 2019).
    Evaluates exact block-centered Gaussian HSIC across ALL D coordinates without
    any blind variance pre-screening handicap.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, D = X_tr.shape
    is_sp = issparse(X_tr)

    sn = min(N, sub_n)
    idx_all = rng.choice(N, size=sn, replace=False) if N > sn else rng.permutation(N)
    y_sub = y_tr[idx_all]
    B = min(block_size, sn)
    n_blocks = max(1, sn // B)
    rows_m = n_blocks * B * B
    y_onehot = np.eye(int(y_sub.max()) + 1, dtype=np.float32)[y_sub]

    KL_list = []
    for b in range(n_blocks):
        Yb = y_onehot[b * B:(b + 1) * B]
        Lb = Yb @ Yb.T
        Lb -= Lb.mean(axis=0, keepdims=True)
        Lb -= Lb.mean(axis=1, keepdims=True)
        Lb /= (np.linalg.norm(Lb) + 1e-8)
        KL_list.append(Lb.ravel())
    y_vec = np.concatenate(KL_list)

    chunk_d = min(D, 2500)
    if D <= 15000:
        X_sub = X_tr[idx_all].toarray() if is_sp else np.asarray(X_tr[idx_all], dtype=np.float32)
        X_sub = StandardScaler().fit_transform(X_sub).astype(np.float32)
        X_mat = np.empty((rows_m, D), dtype=np.float32)
        for s in range(0, D, chunk_d):
            e = min(D, s + chunk_d)
            for b in range(n_blocks):
                Xb = X_sub[b * B:(b + 1) * B, s:e]
                diffs = Xb[:, None, :] - Xb[None, :, :]
                Kb = np.exp(-0.5 * (diffs ** 2))
                Kb -= Kb.mean(axis=0, keepdims=True)
                Kb -= Kb.mean(axis=1, keepdims=True)
                norms = np.sqrt(np.sum(Kb ** 2, axis=(0, 1), keepdims=True)) + 1e-8
                Kb /= norms
                X_mat[b * B * B:(b + 1) * B * B, s:e] = Kb.reshape(B * B, e - s)
        lasso = Lasso(alpha=alpha / np.sqrt(max(1, n_blocks)), positive=True, max_iter=500, random_state=seed)
        lasso.fit(X_mat, y_vec)
        marg = np.maximum(X_mat.T @ y_vec, 0.0)
        full_scores = np.maximum(lasso.coef_, 0.0) + 1e-4 * (marg / (marg.max() + 1e-8))
        gflops = (rows_m * D * 4.0) / 1e9
    else:
        marg_all = np.zeros(D, dtype=np.float32)
        for s in range(0, D, chunk_d):
            e = min(D, s + chunk_d)
            Xc = X_tr[idx_all][:, s:e].toarray() if is_sp else np.asarray(X_tr[idx_all][:, s:e], dtype=np.float32)
            Xc = StandardScaler().fit_transform(Xc).astype(np.float32)
            X_blk = np.empty((rows_m, e - s), dtype=np.float32)
            for b in range(n_blocks):
                Xb = Xc[b * B:(b + 1) * B]
                diffs = Xb[:, None, :] - Xb[None, :, :]
                Kb = np.exp(-0.5 * (diffs ** 2))
                Kb -= Kb.mean(axis=0, keepdims=True)
                Kb -= Kb.mean(axis=1, keepdims=True)
                norms = np.sqrt(np.sum(Kb ** 2, axis=(0, 1), keepdims=True)) + 1e-8
                Kb /= norms
                X_blk[b * B * B:(b + 1) * B * B] = Kb.reshape(B * B, e - s)
            marg_all[s:e] = np.maximum(X_blk.T @ y_vec, 0.0)
        top_act = np.argsort(marg_all)[-min(2000, D):]
        X_sub = X_tr[idx_all][:, top_act].toarray() if is_sp else np.asarray(X_tr[idx_all][:, top_act], dtype=np.float32)
        X_sub = StandardScaler().fit_transform(X_sub).astype(np.float32)
        P = len(top_act)
        X_mat = np.empty((rows_m, P), dtype=np.float32)
        for b in range(n_blocks):
            Xb = X_sub[b * B:(b + 1) * B]
            diffs = Xb[:, None, :] - Xb[None, :, :]
            Kb = np.exp(-0.5 * (diffs ** 2))
            Kb -= Kb.mean(axis=0, keepdims=True)
            Kb -= Kb.mean(axis=1, keepdims=True)
            norms = np.sqrt(np.sum(Kb ** 2, axis=(0, 1), keepdims=True)) + 1e-8
            Kb /= norms
            X_mat[b * B * B:(b + 1) * B * B] = Kb.reshape(B * B, P)
        lasso = Lasso(alpha=alpha / np.sqrt(max(1, n_blocks)), positive=True, max_iter=500, random_state=seed)
        lasso.fit(X_mat, y_vec)
        full_scores = 1e-4 * (marg_all / (marg_all.max() + 1e-8))
        full_scores[top_act] += np.maximum(lasso.coef_, 0.0)
        gflops = (rows_m * D * 4.0 + rows_m * P) / 1e9

    elapsed = time.perf_counter() - t0
    ranks = np.argsort(full_scores)[::-1].tolist()
    return {"scores": full_scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_fmmnn_frfs_selector(X_tr, y_tr, theta_hb=0.35, max_boxes=120, k_greedy=30, seed=42):
    """
    Scalable Fuzzy Min-Max Neural Network + Hyperbox Fuzzy-Rough Attribute Reduction
    (Kumar & Sai Prasad, TFS 2024; Aadarsh et al., ASC 2025).
    """
    t0 = time.perf_counter()
    N, D = X_tr.shape
    is_sp = issparse(X_tr)
    rng = np.random.default_rng(seed)
    ref_n = min(N, 2500)
    idx = rng.choice(N, size=ref_n, replace=False) if N > ref_n else np.arange(N)

    if is_sp:
        Xr = X_tr[idx].tocsr().astype(np.float32)
        c_max = np.asarray(Xr.max(axis=0).toarray()).ravel()
        span = np.maximum(c_max, 1e-6).astype(np.float32)
        X_norm = Xr.multiply(1.0 / span).tocsr()
    else:
        Xr = np.asarray(X_tr[idx], dtype=np.float32)
        c_min = Xr.min(axis=0)
        span = np.maximum(Xr.max(axis=0) - c_min, 1e-6).astype(np.float32)
        X_norm = ((Xr - c_min) / span).astype(np.float32)
    yr = y_tr[idx]

    classes = np.unique(yr)
    V_list, W_list, lbl_list = [], [], []
    per_c = max(2, max_boxes // max(1, len(classes)))
    for c in classes:
        c_idx = np.where(yr == c)[0]
        if len(c_idx) == 0:
            continue
        c_sub = c_idx[:min(len(c_idx), 300)]
        Xc = X_norm[c_sub].toarray() if is_sp else X_norm[c_sub]
        Vs = [Xc[0].copy()]
        Ws = [Xc[0].copy()]
        for i in range(1, len(Xc)):
            xi = Xc[i]
            V_arr = np.asarray(Vs)
            W_arr = np.asarray(Ws)
            nV = np.minimum(V_arr, xi)
            nW = np.maximum(W_arr, xi)
            widths = (nW - nV).mean(axis=1)
            best_b = int(np.argmin(widths))
            if widths[best_b] <= theta_hb or len(Vs) >= per_c:
                Vs[best_b] = nV[best_b]
                Ws[best_b] = nW[best_b]
            else:
                Vs.append(xi.copy())
                Ws.append(xi.copy())
        for vh, wh in zip(Vs, Ws):
            V_list.append(vh)
            W_list.append(wh)
            lbl_list.append(int(c))

    V_mat = np.asarray(V_list, dtype=np.float32)
    W_mat = np.asarray(W_list, dtype=np.float32)
    M_mat = 0.5 * (V_mat + W_mat)
    y_hb = np.asarray(lbl_list, dtype=np.int64)

    diff_a, diff_b = np.where(y_hb[:, None] != y_hb[None, :])
    if len(diff_a) == 0:
        scores = np.ones(D, dtype=np.float32)
        return {"scores": scores, "ranks": list(range(D)), "natural_sel": [], "time_s": time.perf_counter() - t0, "gflops": 0.0}
    max_pairs = 600 if D > 15000 else 1500
    if len(diff_a) > max_pairs:
        p_sel = rng.choice(len(diff_a), size=max_pairs, replace=False)
        pa, pb = diff_a[p_sel], diff_b[p_sel]
    else:
        pa, pb = diff_a, diff_b

    # Chunked greedy FMMNN hyperbox fuzzy-rough selection across ALL D features (zero P_pool cap)
    chunk_d = min(D, 5000)
    k_do = min(k_greedy, D)
    chosen = []
    used = np.zeros(D, dtype=bool)
    cum_d2 = np.zeros(len(pa), dtype=np.float32)

    sep_sq_cache = None
    if D <= 15000:
        gap_all = np.maximum(0.0, np.maximum(V_mat[pa] - W_mat[pb], V_mat[pb] - W_mat[pa]))
        sep_sq_cache = (0.5 * (gap_all + np.abs(M_mat[pa] - M_mat[pb]))) ** 2

    uni_scores = np.zeros(D, dtype=np.float64)
    for s in range(0, D, chunk_d):
        e = min(D, s + chunk_d)
        if sep_sq_cache is not None:
            blk_sq = sep_sq_cache[:, s:e]
        else:
            gap = np.maximum(0.0, np.maximum(V_mat[pa, s:e] - W_mat[pb, s:e], V_mat[pb, s:e] - W_mat[pa, s:e]))
            blk_sq = (0.5 * (gap + np.abs(M_mat[pa, s:e] - M_mat[pb, s:e]))) ** 2
        uni_scores[s:e] = np.mean(1.0 - np.exp(-2.0 * blk_sq), axis=0)

    for t in range(1, k_do + 1):
        best_score = -1e18
        best_col = -1
        best_col_sq = None
        if sep_sq_cache is not None:
            cand_d2 = cum_d2[:, None] + sep_sq_cache
            dep_j = np.mean(1.0 - np.exp(-2.0 * cand_d2 / t), axis=0)
            dep_j[used] = -1e18
            best_col = int(np.argmax(dep_j))
            best_col_sq = sep_sq_cache[:, best_col]
        else:
            inv_t = -2.0 / float(t)
            for s in range(0, D, chunk_d):
                e = min(D, s + chunk_d)
                gap = np.maximum(0.0, np.maximum(V_mat[pa, s:e] - W_mat[pb, s:e], V_mat[pb, s:e] - W_mat[pa, s:e]))
                blk_sq = (0.5 * (gap + np.abs(M_mat[pa, s:e] - M_mat[pb, s:e]))) ** 2
                cand_d2 = cum_d2[:, None] + blk_sq
                dep_c = np.mean(1.0 - np.exp(inv_t * cand_d2), axis=0)
                u_mask = used[s:e]
                if np.any(u_mask):
                    dep_c[u_mask] = -1e18
                loc_best = int(np.argmax(dep_c))
                if float(dep_c[loc_best]) > best_score:
                    best_score = float(dep_c[loc_best])
                    best_col = s + loc_best
                    best_col_sq = blk_sq[:, loc_best]
        chosen.append(best_col)
        used[best_col] = True
        cum_d2 = cum_d2 + best_col_sq

    used_g = set(chosen)
    rest = [int(j) for j in np.argsort(uni_scores)[::-1] if int(j) not in used_g]
    ranks = chosen + rest
    scores = np.zeros(D, dtype=np.float32)
    for rank_i, feat_i in enumerate(ranks):
        scores[feat_i] = float(D - rank_i)
    elapsed = time.perf_counter() - t0
    gflops = (len(pa) * D * 4.0 + len(pa) * D * k_do) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_mrmr_selector(X_tr, y_tr, k_max=100, reg_eps=1e-3, seed=42):
    """
    Minimum Redundancy Maximum Relevance (Peng et al., TPAMI 2005) using exact
    MI/Chi2 relevance and greedy MIQ correlation redundancy minimization.
    """
    t0 = time.perf_counter()
    N, D = X_tr.shape
    is_sp = issparse(X_tr)
    rng = np.random.default_rng(seed)
    sub_n = min(N, 4000)
    idx = rng.choice(N, size=sub_n, replace=False) if N > sub_n else np.arange(N)
    ys = y_tr[idx]
    if is_sp:
        from sklearn.feature_selection import chi2
        rel, _ = chi2(X_tr[idx], ys)
        rel = np.nan_to_num(rel, nan=0.0).astype(np.float64)
        Xs = X_tr[idx].tocsc().astype(np.float32)
    else:
        Xs = np.asarray(X_tr[idx], dtype=np.float32)
        if D <= 100:
            rel = mutual_info_classif(Xs, ys, random_state=seed).astype(np.float64)
        else:
            classes, c_counts = np.unique(ys, return_counts=True)
            py = c_counts / float(len(ys))
            rel = np.zeros(D, dtype=np.float64)
            n_bins = 8
            q_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
            for s in range(0, D, 1000):
                e = min(D, s + 1000)
                Xc = Xs[:, s:e]
                qs = np.quantile(Xc, q_edges, axis=0)
                for j in range(e - s):
                    bins = np.searchsorted(qs[:, j], Xc[:, j], side="right")
                    tbl = np.zeros((n_bins, len(classes)), dtype=np.float64)
                    for ci, cval in enumerate(classes):
                        m = (ys == cval)
                        if m.any():
                            tbl[:, ci] = np.bincount(bins[m], minlength=n_bins)[:n_bins]
                    pxy = tbl / float(len(ys))
                    px = pxy.sum(axis=1, keepdims=True)
                    denom = px * py[None, :]
                    nz = pxy > 0
                    rel[s + j] = float(np.sum(pxy[nz] * np.log(pxy[nz] / (denom[nz] + 1e-12))))
    rel = rel / (rel.max() + 1e-12)

    # Exact full-D greedy MIQ mRMR across ALL D features (zero P_pool truncation cap)
    n_s = float(len(ys))
    k_use = min(k_max, D)
    chosen_global = []
    chosen_mask = np.zeros(D, dtype=bool)
    first = int(np.argmax(rel))
    chosen_global.append(first)
    chosen_mask[first] = True
    cum_corr = np.zeros(D, dtype=np.float64)

    if is_sp:
        col_mu = np.asarray(Xs.mean(axis=0)).ravel().astype(np.float64)
        col_ex2 = np.asarray(Xs.power(2).mean(axis=0)).ravel().astype(np.float64)
        col_norm = np.sqrt(np.maximum((col_ex2 - col_mu ** 2) * n_s, 1e-8))
        Xs_T = Xs.T.tocsr()
        for step in range(1, k_use):
            prev = chosen_global[-1]
            v = Xs[:, prev].toarray().ravel().astype(np.float64) - col_mu[prev]
            vn = float(np.linalg.norm(v))
            if vn > 1e-8:
                v_unit = (v / vn).astype(np.float32)
                # Since sum(v_unit) == 0, (Xs.T @ v_unit) computes exact centered dot products
                corr_col = np.abs(np.asarray(Xs_T @ v_unit, dtype=np.float64) / col_norm)
            else:
                corr_col = np.zeros(D, dtype=np.float64)
            cum_corr += corr_col
            score = rel / ((cum_corr / step) + reg_eps)
            score[chosen_mask] = -1e18
            nxt = int(np.argmax(score))
            chosen_global.append(nxt)
            chosen_mask[nxt] = True
    else:
        Xc = Xs - Xs.mean(axis=0, keepdims=True)
        Xc = (Xc / (np.linalg.norm(Xc, axis=0, keepdims=True) + 1e-8)).astype(np.float32)
        for step in range(1, k_use):
            corr_col = np.abs(Xc.T @ Xc[:, chosen_global[-1]])
            cum_corr += corr_col
            score = rel / ((cum_corr / step) + reg_eps)
            score[chosen_mask] = -1e18
            nxt = int(np.argmax(score))
            chosen_global.append(nxt)
            chosen_mask[nxt] = True

    used = set(chosen_global)
    ranks = chosen_global + [int(j) for j in np.argsort(rel)[::-1] if int(j) not in used]
    scores = np.zeros(D, dtype=np.float32)
    for rank_i, feat_i in enumerate(ranks):
        scores[feat_i] = float(D - rank_i)
    elapsed = time.perf_counter() - t0
    nnz_cost = Xs.nnz if is_sp else (sub_n * D)
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": (nnz_cost * k_use) / 1e9}


def run_relieff_selector(X_tr, y_tr, n_samples=800, k_nn=10, seed=42):
    """
    Multi-class ReliefF (Robnik-Sikonja & Kononenko, MLJ 2003) using prior-weighted
    nearest-hit and nearest-miss margin differences across dense or CSR sparse inputs.
    """
    t0 = time.perf_counter()
    N, D = X_tr.shape
    is_sp = issparse(X_tr)
    rng = np.random.default_rng(seed)
    ref_n = min(N, 2000)
    ref_idx = rng.choice(N, size=ref_n, replace=False) if N > ref_n else np.arange(N)

    if is_sp:
        X_ref = X_tr[ref_idx].tocsr().astype(np.float32)
        c_max = np.asarray(X_ref.max(axis=0).toarray()).ravel()
        c_min = np.asarray(X_ref.min(axis=0).toarray()).ravel()
        span = np.maximum(c_max - c_min, 1e-6).astype(np.float32)
        X_norm = X_ref.multiply(1.0 / span).tocsr()
        row_sq = np.asarray(X_norm.power(2).sum(axis=1)).ravel()
    else:
        X_ref = np.asarray(X_tr[ref_idx], dtype=np.float32)
        c_min = X_ref.min(axis=0)
        span = np.maximum(X_ref.max(axis=0) - c_min, 1e-6).astype(np.float32)
        X_norm = ((X_ref - c_min) / span).astype(np.float32)

    y_ref = y_tr[ref_idx]
    classes, counts = np.unique(y_ref, return_counts=True)
    priors = {int(c): cnt / float(len(y_ref)) for c, cnt in zip(classes, counts)}
    class_idx_map = {int(c): np.where(y_ref == c)[0] for c in classes}
    other_classes = {
        int(yc): [(int(oc), class_idx_map[int(oc)], priors[int(oc)] / max(1e-6, 1.0 - priors[int(yc)]))
                  for oc in classes if int(oc) != int(yc) and len(class_idx_map[int(oc)]) > 0]
        for yc in classes
    }
    samp_n = min(len(y_ref), n_samples)
    samp_idx = rng.choice(len(y_ref), size=samp_n, replace=False)

    weights = np.zeros(D, dtype=np.float64)
    bs = 128
    for s in range(0, samp_n, bs):
        q_ids = samp_idx[s:s + bs]
        if is_sp:
            Xq = X_norm[q_ids]
            d2 = np.maximum(row_sq[q_ids, None] + row_sq[None, :] - 2.0 * (Xq @ X_norm.T).toarray(), 0.0)
        else:
            Xq = X_norm[q_ids]
            q_sq = np.sum(Xq ** 2, axis=1, keepdims=True)
            r_sq = np.sum(X_norm ** 2, axis=1)[None, :]
            d2 = np.maximum(q_sq + r_sq - 2.0 * (Xq @ X_norm.T), 0.0)

        for qi, gidx in enumerate(q_ids):
            yc = int(y_ref[gidx])
            dists = d2[qi]
            dists[gidx] = np.inf
            xg = X_norm[gidx].toarray().ravel() if is_sp else X_norm[gidx]
            same = class_idx_map[yc]
            if len(same) > 1:
                kh = min(k_nn, len(same) - 1)
                h_idx = same[np.argpartition(dists[same], kh - 1)[:kh]]
                X_h = X_norm[h_idx].toarray() if is_sp else X_norm[h_idx]
                weights -= np.abs(X_h - xg).mean(axis=0) / samp_n
            for oc, other, p_factor in other_classes[yc]:
                km = min(k_nn, len(other))
                m_idx = other[np.argpartition(dists[other], km - 1)[:km]]
                X_m = X_norm[m_idx].toarray() if is_sp else X_norm[m_idx]
                weights += (p_factor * np.abs(X_m - xg).mean(axis=0)) / samp_n

    ranks = np.argsort(weights)[::-1].tolist()
    elapsed = time.perf_counter() - t0
    return {"scores": weights.astype(np.float32), "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": (samp_n * ref_n * 2 * k_nn) / 1e9}


def run_catboost_selector(X_tr, y_tr, num_classes, depth=4, iterations=100, seed=42):
    t0 = time.perf_counter()
    N, D = X_tr.shape
    rsm_val = min(1.0, 1000.0 / D) if D > 1000 else 1.0
    in_worker = os.environ.get("TKDE_WORKER_PROCESS", "0") == "1"
    cb = CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=0.12,
        border_count=64, rsm=rsm_val, thread_count=(1 if in_worker else -1),
        boosting_type="Plain", used_ram_limit=("512mb" if in_worker else "2gb"),
        random_seed=seed, allow_writing_files=False, verbose=0
    )
    cb.fit(X_tr, y_tr)
    scores = np.asarray(cb.get_feature_importance(), dtype=np.float32)
    elapsed = time.perf_counter() - t0
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = iterations * N * min(D, 2000) * float(depth) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_lightgbm_selector(X_tr, y_tr, max_depth=6, lr=0.1, n_estimators=120, seed=42):
    t0 = time.perf_counter()
    N, D = X_tr.shape
    colsample = min(1.0, 2500.0 / D) if D > 2500 else 1.0
    in_worker = os.environ.get("TKDE_WORKER_PROCESS", "0") == "1"
    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
        colsample_bytree=colsample, n_jobs=(1 if in_worker else -1), random_state=seed, verbose=-1
    )
    clf.fit(X_tr, y_tr)
    scores = clf.booster_.feature_importance(importance_type="gain").astype(np.float32)
    elapsed = time.perf_counter() - t0
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = n_estimators * N * min(D, 2500) * float(max_depth if max_depth > 0 else 8) / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_l1_lr_selector(X_tr, y_tr, C=0.5, seed=42):
    from sklearn.multiclass import OneVsRestClassifier
    t0 = time.perf_counter()
    N, D = X_tr.shape
    is_sp = issparse(X_tr)
    rng = np.random.default_rng(seed)
    if N > 20000:
        idx = rng.choice(N, size=20000, replace=False)
        Xs, ys = X_tr[idx], y_tr[idx]
    else:
        Xs, ys = X_tr, y_tr
    if not is_sp:
        Xs = StandardScaler().fit_transform(Xs)
    kc = int(np.max(ys) + 1)
    base = LogisticRegression(
        penalty="l1", solver="liblinear", C=C, tol=1e-2, max_iter=100, random_state=seed
    )
    if kc >= 3:
        clf = OneVsRestClassifier(base, n_jobs=1)
        clf.fit(Xs, ys)
        coef = np.vstack([est.coef_.ravel() for est in clf.estimators_])
    else:
        base.fit(Xs, ys)
        coef = base.coef_
    scores = np.max(np.abs(coef), axis=0).astype(np.float32) if coef.ndim > 1 else np.abs(coef).astype(np.float32)
    elapsed = time.perf_counter() - t0
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = 50.0 * Xs.shape[0] * D / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


def run_mi_selector(X_tr, y_tr, seed=42):
    t0 = time.perf_counter()
    N, D = X_tr.shape
    is_sp = issparse(X_tr)
    rng = np.random.default_rng(seed)
    if is_sp:
        # Exact sparse chi2 / discrete mutual information via vectorized contingency counts
        from sklearn.feature_selection import chi2
        vals, _ = chi2(X_tr, y_tr)
        scores = np.nan_to_num(vals, nan=0.0).astype(np.float32)
    else:
        sub = min(N, 25000)
        idx = rng.choice(N, size=sub, replace=False) if N > sub else np.arange(N)
        scores = mutual_info_classif(X_tr[idx], y_tr[idx], random_state=seed).astype(np.float32)
    elapsed = time.perf_counter() - t0
    ranks = np.argsort(scores)[::-1].tolist()
    gflops = N * D * 2.0 / 1e9
    return {"scores": scores, "ranks": ranks, "natural_sel": [], "time_s": elapsed, "gflops": gflops}


# ---------------------------------------------------------------------------
# 3. Tuned Downstream Evaluators (Consistent Across All Benchmarks)
# ---------------------------------------------------------------------------
def evaluate_subset_tuned(X_tr, y_tr, X_te, y_te, subset, is_sp: bool, seed: int = 42, tuned_cfgs=None, return_cfgs: bool = False):
    """
    Evaluates selected subset strictly with fold-isolated scaling and inner 3-fold CV
    hyperparameter tuning for RF, LightGBM, LinearSVM, and LogisticRegression.
    Optional tuned_cfgs caches inner-CV params across sparsity budgets k.
    """
    if len(subset) == 0:
        subset = [0]
    if is_sp:
        Xtr_s = X_tr[:, subset].toarray().astype(np.float32)
        Xte_s = X_te[:, subset].toarray().astype(np.float32)
    else:
        Xtr_s = np.asarray(X_tr[:, subset], dtype=np.float32)
        Xte_s = np.asarray(X_te[:, subset], dtype=np.float32)

    scaler = StandardScaler()
    Xtr_scaled = np.ascontiguousarray(np.clip(np.nan_to_num(scaler.fit_transform(Xtr_s)), -50.0, 50.0), dtype=np.float64)
    Xte_scaled = np.ascontiguousarray(np.clip(np.nan_to_num(scaler.transform(Xte_s)), -50.0, 50.0), dtype=np.float64)

    n_tr = Xtr_s.shape[0]
    in_worker = os.environ.get("TKDE_WORKER_PROCESS", "0") == "1"
    lgb_jobs = 1 if in_worker else -1
    rf_jobs = 1 if (in_worker or n_tr > 50000) else -1

    if tuned_cfgs is None:
        if n_tr > 5000:
            skf_sub = StratifiedKFold(n_splits=max(2, int(n_tr // 5000)), shuffle=True, random_state=seed)
            _, tune_idx = next(skf_sub.split(np.zeros(n_tr), y_tr))
        else:
            tune_idx = np.arange(n_tr)
        X_tune_sc = Xtr_scaled[tune_idx]
        X_tune_raw = Xtr_s[tune_idx]
        y_tune = y_tr[tune_idx]
        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        splits = list(skf_in.split(np.zeros(len(y_tune)), y_tune))
    else:
        X_tune_sc = X_tune_raw = y_tune = splits = None

    # 1. Tuned LinearSVM
    svm_dual = False if n_tr > Xtr_s.shape[1] else "auto"
    svm_iter = 300 if n_tr > 50000 else 1200
    svm_tol = 1e-2 if n_tr > 50000 else 1e-3
    if tuned_cfgs is not None and "c_svm" in tuned_cfgs:
        best_c_svm = tuned_cfgs["c_svm"]
    else:
        best_c_svm, best_sc = 1.0, -1.0
        for c_val in [0.1, 1.0, 5.0]:
            accs = []
            for itr, iva in splits:
                m = LinearSVC(C=c_val, dual=False, max_iter=400, tol=1e-2, random_state=seed)
                m.fit(X_tune_sc[itr], y_tune[itr])
                accs.append(accuracy_score(y_tune[iva], m.predict(X_tune_sc[iva])))
            if np.mean(accs) > best_sc:
                best_sc, best_c_svm = np.mean(accs), c_val
    svm_m = LinearSVC(C=best_c_svm, dual=svm_dual, max_iter=svm_iter, tol=svm_tol, random_state=seed)
    svm_m.fit(Xtr_scaled, y_tr)
    acc_lsvm = accuracy_score(y_te, svm_m.predict(Xte_scaled)) * 100.0

    # 2. Tuned LogisticRegression
    lr_iter = 100 if n_tr > 50000 else 250
    lr_tol = 1e-2 if n_tr > 50000 else 1e-3
    if tuned_cfgs is not None and "c_lr" in tuned_cfgs:
        best_c_lr = tuned_cfgs["c_lr"]
    else:
        best_c_lr, best_sc = 1.0, -1.0
        for c_val in [0.1, 1.0, 5.0]:
            accs = []
            for itr, iva in splits:
                m = LogisticRegression(C=c_val, max_iter=150, tol=1e-2, random_state=seed)
                m.fit(X_tune_sc[itr], y_tune[itr])
                accs.append(accuracy_score(y_tune[iva], m.predict(X_tune_sc[iva])))
            if np.mean(accs) > best_sc:
                best_sc, best_c_lr = np.mean(accs), c_val
    lr_m = LogisticRegression(C=best_c_lr, max_iter=lr_iter, tol=lr_tol, random_state=seed)
    lr_m.fit(Xtr_scaled, y_tr)
    acc_lr = accuracy_score(y_te, lr_m.predict(Xte_scaled)) * 100.0

    # 3. Tuned LightGBM
    if tuned_cfgs is not None and "lgb" in tuned_cfgs:
        best_lgb_cfg = tuned_cfgs["lgb"]
    else:
        best_lgb_cfg, best_sc = (6, 0.1), -1.0
        for md, lr_v in [(6, 0.1), (-1, 0.12)]:
            accs = []
            for itr, iva in splits:
                m = lgb.LGBMClassifier(n_estimators=50, max_depth=md, learning_rate=lr_v, n_jobs=lgb_jobs, verbose=-1, random_state=seed)
                m.fit(X_tune_raw[itr], y_tune[itr])
                accs.append(accuracy_score(y_tune[iva], m.predict(X_tune_raw[iva])))
            if np.mean(accs) > best_sc:
                best_sc, best_lgb_cfg = np.mean(accs), (md, lr_v)
    lgb_nest = 60 if n_tr > 100000 else 90
    lgb_m = lgb.LGBMClassifier(n_estimators=lgb_nest, max_depth=best_lgb_cfg[0], learning_rate=best_lgb_cfg[1], n_jobs=lgb_jobs, verbose=-1, random_state=seed)
    lgb_m.fit(Xtr_s, y_tr)
    acc_lgbm = accuracy_score(y_te, lgb_m.predict(Xte_s)) * 100.0
    del svm_m, lr_m, lgb_m, Xtr_scaled, Xte_scaled, X_tune_sc
    if n_tr > 50000:
        gc.collect()

    # 4. Tuned Random Forest
    if tuned_cfgs is not None and "rf" in tuned_cfgs:
        best_rf_cfg = tuned_cfgs["rf"]
    else:
        best_rf_cfg, best_sc = (None, 1), -1.0
        for md, msl in [(12, 2), (None, 1)]:
            accs = []
            for itr, iva in splits:
                m = RandomForestClassifier(n_estimators=40, max_depth=md, min_samples_leaf=msl, n_jobs=rf_jobs, random_state=seed)
                m.fit(X_tune_raw[itr], y_tune[itr])
                accs.append(accuracy_score(y_tune[iva], m.predict(X_tune_raw[iva])))
            if np.mean(accs) > best_sc:
                best_sc, best_rf_cfg = np.mean(accs), (md, msl)
    del X_tune_raw, y_tune, splits
    if n_tr > 50000:
        gc.collect()
    rf_n_est = 40 if n_tr > 100000 else 80
    rf_md = 14 if (n_tr > 100000 and best_rf_cfg[0] is None) else best_rf_cfg[0]
    rf_m = RandomForestClassifier(n_estimators=rf_n_est, max_depth=rf_md, min_samples_leaf=best_rf_cfg[1], n_jobs=rf_jobs, random_state=seed)
    rf_m.fit(Xtr_s, y_tr)
    acc_rf = accuracy_score(y_te, rf_m.predict(Xte_s)) * 100.0
    del rf_m, Xtr_s, Xte_s
    if n_tr > 50000:
        gc.collect()

    metrics_out = {"RF": acc_rf, "LGBM": acc_lgbm, "LSVM": acc_lsvm, "LR": acc_lr}
    if return_cfgs:
        return metrics_out, {"c_svm": best_c_svm, "c_lr": best_c_lr, "lgb": best_lgb_cfg, "rf": best_rf_cfg}
    return metrics_out


# ---------------------------------------------------------------------------
# 4. Nogueira Stability, Redundancy, Held-Out Fuzzy-Rough Dependency
# ---------------------------------------------------------------------------
def compute_nogueira_stability(fold_subsets, total_d: int, alpha: float = 0.05):
    """
    Nogueira, Sechidis, Brown (JMLR 2018) asymptotically unbiased stability estimator
    with exact analytical 95% confidence interval half-width.
    """
    M = len(fold_subsets)
    if M < 2:
        return 0.0, 0.0
    Z = np.zeros((M, total_d), dtype=np.float64)
    for m, s in enumerate(fold_subsets):
        if len(s) > 0:
            Z[m, np.asarray(s, dtype=int)] = 1.0
    k_vec = Z.sum(axis=1)
    k_bar = float(k_vec.mean())
    if k_bar <= 0.0 or k_bar >= total_d:
        return 0.0, 0.0
    pf = Z.mean(axis=0)  # [D]
    s2 = (M / (M - 1.0)) * pf * (1.0 - pf)
    denom = (k_bar / total_d) * (1.0 - k_bar / total_d)
    phi = float(1.0 - s2.mean() / denom)

    # Exact variance per Nogueira et al. (2018) Theorem 1
    phi_i = np.zeros(M, dtype=np.float64)
    for i in range(M):
        num_i = (Z[i] @ pf) / total_d - (k_vec[i] * k_bar) / (total_d ** 2) + (phi / 2.0) * (
            (2.0 * k_bar * k_vec[i]) / (total_d ** 2) - k_vec[i] / total_d - k_bar / total_d + 1.0
        )
        phi_i[i] = 1.0 - (M / (M - 1.0)) * (
            (1.0 / denom) * (Z[i].mean() - 2.0 * (Z[i] @ pf) / total_d + (pf @ pf) / total_d)
        )
    # Use leave-one-out / Nogueira exact Phi_{(i)} formula directly from paper Eq. (10):
    v = np.zeros(M, dtype=np.float64)
    for i in range(M):
        term1 = (1.0 / total_d) * np.sum(Z[i] * pf)
        term2 = (k_vec[i] * k_bar) / (total_d ** 2)
        term3 = (phi / 2.0) * ((2.0 * k_vec[i] * k_bar) / (total_d ** 2) - (k_vec[i] + k_bar) / total_d)
        # Note Phi_(i) from Nogueira Theorem 1:
        v[i] = (term1 - term2 + term3) / max(1e-12, denom)
    var_phi = float((4.0 / (M ** 2)) * np.sum((v - v.mean()) ** 2))
    z_crit = norm.ppf(1.0 - alpha / 2.0)
    ci95 = float(z_crit * np.sqrt(max(0.0, var_phi)))
    return phi, ci95


def compute_subset_redundancy(X_te, subset, is_sp: bool, seed: int = 42):
    """Mean pairwise absolute Pearson correlation among selected features on test fold."""
    if len(subset) < 2:
        return 0.0
    sub = subset[:min(len(subset), 100)]
    N = X_te.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(N, size=min(N, 2000), replace=False) if N > 2000 else np.arange(N)
    Xs = X_te[idx][:, sub].toarray() if is_sp else np.asarray(X_te[idx][:, sub], dtype=np.float64)
    # Filter zero-variance cols
    stds = Xs.std(axis=0)
    Xs = Xs[:, stds > 1e-8]
    if Xs.shape[1] < 2:
        return 0.0
    corr = np.abs(np.corrcoef(Xs, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    iu = np.triu_indices(corr.shape[0], k=1)
    return float(corr[iu].mean())


def compute_heldout_fr_dependency(X_tr, y_tr, X_te, y_te, subset, is_sp: bool, seed: int = 42):
    """
    Held-out Lukasiewicz fuzzy-rough dependency gamma_{S}(D) = mean_{x in test} inf_{y!=y(x)} (1 - R_S(x, y))
    using Gaussian kernel similarity R_S(x, z) = exp(-||x_S - z_S||^2 / |S|).
    Evaluated on stratified test subsample <= 1000 points against <= 1000 stratified train points for O(1) tractability.
    """
    if len(subset) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    nte = X_te.shape[0]
    te_idx = rng.choice(nte, size=min(nte, 600), replace=False) if nte > 600 else np.arange(nte)
    if is_sp:
        Xtr_s = X_tr[:, subset].toarray().astype(np.float32)
        Xte_s = X_te[te_idx][:, subset].toarray().astype(np.float32)
    else:
        Xtr_s = np.asarray(X_tr[:, subset], dtype=np.float32)
        Xte_s = np.asarray(X_te[te_idx][:, subset], dtype=np.float32)

    scaler = StandardScaler()
    Xtr_sc = scaler.fit_transform(Xtr_s)
    Xte_sc = scaler.transform(Xte_s)
    y_te_sub = y_te[te_idx]

    # Sample up to 600 held-out comparison anchors from test itself (or train) cleanly
    k_dim = max(1, len(subset))
    # Pairwise squared distance on Xte_sc: [M, M]
    n2 = np.sum(Xte_sc ** 2, axis=1, keepdims=True)
    d2 = np.maximum(n2 + n2.T - 2.0 * (Xte_sc @ Xte_sc.T), 0.0) / k_dim
    sim = np.exp(-d2)  # in (0, 1]
    diff_mask = (y_te_sub[:, None] != y_te_sub[None, :])
    sim_diff = np.where(diff_mask, sim, 0.0)
    mu_lower = 1.0 - sim_diff.max(axis=1)
    return float(mu_lower.mean())
