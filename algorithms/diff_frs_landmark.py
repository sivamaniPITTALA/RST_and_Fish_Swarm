"""
Diff-FRS-Landmark: Differentiable Fuzzy-Rough Feature Selection
via Subspace-Factorized Prototype Surrogates and Correlation-Coupled L0 Gating.

Unified Architecture:
  1. Adaptive Fuzzy Similarity: zero-preserving bounded cosine on sparse inputs
     and centered Euclidean L2 (with fold-mean subtraction) on dense multi-class manifolds.
  2. Correlation-Coupled Hard-Concrete L0 Gates: Laplacian total-variation coupling over |Sigma|
     with stop-gradient EMA active mass (tilde_Omega_t).
  3. Rank-r Randomized-SVD Subspace Factorization: P_base = U_proto V^T, W_1 = U_head V^T.
  4. Calibrated Adaptive Temperature LogSumExp: beta(x_i) in [beta_min, beta_max <= 15.0]
     with NaN-safe -10^4 class masks and empty-class guards.
  5. End-to-End Sparse COO Slicing: pure 2D sparse-dense matrix products without [B, D]
     or [B, K_base, D] dense materialization.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import issparse
from sklearn.utils.extmath import randomized_svd


def select_regime_metric(X_train):
    """
    A-priori deterministic regime diagnostic from training-fold zero-sparsity fraction s_0
    and dimensionality D: selects bounded cosine on high-D sparse inputs (s_0 >= 0.50 and D >= 500)
    to preserve exact zeros, and centered Euclidean L2 otherwise to avoid angular crowding.
    """
    N, D = X_train.shape
    if issparse(X_train):
        s0 = 1.0 - float(X_train.nnz) / max(1, N * D)
    else:
        s0 = float(np.mean(X_train == 0.0))
    return "cosine" if (s0 >= 0.50 and D >= 500) else "euclidean"


def group_aware_rank_and_dedup(X_train, ranking_scores, z_det=None, k_pool: int = 400, corr_thresh: float = 0.80, max_rows: int = 1000, seed: int = 42):
    """
    Two-tier fold-isolated canonical representative ordering:
    Never demotes active features (z_det > 0.5) behind pruned gates (z_det <= 0.5).
    Within Tier 1 (active gates), greedily promotes non-redundant canonical cluster
    leaders whose absolute Pearson correlation with previously promoted leaders is < corr_thresh.
    """
    N, D = X_train.shape
    order = np.argsort(ranking_scores)[::-1].tolist()
    m = min(D, max(k_pool, 200))
    if D <= 1 or m <= 1:
        return order

    head = np.asarray(order[:m], dtype=np.int64)
    if z_det is not None:
        active_pos = [pos for pos in range(m) if z_det[int(head[pos])] > 0.5]
        pruned_feats = [int(head[pos]) for pos in range(m) if z_det[int(head[pos])] <= 0.5]
    else:
        active_pos = list(range(m))
        pruned_feats = []

    if len(active_pos) <= 1:
        return order

    act_feats = np.asarray([int(head[pos]) for pos in active_pos], dtype=np.int64)
    rng = np.random.default_rng(seed)
    r_idx = rng.choice(N, size=min(N, max_rows), replace=False) if N > max_rows else np.arange(N)
    if issparse(X_train):
        Xs = X_train[r_idx][:, act_feats].toarray().astype(np.float32)
    else:
        Xs = np.asarray(X_train[r_idx][:, act_feats], dtype=np.float32)

    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True)
    valid = (norms.ravel() > 1e-8)
    Xn = np.zeros_like(Xc)
    Xn[:, valid] = Xc[:, valid] / norms[:, valid]

    canonical, deferred = [], []
    chosen_cols = []
    for pos, feat in enumerate(act_feats):
        feat = int(feat)
        if not valid[pos] or not chosen_cols:
            canonical.append(feat)
            if valid[pos]:
                chosen_cols.append(Xn[:, pos])
            continue
        mat = np.column_stack(chosen_cols)
        max_c = float(np.max(np.abs(mat.T @ Xn[:, pos])))
        if max_c < corr_thresh:
            canonical.append(feat)
            chosen_cols.append(Xn[:, pos])
        else:
            deferred.append(feat)

    return canonical + deferred + pruned_feats + order[m:]


def scipy_to_torch_coo(X_sp):
    """Convert scipy sparse matrix to coalesced torch.sparse_coo_tensor."""
    X_coo = X_sp.tocoo()
    rc = np.vstack([X_coo.row, X_coo.col]).astype(np.int64, copy=False)
    indices = torch.from_numpy(rc)
    values = torch.from_numpy(np.asarray(X_coo.data, dtype=np.float32))
    return torch.sparse_coo_tensor(indices, values, size=X_coo.shape, check_invariants=False).coalesce()


class SparseCOOBatchLoader:
    """
    Fold-isolated mini-batch data loader streaming coalesced torch.sparse_coo_tensor
    slices directly from a CSR matrix (or dense float32 batches for dense inputs)
    without materializing dense N x D or B x D arrays.
    """

    def __init__(
        self,
        X,
        y_idx,
        batch_size: int = 128,
        shuffle: bool = True,
        drop_single: bool = True,
        max_batches: int = None,
        seed: int = 42,
    ):
        self.is_sparse = issparse(X)
        self.X = X.tocsr() if self.is_sparse else np.asarray(X, dtype=np.float32)
        self.y_t = torch.as_tensor(y_idx, dtype=torch.long)
        self.n_samples = X.shape[0]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_single = drop_single
        self.max_batches = max_batches
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        perm = self.rng.permutation(self.n_samples) if self.shuffle else np.arange(self.n_samples)
        n_yielded = 0
        for start in range(0, self.n_samples, self.batch_size):
            if self.max_batches is not None and n_yielded >= self.max_batches:
                break
            b_idx = perm[start:start + self.batch_size]
            if self.drop_single and len(b_idx) <= 1:
                continue
            if self.is_sparse:
                bx = scipy_to_torch_coo(self.X[b_idx])
            else:
                bx = torch.from_numpy(self.X[b_idx])
            by = self.y_t[b_idx]
            n_yielded += 1
            yield bx, by


def build_correlation_edges(X_train, top_k: int = 6, corr_thresh: float = 0.25, max_rows: int = 1000, seed: int = 42):
    """
    Extracts top-k sparse correlation graph edges (src, dst, |Sigma_{uv}|) strictly
    from the training fold without materializing D x D matrices at high D.
    """
    N, D = X_train.shape
    if D <= 1:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32)

    sp = issparse(X_train)
    rng = np.random.default_rng(seed)
    idx = rng.choice(N, size=min(N, max_rows), replace=False) if N > max_rows else np.arange(N)

    if sp:
        Xs = X_train[idx].tocsr().astype(np.float32)
        mu = np.asarray(Xs.mean(axis=0)).ravel()
        ex2 = np.asarray(Xs.power(2).mean(axis=0)).ravel()
        std = np.sqrt(np.maximum(ex2 - mu ** 2, 1e-8))
        cand = np.where(std > 1e-5)[0]
        if len(cand) > 4000:
            cand = cand[np.argsort(std[cand])[-4000:]]
        if len(cand) <= 1:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
        Z = ((Xs[:, cand].toarray() - mu[cand]) / std[cand]).astype(np.float32)
    else:
        Xd = np.asarray(X_train[idx], dtype=np.float32)
        mu = Xd.mean(axis=0)
        std = np.maximum(Xd.std(axis=0), 1e-8)
        cand = np.where(std > 1e-5)[0]
        if len(cand) > 4000:
            cand = cand[np.argsort(std[cand])[-4000:]]
        if len(cand) <= 1:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
        Z = ((Xd[:, cand] - mu[cand]) / std[cand]).astype(np.float32)

    Z_t = torch.from_numpy(Z)
    P = Z.shape[1]
    Zt = Z_t.t()
    n_inv = 1.0 / max(1, Z.shape[0] - 1)
    src_list, dst_list, w_list = [], [], []
    bs = 512
    k_use = min(top_k, P - 1)
    for s in range(0, P, bs):
        e = min(P, s + bs)
        C = torch.abs(torch.mm(Zt[s:e], Z_t)) * n_inv
        rows = torch.arange(e - s)
        C[rows, s + rows] = 0.0
        vals, cols = torch.topk(C, k=k_use, dim=1)
        mask = vals >= corr_thresh
        if torch.any(mask):
            r_idx, c_pos = torch.where(mask)
            src_list.append(torch.from_numpy(cand[s + r_idx.numpy()]))
            dst_list.append(torch.from_numpy(cand[cols[r_idx, c_pos].numpy()]))
            w_list.append(vals[r_idx, c_pos])

    if not src_list:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32)
    return torch.cat(src_list), torch.cat(dst_list), torch.cat(w_list)


class HardConcreteGate(nn.Module):
    """
    Hard-Concrete L0 gates with stop-gradient EMA active mass (tilde_Omega_t)
    and correlation-aware Graph-Laplacian elastic stability regularization.
    """

    def __init__(self, num_features, init_mean=0.5, tau=0.5, gamma=-0.1, zeta=1.1, ema_decay=0.95, eta_stab=0.5):
        super().__init__()
        self.num_features = num_features
        self.tau = tau
        self.gamma = gamma
        self.zeta = zeta
        self.ema_decay = ema_decay
        self.eta_stab = eta_stab

        init_val = np.log(init_mean) - np.log(1.0 - init_mean)
        self.log_alpha = nn.Parameter(torch.full((num_features,), init_val, dtype=torch.float32))
        self.register_buffer("running_norm_mass", torch.tensor(float(num_features * init_mean)))
        self.register_buffer("corr_src", torch.empty(0, dtype=torch.long))
        self.register_buffer("corr_dst", torch.empty(0, dtype=torch.long))
        self.register_buffer("corr_w", torch.empty(0, dtype=torch.float32))

    def set_correlation_edges(self, src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor):
        dev = self.log_alpha.device
        self.corr_src = src.to(dtype=torch.long, device=dev)
        self.corr_dst = dst.to(dtype=torch.long, device=dev)
        self.corr_w = weights.to(dtype=torch.float32, device=dev)

    def sample_gates(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1.0 - 1e-6)
            s = torch.sigmoid((self.log_alpha + torch.log(u) - torch.log(1.0 - u)) / self.tau)
            s_bar = s * (self.zeta - self.gamma) + self.gamma
            z = torch.clamp(s_bar, 0.0, 1.0)
            with torch.no_grad():
                current_mass = torch.sum(z).detach()
                self.running_norm_mass.mul_(self.ema_decay).add_((1.0 - self.ema_decay) * current_mass)
        else:
            s = torch.sigmoid(self.log_alpha)
            s_bar = s * (self.zeta - self.gamma) + self.gamma
            z = torch.clamp(s_bar, 0.0, 1.0)
        return z

    def forward(self, x=None):
        z = self.sample_gates()
        if x is None or x.is_sparse:
            return None, z
        return x * z, z

    def deterministic_gates(self):
        with torch.no_grad():
            s = torch.sigmoid(self.log_alpha)
            s_bar = s * (self.zeta - self.gamma) + self.gamma
            return torch.clamp(s_bar, 0.0, 1.0)

    def open_probabilities(self):
        term = self.log_alpha - self.tau * np.log(-self.gamma / self.zeta)
        return torch.sigmoid(term)

    def get_sparsity_loss(self, normalize_dim=False, lambda_0: float = 1.0, eta_stab: float = None):
        """
        Computes L0 sparsity + Graph-Laplacian correlation stability penalty:
        R_stab(pi) = lambda_0 * mean(pi) + eta_stab * (1/D) * sum_{(u,v) in E} w_{uv} * (pi_u - pi_v)^2.
        """
        pi = self.open_probabilities()
        l0_term = torch.mean(pi) if normalize_dim else torch.sum(pi)
        loss = lambda_0 * l0_term
        eta = self.eta_stab if eta_stab is None else eta_stab
        if eta > 0.0 and self.corr_src.numel() > 0:
            diff_sq = (pi[self.corr_src] - pi[self.corr_dst]).square()
            lap_sum = torch.sum(self.corr_w * diff_sq)
            lap_term = (lap_sum / self.num_features) if normalize_dim else lap_sum
            loss = loss + eta * lap_term
        return loss


class DiffFRSLandmark(nn.Module):
    """
    Streamlined Diff-FRS-Landmark:
    - Choice of Zero-Preserving Bounded Cosine or Centered Euclidean L2 Distance
    - Correlation-Coupled Hard-Concrete L0 Gate Regularization
    - Rank-r SVD Subspace Factorization (P_base = U_proto V^T, W_1 = U_head V^T)
    - Sample-Adaptive Inverse Temperature beta(x_i) in [beta_min, beta_max <= 15.0]
    - End-to-end Sparse COO Slicing without dense [B, D] or [B, K, D] tensors
    """

    def __init__(
        self,
        num_features,
        num_classes,
        kp_per_class=5,
        hidden_dim=64,
        subspace_rank=64,
        similarity_mode="cosine",
        cos_alpha=2.0,
        eta_stab=0.5,
        beta=10.0,
        beta_min=3.0,
        beta_max=15.0,
        adaptive_beta=True,
        proto_bound=5.0,
        smooth_margin=True,
        freeze_V=True,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.kp = kp_per_class
        self.total_base_protos = num_classes * kp_per_class
        self.hidden_dim = hidden_dim
        self.rank = min(subspace_rank, num_features)
        self.similarity_mode = similarity_mode
        self.cos_alpha = cos_alpha
        self.freeze_V = bool(freeze_V)

        # Strictly clamp beta_max <= 15.0 so adaptive Lipschitz factor C_beta remains tight (Theorem 1)
        self.beta_max = min(float(beta_max), 15.0)
        self.beta_min = max(1.0, min(float(beta_min), self.beta_max))
        self.beta = min(float(beta), 15.0)
        self.adaptive_beta = adaptive_beta
        self.proto_bound = proto_bound
        self.smooth_margin = smooth_margin

        # 1. Correlation-Aware Hard-Concrete L0 Gates
        self.gates = HardConcreteGate(num_features, eta_stab=eta_stab)

        # 2. Rank-r Subspace Factorization: P_base = U_proto V^T, W_1 = U_head V^T
        self.V = nn.Parameter(
            torch.randn(num_features, self.rank) * (1.0 / np.sqrt(max(1, num_features))),
            requires_grad=(not self.freeze_V),
        )
        self.U_proto = nn.Parameter(torch.randn(self.total_base_protos, self.rank))
        proto_labels = []
        for c in range(num_classes):
            proto_labels.extend([c] * kp_per_class)
        self.register_buffer("proto_labels", torch.tensor(proto_labels, dtype=torch.long))

        # 3. Subspace-Projected Auxiliary Classification Head (O((H + D) * r) parameters)
        self.U_head = nn.Parameter(torch.randn(hidden_dim, self.rank) * (1.0 / np.sqrt(max(1, self.rank))))
        self.head_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.task_head = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def orthogonality_drift(self):
        """Measures ||I_r - V^T V||_2 orthogonality drift (strictly ~0 when freeze_V=True)."""
        with torch.no_grad():
            eye_r = torch.eye(self.rank, device=self.V.device, dtype=self.V.dtype)
            gram = torch.mm(self.V.t(), self.V)
            return float(torch.linalg.norm(eye_r - gram, ord=2).item())

    def project_prototypes(self):
        """Enforces ||u_k||_2 <= R_p (and ||v_j||_2 <= 1 when V is learnable) so ||p_k||_inf <= R_p."""
        with torch.no_grad():
            u_norms = self.U_proto.data.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
            u_scale = torch.clamp(self.proto_bound / u_norms, max=1.0)
            self.U_proto.data.mul_(u_scale)

            if not self.freeze_V:
                v_norms = self.V.data.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
                v_scale = torch.clamp(1.0 / v_norms, max=1.0)
                self.V.data.mul_(v_scale)

    @staticmethod
    def _fast_kmeans_centers_r(Z_sub, kp: int, rng, n_iters: int = 8):
        """Fast float32 Lloyd K-Means inside rank-r subspace R^r."""
        m, r = Z_sub.shape
        Z = np.ascontiguousarray(Z_sub, dtype=np.float32)
        Z_norm2 = np.einsum("ij,ij->i", Z, Z)

        centers = np.empty((kp, r), dtype=np.float32)
        first = int(rng.integers(m))
        centers[0] = Z[first]
        min_d2 = np.maximum(Z_norm2 + float(np.dot(centers[0], centers[0])) - 2.0 * (Z @ centers[0]), 0.0)

        for k in range(1, kp):
            total = float(min_d2.sum())
            nxt = int(rng.choice(m, p=(min_d2 / total))) if total > 1e-12 else int(rng.integers(m))
            centers[k] = Z[nxt]
            d2k = np.maximum(Z_norm2 + float(np.dot(centers[k], centers[k])) - 2.0 * (Z @ centers[k]), 0.0)
            min_d2 = np.minimum(min_d2, d2k)

        prev_labels = None
        for _ in range(n_iters):
            c_norms = np.einsum("kd,kd->k", centers, centers)[None, :]
            d2_mat = Z_norm2[:, None] + c_norms - 2.0 * (Z @ centers.T)
            labels = np.argmin(d2_mat, axis=1)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels
            for k in range(kp):
                mask = (labels == k)
                if np.any(mask):
                    centers[k] = Z[mask].mean(axis=0)
                else:
                    centers[k] = Z[int(np.argmax(np.min(d2_mat, axis=1)))]
        return centers

    def initialize_prototypes_from_train(
        self, X_train, y_train, mu_train=None, std_train=None, seed=42, build_corr=True, init_subspace=True
    ):
        """
        Fold-isolated initialization:
          1. Fits orthonormal rank-r basis V via randomized_svd (zero-preserving on sparse inputs).
          2. Fits class-wise subspace K-Means centroids U_proto in R^r.
          3. Optionally extracts top-k correlation graph edges for stability regularization.
        """
        rng = np.random.default_rng(seed)
        N, D = X_train.shape
        sp_input = issparse(X_train)
        has_stats = (mu_train is not None) and (std_train is not None)

        with torch.no_grad():
            if init_subspace:
                n_svd = min(N, 1000)
                svd_idx = rng.choice(N, size=n_svd, replace=False) if N > n_svd else np.arange(N)
                if sp_input:
                    X_svd = X_train[svd_idx].tocsr().astype(np.float32)
                    if has_stats:
                        inv_sqrt_s = (1.0 / np.sqrt(np.asarray(std_train, dtype=np.float32) + 1e-8)).astype(np.float32)
                        X_svd = X_svd.multiply(inv_sqrt_s).tocsr()
                else:
                    X_svd = np.asarray(X_train[svd_idx], dtype=np.float32)
                    if has_stats:
                        X_svd = (X_svd - mu_train) / std_train

                if D <= self.rank and D <= 64 and not sp_input:
                    V_init = np.eye(D, self.rank, dtype=np.float32)
                elif n_svd > self.rank:
                    _, _, Vt = randomized_svd(X_svd, n_components=self.rank, n_iter=2, random_state=seed)
                    V_init, _ = np.linalg.qr(Vt.T.astype(np.float64))
                    V_init = V_init[:, :self.rank].astype(np.float32)
                else:
                    V_init = np.zeros((D, self.rank), dtype=np.float32)
                    V_init[:min(D, self.rank), :min(D, self.rank)] = np.eye(min(D, self.rank), dtype=np.float32)

                self.V.data.copy_(torch.from_numpy(V_init).to(self.V.device))
            else:
                V_init = self.V.data.cpu().numpy()

            new_u = []
            for c in range(self.num_classes):
                idx = np.where(y_train == c)[0]
                if len(idx) == 0:
                    centers_r = np.zeros((self.kp, self.rank), dtype=np.float32)
                else:
                    sub_idx = rng.choice(idx, size=1000, replace=False) if len(idx) > 1000 else idx
                    if sp_input:
                        Xs = X_train[sub_idx].tocsr().astype(np.float32)
                        if has_stats:
                            inv_sqrt_s = (1.0 / np.sqrt(np.asarray(std_train, dtype=np.float32) + 1e-8)).astype(np.float32)
                            Xs = Xs.multiply(inv_sqrt_s).tocsr()
                        Z_r = np.asarray(Xs @ V_init, dtype=np.float32)
                    else:
                        Xd = np.asarray(X_train[sub_idx], dtype=np.float32)
                        if has_stats:
                            Xd = (Xd - mu_train) / std_train
                        Z_r = Xd @ V_init

                    if len(idx) >= self.kp:
                        centers_r = self._fast_kmeans_centers_r(Z_r, self.kp, rng)
                    else:
                        reps = int(np.ceil(self.kp / max(1, len(idx))))
                        centers_r = np.tile(Z_r, (reps, 1))[:self.kp]
                new_u.append(centers_r)

            stacked_u = np.vstack(new_u).astype(np.float32)
            u_n2 = np.linalg.norm(stacked_u, axis=1, keepdims=True).clip(min=1e-8)
            stacked_u = stacked_u * np.minimum(1.0, self.proto_bound / u_n2)
            self.U_proto.data.copy_(torch.from_numpy(stacked_u).to(self.U_proto.device))

        if build_corr and self.gates.eta_stab > 0.0:
            src, dst, cw = build_correlation_edges(X_train, seed=seed)
            self.gates.set_correlation_edges(src, dst, cw)

    def compute_adaptive_beta(self, A):
        """
        Computes detached sample-adaptive inverse temperature beta(x_i) in [beta_min, beta_max <= 15].
        """
        B = A.shape[0]
        if not self.adaptive_beta:
            return torch.full((B, 1), float(self.beta), device=A.device, dtype=A.dtype)

        with torch.no_grad():
            rho = A.detach().max(dim=1).values.clamp(0.0, 1.0)
            return (self.beta_min + (self.beta_max - self.beta_min) * rho).unsqueeze(1)

    def subspace_task_head_forward(self, X, z, feature_stds=None):
        """
        Evaluates subspace MLP head W_1 = U_head V^T on sparse COO slices (zero-preserving)
        or centered standardized dense inputs without materializing [B, D] or [H, D] tensors.
        """
        if X.is_sparse:
            X_c = X.coalesce() if not X.is_coalesced() else X
            s_vec = (1.0 / torch.sqrt(feature_stds + 1e-8)) if feature_stds is not None else torch.ones_like(z)
            V_z = self.V * (z * s_vec).unsqueeze(1)
            Q = torch.sparse.mm(X_c, V_z)
        else:
            Q = torch.mm(X * z, self.V)
        h = torch.mm(Q, self.U_head.t()) + self.head_bias.unsqueeze(0)
        return self.task_head(h)

    def _compute_pairwise_distances(self, X, z, feature_stds, active_mass):
        """
        Computes subspace-factorized distances (bounded cosine or centered Euclidean L2) in [B, K_base]
        strictly in 2D via sparse-dense matrix products and r x r Gram matrices.
        """
        eps = 1e-8
        inv_sqrt_sigma = (1.0 / torch.sqrt(feature_stds + eps)) if feature_stds is not None else torch.ones_like(z)

        if self.similarity_mode == "cosine":
            z_sq = z.square()
            if X.is_sparse:
                X_c = X.coalesce() if not X.is_coalesced() else X
                X_sq = torch.sparse_coo_tensor(
                    X_c.indices(), X_c.values().square(), size=X_c.shape, check_invariants=False
                ).coalesce()
                Q_fr = torch.sparse.mm(X_c, self.V * (z_sq * inv_sqrt_sigma).unsqueeze(1))
                norm_X = torch.sqrt(
                    torch.sparse.mm(X_sq, (z_sq * inv_sqrt_sigma.square()).unsqueeze(1)).clamp(min=0.0) + 1e-12
                )
            else:
                X_s = X * inv_sqrt_sigma
                Q_fr = torch.mm(X_s * z_sq, self.V)
                norm_X = torch.sqrt(torch.sum((X_s * z).square(), dim=-1, keepdim=True).clamp(min=0.0) + 1e-12)

            M_base = torch.mm(Q_fr, self.U_proto.t())
            Vz = self.V * z.unsqueeze(1)
            G_z = torch.mm(Vz.t(), Vz)
            norm_P = torch.sqrt(
                torch.sum(torch.mm(self.U_proto, G_z) * self.U_proto, dim=1).clamp(min=0.0) + 1e-12
            ).unsqueeze(0)
            cos_sim = M_base / (norm_X * norm_P + eps)
            return torch.clamp(1.0 - cos_sim, min=0.0, max=2.0)

        # Normalized Euclidean L2 distance: D_z^2 = (||x||_z^2 + ||p||_z^2 - 2 <x, p>_z) / active_mass
        V_sz = self.V * torch.sqrt(z.clamp(min=1e-8)).unsqueeze(1)
        G_sz = torch.mm(V_sz.t(), V_sz)
        norm_P = torch.sum(torch.mm(self.U_proto, G_sz) * self.U_proto, dim=1).unsqueeze(0)

        if X.is_sparse:
            X_c = X.coalesce() if not X.is_coalesced() else X
            X_sq = torch.sparse_coo_tensor(
                X_c.indices(), X_c.values().square(), size=X_c.shape, check_invariants=False
            ).coalesce()
            Q_fr = torch.sparse.mm(X_c, self.V * (z * inv_sqrt_sigma).unsqueeze(1))
            norm_X = torch.sparse.mm(X_sq, (z * inv_sqrt_sigma.square()).unsqueeze(1))
        else:
            X_s = X * inv_sqrt_sigma
            Q_fr = torch.mm(X_s * z, self.V)
            norm_X = torch.matmul(X_s.square(), z).unsqueeze(1)

        M_base = torch.mm(Q_fr, self.U_proto.t())
        return torch.clamp((norm_X + norm_P - 2.0 * M_base) / active_mass, min=0.0)

    def compute_fuzzy_rough_loss(
        self,
        X,
        y,
        z,
        feature_stds=None,
        detach_omega=True,
        use_masked_lse=True,
    ):
        if detach_omega:
            active_mass = self.gates.running_norm_mass.clamp(min=1.0)
        else:
            active_mass = torch.sum(z).clamp(min=1.0)

        d_z = self._compute_pairwise_distances(X, z, feature_stds, active_mass)
        if self.similarity_mode == "cosine":
            A = torch.exp(-self.cos_alpha * d_z)
        else:
            A = torch.exp(-0.5 * d_z)

        beta_vec = self.compute_adaptive_beta(A)

        B = X.shape[0]
        same_mask = (y.unsqueeze(1) == self.proto_labels.unsqueeze(0))
        diff_mask = ~same_mask

        mu_in = torch.zeros(B, device=A.device, dtype=A.dtype)
        mu_out = torch.zeros(B, device=A.device, dtype=A.dtype)

        if use_masked_lse:
            has_same = same_mask.any(dim=1)
            has_diff = diff_mask.any(dim=1)
            clamp_val = -1e4
            beta_A = beta_vec * A
            if torch.any(has_same):
                masked_same = beta_A[has_same].masked_fill(~same_mask[has_same], clamp_val)
                mu_in[has_same] = (1.0 / beta_vec[has_same, 0]) * torch.logsumexp(masked_same, dim=1)
            if torch.any(has_diff):
                masked_diff = beta_A[has_diff].masked_fill(~diff_mask[has_diff], clamp_val)
                mu_out[has_diff] = (1.0 / beta_vec[has_diff, 0]) * torch.logsumexp(masked_diff, dim=1)
        else:
            w = torch.softmax(beta_vec * A, dim=1)
            mu_in = torch.sum(w * A * same_mask.float(), dim=1)
            mu_out = torch.sum(w * A * diff_mask.float(), dim=1)

        mu_exact = torch.clamp(mu_in - mu_out, min=0.0, max=1.0)
        mu_opt = 0.5 * (1.0 + mu_in - mu_out) if self.smooth_margin else mu_exact
        l_fr = 1.0 - torch.mean(mu_opt)
        return l_fr, mu_exact

    def forward(
        self, X, y=None, feature_stds=None,
        normalize_l0=True, compute_task_head=True, lambda_0=1.0, eta_stab=None,
    ):
        if X.is_sparse and feature_stds is None:
            raise ValueError("Sparse COO forward requires feature_stds.")
        z = self.gates.sample_gates()
        logits = self.subspace_task_head_forward(X, z, feature_stds) if compute_task_head else None

        if self.training and y is not None:
            std_arg = feature_stds if X.is_sparse else None
            l_fr, _ = self.compute_fuzzy_rough_loss(X, y, z, std_arg)
            l_0 = self.gates.get_sparsity_loss(normalize_dim=normalize_l0, lambda_0=lambda_0, eta_stab=eta_stab)
            return logits, l_fr, l_0, z

        return logits, z


def fit_diff_frs_fold(
    X_train,
    y_train,
    num_epochs: int = 25,
    batch_size: int = 128,
    lr: float = 0.03,
    gate_lr: float = 0.08,
    lambda_ce: float = 0.10,
    lambda_fr: float = 1.0,
    lambda_0: float = 0.05,
    eta_stab: float = 0.5,
    subspace_rank: int = 64,
    similarity_mode: str = "cosine",
    beta: float = 10.0,
    beta_min: float = 3.0,
    beta_max: float = 15.0,
    adaptive_beta: bool = True,
    kp_per_class: int = 5,
    proto_bound: float = 5.0,
    normalize_l0: bool = True,
    freeze_V: bool = True,
    group_dedup: bool = True,
    corr_thresh: float = 0.80,
    max_batches_per_epoch: int = None,
    target_k: int = None,
    seed: int = 42,
):
    """Leak-free fold trainer for the unified Diff-FRS-Landmark architecture."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if similarity_mode is None:
        similarity_mode = select_regime_metric(X_train)

    n_samples, n_features = X_train.shape
    classes = np.unique(y_train)
    n_classes = len(classes)
    y_map = {int(c): idx for idx, c in enumerate(classes)}
    y_idx = np.array([y_map[int(v)] for v in y_train], dtype=np.int64)

    sparse_mode = issparse(X_train)
    if sparse_mode:
        mu_train = np.asarray(X_train.mean(axis=0)).ravel().astype(np.float32)
        ex2 = np.asarray(X_train.power(2).mean(axis=0)).ravel().astype(np.float32)
        std_train = np.sqrt(np.maximum(ex2 - mu_train ** 2, 1e-6)).astype(np.float32)
    else:
        X_arr = X_train if (isinstance(X_train, np.ndarray) and X_train.dtype == np.float32) else np.asarray(X_train, dtype=np.float32)
        mu_train = X_arr.mean(axis=0)
        std_train = np.maximum(X_arr.std(axis=0), 1e-4)

    mu_t = torch.tensor(mu_train, dtype=torch.float32)
    std_t = torch.tensor(std_train, dtype=torch.float32)

    model = DiffFRSLandmark(
        num_features=n_features,
        num_classes=n_classes,
        kp_per_class=kp_per_class,
        subspace_rank=subspace_rank,
        similarity_mode=similarity_mode,
        eta_stab=eta_stab,
        beta=beta,
        beta_min=beta_min,
        beta_max=beta_max,
        adaptive_beta=adaptive_beta,
        proto_bound=proto_bound,
        freeze_V=freeze_V,
    )
    model.initialize_prototypes_from_train(
        X_train, y_idx, mu_train=mu_train, std_train=std_train, seed=seed,
        build_corr=(eta_stab > 0.0), init_subspace=True,
    )

    loader = SparseCOOBatchLoader(
        X_train if sparse_mode else ((X_arr - mu_train) / std_train),
        y_idx,
        batch_size=batch_size,
        shuffle=True,
        drop_single=True,
        max_batches=max_batches_per_epoch,
        seed=seed,
    )

    use_task_head = lambda_ce > 0.0
    sub_params = [model.U_proto] if freeze_V else [model.V, model.U_proto]
    if use_task_head:
        sub_params.extend([model.U_head, model.head_bias, *model.task_head.parameters()])

    opt = torch.optim.Adam([
        {"params": [model.gates.log_alpha], "lr": gate_lr},
        {"params": sub_params, "lr": lr},
    ])
    ce_loss = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    epoch_times = []
    for _ in range(num_epochs):
        ep_t0 = time.perf_counter()
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            logits, l_fr, l_0, _ = model(
                bx, by, std_t if sparse_mode else None,
                normalize_l0=normalize_l0,
                compute_task_head=use_task_head,
                lambda_0=lambda_0,
                eta_stab=eta_stab,
            )
            loss = lambda_fr * l_fr + l_0
            if lambda_ce > 0.0 and logits is not None:
                loss = loss + lambda_ce * ce_loss(logits, by)
            loss.backward()
            opt.step()
            model.project_prototypes()
        epoch_times.append(time.perf_counter() - ep_t0)

    total_ms = (time.perf_counter() - t0) * 1000.0
    model.eval()
    z_det = model.gates.deterministic_gates().numpy()
    log_a = model.gates.log_alpha.detach().numpy()
    ranking_score = z_det + 1e-3 * log_a
    if group_dedup:
        ranks = group_aware_rank_and_dedup(X_train, ranking_score, z_det=z_det, k_pool=min(n_features, 400), corr_thresh=corr_thresh, seed=seed)
    else:
        ranks = np.argsort(ranking_score)[::-1].tolist()

    selected = np.where(z_det > 0.5)[0].tolist()
    if target_k is not None:
        selected = ranks[:min(target_k, n_features)]
    elif not selected:
        selected = ranks[:max(1, min(20, n_features))]

    return {
        "model": model,
        "mu_t": mu_t,
        "std_t": std_t,
        "selected": sorted(selected),
        "ranks": ranks,
        "gates": z_det,
        "time_ms": total_ms,
        "sec_per_epoch": float(np.mean(epoch_times)),
        "ortho_drift": model.orthogonality_drift(),
    }
