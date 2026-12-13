"""
Diff-FRS-Landmark: Differentiable Fuzzy-Rough Feature Selection
via Matrix-Factorized Prototype Surrogates and Finite-Sample Calibrated Boundary Memory.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import issparse
from sklearn.cluster import KMeans


class HardConcreteGate(nn.Module):
    """
    Continuous relaxation of L0 feature gates via Hard-Concrete distribution.
    Features detached moving-average mass tracking to guarantee Theorem 2 monotonicity.
    """
    def __init__(self, num_features, init_mean=0.5, tau=0.5, gamma=-0.1, zeta=1.1, ema_decay=0.95):
        super().__init__()
        self.tau = tau
        self.gamma = gamma
        self.zeta = zeta
        self.ema_decay = ema_decay

        init_val = np.log(init_mean) - np.log(1.0 - init_mean)
        self.log_alpha = nn.Parameter(torch.full((num_features,), init_val, dtype=torch.float32))
        self.register_buffer("running_norm_mass", torch.tensor(float(num_features * init_mean)))

    def forward(self, x):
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

        return x * z, z

    def get_sparsity_loss(self):
        term = self.log_alpha - self.tau * np.log(-self.gamma / self.zeta)
        return torch.sum(torch.sigmoid(term))


class DiffFRSLandmark(nn.Module):
    """
    Diff-FRS-Landmark (Camera-Ready Production Build):
    - Native support for dense mini-batches sliced from torch.sparse_coo_tensor
    - Exact inverse square root feature scaling (1/sqrt(sigma))
    - Leak-free LogSumExp masking via exact tensor logical inverse masking
    - Formally detached FIFO boundary buffer (B_proto) eliminating computation graph leakage
    - Explicit outer-loop epoch reset protocol (model.reset_epoch_boundary_buffer)
    """
    def __init__(self, num_features, num_classes, kp_per_class=5, buffer_size=100, hidden_dim=64, beta=10.0):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.kp = kp_per_class
        self.total_base_protos = num_classes * kp_per_class
        self.buffer_size = buffer_size
        self.beta = beta

        # 1. Learnable Feature Gates
        self.gates = HardConcreteGate(num_features)

        # 2. Base Centroid Prototypes [K_base, D]
        self.prototypes = nn.Parameter(torch.randn(self.total_base_protos, num_features))
        proto_labels = []
        for c in range(num_classes):
            proto_labels.extend([c] * kp_per_class)
        self.register_buffer("proto_labels", torch.tensor(proto_labels, dtype=torch.long))

        # 3. Dynamic Boundary Buffer (B_proto)
        self.register_buffer("boundary_protos", torch.empty(0, num_features))
        self.register_buffer("boundary_labels", torch.empty(0, dtype=torch.long))

        # 4. Decoupled Downstream Task Head
        self.task_head = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )

    def reset_epoch_boundary_buffer(self):
        """
        CRITICAL: Must be explicitly invoked at the start of EVERY epoch
        in the outer training loop to guarantee absolute epoch isolation.
        """
        self.boundary_protos = torch.empty(0, self.num_features, device=self.prototypes.device)
        self.boundary_labels = torch.empty(0, dtype=torch.long, device=self.prototypes.device)

    def initialize_prototypes_from_train(self, X_train, y_train, mu_train=None, std_train=None):
        """
        Zero-leakage base prototype fitting strictly on inner training partition.
        Supports both dense numpy arrays and scipy sparse matrices.
        """
        with torch.no_grad():
            new_protos = []
            for c in range(self.num_classes):
                idx = np.where(y_train == c)[0]
                if len(idx) == 0:
                    centers = np.zeros((self.kp, self.num_features), dtype=np.float32)
                elif len(idx) >= self.kp:
                    # Subsample large classes for fast KMeans initialization
                    sub_idx = idx[:2000] if len(idx) > 2000 else idx
                    X_sub = X_train[sub_idx].toarray() if issparse(X_train) else np.asarray(X_train[sub_idx], dtype=np.float32)
                    if mu_train is not None and std_train is not None:
                        X_sub = (X_sub - mu_train) / std_train
                    kmeans = KMeans(n_clusters=self.kp, n_init=5, random_state=42)
                    kmeans.fit(X_sub)
                    centers = kmeans.cluster_centers_
                else:
                    X_sub = X_train[idx].toarray() if issparse(X_train) else np.asarray(X_train[idx], dtype=np.float32)
                    if mu_train is not None and std_train is not None:
                        X_sub = (X_sub - mu_train) / std_train
                    reps = int(np.ceil(self.kp / max(1, len(idx))))
                    centers = np.tile(X_sub, (reps, 1))[:self.kp]
                new_protos.append(centers)
            stacked = np.vstack(new_protos).astype(np.float32)

            target_tensor = torch.from_numpy(stacked).to(dtype=torch.float32, device=self.prototypes.device)
            self.prototypes.data.copy_(target_tensor)
            self.reset_epoch_boundary_buffer()

    def update_boundary_buffer(self, X_batch, y_batch, mu_lower):
        """
        Maintains top-M ambiguous boundary instances.
        Formally detaches computational graphs (grad_X = 0) to eliminate graph persistence.
        """
        if not self.training:
            return
        boundary_mask = (mu_lower > 0.001) & (mu_lower < 0.999)
        if not torch.any(boundary_mask):
            return

        conflicting_x = X_batch[boundary_mask].detach()
        conflicting_y = y_batch[boundary_mask].detach()

        updated_protos = torch.cat([self.boundary_protos, conflicting_x], dim=0)
        updated_labels = torch.cat([self.boundary_labels, conflicting_y], dim=0)

        if updated_protos.shape[0] > self.buffer_size:
            updated_protos = updated_protos[-self.buffer_size:]
            updated_labels = updated_labels[-self.buffer_size:]

        self.boundary_protos = updated_protos
        self.boundary_labels = updated_labels

    def compute_fuzzy_rough_loss(self, X, y, z, feature_stds):
        eps = 1e-8
        inv_sigma = 1.0 / torch.sqrt(feature_stds + eps)

        X_s = X * inv_sigma
        P_base_s = self.prototypes * inv_sigma

        if self.boundary_protos.shape[0] > 0:
            P_bound_s = self.boundary_protos * inv_sigma
            P_all = torch.cat([P_base_s, P_bound_s], dim=0)
            all_labels = torch.cat([self.proto_labels, self.boundary_labels], dim=0)
        else:
            P_all = P_base_s
            all_labels = self.proto_labels

        # 1. 2D Matrix Factorization (VRAM Peak: O(B*D + K*D + B*K))
        active_mass = self.gates.running_norm_mass.clamp(min=1.0)
        norm_X = torch.sum((X_s ** 2) * z, dim=-1, keepdim=True)
        norm_P = torch.sum((P_all ** 2) * z, dim=-1, keepdim=True).T
        sqrt_z = torch.sqrt(z.clamp(min=1e-8))
        M_xp = torch.mm(X_s * sqrt_z, (P_all * sqrt_z).T)

        d_z_sq = torch.clamp((norm_X + norm_P - 2.0 * M_xp) / active_mass, min=0.0)
        A = torch.exp(-0.5 * d_z_sq)

        # 2. Leak-Free Masked LogSumExp
        B = X.shape[0]
        same_mask = (y.unsqueeze(1) == all_labels.unsqueeze(0))
        diff_mask = ~same_mask

        mu_in = torch.zeros(B, device=X.device, dtype=X.dtype)
        mu_out = torch.zeros(B, device=X.device, dtype=X.dtype)

        has_same = same_mask.any(dim=1)
        has_diff = diff_mask.any(dim=1)

        clamp_val = -1e4
        if torch.any(has_same):
            masked_A_same = (self.beta * A[has_same]).masked_fill(~same_mask[has_same], clamp_val)
            mu_in[has_same] = (1.0 / self.beta) * torch.logsumexp(masked_A_same, dim=1)

        if torch.any(has_diff):
            masked_A_diff = (self.beta * A[has_diff]).masked_fill(~diff_mask[has_diff], clamp_val)
            mu_out[has_diff] = (1.0 / self.beta) * torch.logsumexp(masked_A_diff, dim=1)

        # 3. Continuous Lukasiewicz T-Norm Conjunction
        mu_lower = torch.clamp(mu_in - mu_out, min=0.0, max=1.0)

        # 4. Refresh Boundary Memory Buffer
        self.update_boundary_buffer(X, y, mu_lower)

        # 5. Dependency Objective
        l_fr = 1.0 - torch.mean(mu_lower)
        return l_fr, mu_lower

    def forward(self, X, y=None, feature_stds=None):
        X_gated, z = self.gates(X)
        logits = self.task_head(X_gated)

        if self.training and y is not None and feature_stds is not None:
            l_fr, _ = self.compute_fuzzy_rough_loss(X, y, z, feature_stds)
            l_0 = self.gates.get_sparsity_loss()
            return logits, l_fr, l_0, z

        return logits, z


def scipy_to_torch_coo(X_sp):
    """Convert scipy sparse matrix to coalesced torch.sparse_coo_tensor."""
    X_coo = X_sp.tocoo()
    indices = torch.tensor(np.vstack([X_coo.row, X_coo.col]), dtype=torch.long)
    values = torch.tensor(X_coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=X_coo.shape).coalesce()


def fit_diff_frs_fold(
    X_train,
    y_train,
    num_epochs: int = 25,
    batch_size: int = 64,
    lr: float = 0.03,
    lambda_fr: float = 1.0,
    lambda_0: float = 0.01,
    kp_per_class: int = 5,
    buffer_size: int = 100,
    target_k: int = None,
    seed: int = 42,
):
    """
    Leak-free fold trainer for Diff-FRS-Landmark.
    Fits standardization (mu_train, sigma_train) and KMeans prototypes strictly on X_train.
    Supports both dense np.ndarray and scipy.sparse matrices (via torch.sparse_coo_tensor slicing).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_samples, n_features = X_train.shape
    classes = np.unique(y_train)
    n_classes = len(classes)
    # Remap labels to 0..C-1 safely
    y_map = {int(c): idx for idx, c in enumerate(classes)}
    y_idx = np.array([y_map[int(v)] for v in y_train], dtype=np.int64)

    sparse_mode = issparse(X_train)
    if sparse_mode:
        # Compute per-feature mean and std directly on sparse training fold without densifying N x D
        mu_train = np.asarray(X_train.mean(axis=0)).ravel().astype(np.float32)
        ex2 = np.asarray(X_train.power(2).mean(axis=0)).ravel().astype(np.float32)
        var_train = np.maximum(ex2 - mu_train ** 2, 1e-6)
        std_train = np.sqrt(var_train).astype(np.float32)
        X_csr = X_train.tocsr()
    else:
        X_arr = np.asarray(X_train, dtype=np.float32)
        mu_train = X_arr.mean(axis=0)
        std_train = np.maximum(X_arr.std(axis=0), 1e-4)

    mu_t = torch.tensor(mu_train, dtype=torch.float32)
    std_t = torch.tensor(std_train, dtype=torch.float32)
    y_t = torch.tensor(y_idx, dtype=torch.long)

    model = DiffFRSLandmark(
        num_features=n_features,
        num_classes=n_classes,
        kp_per_class=kp_per_class,
        buffer_size=buffer_size,
    )
    model.initialize_prototypes_from_train(X_train, y_idx, mu_train=mu_train, std_train=std_train)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    epoch_times = []
    for epoch in range(num_epochs):
        ep_t0 = time.perf_counter()
        model.reset_epoch_boundary_buffer()
        model.train()

        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            b_idx = perm[start:start + batch_size]
            if len(b_idx) <= 1:
                continue
            if sparse_mode:
                bx_sp = scipy_to_torch_coo(X_csr[b_idx])
                bx_dense = bx_sp.to_dense()
            else:
                bx_dense = torch.from_numpy(X_arr[b_idx])

            bx = (bx_dense - mu_t) / std_t
            by = y_t[b_idx]

            opt.zero_grad()
            logits, l_fr, l_0, _ = model(bx, by, std_t)
            loss = ce_loss(logits, by) + lambda_fr * l_fr + lambda_0 * l_0
            loss.backward()
            opt.step()
        epoch_times.append(time.perf_counter() - ep_t0)

    total_ms = (time.perf_counter() - t0) * 1000.0
    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(model.gates.log_alpha)
        z_det = torch.clamp(s * (model.gates.zeta - model.gates.gamma) + model.gates.gamma, 0.0, 1.0).numpy()

    selected = np.where(z_det > 0.5)[0].tolist()
    if not selected:
        k_fb = target_k if target_k is not None else max(1, min(10, n_features))
        selected = np.argsort(z_det)[::-1][:k_fb].tolist()
    elif target_k is not None and len(selected) > target_k:
        selected = sorted(selected, key=lambda j: -z_det[j])[:target_k]

    return {
        "selected": sorted(selected),
        "gates": z_det,
        "time_ms": total_ms,
        "sec_per_epoch": float(np.mean(epoch_times)),
    }
