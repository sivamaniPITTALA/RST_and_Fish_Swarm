"""
Diff-FRS-Landmark: Differentiable Fuzzy-Rough Feature Selection
via Matrix-Factorized Prototype Surrogates and Time-Decayed Boundary Memory.

Architectural pillars:
  1. Exponential time-decayed A-Res reservoir sampling for B_proto
  2. Sample-adaptive inverse temperature beta(x_i) in [beta_min, beta_max]
  3. End-to-end sparse COO mini-batch slicing without dense [B, D] allocation
  4. Stop-gradient EMA mass normalization (tilde_Omega_t) & NaN-safe masked LogSumExp
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import issparse
from sklearn.cluster import KMeans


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


class HardConcreteGate(nn.Module):
    """
    Continuous relaxation of L0 feature gates via Hard-Concrete distribution.
    Tracks stop-gradient exponential moving average mass (tilde_Omega_t).
    """
    def __init__(self, num_features, init_mean=0.5, tau=0.5, gamma=-0.1, zeta=1.1, ema_decay=0.95):
        super().__init__()
        self.num_features = num_features
        self.tau = tau
        self.gamma = gamma
        self.zeta = zeta
        self.ema_decay = ema_decay

        init_val = np.log(init_mean) - np.log(1.0 - init_mean)
        self.log_alpha = nn.Parameter(torch.full((num_features,), init_val, dtype=torch.float32))
        self.register_buffer("running_norm_mass", torch.tensor(float(num_features * init_mean)))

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

    def get_sparsity_loss(self, normalize_dim=False):
        term = self.log_alpha - self.tau * np.log(-self.gamma / self.zeta)
        loss = torch.sum(torch.sigmoid(term))
        return loss / float(self.num_features) if normalize_dim else loss


class DiffFRSLandmark(nn.Module):
    """
    Diff-FRS-Landmark:
    - Exponential time-decayed A-Res reservoir sampling for B_proto
    - Sample-adaptive inverse temperature beta(x_i) in [beta_min, beta_max]
    - Sparse COO mini-batch algebra avoiding dense [B, D] allocations
    - Stop-gradient EMA mass tilde_Omega_t and NaN-safe -10^4 masked LogSumExp
    """
    def __init__(
        self,
        num_features,
        num_classes,
        kp_per_class=5,
        buffer_size=100,
        hidden_dim=64,
        beta=10.0,
        beta_min=2.0,
        beta_max=20.0,
        adaptive_beta=True,
        beta_mode="density",
        gamma_decay=0.85,
        residual_weight=0.5,
        proto_bound=5.0,
        smooth_margin=True,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.kp = kp_per_class
        self.total_base_protos = num_classes * kp_per_class
        self.buffer_size = buffer_size
        self.beta = beta
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.adaptive_beta = adaptive_beta
        self.beta_mode = beta_mode
        self.gamma_decay = gamma_decay
        self.residual_weight = residual_weight
        self.proto_bound = proto_bound
        self.smooth_margin = smooth_margin

        # 1. Learnable Feature Gates
        self.gates = HardConcreteGate(num_features)

        # 2. Bounded Base Centroid Prototypes [K_base, D] (standardized feature space)
        self.prototypes = nn.Parameter(torch.randn(self.total_base_protos, num_features))
        proto_labels = []
        for c in range(num_classes):
            proto_labels.extend([c] * kp_per_class)
        self.register_buffer("proto_labels", torch.tensor(proto_labels, dtype=torch.long))

        # 3. Time-Decayed Weighted Reservoir Boundary Buffer (B_proto)
        self.register_buffer("boundary_protos", torch.empty(0, num_features))
        self.register_buffer("boundary_labels", torch.empty(0, dtype=torch.long))
        self.register_buffer("boundary_weights", torch.empty(0, dtype=torch.float32))
        self.register_buffer("boundary_log_keys", torch.empty(0, dtype=torch.float32))

        # 4. Auxiliary Downstream Classification Head
        self.task_head = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )

    def decay_boundary_buffer(self, decay_factor=None):
        """Applies exponential temporal decay to reservoir priority weights and A-Res keys."""
        if self.boundary_weights.numel() == 0:
            return
        factor = float(self.gamma_decay if decay_factor is None else decay_factor)
        factor = max(1e-4, min(1.0, factor))
        with torch.no_grad():
            self.boundary_weights.mul_(factor).clamp_(min=1e-6)
            # In A-Res: k = u^(1/w) -> log(k) = log(u)/w; decaying w <- factor*w scales log(k) <- log(k)/factor
            self.boundary_log_keys.div_(factor)

    def reset_epoch_boundary_buffer(self, hard: bool = False):
        """
        Soft exponential time-decay step across epochs for continuous reservoir adaptation
        (pass hard=True only to explicitly wipe buffer at fold boundaries).
        """
        if hard:
            dev = self.prototypes.device
            self.boundary_protos = torch.empty(0, self.num_features, device=dev)
            self.boundary_labels = torch.empty(0, dtype=torch.long, device=dev)
            self.boundary_weights = torch.empty(0, dtype=torch.float32, device=dev)
            self.boundary_log_keys = torch.empty(0, dtype=torch.float32, device=dev)
        else:
            self.decay_boundary_buffer(self.gamma_decay)

    def project_prototypes(self):
        """Enforces ||P_base||_inf <= R_p after gradient steps."""
        with torch.no_grad():
            self.prototypes.data.clamp_(-self.proto_bound, self.proto_bound)

    def initialize_prototypes_from_train(self, X_train, y_train, mu_train=None, std_train=None, seed=42):
        """
        Zero-leakage base prototype fitting strictly on inner training partition.
        Subsamples uniformly up to 2,000 samples per class so KMeans cost is O(1) in N.
        """
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            new_protos = []
            for c in range(self.num_classes):
                idx = np.where(y_train == c)[0]
                if len(idx) == 0:
                    centers = np.zeros((self.kp, self.num_features), dtype=np.float32)
                elif len(idx) >= self.kp:
                    sub_idx = rng.choice(idx, size=2000, replace=False) if len(idx) > 2000 else idx
                    X_sub = X_train[sub_idx].toarray() if issparse(X_train) else np.asarray(X_train[sub_idx], dtype=np.float32)
                    if mu_train is not None and std_train is not None:
                        X_sub = (X_sub - mu_train) / std_train
                    kmeans = KMeans(n_clusters=self.kp, n_init=3, random_state=seed)
                    kmeans.fit(X_sub)
                    centers = kmeans.cluster_centers_
                else:
                    X_sub = X_train[idx].toarray() if issparse(X_train) else np.asarray(X_train[idx], dtype=np.float32)
                    if mu_train is not None and std_train is not None:
                        X_sub = (X_sub - mu_train) / std_train
                    reps = int(np.ceil(self.kp / max(1, len(idx))))
                    centers = np.tile(X_sub, (reps, 1))[:self.kp]
                new_protos.append(centers)
            stacked = np.clip(np.vstack(new_protos).astype(np.float32), -self.proto_bound, self.proto_bound)

            target_tensor = torch.from_numpy(stacked).to(dtype=torch.float32, device=self.prototypes.device)
            self.prototypes.data.copy_(target_tensor)
            self.reset_epoch_boundary_buffer(hard=True)

    @staticmethod
    def _extract_sparse_rows_standardized(X_coo, row_indices, mu_train, std_train):
        """
        Materializes ONLY the small candidate subset of sparse rows (m <= M_buf)
        standardized as (X_row - mu_train) / std_train, never densifying the full [B, D] batch.
        """
        m = int(row_indices.numel())
        D = X_coo.shape[1]
        out = (-mu_train / std_train).unsqueeze(0).expand(m, D).clone()
        X_c = X_coo.coalesce() if not X_coo.is_coalesced() else X_coo
        coo_idx = X_c.indices()
        coo_val = X_c.values()

        # Map original batch row -> compact candidate index 0..m-1
        B = X_coo.shape[0]
        row_map = torch.full((B,), -1, dtype=torch.long, device=X_coo.device)
        row_map[row_indices] = torch.arange(m, dtype=torch.long, device=X_coo.device)
        mapped = row_map[coo_idx[0]]
        keep = mapped >= 0
        if torch.any(keep):
            r_sel = mapped[keep]
            c_sel = coo_idx[1][keep]
            v_sel = coo_val[keep] / std_train[c_sel]
            out.index_put_((r_sel, c_sel), v_sel, accumulate=True)
        return out

    def update_boundary_buffer(
        self,
        X_batch,
        y_batch,
        mu_exact,
        ce_residuals=None,
        mu_train=None,
        std_train=None,
        step_decay=0.98,
    ):
        """
        Updates B_proto using exponential time-decayed weighted reservoir sampling (A-Res).
        Combines temporal recency (gamma_decay) and boundary uncertainty / prediction residual,
        keeping grad_X(B_proto) = 0 and |B_proto| <= M_buf.
        """
        if not self.training or self.buffer_size <= 0:
            return

        # Mild intra-epoch temporal decay so newer streaming boundary samples gain relative priority
        if step_decay < 1.0 and self.boundary_weights.numel() > 0:
            self.decay_boundary_buffer(step_decay)

        with torch.no_grad():
            boundary_mask = (mu_exact > 0.001) & (mu_exact < 0.999)
            if not torch.any(boundary_mask):
                return

            cand_idx = torch.where(boundary_mask)[0]
            # Priority weight w_i: boundary uncertainty (peaks at mu=0.5) + optional CE residual
            unc = 1.0 - torch.abs(2.0 * mu_exact[cand_idx].detach() - 1.0)
            w_new = unc
            if ce_residuals is not None:
                res_term = ce_residuals[cand_idx].detach().clamp(min=0.0, max=5.0)
                w_new = w_new + self.residual_weight * res_term
            w_new = w_new.clamp(min=1e-4)

            # Cap per-batch candidate ingestion to buffer_size before densifying sparse rows
            if cand_idx.numel() > self.buffer_size:
                top_local = torch.topk(w_new, k=self.buffer_size).indices
                cand_idx = cand_idx[top_local]
                w_new = w_new[top_local]

            if X_batch.is_sparse:
                if mu_train is None or std_train is None:
                    raise ValueError("mu_train and std_train are required for sparse boundary buffer extraction.")
                conflicting_x = self._extract_sparse_rows_standardized(X_batch, cand_idx, mu_train, std_train).detach()
            else:
                conflicting_x = X_batch[cand_idx].detach()
            conflicting_y = y_batch[cand_idx].detach()

            # A-Res reservoir keys in log-space: log(k_i) = log(u_i) / w_i
            u = torch.rand_like(w_new).clamp(1e-7, 1.0 - 1e-7)
            log_k_new = torch.log(u) / w_new

            if self.boundary_protos.shape[0] > 0:
                updated_protos = torch.cat([self.boundary_protos, conflicting_x], dim=0)
                updated_labels = torch.cat([self.boundary_labels, conflicting_y], dim=0)
                updated_weights = torch.cat([self.boundary_weights, w_new], dim=0)
                updated_log_keys = torch.cat([self.boundary_log_keys, log_k_new], dim=0)
            else:
                updated_protos = conflicting_x
                updated_labels = conflicting_y
                updated_weights = w_new
                updated_log_keys = log_k_new

            if updated_protos.shape[0] > self.buffer_size:
                keep_idx = torch.topk(updated_log_keys, k=self.buffer_size, sorted=False).indices
                updated_protos = updated_protos[keep_idx]
                updated_labels = updated_labels[keep_idx]
                updated_weights = updated_weights[keep_idx]
                updated_log_keys = updated_log_keys[keep_idx]

            self.boundary_protos = updated_protos.detach()
            self.boundary_labels = updated_labels.detach()
            self.boundary_weights = updated_weights.detach()
            self.boundary_log_keys = updated_log_keys.detach()

    def compute_adaptive_beta(self, A, logits=None):
        """
        Computes sample-adaptive inverse temperature beta(x_i) in [beta_min, beta_max].
        High-density / high-certainty ID points sharpen toward beta_max; OOD points soften toward beta_min.
        Returns shape [B, 1] suitable for broadcasting across A [B, K_tot].
        """
        B = A.shape[0]
        if not self.adaptive_beta:
            return torch.full((B, 1), float(self.beta), device=A.device, dtype=A.dtype)

        with torch.no_grad():
            rho = A.detach().max(dim=1).values.clamp(0.0, 1.0)
            if self.beta_mode == "entropy" and logits is not None:
                probs = torch.softmax(logits.detach(), dim=-1).clamp(min=1e-7)
                ent = -torch.sum(probs * torch.log(probs), dim=-1)
                max_ent = max(1e-6, float(np.log(max(2, self.num_classes))))
                score = (1.0 - ent / max_ent).clamp(0.0, 1.0)
            elif self.beta_mode == "hybrid" and logits is not None:
                probs = torch.softmax(logits.detach(), dim=-1).clamp(min=1e-7)
                ent = -torch.sum(probs * torch.log(probs), dim=-1)
                max_ent = max(1e-6, float(np.log(max(2, self.num_classes))))
                cert = (1.0 - ent / max_ent).clamp(0.0, 1.0)
                score = 0.5 * (rho + cert)
            else:
                score = rho

            beta_vec = self.beta_min + (self.beta_max - self.beta_min) * score
            return beta_vec.unsqueeze(1)

    def sparse_task_head_forward(self, X_coo, z, mu_train, std_train):
        """
        Evaluates task_head on sparse COO batch without materializing dense [B, D].
        Matches task_head(((X - mu) / std) * z) algebraically.
        """
        w1 = self.task_head[0].weight  # [H, D]
        b1 = self.task_head[0].bias    # [H]
        inv_std = 1.0 / std_train      # [D]
        a_z = z * inv_std              # [D]
        shift_z = (-mu_train * inv_std) * z  # [D]

        W_eff = (w1 * a_z.unsqueeze(0)).t()  # [D, H]
        X_c = X_coo.coalesce() if not X_coo.is_coalesced() else X_coo
        h = torch.sparse.mm(X_c, W_eff) + (w1 @ shift_z).unsqueeze(0) + b1.unsqueeze(0)
        return self.task_head[1:](h)

    def _compute_2d_distances(self, X, z, feature_stds, active_mass, mu_train=None):
        """
        2D Matrix-Factorized weighted distance matrix D_z^2 in [B, K_tot].
        Supports both dense standardized X and raw sparse COO slices X_coo
        via exact sparse-dense algebra with zero [B, D] dense materialization.
        """
        eps = 1e-8
        inv_sqrt_sigma = 1.0 / torch.sqrt(feature_stds + eps)  # [D]
        has_buf = self.boundary_protos.shape[0] > 0

        # Base prototypes [K_base, D]: compute P_base^2 z and cross terms cleanly
        p_base_s = self.prototypes * inv_sqrt_sigma              # [K_base, D]
        norm_P_base = torch.matmul(p_base_s.square(), z)         # [K_base]

        if has_buf:
            with torch.no_grad():
                b_s = self.boundary_protos * inv_sqrt_sigma      # [M_buf, D]
                b_sq = b_s.square()
            norm_P_buf = torch.matmul(b_sq, z)                   # [M_buf]
            del b_sq
            norm_P = torch.cat([norm_P_base, norm_P_buf], dim=0).unsqueeze(0)
        else:
            norm_P = norm_P_base.unsqueeze(0)

        if X.is_sparse:
            if mu_train is None:
                raise ValueError("mu_train is required for sparse COO distance computation.")
            # Affine map: tilde_X = s * X_raw + c where s = 1 / (sigma * sqrt(sigma + eps)), c = -mu * s
            s = inv_sqrt_sigma / feature_stds
            c = -mu_train * s
            X_c = X.coalesce() if not X.is_coalesced() else X
            X_sq = torch.sparse_coo_tensor(
                X_c.indices(), X_c.values().square(), size=X_c.shape, check_invariants=False
            ).coalesce()

            norm_X = (
                torch.sparse.mm(X_sq, (z * s.square()).unsqueeze(1))
                + torch.sparse.mm(X_c, (2.0 * z * s * c).unsqueeze(1))
                + torch.sum(z * c.square())
            )  # [B, 1]

            # Cross term M_xp = tilde_X @ (P_all * z)^T without storing redundant [K_tot, D] temporaries
            z_s = z * s
            c_z = c * z
            M_base = torch.sparse.mm(X_c, (p_base_s * z_s).t()) + torch.matmul(p_base_s, c_z).unsqueeze(0)
            if has_buf:
                M_buf = torch.sparse.mm(X_c, (b_s * z_s).t()) + torch.matmul(b_s, c_z).unsqueeze(0)
                M_xp = torch.cat([M_base, M_buf], dim=1)
            else:
                M_xp = M_base
        else:
            X_s = X * inv_sqrt_sigma
            norm_X = torch.matmul(X_s.square(), z).unsqueeze(1)  # [B, 1]
            X_z_full = X_s * z
            M_base = torch.mm(X_z_full, p_base_s.t())
            if has_buf:
                M_buf = torch.mm(X_z_full, b_s.t())
                M_xp = torch.cat([M_base, M_buf], dim=1)
            else:
                M_xp = M_base

        return torch.clamp((norm_X + norm_P - 2.0 * M_xp) / active_mass, min=0.0)

    def compute_fuzzy_rough_loss(
        self,
        X,
        y,
        z,
        feature_stds,
        mu_train=None,
        logits=None,
        ce_residuals=None,
        detach_omega=True,
        use_masked_lse=True,
        update_buffer=True,
    ):
        if self.boundary_protos.shape[0] > 0:
            all_labels = torch.cat([self.proto_labels, self.boundary_labels], dim=0)
        else:
            all_labels = self.proto_labels

        if detach_omega:
            active_mass = self.gates.running_norm_mass.clamp(min=1.0)
        else:
            active_mass = torch.sum(z).clamp(min=1.0)

        d_z_sq = self._compute_2d_distances(X, z, feature_stds, active_mass, mu_train=mu_train)
        A = torch.exp(-0.5 * d_z_sq)  # [B, K_tot]

        beta_vec = self.compute_adaptive_beta(A, logits=logits)  # [B, 1]

        B = X.shape[0]
        same_mask = (y.unsqueeze(1) == all_labels.unsqueeze(0))
        diff_mask = ~same_mask

        mu_in = torch.zeros(B, device=A.device, dtype=A.dtype)
        mu_out = torch.zeros(B, device=A.device, dtype=A.dtype)

        if use_masked_lse:
            has_same = same_mask.any(dim=1)
            has_diff = diff_mask.any(dim=1)
            clamp_val = -1e4
            beta_A = beta_vec * A
            if torch.any(has_same):
                masked_A_same = beta_A[has_same].masked_fill(~same_mask[has_same], clamp_val)
                mu_in[has_same] = (1.0 / beta_vec[has_same, 0]) * torch.logsumexp(masked_A_same, dim=1)
            if torch.any(has_diff):
                masked_A_diff = beta_A[has_diff].masked_fill(~diff_mask[has_diff], clamp_val)
                mu_out[has_diff] = (1.0 / beta_vec[has_diff, 0]) * torch.logsumexp(masked_A_diff, dim=1)
        else:
            w = torch.softmax(beta_vec * A, dim=1)
            mu_in = torch.sum(w * A * same_mask.float(), dim=1)
            mu_out = torch.sum(w * A * diff_mask.float(), dim=1)

        mu_exact = torch.clamp(mu_in - mu_out, min=0.0, max=1.0)
        if self.smooth_margin:
            mu_opt = 0.5 * (1.0 + mu_in - mu_out)
        else:
            mu_opt = mu_exact

        if update_buffer and self.training:
            self.update_boundary_buffer(
                X, y, mu_exact,
                ce_residuals=ce_residuals,
                mu_train=mu_train,
                std_train=feature_stds,
            )

        l_fr = 1.0 - torch.mean(mu_opt)
        return l_fr, mu_exact

    def forward(self, X, y=None, feature_stds=None, mu_train=None, normalize_l0=True, compute_task_head=True):
        if X.is_sparse:
            if feature_stds is None or mu_train is None:
                raise ValueError("Sparse COO forward requires mu_train and feature_stds.")
            z = self.gates.sample_gates()
            logits = self.sparse_task_head_forward(X, z, mu_train, feature_stds) if compute_task_head else None
        else:
            X_gated, z = self.gates(X)
            logits = self.task_head(X_gated) if compute_task_head else None

        if self.training and y is not None and feature_stds is not None:
            ce_res = None
            if logits is not None:
                with torch.no_grad():
                    ce_res = F.cross_entropy(logits.detach(), y, reduction="none")
            l_fr, _ = self.compute_fuzzy_rough_loss(
                X, y, z, feature_stds,
                mu_train=mu_train,
                logits=logits,
                ce_residuals=ce_res,
            )
            l_0 = self.gates.get_sparsity_loss(normalize_dim=normalize_l0)
            return logits, l_fr, l_0, z

        return logits, z


def fit_diff_frs_fold(
    X_train,
    y_train,
    num_epochs: int = 25,
    batch_size: int = 128,
    lr: float = 0.03,
    gate_lr: float = 0.08,
    lambda_ce: float = 1.0,
    lambda_fr: float = 1.0,
    lambda_0: float = 0.2,
    beta: float = 10.0,
    beta_min: float = 2.0,
    beta_max: float = 20.0,
    adaptive_beta: bool = True,
    beta_mode: str = "density",
    gamma_decay: float = 0.85,
    kp_per_class: int = 5,
    buffer_size: int = 100,
    proto_bound: float = 5.0,
    normalize_l0: bool = True,
    max_batches_per_epoch: int = None,
    target_k: int = None,
    seed: int = 42,
):
    """
    Leak-free fold trainer for Diff-FRS-Landmark using end-to-end sparse COO slicing
    (when X_train is scipy.sparse), exponential time-decayed boundary reservoir,
    and sample-adaptive inverse temperature beta(x_i).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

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
        buffer_size=buffer_size,
        beta=beta,
        beta_min=beta_min,
        beta_max=beta_max,
        adaptive_beta=adaptive_beta,
        beta_mode=beta_mode,
        gamma_decay=gamma_decay,
        proto_bound=proto_bound,
    )
    model.initialize_prototypes_from_train(X_train, y_idx, mu_train=mu_train, std_train=std_train, seed=seed)

    loader = SparseCOOBatchLoader(
        X_train if sparse_mode else ((X_arr - mu_train) / std_train),
        y_idx,
        batch_size=batch_size,
        shuffle=True,
        drop_single=True,
        max_batches=max_batches_per_epoch,
        seed=seed,
    )

    opt = torch.optim.Adam([
        {"params": [model.gates.log_alpha], "lr": gate_lr},
        {"params": [model.prototypes, *model.task_head.parameters()], "lr": lr},
    ])
    ce_loss = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    epoch_times = []
    use_task_head = (lambda_ce > 0.0) or (adaptive_beta and beta_mode in ("entropy", "hybrid"))
    for _ in range(num_epochs):
        ep_t0 = time.perf_counter()
        model.reset_epoch_boundary_buffer(hard=False)  # Soft exponential decay step
        model.train()

        for bx, by in loader:
            opt.zero_grad()
            logits, l_fr, l_0, _ = model(
                bx, by, std_t,
                mu_train=(mu_t if sparse_mode else None),
                normalize_l0=normalize_l0,
                compute_task_head=use_task_head,
            )
            loss = lambda_fr * l_fr + lambda_0 * l_0
            if lambda_ce > 0.0 and logits is not None:
                loss = loss + lambda_ce * ce_loss(logits, by)
            loss.backward()
            opt.step()
            model.project_prototypes()

        epoch_times.append(time.perf_counter() - ep_t0)

    total_ms = (time.perf_counter() - t0) * 1000.0
    model.eval()
    z_det = model.gates.deterministic_gates().numpy()

    selected = np.where(z_det > 0.5)[0].tolist()
    if not selected:
        k_fb = target_k if target_k is not None else max(1, min(20, n_features))
        selected = np.argsort(z_det)[::-1][:k_fb].tolist()
    elif target_k is not None:
        selected = np.argsort(z_det)[::-1][:min(target_k, n_features)].tolist()

    return {
        "model": model,
        "mu_t": mu_t,
        "std_t": std_t,
        "selected": sorted(selected),
        "gates": z_det,
        "time_ms": total_ms,
        "sec_per_epoch": float(np.mean(epoch_times)),
    }
