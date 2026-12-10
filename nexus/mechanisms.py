"""NEXUS Mechanism Discovery Organ & Reusable Template Library (World V4).

Upgrades NEXUS from pairwise edges to first-class higher-order and conditional
Mechanisms operating strictly on unsupervised bound entity trajectories (ZERO oracle
access):

  - SharedSubspaceProjector:  Extracts the global unsupervised dynamical subspace
                              V_shared [obs_dim, r] via pooled SVD across all entities.
  - MechanismTemplate:        Reusable canonical operator core stored with provenance
                              and transfer acceptance/rejection history.
  - MechanismTemplateLibrary: Manages crystallized templates for few-shot transfer with
                              strict held-out validation gating (negative-transfer safe).
  - MechanismCapsule:         First-class causal mechanism carrying all 8 structural fields:
                              participants, operator, condition, temporal structure,
                              directionality/roles, predictive uncertainty, evidence,
                              and lifecycle (PROVISIONAL -> ESTABLISHED -> DORMANT/INVALIDATED).
  - MechanismDiscoveryEngine: Multi-stage statistical discovery + BIC/held-out-NLL
                              structural competition across PAIRWISE, CONDITIONAL_GATE
                              (SVD-initialized Variable Projection!), BILINEAR_SYNERGY,
                              and REUSED_TEMPLATE candidates.
  - NEXUSMechanismOrganism:   Integrates NEXUSOrganismV2's unsupervised entity binding
                              with MechanismDiscoveryEngine & MechanismTemplateLibrary,
                              supporting exact online forecasting and counterfactual
                              do-intervention rollouts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from nexus.organism import NEXUSConfig, NEXUSOrganismV2


MechanismKind = Literal["PAIRWISE", "CONDITIONAL_GATE", "BILINEAR_SYNERGY", "REUSED_TEMPLATE"]
MechanismLifecycle = Literal["PROVISIONAL", "ESTABLISHED", "DORMANT", "INVALIDATED"]


# =====================================================================
# 1. UNSUPERVISED SHARED DYNAMICAL SUBSPACE PROJECTOR
# =====================================================================
class SharedSubspaceProjector:
    """Projects centered observation vectors x in R^{obs_dim} into a shared unsupervised
    dynamical subspace z in R^{r} (r = 4) via pooled SVD across all bound entities.
    Because all entities share the same physical sensor mixing Q_obs, pooling centered
    trajectories recovers the physical dynamical frame up to a single shared orthogonal
    rotation R in O(r)—enabling cross-entity mechanism template reuse without oracle Q_obs!
    """

    def __init__(self, obs_dim: int = 8, sub_dim: int = 4):
        self.obs_dim = obs_dim
        self.sub_dim = sub_dim
        self.basis: torch.Tensor = torch.eye(obs_dim, sub_dim, dtype=torch.float32)  # [O, r]
        self.fitted: bool = False
        self.explained_variance_ratio: float = 0.0

    def fit(self, X_cent: torch.Tensor) -> None:
        """Fits shared top-r right singular vectors from bound centered history [T, N, O]."""
        flat = X_cent.detach().float().reshape(-1, self.obs_dim)
        flat = flat - flat.mean(dim=0, keepdim=True)
        _, svals, vh = torch.linalg.svd(flat, full_matrices=False)
        self.basis = vh[: self.sub_dim].T.contiguous()  # [O, r]
        var_tot = float(torch.sum(svals * svals).item()) + 1e-8
        var_top = float(torch.sum(svals[: self.sub_dim] ** 2).item())
        self.explained_variance_ratio = var_top / var_tot
        self.fitted = True

    def project(self, x_cent: torch.Tensor) -> torch.Tensor:
        """Projects [..., O] -> [..., r]."""
        return x_cent.float() @ self.basis

    def lift(self, z: torch.Tensor) -> torch.Tensor:
        """Lifts [..., r] -> [..., O]."""
        return z.float() @ self.basis.T

    def orthogonal_residual(self, x_cent: torch.Tensor) -> torch.Tensor:
        """Returns the signature-subspace residual x_cent - lift(project(x_cent))."""
        return x_cent.float() - self.lift(self.project(x_cent))


# =====================================================================
# 2. CONJUGATE BAYESIAN LINEAR & BILINEAR HELPERS
# =====================================================================
def _fit_ridge(
    X: torch.Tensor,
    Y: torch.Tensor,
    ridge: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fits Y ~ X @ W^T with ridge penalty. Returns (W [D, P], param_cov [P, P], noise_cov [D, D])."""
    Xf = X.detach().float()
    Yf = Y.detach().float()
    m, p = Xf.shape
    d = Yf.shape[1]
    xtx = Xf.T @ Xf + ridge * torch.eye(p, dtype=torch.float32)
    param_cov = torch.linalg.inv(xtx)
    w_t = param_cov @ (Xf.T @ Yf)
    resid = Yf - (Xf @ w_t)
    dof = max(3.0, float(m - p))
    noise_cov = (resid.T @ resid) / dof
    noise_cov = 0.5 * (noise_cov + noise_cov.T) + 1e-4 * torch.eye(d, dtype=torch.float32)
    return w_t.T.contiguous(), param_cov, noise_cov


def _eval_gaussian_ll(
    Y_true: torch.Tensor,
    Y_pred: torch.Tensor,
    noise_cov: torch.Tensor,
) -> Tuple[float, float]:
    """Returns (robust held-out Gaussian log-likelihood on Y_true, MSE).

    Blends training noise covariance with empirical held-out residual covariance so
    model selection retains full sensitivity to sharp fit and overfitting while staying
    immune to thin-tail log-likelihood explosions from single heavy-tailed outliers.
    """
    diff = (Y_true - Y_pred).detach().float()
    n_pts, d = diff.shape
    cov_val_emp = (diff.T @ diff) / max(1.0, float(n_pts))
    cov = 0.5 * (noise_cov.detach().float() + cov_val_emp)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=1e-3)
    cov_pd = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
    chol = torch.linalg.cholesky(cov_pd)
    log_det = 2.0 * float(torch.sum(torch.log(torch.diagonal(chol))).item())
    sol = torch.linalg.solve_triangular(chol, diff.T, upper=False)  # [D, N]
    maha = torch.sum(sol * sol, dim=0)
    ll = float(torch.sum(-0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)).item())
    mse = float(torch.mean(diff * diff).item())
    return ll, mse


def _kronecker_features(z_u: torch.Tensor, z_w: torch.Tensor) -> torch.Tensor:
    """Computes flattened outer product vec(z_u x z_w) of shape [..., r*r] from [..., r]."""
    outer = torch.einsum("...i,...j->...ij", z_u.float(), z_w.float())
    return outer.reshape(*z_u.shape[:-1], z_u.shape[-1] * z_w.shape[-1])


def _fit_conditional_gate_varpro(
    Z_self_tr: torch.Tensor,
    Z_driver_tr: torch.Tensor,
    Z_gate_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    W_bilin_init: Optional[torch.Tensor] = None,
    ridge: float = 2e-2,
    n_iters: int = 55,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float, torch.Tensor, torch.Tensor]:
    """Fits conditional threshold-gated operator jointly with self-AR(1) (zero omitted-variable bias!):
        Y_hat = A_self @ z_self + b_self + sigmoid(s * (w_g^T z_gate - b_g)) * (W_driver @ z_driver)
    using SVD tensor-mode initialization + Variable Projection (closed-form optimal [A_self, b_self, W_driver]
    at every step while optimizing the 5 gate parameters).

    Returns (A_self, b_self, W_driver, w_gate_unit, gate_bias, gate_steepness, param_cov, noise_cov).
    """
    m, r = Z_driver_tr.shape
    d = Y_tr.shape[1]
    ones_m = torch.ones(m, 1, dtype=torch.float32)
    eye_p = torch.eye(2 * r + 1, dtype=torch.float32)

    w_init_candidates: List[torch.Tensor] = []
    if W_bilin_init is not None:
        B_3d = W_bilin_init.detach().float().reshape(d, r, r)
        M_gate = B_3d.permute(2, 0, 1).reshape(r, d * r)
        u_svd, _, _ = torch.linalg.svd(M_gate, full_matrices=False)
        wg0 = u_svd[:, 0]
        wg0 = wg0 / (torch.norm(wg0) + 1e-8)
        w_init_candidates.extend([wg0, -wg0])
    else:
        e0 = torch.zeros(r)
        e0[0] = 1.0
        w_init_candidates.extend([e0, -e0])

    def _solve_joint(gates_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xg = Z_driver_tr * gates_1d.unsqueeze(-1)
        Phi = torch.cat([Z_self_tr, ones_m, Xg], dim=-1)  # [M, 2r+1]
        xtx = Phi.T @ Phi + ridge * eye_p
        pcov = torch.linalg.inv(xtx)
        w_t = pcov @ (Phi.T @ Y_tr)  # [2r+1, d]
        return w_t.T.contiguous(), pcov

    best_wg0 = w_init_candidates[0]
    best_init_loss = float("inf")
    for cand_wg in w_init_candidates:
        g0 = torch.sigmoid(4.5 * (Z_gate_tr @ cand_wg))
        W_j0, _ = _solve_joint(g0)
        Phi0 = torch.cat([Z_self_tr, ones_m, Z_driver_tr * g0.unsqueeze(-1)], dim=-1)
        loss0 = float(torch.mean((Y_tr - Phi0 @ W_j0.T) ** 2).item())
        if loss0 < best_init_loss:
            best_init_loss = loss0
            best_wg0 = cand_wg

    w_g_param = (best_wg0.clone() * 4.5).requires_grad_(True)
    b_g_param = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w_g_param, b_g_param], lr=0.12)

    for _ in range(n_iters):
        opt.zero_grad()
        logits = torch.clamp(Z_gate_tr @ w_g_param - b_g_param, -18.0, 18.0)
        gates = torch.sigmoid(logits)
        with torch.no_grad():
            W_j_cur, _ = _solve_joint(gates.detach())
        A_cur = W_j_cur[:, :r]
        b_cur = W_j_cur[:, r]
        W_drv_cur = W_j_cur[:, r + 1 :]
        pred = (Z_self_tr @ A_cur.T) + b_cur.unsqueeze(0) + (Z_driver_tr @ W_drv_cur.T) * gates.unsqueeze(-1)
        reg = 1e-4 * torch.sum(w_g_param * w_g_param) + 1e-4 * (b_g_param * b_g_param)
        loss = F.mse_loss(pred, Y_tr) + reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        steep = max(0.5, min(14.0, float(torch.norm(w_g_param).item())))
        w_unit = w_g_param.detach() / (float(torch.norm(w_g_param).item()) + 1e-8)
        bias_norm = float(b_g_param.detach().item()) / (steep + 1e-8)
        final_gates = torch.sigmoid(torch.clamp(steep * (Z_gate_tr @ w_unit - bias_norm), -18.0, 18.0))
        W_j_fin, param_cov = _solve_joint(final_gates)
        A_fin = W_j_fin[:, :r].contiguous()
        b_fin = W_j_fin[:, r].contiguous()
        W_drv_fin = W_j_fin[:, r + 1 :].contiguous()
        Phi_f = torch.cat([Z_self_tr, ones_m, Z_driver_tr * final_gates.unsqueeze(-1)], dim=-1)
        resid = Y_tr - (Phi_f @ W_j_fin.T)
        dof = max(3.0, float(m - (2 * r + 3)))
        noise_cov = (resid.T @ resid) / dof
        noise_cov = 0.5 * (noise_cov + noise_cov.T) + 1e-4 * torch.eye(d, dtype=torch.float32)

    return A_fin, b_fin, W_drv_fin, w_unit, bias_norm, steep, param_cov, noise_cov


# =====================================================================
# 3. REUSABLE MECHANISM TEMPLATES & LIBRARY
# =====================================================================
@dataclass
class MechanismTemplate:
    """Crystallized reusable causal operator core in the shared unsupervised dynamical basis."""

    template_id: str
    kind: MechanismKind
    core_operator: torch.Tensor            # [r, r*r] for BILINEAR_SYNERGY, [r, r] for CONDITIONAL_GATE/PAIRWISE
    gate_vec: Optional[torch.Tensor] = None
    gate_bias: float = 0.0
    gate_steepness: float = 6.0
    origin_participants: Tuple[Tuple[int, ...], int] = ((), -1)
    origin_val_r2: float = 0.0
    reuse_accept_count: int = 0
    reuse_reject_count: int = 0


class MechanismTemplateLibrary:
    """Stores established mechanism templates and tracks positive reuse vs rejected transfers."""

    def __init__(self) -> None:
        self.templates: Dict[str, MechanismTemplate] = {}
        self._next_id: int = 1

    def register_from_capsule(self, cap: "MechanismCapsule") -> Optional[MechanismTemplate]:
        if cap.kind not in ("BILINEAR_SYNERGY", "CONDITIONAL_GATE"):
            return None
        if cap.kind == "BILINEAR_SYNERGY" and cap.W_bilin is not None:
            tid = f"T{self._next_id}_BILINEAR"
            self._next_id += 1
            tpl = MechanismTemplate(
                template_id=tid,
                kind="BILINEAR_SYNERGY",
                core_operator=cap.W_bilin.detach().clone(),
                origin_participants=(cap.src_slots, cap.dst_slot),
                origin_val_r2=cap.val_r2_gain,
            )
            self.templates[tid] = tpl
            return tpl
        if cap.kind == "CONDITIONAL_GATE" and cap.W_driver is not None and cap.gate_vec is not None:
            tid = f"T{self._next_id}_CONDGATE"
            self._next_id += 1
            tpl = MechanismTemplate(
                template_id=tid,
                kind="CONDITIONAL_GATE",
                core_operator=cap.W_driver.detach().clone(),
                gate_vec=cap.gate_vec.detach().clone(),
                gate_bias=cap.gate_bias,
                gate_steepness=cap.gate_steepness,
                origin_participants=(cap.src_slots, cap.dst_slot),
                origin_val_r2=cap.val_r2_gain,
            )
            self.templates[tid] = tpl
            return tpl
        return None

    def get_by_kind(self, kind: MechanismKind) -> List[MechanismTemplate]:
        return [t for t in self.templates.values() if t.kind == kind]


# =====================================================================
# 4. FIRST-CLASS MECHANISM CAPSULE (ALL 8 STRUCTURAL COMPONENTS)
# =====================================================================
@dataclass
class MechanismCapsule:
    """First-class causal mechanism representing pairwise, conditional-gated,
    higher-order synergistic, or template-reused causal interactions.

    Carries all 8 structural components:
      1. Participants:   src_slots, dst_slot, driver_slot, gate_slot
      2. Operator:       W_lin / W_driver / W_bilin / template_core + adapter_gain
      3. Conditions:     gate_vec, gate_bias, gate_steepness (for CONDITIONAL_GATE)
      4. Temporal:       lags per participant
      5. Directionality: explicit causal role mapping (`roles`)
      6. Uncertainty:    noise_cov, param_cov, calibrated confidence
      7. Evidence:       val_r2_gain, delta_bic, val_mse, supported_steps, contradicted_steps
      8. Lifecycle:      status (PROVISIONAL -> ESTABLISHED -> DORMANT / INVALIDATED), age
    """

    mech_id: int
    kind: MechanismKind
    # 1. Participants
    src_slots: Tuple[int, ...]
    dst_slot: int
    driver_slot: Optional[int] = None
    gate_slot: Optional[int] = None
    # 2. Operator parameters (in shared r-dimensional dynamical subspace)
    W_lin: Optional[torch.Tensor] = None           # [r, r] for PAIRWISE
    W_driver: Optional[torch.Tensor] = None        # [r, r] for CONDITIONAL_GATE
    W_bilin: Optional[torch.Tensor] = None         # [r, r*r] for BILINEAR_SYNERGY
    template_id: Optional[str] = None              # for REUSED_TEMPLATE
    template_core: Optional[torch.Tensor] = None   # frozen [r, r*r]
    adapter_gain: float = 1.0                      # lightweight entity-specific scalar gain
    # 3. Conditions (for CONDITIONAL_GATE)
    gate_vec: Optional[torch.Tensor] = None        # [r] unit gate normal
    gate_bias: float = 0.0
    gate_steepness: float = 6.0
    # 4. Temporal structure
    lags: Tuple[int, ...] = (1,)
    # 5. Directionality / causal roles
    roles: Dict[int, str] = field(default_factory=dict)
    # 6. Uncertainty
    noise_cov: Optional[torch.Tensor] = None       # [r, r]
    param_cov: Optional[torch.Tensor] = None
    confidence: float = 0.5
    # 7. Evidence
    val_r2_gain: float = 0.0
    delta_bic: float = 0.0
    val_mse: float = 0.0
    supported_steps: int = 0
    contradicted_steps: int = 0
    # 8. Lifecycle
    status: MechanismLifecycle = "PROVISIONAL"
    age: int = 0

    def active_param_count(self) -> int:
        if self.status in ("DORMANT", "INVALIDATED"):
            return 0
        if self.kind == "PAIRWISE" and self.W_lin is not None:
            return int(self.W_lin.numel())
        if self.kind == "CONDITIONAL_GATE" and self.W_driver is not None and self.gate_vec is not None:
            return int(self.W_driver.numel() + self.gate_vec.numel() + 2)
        if self.kind == "BILINEAR_SYNERGY" and self.W_bilin is not None:
            return int(self.W_bilin.numel())
        if self.kind == "REUSED_TEMPLATE":
            # Frozen core lives once in template library; only entity-specific adapter gain is new!
            return 1
        return 0

    def predict_z(self, z_prev_all: torch.Tensor) -> torch.Tensor:
        """Evaluates this mechanism's predicted contribution in R^r given z_prev_all [..., N, r]."""
        if self.kind == "PAIRWISE":
            assert self.W_lin is not None
            zu = z_prev_all[..., self.src_slots[0], :]
            return zu @ self.W_lin.T
        if self.kind == "CONDITIONAL_GATE":
            assert self.W_driver is not None and self.gate_vec is not None
            assert self.driver_slot is not None and self.gate_slot is not None
            z_drv = z_prev_all[..., self.driver_slot, :]
            z_gate = z_prev_all[..., self.gate_slot, :]
            logits = torch.clamp(self.gate_steepness * ((z_gate @ self.gate_vec) - self.gate_bias), -18.0, 18.0)
            g = torch.sigmoid(logits).unsqueeze(-1)
            return g * (z_drv @ self.W_driver.T)
        if self.kind == "BILINEAR_SYNERGY":
            assert self.W_bilin is not None
            zu = z_prev_all[..., self.src_slots[0], :]
            zw = z_prev_all[..., self.src_slots[1], :]
            kron = _kronecker_features(zu, zw)
            return kron @ self.W_bilin.T
        if self.kind == "REUSED_TEMPLATE":
            assert self.template_core is not None
            zu = z_prev_all[..., self.src_slots[0], :]
            zw = z_prev_all[..., self.src_slots[1], :]
            kron = _kronecker_features(zu, zw)
            return self.adapter_gain * (kron @ self.template_core.T)
        raise ValueError(f"Unsupported mechanism kind: {self.kind}")

    def gate_activation(self, z_gate: torch.Tensor) -> float:
        if self.kind != "CONDITIONAL_GATE" or self.gate_vec is None:
            return 1.0
        logit = self.gate_steepness * (float(torch.dot(z_gate.float(), self.gate_vec).item()) - self.gate_bias)
        return 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, logit))))


# =====================================================================
# 5. MECHANISM DISCOVERY ENGINE (STATISTICAL COMPETITION + LIFECYCLE)
# =====================================================================
@dataclass
class TargetSelfDynamics:
    """Self-AR(1) baseline in shared dynamical coordinates + orthogonal signature decay."""

    A_self: torch.Tensor       # [r, r]
    b_self: torch.Tensor       # [r]
    sig_decay: float = 0.72    # AR(1) decay in orthogonal signature residual space
    noise_cov: torch.Tensor = field(default_factory=lambda: torch.eye(4) * 0.1)


class MechanismDiscoveryEngine:
    """Discovers and maintains MechanismCapsules per target using strict held-out
    validation likelihood + BIC Occam competition (preventing spurious synergy on
    additive controls and rejecting invalid template transfer!).
    """

    def __init__(
        self,
        num_entities: int = 6,
        sub_dim: int = 4,
        enable_conditional_gate: bool = True,
        enable_template_reuse: bool = True,
        dense_no_lifecycle: bool = False,
        ridge_lin: float = 2e-2,
        ridge_bilin: float = 8e-2,
        val_fraction: float = 0.28,
        bic_weight: float = 0.65,
        min_val_r2_pairwise: float = 0.08,
        min_val_r2_higher_order: float = 0.16,
    ):
        self.num_entities = num_entities
        self.sub_dim = sub_dim
        self.enable_conditional_gate = enable_conditional_gate
        self.enable_template_reuse = enable_template_reuse
        self.dense_no_lifecycle = dense_no_lifecycle
        self.ridge_lin = ridge_lin
        self.ridge_bilin = ridge_bilin
        self.val_fraction = val_fraction
        self.bic_weight = bic_weight
        self.min_val_r2_pairwise = min_val_r2_pairwise
        self.min_val_r2_higher_order = min_val_r2_higher_order

        self._next_mech_id: int = 1
        self.self_models: Dict[int, TargetSelfDynamics] = {}
        self.mechanisms_by_target: Dict[int, List[MechanismCapsule]] = {k: [] for k in range(num_entities)}
        self.library = MechanismTemplateLibrary()

    def _new_id(self) -> int:
        mid = self._next_mech_id
        self._next_mech_id += 1
        return mid

    def fit_self_dynamics(self, Z_all: torch.Tensor, X_orth_all: torch.Tensor) -> None:
        """Fits per-entity AR(1) self-dynamics on Z_all [T, N, r] and signature decay on X_orth_all."""
        t_len = Z_all.shape[0]
        ones = torch.ones(t_len - 1, 1, dtype=torch.float32)
        for v in range(self.num_entities):
            X_s = torch.cat([Z_all[:-1, v, :], ones], dim=-1)
            Y_s = Z_all[1:, v, :]
            W_s, _, ncov = _fit_ridge(X_s, Y_s, ridge=self.ridge_lin)
            A_v = W_s[:, : self.sub_dim]
            b_v = W_s[:, self.sub_dim]

            # Estimate scalar decay in orthogonal signature space
            xo_prev = X_orth_all[:-1, v, :]
            xo_curr = X_orth_all[1:, v, :]
            denom = float(torch.sum(xo_prev * xo_prev).item()) + 1e-6
            num = float(torch.sum(xo_prev * xo_curr).item())
            decay = max(0.0, min(0.95, num / denom))

            self.self_models[v] = TargetSelfDynamics(
                A_self=A_v,
                b_self=b_v,
                sig_decay=decay,
                noise_cov=ncov,
            )

    def _compute_self_residual(self, Z_all: torch.Tensor, v: int) -> torch.Tensor:
        """Computes self-AR(1) residual Y_res[t-1] = Z[t, v] - (A_v Z[t-1, v] + b_v) of shape [T-1, r]."""
        sm = self.self_models[v]
        pred_self = Z_all[:-1, v, :] @ sm.A_self.T + sm.b_self.unsqueeze(0)
        return Z_all[1:, v, :] - pred_self

    def _fit_target_mechanisms(
        self,
        Z_all: torch.Tensor,
        v: int,
        allow_templates: bool = True,
        min_train_bilin: int = 24,
    ) -> Tuple[List[MechanismCapsule], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Discovers the statistically optimal mechanism set for target slot `v` from Z_all [T, N, r],
        jointly estimating unbiased self-AR(1) [A_self, b_self] alongside every candidate mechanism!

        Returns (winning_mechanisms, optional_updated_(A_self, b_self, noise_cov)).
        """
        t_len = Z_all.shape[0]
        m = t_len - 1
        r = self.sub_dim
        n_val = max(6, int(round(m * self.val_fraction)))
        n_tr = m - n_val
        if n_tr < 10:
            return [], None

        Z_prev = Z_all[:-1]               # [M, N, r]
        Y_full = Z_all[1:, v, :]          # [M, r]
        Z_self_tr, Z_self_val = Z_prev[:n_tr, v, :], Z_prev[n_tr:, v, :]
        Y_tr, Y_val = Y_full[:n_tr], Y_full[n_tr:]
        ones_tr = torch.ones(n_tr, 1, dtype=torch.float32)
        ones_val = torch.ones(n_val, 1, dtype=torch.float32)
        Phi_self_tr = torch.cat([Z_self_tr, ones_tr], dim=-1)    # [n_tr, r+1]
        Phi_self_val = torch.cat([Z_self_val, ones_val], dim=-1) # [n_val, r+1]

        # Baseline (NONE): self-AR(1) alone
        W_self0, _, cov_none = _fit_ridge(Phi_self_tr, Y_tr, ridge=self.ridge_lin)
        pred_none_val = Phi_self_val @ W_self0.T
        ll_none, mse_none = _eval_gaussian_ll(Y_val, pred_none_val, cov_none)
        log_n_val = math.log(float(n_val))
        best_self_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
            W_self0[:, :r].contiguous(),
            W_self0[:, r].contiguous(),
            cov_none,
        )

        def bic_score(ll_val: float, k_extra_params: int) -> float:
            return ll_val - self.bic_weight * 0.5 * float(k_extra_params) * log_n_val

        score_none = bic_score(ll_none, 0)
        other_slots = [s for s in range(self.num_entities) if s != v]

        # Ablation mode: DenseBilinear_NoLifecycle fits bilinear interaction to ALL targets without BIC pruning!
        if self.dense_no_lifecycle:
            lin_scores: List[Tuple[float, int]] = []
            for u in other_slots:
                Phi_u = torch.cat([Phi_self_tr, Z_prev[:n_tr, u, :]], dim=-1)
                W_u, _, _ = _fit_ridge(Phi_u, Y_tr, ridge=self.ridge_lin)
                tr_mse = float(torch.mean((Y_tr - Phi_u @ W_u.T) ** 2).item())
                lin_scores.append((tr_mse, u))
            lin_scores.sort(key=lambda item: item[0])

            best_pair_tr = float("inf")
            best_pair = (other_slots[0], other_slots[1])
            for i_idx in range(len(other_slots)):
                for j_idx in range(i_idx + 1, len(other_slots)):
                    u, w = other_slots[i_idx], other_slots[j_idx]
                    Phi_b = torch.cat(
                        [Phi_self_tr, _kronecker_features(Z_prev[:n_tr, u, :], Z_prev[:n_tr, w, :])], dim=-1
                    )
                    W_b, _, _ = _fit_ridge(Phi_b, Y_tr, ridge=self.ridge_bilin)
                    tr_mse = float(torch.mean((Y_tr - Phi_b @ W_b.T) ** 2).item())
                    if tr_mse < best_pair_tr:
                        best_pair_tr = tr_mse
                        best_pair = (u, w)

            u1, u2 = lin_scores[0][1], lin_scores[1][1]
            bu, bw = best_pair
            Phi_tr = torch.cat(
                [
                    Phi_self_tr,
                    Z_prev[:n_tr, u1, :],
                    Z_prev[:n_tr, u2, :],
                    _kronecker_features(Z_prev[:n_tr, bu, :], Z_prev[:n_tr, bw, :]),
                ],
                dim=-1,
            )
            W_joint, _, nc_j = _fit_ridge(Phi_tr, Y_tr, ridge=self.ridge_bilin)
            A_j = W_joint[:, :r].contiguous()
            b_j = W_joint[:, r].contiguous()
            off = r + 1
            caps_dense = [
                MechanismCapsule(
                    mech_id=self._new_id(),
                    kind="PAIRWISE",
                    src_slots=(u1,),
                    dst_slot=v,
                    W_lin=W_joint[:, off : off + r].contiguous(),
                    lags=(1,),
                    roles={u1: "driver", v: "target"},
                    noise_cov=nc_j,
                    confidence=0.8,
                    status="ESTABLISHED",
                ),
                MechanismCapsule(
                    mech_id=self._new_id(),
                    kind="PAIRWISE",
                    src_slots=(u2,),
                    dst_slot=v,
                    W_lin=W_joint[:, off + r : off + 2 * r].contiguous(),
                    lags=(1,),
                    roles={u2: "driver", v: "target"},
                    noise_cov=nc_j,
                    confidence=0.8,
                    status="ESTABLISHED",
                ),
                MechanismCapsule(
                    mech_id=self._new_id(),
                    kind="BILINEAR_SYNERGY",
                    src_slots=(bu, bw),
                    dst_slot=v,
                    W_bilin=W_joint[:, off + 2 * r :].contiguous(),
                    lags=(1, 1),
                    roles={bu: "co_parent", bw: "co_parent", v: "target"},
                    noise_cov=nc_j,
                    confidence=0.8,
                    status="ESTABLISHED",
                ),
            ]
            return caps_dense, (A_j, b_j, nc_j)

        # =====================================================================
        # STAGE 1: FORWARD STEPWISE PAIRWISE ADDITIVE DISCOVERY (JOINT SELF-AR)
        # =====================================================================
        selected_lin: List[int] = []
        best_lin_score = score_none
        best_lin_mse = mse_none
        best_lin_W: Optional[torch.Tensor] = None
        best_lin_pcov: Optional[torch.Tensor] = None
        best_lin_ncov: torch.Tensor = cov_none

        for _ in range(2):
            cand_best_s = best_lin_score
            cand_best_u: Optional[int] = None
            cand_best_pack = None

            for u in other_slots:
                if u in selected_lin:
                    continue
                trial_srcs = selected_lin + [u]
                X_tr_l = torch.cat([Phi_self_tr] + [Z_prev[:n_tr, s, :] for s in trial_srcs], dim=-1)
                X_val_l = torch.cat([Phi_self_val] + [Z_prev[n_tr:, s, :] for s in trial_srcs], dim=-1)
                W_l, pc_l, nc_l = _fit_ridge(X_tr_l, Y_tr, ridge=self.ridge_lin)
                pred_val_l = X_val_l @ W_l.T
                ll_l, mse_l = _eval_gaussian_ll(Y_val, pred_val_l, nc_l)
                r2_gain = 1.0 - mse_l / (best_lin_mse + 1e-8)
                k_extra = len(trial_srcs) * r * r
                sc_l = bic_score(ll_l, k_extra)
                if r2_gain > self.min_val_r2_pairwise and sc_l > cand_best_s + 2.0:
                    cand_best_s = sc_l
                    cand_best_u = u
                    cand_best_pack = (W_l, pc_l, nc_l, mse_l)

            if cand_best_u is None or cand_best_pack is None:
                break
            selected_lin.append(cand_best_u)
            best_lin_score = cand_best_s
            best_lin_W, best_lin_pcov, best_lin_ncov, best_lin_mse = cand_best_pack

        pairwise_caps: List[MechanismCapsule] = []
        if selected_lin and best_lin_W is not None:
            tot_r2_lin = max(0.0, 1.0 - best_lin_mse / (mse_none + 1e-8))
            off = r + 1
            best_self_tuple = (
                best_lin_W[:, :r].contiguous(),
                best_lin_W[:, r].contiguous(),
                best_lin_ncov,
            )
            for idx_s, u in enumerate(selected_lin):
                W_u = best_lin_W[:, off + idx_s * r : off + (idx_s + 1) * r].contiguous()
                pairwise_caps.append(
                    MechanismCapsule(
                        mech_id=self._new_id(),
                        kind="PAIRWISE",
                        src_slots=(u,),
                        dst_slot=v,
                        W_lin=W_u,
                        lags=(1,),
                        roles={u: "driver", v: "target"},
                        noise_cov=best_lin_ncov,
                        param_cov=best_lin_pcov,
                        confidence=min(0.99, 0.5 + 0.5 * tot_r2_lin),
                        val_r2_gain=tot_r2_lin,
                        delta_bic=best_lin_score - score_none,
                        val_mse=best_lin_mse,
                        status="ESTABLISHED",
                    )
                )

        # Residual remaining after Stage 1 (used purely for fast screening of candidate pairs)
        if selected_lin and best_lin_W is not None:
            X_all_l = torch.cat(
                [Z_prev[:, v, :], torch.ones(m, 1)] + [Z_prev[:, s, :] for s in selected_lin], dim=-1
            )
            Y_after_lin = Y_full - (X_all_l @ best_lin_W.T)
        else:
            X_all_0 = torch.cat([Z_prev[:, v, :], torch.ones(m, 1)], dim=-1)
            Y_after_lin = Y_full - (X_all_0 @ W_self0.T)

        Y_al_tr, Y_al_val = Y_after_lin[:n_tr], Y_after_lin[n_tr:]
        mse_after_lin = float(torch.mean(Y_al_val * Y_al_val).item()) + 1e-8

        # =====================================================================
        # STAGE 2 & 3: HIGHER-ORDER & TEMPLATE COMPETITION (ALL JOINT SELF-AR!)
        # =====================================================================
        best_winner_score = best_lin_score
        best_winner_caps: List[MechanismCapsule] = pairwise_caps
        best_winner_self = best_self_tuple

        # 2A. Test REUSED_TEMPLATE candidates from MechanismTemplateLibrary FIRST (few-shot 1-param gain + isotropic AR!)
        if allow_templates and self.enable_template_reuse:
            # Apples-to-apples isotropic self-AR(1) baseline (gain = 0) prevents 2-param template
            # from falsely beating an overfitted 20-param self-AR on short 15-step windows!
            alpha_iso_num = float(torch.sum(Z_self_tr * Y_tr).item())
            alpha_iso_den = float(torch.sum(Z_self_tr * Z_self_tr).item()) + 1e-4
            alpha_iso_only = max(0.0, min(0.95, alpha_iso_num / alpha_iso_den))
            resid_iso_tr = Y_tr - alpha_iso_only * Z_self_tr
            nc_iso = (resid_iso_tr.T @ resid_iso_tr) / max(3.0, float(n_tr - 1)) + 1e-4 * torch.eye(r)
            ll_iso_only, mse_iso_only = _eval_gaussian_ll(Y_val, alpha_iso_only * Z_self_val, nc_iso)
            sc_iso_base = bic_score(ll_iso_only, 0)
            tpl_ref_score = max(best_winner_score, sc_iso_base)

            bilin_templates = self.library.get_by_kind("BILINEAR_SYNERGY")
            for tpl in bilin_templates:
                best_tpl_sc = -1e18
                best_tpl_cap: Optional[MechanismCapsule] = None
                best_tpl_self: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
                for i_idx in range(len(other_slots)):
                    for j_idx in range(i_idx + 1, len(other_slots)):
                        s1, s2 = other_slots[i_idx], other_slots[j_idx]
                        for u, w in ((s1, s2), (s2, s1)):
                            K_tr = _kronecker_features(Z_prev[:n_tr, u, :], Z_prev[:n_tr, w, :])
                            K_val = _kronecker_features(Z_prev[n_tr:, u, :], Z_prev[n_tr:, w, :])
                            raw_tr = K_tr @ tpl.core_operator.T    # [n_tr, r]
                            raw_val = K_val @ tpl.core_operator.T  # [n_val, r]

                            # Fit 2 scalars jointly: isotropic self-decay alpha_self + template adapter gain!
                            F_mat = torch.stack([Z_self_tr.reshape(-1), raw_tr.reshape(-1)], dim=-1)
                            y_vec = Y_tr.reshape(-1, 1)
                            coeffs = torch.linalg.solve(
                                F_mat.T @ F_mat + 1e-3 * torch.eye(2), F_mat.T @ y_vec
                            ).reshape(2)
                            alpha_s = max(0.0, min(0.95, float(coeffs[0].item())))
                            gain = float(coeffs[1].item())

                            pred_tr = alpha_s * Z_self_tr + gain * raw_tr
                            pred_val = alpha_s * Z_self_val + gain * raw_val
                            resid_tr = Y_tr - pred_tr
                            nc_t = (resid_tr.T @ resid_tr) / max(3.0, float(n_tr - 1)) + 1e-4 * torch.eye(r)
                            ll_t, mse_t = _eval_gaussian_ll(Y_val, pred_val, nc_t)
                            # True incremental R^2 gain of adding the template over isotropic self-AR alone!
                            r2_inc_t = 1.0 - mse_t / (mse_iso_only + 1e-8)
                            sc_t = bic_score(ll_t, 1)

                            if abs(gain) > 0.25 and r2_inc_t > 0.50 and sc_t > best_tpl_sc:
                                best_tpl_sc = sc_t
                                best_tpl_self = (
                                    alpha_s * torch.eye(r, dtype=torch.float32),
                                    torch.zeros(r, dtype=torch.float32),
                                    nc_t,
                                )
                                best_tpl_cap = MechanismCapsule(
                                    mech_id=self._new_id(),
                                    kind="REUSED_TEMPLATE",
                                    src_slots=(u, w),
                                    dst_slot=v,
                                    template_id=tpl.template_id,
                                    template_core=tpl.core_operator.clone(),
                                    adapter_gain=gain,
                                    lags=(1, 1),
                                    roles={u: "co_parent", w: "co_parent", v: "target"},
                                    noise_cov=nc_t,
                                    confidence=min(0.99, 0.5 + 0.5 * r2_inc_t),
                                    val_r2_gain=r2_inc_t,
                                    delta_bic=sc_t - tpl_ref_score,
                                    val_mse=mse_t,
                                    status="ESTABLISHED",
                                )

                if best_tpl_cap is not None and best_tpl_sc > tpl_ref_score + 10.0:
                    best_winner_score = best_tpl_sc
                    best_winner_caps = [best_tpl_cap]
                    best_winner_self = best_tpl_self
                    tpl.reuse_accept_count += 1
                else:
                    if mse_after_lin / (mse_none + 1e-8) > 0.30 and len(selected_lin) == 0:
                        tpl.reuse_reject_count += 1

        # 2B. Screen all unordered entity pairs {u, w} for higher-order residual interaction
        if n_tr >= min_train_bilin:
            pair_candidates: List[Tuple[float, int, int, torch.Tensor]] = []
            for i_idx in range(len(other_slots)):
                for j_idx in range(i_idx + 1, len(other_slots)):
                    u, w = other_slots[i_idx], other_slots[j_idx]
                    K_tr = _kronecker_features(Z_prev[:n_tr, u, :], Z_prev[:n_tr, w, :])
                    K_val = _kronecker_features(Z_prev[n_tr:, u, :], Z_prev[n_tr:, w, :])
                    W_b_res, _, _ = _fit_ridge(K_tr, Y_al_tr, ridge=self.ridge_bilin)
                    pred_al_val = K_val @ W_b_res.T
                    mse_b_al = float(torch.mean((Y_al_val - pred_al_val) ** 2).item())
                    inc_r2 = 1.0 - mse_b_al / mse_after_lin
                    if inc_r2 > self.min_val_r2_higher_order:
                        pair_candidates.append((inc_r2, u, w, W_b_res))

            pair_candidates.sort(key=lambda item: item[0], reverse=True)

            if pair_candidates:
                _, u, w, W_b_res = pair_candidates[0]
                K_tr = _kronecker_features(Z_prev[:n_tr, u, :], Z_prev[:n_tr, w, :])
                K_val = _kronecker_features(Z_prev[n_tr:, u, :], Z_prev[n_tr:, w, :])

                # Candidate H1: Pure BILINEAR_SYNERGY (u, w) -> v jointly with unbiased self-AR(1)
                Phi_bf_tr = torch.cat([Phi_self_tr, K_tr], dim=-1)
                Phi_bf_val = torch.cat([Phi_self_val, K_val], dim=-1)
                W_bf_all, pc_bf, nc_bf = _fit_ridge(Phi_bf_tr, Y_tr, ridge=self.ridge_bilin)
                pred_bf_val = Phi_bf_val @ W_bf_all.T
                ll_bf, mse_bf = _eval_gaussian_ll(Y_val, pred_bf_val, nc_bf)
                r2_bf = 1.0 - mse_bf / (mse_none + 1e-8)
                W_b_only = W_bf_all[:, r + 1 :].contiguous()
                sc_bf = bic_score(ll_bf, W_b_only.numel())

                if r2_bf > 0.25 and sc_bf > best_winner_score + 4.0:
                    best_winner_score = sc_bf
                    best_winner_self = (
                        W_bf_all[:, :r].contiguous(),
                        W_bf_all[:, r].contiguous(),
                        nc_bf,
                    )
                    best_winner_caps = [
                        MechanismCapsule(
                            mech_id=self._new_id(),
                            kind="BILINEAR_SYNERGY",
                            src_slots=(u, w),
                            dst_slot=v,
                            W_bilin=W_b_only,
                            lags=(1, 1),
                            roles={u: "co_parent", w: "co_parent", v: "target"},
                            noise_cov=nc_bf,
                            param_cov=pc_bf,
                            confidence=min(0.99, 0.5 + 0.5 * r2_bf),
                            val_r2_gain=r2_bf,
                            delta_bic=sc_bf - best_lin_score,
                            val_mse=mse_bf,
                            status="ESTABLISHED",
                        )
                    ]

                # Candidate H1b: Additive Linear + Bilinear (used when conditional gate is ablated!)
                if not self.enable_conditional_gate and selected_lin:
                    Phi_ab_tr = torch.cat([Phi_self_tr] + [Z_prev[:n_tr, s, :] for s in selected_lin] + [K_tr], dim=-1)
                    Phi_ab_val = torch.cat([Phi_self_val] + [Z_prev[n_tr:, s, :] for s in selected_lin] + [K_val], dim=-1)
                    W_ab, pc_ab, nc_ab = _fit_ridge(Phi_ab_tr, Y_tr, ridge=self.ridge_bilin)
                    pred_ab_val = Phi_ab_val @ W_ab.T
                    ll_ab, mse_ab = _eval_gaussian_ll(Y_val, pred_ab_val, nc_ab)
                    k_ab = (len(selected_lin) * r * r) + (r * r * r)
                    sc_ab = bic_score(ll_ab, k_ab)
                    r2_ab = 1.0 - mse_ab / (mse_none + 1e-8)
                    if sc_ab > best_winner_score + 4.0:
                        best_winner_score = sc_ab
                        best_winner_self = (
                            W_ab[:, :r].contiguous(),
                            W_ab[:, r].contiguous(),
                            nc_ab,
                        )
                        off = r + 1
                        ab_caps: List[MechanismCapsule] = []
                        for idx_s, s_lin in enumerate(selected_lin):
                            ab_caps.append(
                                MechanismCapsule(
                                    mech_id=self._new_id(),
                                    kind="PAIRWISE",
                                    src_slots=(s_lin,),
                                    dst_slot=v,
                                    W_lin=W_ab[:, off + idx_s * r : off + (idx_s + 1) * r].contiguous(),
                                    lags=(1,),
                                    roles={s_lin: "driver", v: "target"},
                                    noise_cov=nc_ab,
                                    confidence=min(0.99, 0.5 + 0.5 * r2_ab),
                                    val_r2_gain=r2_ab,
                                    delta_bic=sc_ab - best_lin_score,
                                    val_mse=mse_ab,
                                    status="ESTABLISHED",
                                )
                            )
                        ab_caps.append(
                            MechanismCapsule(
                                mech_id=self._new_id(),
                                kind="BILINEAR_SYNERGY",
                                src_slots=(u, w),
                                dst_slot=v,
                                W_bilin=W_ab[:, off + len(selected_lin) * r :].contiguous(),
                                lags=(1, 1),
                                roles={u: "co_parent", w: "co_parent", v: "target"},
                                noise_cov=nc_ab,
                                param_cov=pc_ab,
                                confidence=min(0.99, 0.5 + 0.5 * r2_ab),
                                val_r2_gain=r2_ab,
                                delta_bic=sc_ab - best_lin_score,
                                val_mse=mse_ab,
                                status="ESTABLISHED",
                            )
                        )
                        best_winner_caps = ab_caps

                # Candidate H2 & H3: CONDITIONAL_GATE(driver=u, gate=w) vs CONDITIONAL_GATE(driver=w, gate=u)
                if self.enable_conditional_gate:
                    B_uw = W_b_res.detach().float()
                    B_wu = B_uw.reshape(r, r, r).permute(0, 2, 1).reshape(r, r * r)
                    for drv_slot, gate_slot, B_init in ((u, w, B_uw), (w, u, B_wu)):
                        A_cg, b_cg, W_drv, wg_unit, bg, steep, pc_cg, nc_cg = _fit_conditional_gate_varpro(
                            Z_self_tr=Z_self_tr,
                            Z_driver_tr=Z_prev[:n_tr, drv_slot, :],
                            Z_gate_tr=Z_prev[:n_tr, gate_slot, :],
                            Y_tr=Y_tr,
                            W_bilin_init=B_init,
                            ridge=self.ridge_lin,
                            n_iters=55,
                        )
                        logits_val = torch.clamp(
                            steep * ((Z_prev[n_tr:, gate_slot, :] @ wg_unit) - bg), -18.0, 18.0
                        )
                        g_val = torch.sigmoid(logits_val).unsqueeze(-1)
                        pred_cg_val = (
                            (Z_self_val @ A_cg.T)
                            + b_cg.unsqueeze(0)
                            + g_val * (Z_prev[n_tr:, drv_slot, :] @ W_drv.T)
                        )
                        ll_cg, mse_cg = _eval_gaussian_ll(Y_val, pred_cg_val, nc_cg)
                        r2_cg = 1.0 - mse_cg / (mse_none + 1e-8)
                        k_cg = W_drv.numel() + wg_unit.numel() + 2
                        sc_cg = bic_score(ll_cg, k_cg)

                        if r2_cg > 0.25 and sc_cg > best_winner_score + 4.0:
                            best_winner_score = sc_cg
                            best_winner_self = (A_cg, b_cg, nc_cg)
                            best_winner_caps = [
                                MechanismCapsule(
                                    mech_id=self._new_id(),
                                    kind="CONDITIONAL_GATE",
                                    src_slots=(drv_slot, gate_slot),
                                    dst_slot=v,
                                    driver_slot=drv_slot,
                                    gate_slot=gate_slot,
                                    W_driver=W_drv,
                                    gate_vec=wg_unit,
                                    gate_bias=bg,
                                    gate_steepness=steep,
                                    lags=(1, 1),
                                    roles={drv_slot: "driver", gate_slot: "gate", v: "target"},
                                    noise_cov=nc_cg,
                                    param_cov=pc_cg,
                                    confidence=min(0.99, 0.5 + 0.5 * r2_cg),
                                    val_r2_gain=r2_cg,
                                    delta_bic=sc_cg - best_lin_score,
                                    val_mse=mse_cg,
                                    status="ESTABLISHED",
                                )
                            ]

        return best_winner_caps, best_winner_self

    def run_full_discovery(self, Z_all: torch.Tensor, X_orth_all: torch.Tensor) -> None:
        """Runs initial full mechanism discovery across all 6 entities and populates TemplateLibrary."""
        self.fit_self_dynamics(Z_all, X_orth_all)
        for v in range(self.num_entities):
            caps, new_self = self._fit_target_mechanisms(Z_all, v, allow_templates=False)
            if new_self is not None:
                A_v, b_v, ncov_v = new_self
                self.self_models[v] = TargetSelfDynamics(
                    A_self=A_v,
                    b_self=b_v,
                    sig_decay=self.self_models[v].sig_decay,
                    noise_cov=ncov_v,
                )
            self.mechanisms_by_target[v] = caps
            for cap in caps:
                if cap.status == "ESTABLISHED":
                    self.library.register_from_capsule(cap)

    def rescreen_inactive_targets(
        self,
        Z_recent_short: torch.Tensor,
        Z_recent_long: torch.Tensor,
        X_orth_recent: torch.Tensor,
    ) -> List[int]:
        """Periodically checks targets with no established mechanisms on sliding recent windows
        (ZERO knowledge of emergence timestamps!) to capture newly emerging mechanisms via
        few-shot template reuse (short window) or cold-start discovery (longer window).
        """
        newly_established: List[int] = []
        for v in range(self.num_entities):
            if self.mechanisms_by_target[v]:
                continue
            saved_sm = self.self_models[v]

            # 1. Fast few-shot template reuse on short recent window (~22 steps)
            if Z_recent_short.shape[0] >= 18 and self.enable_template_reuse and len(self.library.templates) > 0:
                tpl_caps, tpl_self = self._fit_target_mechanisms(
                    Z_recent_short,
                    v,
                    allow_templates=True,
                    min_train_bilin=999,
                )
                reused = [c for c in tpl_caps if c.kind == "REUSED_TEMPLATE"]
                if reused and tpl_self is not None:
                    self.self_models[v] = TargetSelfDynamics(
                        A_self=tpl_self[0],
                        b_self=tpl_self[1],
                        sig_decay=saved_sm.sig_decay,
                        noise_cov=tpl_self[2],
                    )
                    self.mechanisms_by_target[v] = reused
                    newly_established.append(v)
                    continue

            # 2. Cold-start full discovery on longer recent window (~64 steps)
            if Z_recent_long.shape[0] >= 56:
                caps_l, self_l = self._fit_target_mechanisms(
                    Z_recent_long,
                    v,
                    allow_templates=self.enable_template_reuse,
                    min_train_bilin=36,
                )
                strong_caps = [c for c in caps_l if c.val_r2_gain > 0.35 and c.delta_bic > 10.0]
                if strong_caps and self_l is not None:
                    self.self_models[v] = TargetSelfDynamics(
                        A_self=self_l[0],
                        b_self=self_l[1],
                        sig_decay=saved_sm.sig_decay,
                        noise_cov=self_l[2],
                    )
                    self.mechanisms_by_target[v] = caps_l
                    newly_established.append(v)
                    for cap in caps_l:
                        if cap.kind in ("BILINEAR_SYNERGY", "CONDITIONAL_GATE"):
                            self.library.register_from_capsule(cap)

        return newly_established

    def predict_next_centered(
        self,
        x_cent_prev: torch.Tensor,
        projector: SharedSubspaceProjector,
    ) -> torch.Tensor:
        """Predicts next-step centered observations [N, obs_dim] using self-AR + established MechanismCapsules."""
        z_prev = projector.project(x_cent_prev)        # [N, r]
        x_orth_prev = projector.orthogonal_residual(x_cent_prev)  # [N, O]
        z_next = torch.zeros_like(z_prev)
        x_orth_next = torch.zeros_like(x_orth_prev)

        for v in range(self.num_entities):
            sm = self.self_models[v]
            zv = (z_prev[v] @ sm.A_self.T) + sm.b_self
            for cap in self.mechanisms_by_target[v]:
                if cap.status == "ESTABLISHED":
                    zv = zv + cap.predict_z(z_prev)
            z_next[v] = zv
            x_orth_next[v] = sm.sig_decay * x_orth_prev[v]

        return projector.lift(z_next) + x_orth_next


# =====================================================================
# 6. INTEGRATED NEXUS V4 MECHANISM ORGANISM
# =====================================================================
class NEXUSMechanismOrganism:
    """Integrates NEXUSOrganismV2's unsupervised entity binding with the World V4
    MechanismDiscoveryEngine and MechanismTemplateLibrary.

    Conforms to the strict zero-oracle online protocol:
      observe_initial(obs_0) -> loop { predict_next() ; obs_t = world.step() ; update(obs_t) }.
    """

    def __init__(
        self,
        nexus_cfg: Optional[NEXUSConfig] = None,
        sub_dim: int = 4,
        discovery_step: int = 180,
        rescreen_interval: int = 8,
        enable_conditional_gate: bool = True,
        enable_template_reuse: bool = True,
        dense_no_lifecycle: bool = False,
        seed: int = 0,
    ):
        self.seed = int(seed)
        self.nexus_cfg = nexus_cfg if nexus_cfg is not None else NEXUSConfig()
        self.sub_dim = sub_dim
        self.discovery_step = discovery_step
        self.rescreen_interval = rescreen_interval

        # Reuse NEXUSOrganismV2 for unsupervised identity binding & warm-start online forecasting
        self.base_organism = NEXUSOrganismV2(self.nexus_cfg)
        self.projector = SharedSubspaceProjector(obs_dim=self.nexus_cfg.obs_dim, sub_dim=sub_dim)
        self.engine = MechanismDiscoveryEngine(
            num_entities=self.nexus_cfg.num_entities,
            sub_dim=sub_dim,
            enable_conditional_gate=enable_conditional_gate,
            enable_template_reuse=enable_template_reuse,
            dense_no_lifecycle=dense_no_lifecycle,
        )

        self.step_count: int = 0
        self.discovered: bool = False
        self._raw_hist: List[torch.Tensor] = []
        self._cent_hist: List[torch.Tensor] = []
        self._proto_frozen: Optional[torch.Tensor] = None
        self._last_pred_slot_obs: Optional[torch.Tensor] = None

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        torch.manual_seed(self.seed + 14_201)
        self.base_organism.observe_initial(obs_0)
        self.step_count = 0
        self.discovered = False
        self._raw_hist = [self.base_organism._bound_raw_hist[-1].clone()]
        self._cent_hist = [self.base_organism._bound_cent_hist[-1].clone()]
        self._proto_frozen = None
        self._last_pred_slot_obs = None

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self.base_organism.get_last_row_to_slot()

    def predict_next(self) -> torch.Tensor:
        """Forecasts next observations [N, obs_dim] strictly BEFORE world.step()."""
        if not self.discovered:
            return self.base_organism.predict_next()

        assert self._proto_frozen is not None
        x_cent_prev = self._raw_hist[-1] - self._proto_frozen
        x_cent_next_pred = self.engine.predict_next_centered(x_cent_prev, self.projector)
        pred_slot_obs = self._proto_frozen + x_cent_next_pred
        self._last_pred_slot_obs = pred_slot_obs.clone()
        # Keep base organism's matcher informed of our sharper mechanism prediction!
        self.base_organism._last_pred_slot_obs = pred_slot_obs.clone()
        return pred_slot_obs[self.base_organism.get_last_row_to_slot()].clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        self.step_count += 1

        if not self.discovered:
            info = self.base_organism.update(obs_t)
            x_raw = self.base_organism._bound_raw_hist[-1].clone()
            x_cent = self.base_organism._bound_cent_hist[-1].clone()
            self._raw_hist.append(x_raw)
            self._cent_hist.append(x_cent)

            if self.step_count == self.discovery_step:
                # Compute stationary per-slot mean across Stage 1 to freeze clean centered coordinates
                raw_stack = torch.stack(self._raw_hist, dim=0)  # [T, N, O]
                self._proto_frozen = raw_stack.mean(dim=0)      # [N, O]
                cent_stack = raw_stack - self._proto_frozen.unsqueeze(0)
                self.projector.fit(cent_stack)
                Z_all = self.projector.project(cent_stack)
                X_orth = self.projector.orthogonal_residual(cent_stack)
                self.engine.run_full_discovery(Z_all, X_orth)
                self.discovered = True
            return info

        # Post-discovery: bind observations cleanly with base organism's unsupervised matcher
        x_raw, _ = self.base_organism._bind_observations(obs_t.detach())
        assert self._proto_frozen is not None
        x_cent = x_raw - self._proto_frozen
        self._raw_hist.append(x_raw.clone())
        self._cent_hist.append(x_cent.clone())

        # Update online evidence & age on established mechanisms
        if len(self._cent_hist) >= 2:
            z_prev = self.projector.project(self._cent_hist[-2])
            z_curr = self.projector.project(self._cent_hist[-1])
            for v in range(self.nexus_cfg.num_entities):
                sm = self.engine.self_models[v]
                z_self = (z_prev[v] @ sm.A_self.T) + sm.b_self
                err_self = float(torch.sum((z_curr[v] - z_self) ** 2).item())
                z_full = z_self.clone()
                for cap in self.engine.mechanisms_by_target[v]:
                    if cap.status == "ESTABLISHED":
                        cap.age += 1
                        z_full = z_full + cap.predict_z(z_prev)
                err_full = float(torch.sum((z_curr[v] - z_full) ** 2).item())
                for cap in self.engine.mechanisms_by_target[v]:
                    if cap.status == "ESTABLISHED":
                        if err_full < err_self:
                            cap.supported_steps += 1
                        else:
                            cap.contradicted_steps += 1

        # Periodically rescreen inactive targets on sliding recent windows for emerging mechanisms / reuse!
        if self.rescreen_interval > 0 and (self.step_count - self.discovery_step) % self.rescreen_interval == 0:
            raw_stack = torch.stack(self._raw_hist, dim=0)
            cent_all = raw_stack - self._proto_frozen.unsqueeze(0)
            short_win = min(22, cent_all.shape[0])
            long_win = min(64, cent_all.shape[0])
            Z_short = self.projector.project(cent_all[-short_win:])
            Z_long = self.projector.project(cent_all[-long_win:])
            X_orth_long = self.projector.orthogonal_residual(cent_all[-long_win:])
            self.engine.rescreen_inactive_targets(Z_short, Z_long, X_orth_long)

        return {"discovered": 1.0}

    def get_target_mechanism_summary(self) -> Dict[int, Dict[str, object]]:
        """Returns structured mechanism classification & role attribution per bound slot."""
        out: Dict[int, Dict[str, object]] = {}
        for v in range(self.nexus_cfg.num_entities):
            caps = [c for c in self.engine.mechanisms_by_target[v] if c.status == "ESTABLISHED"]
            if not caps:
                out[v] = {
                    "mech_type": "NONE",
                    "parents": (),
                    "driver": None,
                    "gate": None,
                    "reused_template": False,
                }
                continue
            kinds = [c.kind for c in caps]
            if "CONDITIONAL_GATE" in kinds:
                cg = next(c for c in caps if c.kind == "CONDITIONAL_GATE")
                out[v] = {
                    "mech_type": "CONDITIONAL_GATE",
                    "parents": tuple(sorted(cg.src_slots)),
                    "driver": cg.driver_slot,
                    "gate": cg.gate_slot,
                    "reused_template": False,
                }
            elif "REUSED_TEMPLATE" in kinds:
                rt = next(c for c in caps if c.kind == "REUSED_TEMPLATE")
                out[v] = {
                    "mech_type": "BILINEAR_SYNERGY",
                    "parents": tuple(sorted(rt.src_slots)),
                    "driver": None,
                    "gate": None,
                    "reused_template": True,
                    "template_id": rt.template_id,
                }
            elif "BILINEAR_SYNERGY" in kinds:
                bs = next(c for c in caps if c.kind == "BILINEAR_SYNERGY")
                out[v] = {
                    "mech_type": "BILINEAR_SYNERGY",
                    "parents": tuple(sorted(bs.src_slots)),
                    "driver": None,
                    "gate": None,
                    "reused_template": False,
                }
            else:
                parents = tuple(sorted({s for c in caps for s in c.src_slots}))
                out[v] = {
                    "mech_type": "PAIRWISE_ADD",
                    "parents": parents,
                    "driver": None,
                    "gate": None,
                    "reused_template": False,
                }
        return out

    def parameter_count(self) -> int:
        """Total active parameters: lightweight binding prototypes + subspace projector +
        per-target self-AR + established MechanismCapsules + crystallized template cores.
        """
        if not self.discovered:
            return self.base_organism.parameter_count()
        n = self.nexus_cfg.num_entities
        r = self.sub_dim
        o = self.nexus_cfg.obs_dim
        # Binding prototypes (n*o) + shared subspace basis (o*r) + per-entity self-AR (n*(r*r + r + 1))
        base_params = n * o + o * r + n * (r * r + r + 1)
        mech_params = sum(
            cap.active_param_count()
            for caps in self.engine.mechanisms_by_target.values()
            for cap in caps
        )
        tpl_params = sum(t.core_operator.numel() for t in self.engine.library.templates.values())
        return int(base_params + mech_params + tpl_params)
