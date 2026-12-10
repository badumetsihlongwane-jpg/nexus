"""NEXUS World Hypotheses & Active Causal Experimentation Organ (World V6).

Isolated causal reasoning organ operating on top of NEXUS's unsupervised bound
entity representations (zero oracle access). Maintains a population of competing
causal world hypotheses—including a mandatory out-of-set Unknown-World hypothesis—
computes full predictive Gaussian distributions under Pearl do-interventions, and
selects informative, cost- and risk-penalized experiments via Expected Information
Gain (EIG) alongside pairwise full-distribution Jensen–Shannon divergence diagnostics.

Core classes:
  - WorldEvidence:          Records bound observations, interventions, costs, outcomes.
  - PredictiveGaussian:     Full multivariate Gaussian predictive distribution N(mu, Sigma).
  - WorldHypothesis:        Causal structure, Bayesian linear operators, predictive model.
  - HypothesisPopulation:   Discovers & maintains competing worlds (+ mandatory W_unknown).
  - HypothesisPosterior:    Calibrated Bayesian probability & entropy tracker.
  - InterventionPredictor:  Graph-mutilated do(a) predictive distributions & action proposals.
  - ExperimentSelector:     Selects a* = argmax [EIG(a) - lambda_c C(a) - lambda_r R(a)]
                            plus pairwise JSD diagnostic sum_{i,j} p_i p_j D_JS(P_i || P_j).
  - NEXUSActiveWorldAgent:  Integrates NEXUSOrganismV2 with the active causal organ while
                            preserving existing observational forecasting capability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from nexus.organism import NEXUSConfig, NEXUSOrganismV2


SelectionMode = Literal["full_eig", "mean_only", "random", "passive"]


# =====================================================================
# 1. FULL MULTIVARIATE PREDICTIVE DISTRIBUTIONS & DIVERGENCE UTILITIES
# =====================================================================
@dataclass
class PredictiveGaussian:
    """Full multivariate Gaussian predictive distribution N(mean, cov)."""

    mean: torch.Tensor  # [D]
    cov: torch.Tensor   # [D, D] symmetric positive definite

    def __post_init__(self) -> None:
        self.mean = self.mean.detach().float().reshape(-1)
        d = self.mean.shape[0]
        cov = self.cov.detach().float().reshape(d, d)
        cov = 0.5 * (cov + cov.T)
        # Ensure strict positive definiteness for Cholesky log-density stability
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = torch.clamp(eigvals, min=1e-5)
        self.cov = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
        self._chol: Optional[torch.Tensor] = None
        self._log_det: Optional[float] = None

    def _ensure_chol(self) -> Tuple[torch.Tensor, float]:
        if self._chol is None or self._log_det is None:
            chol = torch.linalg.cholesky(self.cov)
            log_det = 2.0 * float(torch.sum(torch.log(torch.diagonal(chol))).item())
            self._chol = chol
            self._log_det = log_det
        return self._chol, self._log_det

    def log_prob(self, y: torch.Tensor) -> torch.Tensor:
        """Evaluates log N(y | mean, cov) for y of shape [..., D]."""
        chol, log_det = self._ensure_chol()
        d = self.mean.shape[0]
        diff = y.float() - self.mean  # [..., D]
        orig_shape = diff.shape[:-1]
        diff_2d = diff.reshape(-1, d).T  # [D, B]
        sol = torch.linalg.solve_triangular(chol, diff_2d, upper=False)  # [D, B]
        maha = torch.sum(sol * sol, dim=0)  # [B]
        log_p = -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)
        return log_p.reshape(orig_shape)

    def sample(self, n_samples: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Draws variance-reduced antithetic samples [n_samples, D] from N(mean, cov)."""
        chol, _ = self._ensure_chol()
        d = self.mean.shape[0]
        half = max(1, n_samples // 2)
        z_half = torch.randn(half, d, generator=generator)
        if n_samples % 2 == 0:
            z = torch.cat([z_half, -z_half], dim=0)
        else:
            z_extra = torch.randn(1, d, generator=generator)
            z = torch.cat([z_half, -z_half, z_extra], dim=0)
        return self.mean.unsqueeze(0) + (z @ chol.T)


def shannon_entropy(probs: Sequence[float]) -> float:
    """Computes Shannon entropy H(W) in nats."""
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return max(0.0, h)


def monte_carlo_eig_and_pairwise_jsd(
    probs: Sequence[float],
    dists: Sequence[PredictiveGaussian],
    n_samples: int = 160,
    seed: int = 0,
) -> Tuple[float, float]:
    """Computes BOTH exact full-distribution Expected Information Gain and pairwise JSD:

        EIG(a)      = H(W | D) - E_{y ~ P(y|do(a),D)} [ H(W | D, do(a), y) ]
                    = sum_i p_i E_{y ~ P_i} [ log P_i(y) - log sum_j p_j P_j(y) ]

        JSD_pair(a) = sum_{i,j} p_i p_j D_JS( P_i || P_j )

    Using shared antithetic Monte Carlo samples over full multivariate Gaussian densities,
    properly capturing both mean and variance/covariance differences and discounting
    unreliable (high-variance) predictions.
    """
    k = len(dists)
    if k <= 1:
        return 0.0, 0.0

    p_vec = torch.tensor(list(probs), dtype=torch.float64)
    p_sum = float(p_vec.sum().item())
    if p_sum <= 0.0:
        return 0.0, 0.0
    p_vec = p_vec / p_sum
    log_p_prior = torch.log(torch.clamp(p_vec, min=1e-15))

    gen = torch.Generator()
    gen.manual_seed(int(seed) + 91_731)

    # Sample S points from each active hypothesis i and score under all hypotheses j
    # log_lik[i, s, j] = log P_j(y_{i,s})
    samples_list = [d.sample(n_samples, generator=gen) for d in dists]
    log_lik = torch.zeros(k, n_samples, k, dtype=torch.float64)
    for i in range(k):
        y_i = samples_list[i]
        for j in range(k):
            log_lik[i, :, j] = dists[j].log_prob(y_i).double()

    # 1. Generalized mixture EIG = sum_i p_i * E_{y~P_i}[ log P_i(y) - log sum_j p_j P_j(y) ]
    # log_mix[i, s] = logsumexp_j(log_p_prior[j] + log_lik[i, s, j])
    log_mix = torch.logsumexp(log_lik + log_p_prior.view(1, 1, k), dim=-1)  # [K, S]
    eig_val = 0.0
    for i in range(k):
        pi = float(p_vec[i].item())
        if pi <= 1e-12:
            continue
        kl_i_mix = float(torch.mean(log_lik[i, :, i] - log_mix[i, :]).item())
        eig_val += pi * kl_i_mix

    h_prior = shannon_entropy([float(x) for x in p_vec.tolist()])
    eig_val = max(0.0, min(h_prior, eig_val))

    # 2. Pairwise JSD diagnostic: sum_{i,j} p_i p_j D_JS(P_i || P_j)
    log_half = math.log(0.5)
    jsd_total = 0.0
    for i in range(k):
        pi = float(p_vec[i].item())
        if pi <= 1e-12:
            continue
        for j in range(i + 1, k):
            pj = float(p_vec[j].item())
            if pj <= 1e-12:
                continue
            # KL(P_i || M_ij) estimated on samples from P_i
            m_on_i = torch.logaddexp(log_lik[i, :, i], log_lik[i, :, j]) + log_half
            kl_i = float(torch.mean(log_lik[i, :, i] - m_on_i).item())
            # KL(P_j || M_ij) estimated on samples from P_j
            m_on_j = torch.logaddexp(log_lik[j, :, i], log_lik[j, :, j]) + log_half
            kl_j = float(torch.mean(log_lik[j, :, j] - m_on_j).item())
            d_js_ij = max(0.0, 0.5 * (kl_i + kl_j))
            # Both (i, j) and (j, i) terms appear in sum_{i,j} p_i p_j D_JS(P_i, P_j)
            jsd_total += 2.0 * pi * pj * d_js_ij

    return eig_val, jsd_total


# =====================================================================
# 2. BAYESIAN LINEAR MECHANISM OPERATOR
# =====================================================================
@dataclass
class BayesianLinearMechanism:
    """Matrix-normal conjugate Bayesian linear regression for predicting target y in R^D
    from feature vector phi in R^P, yielding full predictive N(W @ phi, (1 + phi^T V phi) Sigma).
    """

    weights: torch.Tensor       # [D, P] posterior mean
    param_cov: torch.Tensor     # [P, P] posterior precision inverse Lambda^{-1}
    noise_cov: torch.Tensor     # [D, D] empirical residual covariance Sigma_aleatoric
    r2_score: float = 0.0
    n_samples: int = 0

    @classmethod
    def fit(
        cls,
        X_feat: torch.Tensor,
        Y_target: torch.Tensor,
        ridge: float = 1e-2,
        min_var: float = 1e-4,
    ) -> "BayesianLinearMechanism":
        """Fits conjugate ridge / Bayesian linear regression on [M, P] -> [M, D]."""
        X = X_feat.detach().float()
        Y = Y_target.detach().float()
        m, p = X.shape
        d = Y.shape[1]

        xtx = X.T @ X + ridge * torch.eye(p, dtype=torch.float32)
        param_cov = torch.linalg.inv(xtx)
        w_T = param_cov @ (X.T @ Y)  # [P, D]
        weights = w_T.T.contiguous()  # [D, P]

        pred = X @ w_T
        resid = Y - pred
        dof = max(4.0, float(m - p))
        noise_cov = (resid.T @ resid) / dof
        noise_cov = 0.5 * (noise_cov + noise_cov.T)
        # Mild shrinkage toward isotropic floor prevents singular covariance in low-variance directions
        noise_cov = noise_cov + min_var * torch.eye(d, dtype=torch.float32)

        y_centered = Y - Y.mean(dim=0, keepdim=True)
        tot_ss = float(torch.sum(y_centered * y_centered).item()) + 1e-8
        res_ss = float(torch.sum(resid * resid).item())
        r2 = max(0.0, 1.0 - res_ss / tot_ss)

        return cls(
            weights=weights,
            param_cov=param_cov,
            noise_cov=noise_cov,
            r2_score=r2,
            n_samples=m,
        )

    def predict(
        self,
        phi: torch.Tensor,
        extra_cov: Optional[torch.Tensor] = None,
    ) -> PredictiveGaussian:
        """Returns full predictive Gaussian N(W phi, (1 + phi^T V phi) Sigma + extra_cov)."""
        phi_1d = phi.detach().float().reshape(-1)
        mean = self.weights @ phi_1d
        epistemic_quad = float((phi_1d @ self.param_cov @ phi_1d).item())
        scale = 1.0 + max(0.0, epistemic_quad)
        cov = scale * self.noise_cov
        if extra_cov is not None:
            cov = cov + extra_cov.detach().float()
        return PredictiveGaussian(mean=mean, cov=cov)


# =====================================================================
# 3. WORLD EVIDENCE (OBSERVATIONS, INTERVENTIONS, OUTCOMES)
# =====================================================================
@dataclass
class CandidateIntervention:
    """Candidate action in bound slot coordinates (mapped to obs_row at execution time)."""

    action_id: str
    target_slot: int                 # -1 for no_op
    delta_obs: torch.Tensor          # [obs_dim] observation-space nudge
    amplitude: float
    cost: float
    risk: float
    is_noop: bool = False


@dataclass
class InterventionRecord:
    """Logged outcome of an executed (or passive) experiment step."""

    decision_step: int
    intervention_step: int           # step when do(a) takes effect on target_slot
    outcome_step: int                # step when downstream target entity responds
    action: CandidateIntervention
    obs_row_executed: int
    eig_predicted: float
    jsd_diagnostic: float
    utility_score: float
    entropy_before: float
    entropy_after: float
    realized_ig: float
    posterior_before: Dict[str, float]
    posterior_after: Dict[str, float]
    off_manifold_shift: float
    realized_target_obs: Optional[torch.Tensor] = None


class WorldEvidence:
    """Accumulates bound observational trajectories, executed interventions, and outcomes."""

    def __init__(self, num_entities: int = 6, obs_dim: int = 8):
        self.num_entities = num_entities
        self.obs_dim = obs_dim
        self.steps: List[int] = []
        self.bound_raw: List[torch.Tensor] = []   # each [N, obs_dim]
        self.bound_cent: List[torch.Tensor] = []  # each [N, obs_dim]
        self.intervened_slots: List[Optional[int]] = []
        self.interventions: List[InterventionRecord] = []

    def add_observation(
        self,
        step: int,
        x_raw: torch.Tensor,
        x_cent: torch.Tensor,
        intervened_slot: Optional[int] = None,
    ) -> None:
        self.steps.append(int(step))
        self.bound_raw.append(x_raw.detach().clone().float())
        self.bound_cent.append(x_cent.detach().clone().float())
        self.intervened_slots.append(intervened_slot)

    def add_intervention_record(self, rec: InterventionRecord) -> None:
        self.interventions.append(rec)

    @property
    def num_observations(self) -> int:
        return len(self.bound_cent)

    def get_observational_tensor(self, max_step: Optional[int] = None) -> torch.Tensor:
        """Returns stacked [T, N, obs_dim] centered observations up to max_step (unintervened)."""
        rows: List[torch.Tensor] = []
        for s, xc, islot in zip(self.steps, self.bound_cent, self.intervened_slots):
            if max_step is not None and s > max_step:
                break
            if islot is None:
                rows.append(xc)
        if not rows:
            return torch.zeros(0, self.num_entities, self.obs_dim)
        return torch.stack(rows, dim=0)

    def get_all_centered_tensor(self) -> torch.Tensor:
        if not self.bound_cent:
            return torch.zeros(0, self.num_entities, self.obs_dim)
        return torch.stack(self.bound_cent, dim=0)

    def total_intervention_cost(self) -> float:
        return float(sum(r.action.cost for r in self.interventions if not r.action.is_noop))

    def num_active_interventions(self) -> int:
        return sum(1 for r in self.interventions if not r.action.is_noop)


# =====================================================================
# 4. WORLD HYPOTHESIS
# =====================================================================
class WorldHypothesis:
    """Represents one candidate causal world structure and its full predictive model.

    Supports:
      - 'chain':   u --(lag 1)--> w --(lag 1)--> v  (mediated influence)
      - 'fork':    u --(lag 1)--> w,  u --(lag 2)--> v  (common cause)
      - 'unknown': Out-of-set alternative outside {chain, fork}; matches observational
                   manifold on passive data and widens dynamically when off-manifold
                   interventions break the observational dependency u -> w!
      - 'custom':  Custom predictive callable (for controlled unit tests such as
                   heteroscedastic equal-mean variance discrimination).
    """

    def __init__(
        self,
        name: str,
        kind: Literal["chain", "fork", "unknown", "custom"],
        num_entities: int = 6,
        obs_dim: int = 8,
        triad: Optional[Tuple[int, int, int]] = None,
        adj: Optional[torch.Tensor] = None,
        lags: Optional[torch.Tensor] = None,
        custom_predictor: Optional[Callable[[CandidateIntervention], PredictiveGaussian]] = None,
    ):
        self.name = name
        self.kind = kind
        self.num_entities = num_entities
        self.obs_dim = obs_dim
        self.triad = triad  # (u_driver, w_mediator, v_target) in bound slot IDs
        self.adj = adj.clone() if adj is not None else torch.zeros(num_entities, num_entities)
        self.lags = lags.clone() if lags is not None else torch.zeros(num_entities, num_entities, dtype=torch.long)
        self._custom_predictor = custom_predictor

        # Fitted Bayesian linear operators (populated by fit_from_observational)
        self.mech_u_to_w: Optional[BayesianLinearMechanism] = None
        self.mech_v_chain: Optional[BayesianLinearMechanism] = None  # v_t <- [v_{t-1}, w_{t-1}]
        self.mech_v_fork: Optional[BayesianLinearMechanism] = None   # v_t <- [v_{t-1}, u_{t-2}]
        self.mech_v_joint: Optional[BayesianLinearMechanism] = None  # v_t <- [v_{t-1}, w_{t-1}, u_{t-2}]
        self.mech_v_self: Optional[BayesianLinearMechanism] = None   # v_t <- [v_{t-1}]
        self.obs_distinguishability: float = 0.0  # gamma_w in [0, 1]: 0 under exact obs equivalence!
        self.obs_w_noise_norm: float = 0.15       # Expected ||w - W_uw u|| on passive data
        self.target_dyn_cov: torch.Tensor = torch.eye(obs_dim) / float(obs_dim)
        # Expected squared norm ratio E[||dy_unk||^2] / ||delta_w||^2 for unit-trace target_dyn_cov
        self.unknown_var_gain: float = 1.80

        # Evidence tracking per hypothesis
        self.supported_steps: int = 0
        self.contradicted_steps: int = 0
        self.cumulative_log_lik: float = 0.0

    def fit_from_observational(
        self,
        X_obs: torch.Tensor,
        ridge: float = 2e-2,
    ) -> None:
        """Fits Bayesian linear mechanisms for the ambiguous triad from observational data [T, N, D]."""
        if self.kind == "custom" or self.triad is None:
            return
        u, w, v = self.triad
        t_len = X_obs.shape[0]
        if t_len < 12:
            raise ValueError(f"Need at least 12 observational steps to fit WorldHypothesis, got {t_len}")

        # 1. Fit u_{t-1} -> w_t
        X_u_lag1 = X_obs[1:-1, u, :]    # aligns with w_{t-1} (indices 2..T-1 -> lag 1 is 1..T-2)
        Y_w_curr = X_obs[2:, w, :]
        self.mech_u_to_w = BayesianLinearMechanism.fit(X_u_lag1, Y_w_curr, ridge=ridge)

        # Residual of w given u on training window (to measure on-manifold noise floor)
        X_u_for_w = X_obs[0:-2, u, :]   # t-2
        Y_w_lag1 = X_obs[1:-1, w, :]    # t-1
        w_pred_from_u = X_u_for_w @ self.mech_u_to_w.weights.T
        r_w = Y_w_lag1 - w_pred_from_u  # [T-2, D]
        r_w_norms = torch.norm(r_w, dim=-1)
        self.obs_w_noise_norm = float(torch.mean(r_w_norms).item() + 2.5 * torch.std(r_w_norms).item())

        # 2. Fit v_t mechanisms on indices t = 2 .. T-1
        Y_v = X_obs[2:, v, :]
        X_v_lag1 = X_obs[1:-1, v, :]
        self.mech_v_self = BayesianLinearMechanism.fit(X_v_lag1, Y_v, ridge=ridge)

        phi_chain = torch.cat([X_v_lag1, Y_w_lag1], dim=-1)                # [T-2, 2D]
        phi_fork = torch.cat([X_v_lag1, X_u_for_w], dim=-1)                # [T-2, 2D]
        phi_joint = torch.cat([X_v_lag1, Y_w_lag1, X_u_for_w], dim=-1)     # [T-2, 3D]
        self.mech_v_chain = BayesianLinearMechanism.fit(phi_chain, Y_v, ridge=ridge)
        self.mech_v_fork = BayesianLinearMechanism.fit(phi_fork, Y_v, ridge=ridge)
        self.mech_v_joint = BayesianLinearMechanism.fit(phi_joint, Y_v, ridge=ridge)

        # 3. Exact errors-in-variables observational equivalence test:
        #    When w has zero latent process noise (exact obs equivalence), x_w(t-1) and
        #    W_{uw} x_u(t-2) are two symmetric noisy sensors of the same latent vector, so
        #    per-step MSE_chain and MSE_fork have zero systematic difference AND both Chain
        #    and Fork share the identical Bayes-optimal denoised observational filter (mech_v_joint).
        #    If w actually has real latent process noise (non-equivalent world), one of Chain/Fork
        #    significantly outperforms the other on passive data (paired |t| > 2.5), activating
        #    obs_distinguishability > 0 so passive evidence naturally separates them!
        err_ch_sq = torch.sum((Y_v - (phi_chain @ self.mech_v_chain.weights.T)) ** 2, dim=-1)
        err_fk_sq = torch.sum((Y_v - (phi_fork @ self.mech_v_fork.weights.T)) ** 2, dim=-1)
        diff_sq = err_fk_sq - err_ch_sq  # >0 favors Chain, <0 favors Fork
        mean_diff = float(torch.mean(diff_sq).item())
        se_diff = float(torch.std(diff_sq).item()) / math.sqrt(max(1.0, float(diff_sq.shape[0])))
        paired_t = abs(mean_diff) / (se_diff + 1e-8)
        base_mse_avg = 0.5 * float(torch.mean(err_ch_sq + err_fk_sq).item()) + 1e-8
        rel_gap = abs(mean_diff) / base_mse_avg

        if paired_t > 2.5 and rel_gap > 0.08:
            self.obs_distinguishability = float(min(1.0, rel_gap))
        else:
            self.obs_distinguishability = 0.0

        # 4. Empirical covariance of v's centered observations (captures v's dynamical subspace!)
        vc = Y_v - Y_v.mean(dim=0, keepdim=True)
        emp_cov = (vc.T @ vc) / max(1.0, float(vc.shape[0] - 1))
        emp_cov = 0.5 * (emp_cov + emp_cov.T)
        # Normalize to unit trace so unknown_var_gain directly equals E[||dy_unk||^2] / ||delta_w||^2
        tr = float(torch.trace(emp_cov).item()) + 1e-6
        self.target_dyn_cov = emp_cov / tr

    def off_manifold_distance(self, x_u_lag2: torch.Tensor, x_w_lag1: torch.Tensor) -> float:
        """Measures how far mediator w(t-1) departed from its observational parent prediction W_uw u(t-2)."""
        if self.mech_u_to_w is None:
            return 0.0
        w_nat = self.mech_u_to_w.weights @ x_u_lag2.detach().float()
        return float(torch.norm(x_w_lag1.detach().float() - w_nat).item())

    def predict_target_distribution(
        self,
        x_v_lag1: torch.Tensor,
        x_w_lag1: torch.Tensor,
        x_u_lag2: torch.Tensor,
        w_intervened: bool = False,
        w_extra_cov: Optional[torch.Tensor] = None,
    ) -> PredictiveGaussian:
        """Predicts full distribution P(x_v(t) | x_v(t-1), x_w(t-1), x_u(t-2), w_intervened, W).

        Under observational data (`w_intervened=False`), applies the exact errors-in-variables
        Kalman gain `kalman_gain_obs` so observationally equivalent Chain and Fork models yield
        identical observational predictive distributions (preventing sensor-noise random walks).
        Under graph mutilation (`w_intervened=True`, i.e., `do(w)`), severs `u -> w` so `K_w = 1`
        for Chain while remaining `0` for Fork, and triggers off-manifold variance expansion for
        the out-of-set Unknown hypothesis!
        """
        if (
            self.mech_v_chain is None
            or self.mech_v_fork is None
            or self.mech_v_joint is None
            or self.mech_u_to_w is None
        ):
            raise RuntimeError(f"WorldHypothesis '{self.name}' has not been fitted yet.")

        xv = x_v_lag1.detach().float()
        xw = x_w_lag1.detach().float()
        xu = x_u_lag2.detach().float()

        w_nat = self.mech_u_to_w.weights @ xu
        d_off = float(torch.norm(xw - w_nat).item())

        # Pure single-parent interventional predictions (used when do(w) mutilates u -> w)
        phi_fork = torch.cat([xv, xu], dim=-1)
        dist_fork_mutilated = self.mech_v_fork.predict(phi_fork)

        phi_chain = torch.cat([xv, xw], dim=-1)
        extra_ch = None
        if w_extra_cov is not None:
            W_wv = self.mech_v_chain.weights[:, self.obs_dim :]
            extra_ch = W_wv @ w_extra_cov @ W_wv.T
        dist_chain_mutilated = self.mech_v_chain.predict(phi_chain, extra_cov=extra_ch)

        # Observational regime (no intervention on w):
        # Under exact observational equivalence (obs_distinguishability == 0), Chain, Fork, and
        # an observationally-equivalent Unknown world share the exact joint Bayes-denoised
        # observational filter (averaging symmetric sensor noise across x_w and x_u)!
        if not w_intervened:
            phi_joint = torch.cat([xv, xw, xu], dim=-1)
            dist_joint = self.mech_v_joint.predict(phi_joint)
            g = self.obs_distinguishability
            if g <= 1e-6:
                return dist_joint
            # Non-equivalent world: blend joint observational filter toward structural parent
            if self.kind == "chain":
                mu = (1.0 - g) * dist_joint.mean + g * dist_chain_mutilated.mean
                cov = (1.0 - g) * dist_joint.cov + g * dist_chain_mutilated.cov
                return PredictiveGaussian(mean=mu, cov=cov)
            if self.kind == "fork":
                mu = (1.0 - g) * dist_joint.mean + g * dist_fork_mutilated.mean
                cov = (1.0 - g) * dist_joint.cov + g * dist_fork_mutilated.cov
                return PredictiveGaussian(mean=mu, cov=cov)
            return dist_joint

        # Interventional regime (w_intervened=True: graph mutilation severs u -> w!)
        if self.kind == "chain":
            return dist_chain_mutilated
        if self.kind == "fork":
            return dist_fork_mutilated
        if self.kind == "unknown":
            # Off-manifold structural alternative: centered at the neutral zero-interventional-effect
            # baseline (prior mean delta_y = 0 for an unknown do(w) mechanism) with unit-trace
            # dynamical covariance scaled by unknown_var_gain * d_off^2 (physically O(1) operator norm).
            excess = max(0.5 * d_off, max(0.0, d_off - self.obs_w_noise_norm))
            mu_u = dist_fork_mutilated.mean
            base_cov = 0.5 * (dist_chain_mutilated.cov + dist_fork_mutilated.cov)
            cov_u = base_cov + (self.unknown_var_gain * (excess * excess)) * self.target_dyn_cov
            return PredictiveGaussian(mean=mu_u, cov=cov_u)

        raise ValueError(f"Unsupported WorldHypothesis kind: {self.kind}")

    def predict_for_action(
        self,
        action: CandidateIntervention,
        x_hist_cent: torch.Tensor,
        x_prev_cent: Optional[torch.Tensor] = None,
    ) -> PredictiveGaussian:
        """Predicts outcome distribution P(Y | do(action), W) at step t+2 given current state x_hist_cent.

        `x_hist_cent` is the bound centered state at decision step t ([N, D]).
        """
        if self.kind == "custom":
            if self._custom_predictor is None:
                raise RuntimeError("Custom WorldHypothesis requires custom_predictor.")
            return self._custom_predictor(action)

        if self.triad is None or self.mech_u_to_w is None or self.mech_v_self is None:
            raise RuntimeError(f"WorldHypothesis '{self.name}' is not fitted.")

        u, w, v = self.triad
        x_t = x_hist_cent.detach().float()
        x_tm1 = x_prev_cent.detach().float() if x_prev_cent is not None else x_t

        # Step t+1 simulation under do(action):
        # 1. Predict v_{t+1} (before any t+1 intervention on w can affect v, since w -> v has lag 1!).
        #    If action directly intervenes on v, v_{t+1} is mutilated to x_v(t) + delta_obs!
        if (not action.is_noop) and action.target_slot == v:
            x_v_tp1 = x_t[v] + action.delta_obs.detach().float()
        else:
            # Predict v_{t+1} observationally using t and t-1 (identical under Chain & Fork!)
            dist_v_tp1 = self.predict_target_distribution(
                x_v_lag1=x_t[v],
                x_w_lag1=x_t[w],
                x_u_lag2=x_tm1[u],
                w_intervened=False,
            )
            x_v_tp1 = dist_v_tp1.mean

        # 2. Predict w_{t+1}:
        #    If action is do(w), graph mutilation severs u -> w!
        #    Otherwise w_{t+1} follows u_t -> w_{t+1} naturally.
        w_is_intervened = (not action.is_noop) and (action.target_slot == w)
        if w_is_intervened:
            x_w_tp1 = x_t[w] + action.delta_obs.detach().float()
            w_extra_cov = None
        else:
            dist_w_tp1 = self.mech_u_to_w.predict(x_t[u])
            x_w_tp1 = dist_w_tp1.mean
            w_extra_cov = dist_w_tp1.cov

        # 3. Step t+2 prediction of target v_{t+2} given v_{t+1}, w_{t+1}, u_t:
        return self.predict_target_distribution(
            x_v_lag1=x_v_tp1,
            x_w_lag1=x_w_tp1,
            x_u_lag2=x_t[u],
            w_intervened=w_is_intervened,
            w_extra_cov=w_extra_cov,
        )


# =====================================================================
# 5. HYPOTHESIS POPULATION (AUTO-DISCOVERY + MANDATORY UNKNOWN WORLD)
# =====================================================================
@dataclass
class TriadDiscoveryInfo:
    """Unsupervised diagnostics for the discovered ambiguous triad (u, w, v)."""

    triad: Tuple[int, int, int]
    r2_u_to_w: float
    r2_chain: float
    r2_fork: float
    r2_both: float
    background_edges: List[Tuple[int, int, int]]  # list of (src, dst, lag)


class HypothesisPopulation:
    """Maintains competing WorldHypothesis objects, including optional/mandatory W_unknown."""

    def __init__(
        self,
        hypotheses: Optional[List[WorldHypothesis]] = None,
        discovery_info: Optional[TriadDiscoveryInfo] = None,
    ):
        self.hypotheses: List[WorldHypothesis] = list(hypotheses) if hypotheses is not None else []
        self.discovery_info: Optional[TriadDiscoveryInfo] = discovery_info

    def __len__(self) -> int:
        return len(self.hypotheses)

    @property
    def names(self) -> List[str]:
        return [h.name for h in self.hypotheses]

    def get(self, name: str) -> WorldHypothesis:
        for h in self.hypotheses:
            if h.name == name:
                return h
        raise KeyError(f"Unknown hypothesis: {name}")

    def has_unknown(self) -> bool:
        return any(h.kind == "unknown" for h in self.hypotheses)

    @classmethod
    def discover_from_evidence(
        cls,
        evidence: WorldEvidence,
        include_unknown: bool = True,
        ridge: float = 2e-2,
    ) -> "HypothesisPopulation":
        """Automatically discovers the observationally ambiguous triad (u, w, v) and
        unambiguous background edges strictly from bound Stage A observations (ZERO oracle!).

        Constructs competing worlds:
          - 'chain':   background edges + (w --lag 1--> v)
          - 'fork':    background edges + (u --lag 2--> v)
          - 'unknown': out-of-set alternative outside {chain, fork} (if include_unknown=True)
        """
        X_obs = evidence.get_observational_tensor()  # [T, N, D]
        t_len, n, d = X_obs.shape
        if t_len < 20:
            raise ValueError(f"Need at least 20 observational steps for triad discovery, got {t_len}")

        # Helper: incremental R^2 gain of adding predictor P to target's AR(1) baseline
        def ar_mse(target_idx: int) -> float:
            Y = X_obs[2:, target_idx, :]
            X_self = X_obs[1:-1, target_idx, :]
            m = BayesianLinearMechanism.fit(X_self, Y, ridge=ridge)
            pred = X_self @ m.weights.T
            return float(torch.mean((Y - pred) ** 2).item()) + 1e-8

        def cond_mse(target_idx: int, extra_feats: List[torch.Tensor]) -> float:
            Y = X_obs[2:, target_idx, :]
            X_self = X_obs[1:-1, target_idx, :]
            phi = torch.cat([X_self] + extra_feats, dim=-1)
            m = BayesianLinearMechanism.fit(phi, Y, ridge=ridge)
            pred = phi @ m.weights.T
            return float(torch.mean((Y - pred) ** 2).item())

        base_mses = [ar_mse(i) for i in range(n)]

        # Step 1: Score all directed lag-1 links (u -> w) by incremental variance explained over AR(1)
        lag1_gain = torch.zeros(n, n)
        for u in range(n):
            for w in range(n):
                if u == w:
                    continue
                mse_uw = cond_mse(w, [X_obs[1:-1, u, :]])
                lag1_gain[u, w] = max(0.0, 1.0 - mse_uw / base_mses[w])

        # Identify strong asymmetric lag-1 causal drivers (u -> w clearly beats reverse w -> u)
        strong_lag1: List[Tuple[int, int, float]] = []
        for u in range(n):
            for w in range(n):
                if u == w:
                    continue
                g_fwd = float(lag1_gain[u, w].item())
                g_rev = float(lag1_gain[w, u].item())
                if g_fwd > 0.25 and g_fwd > g_rev + 0.15:
                    strong_lag1.append((u, w, g_fwd))

        # Step 2: Search for ambiguous triads (u -> w, and v explained equally well by w_{t-1} and u_{t-2})
        best_triad: Optional[TriadDiscoveryInfo] = None
        best_score = -1.0
        for u, w, g_uw in strong_lag1:
            for v in range(n):
                if v == u or v == w:
                    continue
                mse_chain = cond_mse(v, [X_obs[1:-1, w, :]])
                mse_fork = cond_mse(v, [X_obs[0:-2, u, :]])
                mse_both = cond_mse(v, [X_obs[1:-1, w, :], X_obs[0:-2, u, :]])

                r2_chain = max(0.0, 1.0 - mse_chain / base_mses[v])
                r2_fork = max(0.0, 1.0 - mse_fork / base_mses[v])
                r2_both = max(0.0, 1.0 - mse_both / base_mses[v])

                min_r2 = min(r2_chain, r2_fork)
                gap = abs(r2_chain - r2_fork)
                add_gain = max(0.0, r2_both - max(r2_chain, r2_fork))

                # Observational ambiguity criterion: both Chain and Fork strongly explain v,
                # neither dominates, and combining them adds negligible observational fit!
                if min_r2 > 0.22 and gap < 0.12 and add_gain < 0.08:
                    # Prefer highest explanatory strength + tightest observational tie
                    score = min_r2 + 0.5 * g_uw - 2.0 * gap - 2.0 * add_gain
                    if score > best_score:
                        best_score = score
                        best_triad = TriadDiscoveryInfo(
                            triad=(u, w, v),
                            r2_u_to_w=g_uw,
                            r2_chain=r2_chain,
                            r2_fork=r2_fork,
                            r2_both=r2_both,
                            background_edges=[],
                        )

        # Fallback if data was very noisy: pick highest-min-R2 triad over all strong lag-1 edges
        if best_triad is None:
            for u, w, g_uw in sorted(strong_lag1, key=lambda x: x[2], reverse=True):
                for v in range(n):
                    if v == u or v == w:
                        continue
                    r2_chain = max(0.0, 1.0 - cond_mse(v, [X_obs[1:-1, w, :]]) / base_mses[v])
                    r2_fork = max(0.0, 1.0 - cond_mse(v, [X_obs[0:-2, u, :]]) / base_mses[v])
                    score = min(r2_chain, r2_fork)
                    if score > best_score:
                        best_score = score
                        best_triad = TriadDiscoveryInfo(
                            triad=(u, w, v),
                            r2_u_to_w=g_uw,
                            r2_chain=r2_chain,
                            r2_fork=r2_fork,
                            r2_both=max(r2_chain, r2_fork),
                            background_edges=[],
                        )

        if best_triad is None:
            best_triad = TriadDiscoveryInfo(
                triad=(0, 1, 2),
                r2_u_to_w=0.0,
                r2_chain=0.0,
                r2_fork=0.0,
                r2_both=0.0,
                background_edges=[],
            )

        u_t, w_t, v_t = best_triad.triad

        # Step 3: Collect unambiguous background causal edges (excluding incoming edges to ambiguous v_t)
        bg_edges: List[Tuple[int, int, int]] = []
        bg_adj = torch.zeros(n, n, dtype=torch.float32)
        bg_lags = torch.zeros(n, n, dtype=torch.long)
        for src, dst, g_fwd in strong_lag1:
            if dst == v_t:
                continue
            # Ensure best single lag-1 parent per non-target node (avoid confounded secondary links)
            best_src_for_dst = int(torch.argmax(lag1_gain[:, dst]).item())
            if src == best_src_for_dst:
                bg_edges.append((src, dst, 1))
                bg_adj[src, dst] = 1.0
                bg_lags[src, dst] = 1
        # Always ensure triad's u -> w edge is in background skeleton
        if bg_adj[u_t, w_t].item() < 0.5:
            bg_edges.append((u_t, w_t, 1))
            bg_adj[u_t, w_t] = 1.0
            bg_lags[u_t, w_t] = 1
        best_triad.background_edges = bg_edges

        # Step 4: Construct competing WorldHypothesis instances and fit on observational data
        adj_chain = bg_adj.clone()
        lags_chain = bg_lags.clone()
        adj_chain[w_t, v_t] = 1.0
        lags_chain[w_t, v_t] = 1

        adj_fork = bg_adj.clone()
        lags_fork = bg_lags.clone()
        adj_fork[u_t, v_t] = 1.0
        lags_fork[u_t, v_t] = 2

        adj_unknown = bg_adj.clone()
        lags_unknown = bg_lags.clone()

        h_chain = WorldHypothesis(
            name="chain",
            kind="chain",
            num_entities=n,
            obs_dim=d,
            triad=(u_t, w_t, v_t),
            adj=adj_chain,
            lags=lags_chain,
        )
        h_fork = WorldHypothesis(
            name="fork",
            kind="fork",
            num_entities=n,
            obs_dim=d,
            triad=(u_t, w_t, v_t),
            adj=adj_fork,
            lags=lags_fork,
        )
        h_chain.fit_from_observational(X_obs, ridge=ridge)
        h_fork.fit_from_observational(X_obs, ridge=ridge)

        hyps = [h_chain, h_fork]
        if include_unknown:
            h_unk = WorldHypothesis(
                name="unknown",
                kind="unknown",
                num_entities=n,
                obs_dim=d,
                triad=(u_t, w_t, v_t),
                adj=adj_unknown,
                lags=lags_unknown,
            )
            h_unk.fit_from_observational(X_obs, ridge=ridge)
            hyps.append(h_unk)

        return cls(hypotheses=hyps, discovery_info=best_triad)


# =====================================================================
# 6. HYPOTHESIS POSTERIOR (CALIBRATED BAYESIAN BELIEF TRACKER)
# =====================================================================
class HypothesisPosterior:
    """Maintains calibrated Bayesian probabilities P(W | D) over a HypothesisPopulation."""

    def __init__(
        self,
        population: HypothesisPopulation,
        prior: Optional[Dict[str, float]] = None,
        min_prob_floor: float = 1e-6,
    ):
        self.population = population
        self.min_prob_floor = min_prob_floor
        names = population.names
        if prior is None:
            # Uniform prior over competing worlds (maximizes initial observational ignorance)
            u_val = 1.0 / float(max(1, len(names)))
            probs = {name: u_val for name in names}
        else:
            raw = {name: max(min_prob_floor, float(prior.get(name, 1.0 / len(names)))) for name in names}
            s = sum(raw.values())
            probs = {name: v / s for name, v in raw.items()}

        self._log_probs: Dict[str, float] = {
            name: math.log(max(min_prob_floor, p)) for name, p in probs.items()
        }
        self._normalize()
        self.history: List[Tuple[int, Dict[str, float], float]] = []

    def _normalize(self) -> None:
        mx = max(self._log_probs.values())
        unnorm = {k: math.exp(max(-60.0, v - mx)) for k, v in self._log_probs.items()}
        total = sum(unnorm.values()) + 1e-30
        floored = {k: max(self.min_prob_floor, v / total) for k, v in unnorm.items()}
        f_sum = sum(floored.values())
        self._probs: Dict[str, float] = {k: v / f_sum for k, v in floored.items()}
        self._log_probs = {k: math.log(max(1e-30, v)) for k, v in self._probs.items()}

    def probabilities(self) -> Dict[str, float]:
        return dict(self._probs)

    def prob_list(self) -> List[float]:
        return [self._probs[h.name] for h in self.population.hypotheses]

    def entropy(self) -> float:
        return shannon_entropy(self.prob_list())

    def max_entropy(self) -> float:
        k = len(self.population.hypotheses)
        return math.log(float(k)) if k > 1 else 0.0

    def normalized_entropy(self) -> float:
        me = self.max_entropy()
        return self.entropy() / me if me > 1e-12 else 0.0

    def map_hypothesis(self) -> Tuple[str, float]:
        best_name = max(self._probs, key=lambda k: self._probs[k])
        return best_name, self._probs[best_name]

    def record_snapshot(self, step: int) -> None:
        self.history.append((int(step), self.probabilities(), self.entropy()))

    def update_from_distributions(
        self,
        step: int,
        outcome: torch.Tensor,
        pred_dists: Dict[str, PredictiveGaussian],
        temper: float = 1.0,
    ) -> Tuple[float, Dict[str, float]]:
        """Exact Bayesian update P(W | D, y) proportional to P(W | D) * P(y | W)^temper.

        Returns (realized_information_gain_nats, log_likelihoods_by_name).
        """
        h_before = self.entropy()
        y_vec = outcome.detach().float().reshape(-1)
        log_liks: Dict[str, float] = {}

        for h in self.population.hypotheses:
            dist = pred_dists[h.name]
            ll = float(dist.log_prob(y_vec).item())
            log_liks[h.name] = ll
            h.cumulative_log_lik += ll
            self._log_probs[h.name] += temper * ll

        # Track evidence support/contradiction per hypothesis
        best_ll = max(log_liks.values())
        for h in self.population.hypotheses:
            if log_liks[h.name] >= best_ll - 2.0:
                h.supported_steps += 1
            else:
                h.contradicted_steps += 1

        self._normalize()
        h_after = self.entropy()
        self.record_snapshot(step)
        return (h_before - h_after), log_liks

    def update_observational_step(
        self,
        step: int,
        x_t: torch.Tensor,
        x_tm1: torch.Tensor,
        x_tm2: torch.Tensor,
    ) -> Tuple[float, Dict[str, float]]:
        """Updates posterior from a passive observational transition (no intervention)."""
        if self.population.discovery_info is None:
            return 0.0, {}
        u, w, v = self.population.discovery_info.triad
        dists: Dict[str, PredictiveGaussian] = {}
        for h in self.population.hypotheses:
            dists[h.name] = h.predict_target_distribution(
                x_v_lag1=x_tm1[v],
                x_w_lag1=x_tm1[w],
                x_u_lag2=x_tm2[u],
                w_intervened=False,
            )
        return self.update_from_distributions(step=step, outcome=x_t[v], pred_dists=dists)

    def update_interventional_outcome(
        self,
        step: int,
        x_outcome: torch.Tensor,
        x_int_step: torch.Tensor,
        x_pre_int: torch.Tensor,
        intervened_slot: int,
    ) -> Tuple[float, Dict[str, float]]:
        """Updates posterior from the realized outcome at step t_int + 1 after do(intervened_slot)."""
        if self.population.discovery_info is None:
            return 0.0, {}
        u, w, v = self.population.discovery_info.triad
        w_was_intervened = (intervened_slot == w)
        dists: Dict[str, PredictiveGaussian] = {}
        for h in self.population.hypotheses:
            dists[h.name] = h.predict_target_distribution(
                x_v_lag1=x_int_step[v],
                x_w_lag1=x_int_step[w],
                x_u_lag2=x_pre_int[u],
                w_intervened=w_was_intervened,
            )
        return self.update_from_distributions(step=step, outcome=x_outcome[v], pred_dists=dists)


# =====================================================================
# 7. INTERVENTION PREDICTOR (CANDIDATE PROPOSALS & DO-PREDICTIONS)
# =====================================================================
class InterventionPredictor:
    """Proposes physically grounded observation-space interventions along each slot's
    unsupervised empirical dynamical principal directions and predicts full outcome
    distributions P(Y | do(a), w_i) across all competing world hypotheses.
    """

    def __init__(
        self,
        base_cost: float = 0.08,
        amp_cost_weight: float = 0.03,
        risk_threshold: float = 2.6,
        candidate_amplitudes: Tuple[float, ...] = (1.1, 1.75),
    ):
        self.base_cost = base_cost
        self.amp_cost_weight = amp_cost_weight
        self.risk_threshold = risk_threshold
        self.candidate_amplitudes = candidate_amplitudes

    def estimate_dynamical_axes(self, evidence: WorldEvidence) -> torch.Tensor:
        """Extracts top 2 empirical dynamical SVD unit vectors [N, 2, D] per bound slot
        strictly from Stage A centered observations (zero oracle access to Q_obs!).
        """
        X = evidence.get_observational_tensor()  # [T, N, D]
        n = evidence.num_entities
        d = evidence.obs_dim
        axes = torch.zeros(n, 2, d, dtype=torch.float32)
        if X.shape[0] < 4:
            axes[:, 0, 0] = 1.0
            axes[:, 1, min(1, d - 1)] = 1.0
            return axes

        for k in range(n):
            xk = X[:, k, :] - X[:, k, :].mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(xk, full_matrices=False)
            axes[k, 0] = vh[0] / (torch.norm(vh[0]) + 1e-8)
            axes[k, 1] = vh[1] / (torch.norm(vh[1]) + 1e-8)
        return axes

    def propose_candidates(
        self,
        evidence: WorldEvidence,
        round_idx: int = 0,
    ) -> List[CandidateIntervention]:
        """Builds candidate intervention set A = {no_op} U {do(slot k, amp) for k in 0..N-1}."""
        n = evidence.num_entities
        d = evidence.obs_dim
        x_curr = evidence.bound_cent[-1] if evidence.bound_cent else torch.zeros(n, d)
        axes = self.estimate_dynamical_axes(evidence)
        axis_choice = round_idx % 2

        candidates: List[CandidateIntervention] = [
            CandidateIntervention(
                action_id="no_op",
                target_slot=-1,
                delta_obs=torch.zeros(d, dtype=torch.float32),
                amplitude=0.0,
                cost=0.0,
                risk=0.0,
                is_noop=True,
            )
        ]

        for slot in range(n):
            u_dir = axes[slot, axis_choice]
            # Push opposite to current projection along u_dir so post-intervention state stays
            # safely inside linear bounds while maximizing separation from natural dynamics!
            proj = float(torch.dot(x_curr[slot], u_dir).item())
            sign = -1.0 if proj >= 0.0 else 1.0
            for amp in self.candidate_amplitudes:
                delta = (sign * amp) * u_dir
                post_norm = float(torch.norm(x_curr[slot] + delta).item())
                cost = self.base_cost + self.amp_cost_weight * amp
                excess_risk = max(0.0, post_norm - self.risk_threshold)
                risk = excess_risk * excess_risk
                candidates.append(
                    CandidateIntervention(
                        action_id=f"do(slot_{slot},amp={amp:.2f})",
                        target_slot=slot,
                        delta_obs=delta,
                        amplitude=amp,
                        cost=cost,
                        risk=risk,
                        is_noop=False,
                    )
                )
        return candidates

    def predict_all_hypotheses(
        self,
        population: HypothesisPopulation,
        action: CandidateIntervention,
        x_curr_cent: torch.Tensor,
        x_prev_cent: Optional[torch.Tensor] = None,
    ) -> List[PredictiveGaussian]:
        return [
            h.predict_for_action(action=action, x_hist_cent=x_curr_cent, x_prev_cent=x_prev_cent)
            for h in population.hypotheses
        ]


# =====================================================================
# 8. EXPERIMENT SELECTOR (EIG + PAIRWISE JSD + COST/RISK PENALTY)
# =====================================================================
@dataclass
class ActionEvaluation:
    """Full decision diagnostics for a single candidate intervention."""

    action: CandidateIntervention
    eig: float
    pairwise_jsd: float
    mean_disagreement: float
    cost: float
    risk: float
    utility: float


class ExperimentSelector:
    """Selects optimal causal experiment:

        a* = argmax_{a in A} [ EIG(a) - lambda_cost * C(a) - lambda_risk * R(a) ]

    where EIG(a) = H(W | D) - E_{y ~ P(y|do(a),D)} [ H(W | D, do(a), y) ],
    and simultaneously records the full-distribution pairwise JSD diagnostic:

        JSD_pair(a) = sum_{i,j} p_i p_j D_JS( P(Y|do(a),w_i) || P(Y|do(a),w_j) ).

    Also supports baseline selection modes ('mean_only', 'random', 'passive') for ablation.
    """

    def __init__(
        self,
        lambda_cost: float = 1.0,
        lambda_risk: float = 0.5,
        n_mc_samples: int = 160,
        selection_mode: SelectionMode = "full_eig",
        seed: int = 0,
    ):
        self.lambda_cost = lambda_cost
        self.lambda_risk = lambda_risk
        self.n_mc_samples = n_mc_samples
        self.selection_mode: SelectionMode = selection_mode
        self._rng = torch.Generator()
        self._rng.manual_seed(int(seed) + 7_331)

    def __deepcopy__(self, memo: Dict[int, object]) -> "ExperimentSelector":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        result.lambda_cost = self.lambda_cost
        result.lambda_risk = self.lambda_risk
        result.n_mc_samples = self.n_mc_samples
        result.selection_mode = self.selection_mode
        result._rng = torch.Generator()
        result._rng.set_state(self._rng.get_state())
        return result

    def evaluate_candidates(
        self,
        population: HypothesisPopulation,
        posterior: HypothesisPosterior,
        predictor: InterventionPredictor,
        candidates: Sequence[CandidateIntervention],
        x_curr_cent: torch.Tensor,
        x_prev_cent: Optional[torch.Tensor] = None,
        step_seed: int = 0,
    ) -> List[ActionEvaluation]:
        probs = posterior.prob_list()
        k = len(probs)
        evals: List[ActionEvaluation] = []

        for idx, act in enumerate(candidates):
            dists = predictor.predict_all_hypotheses(
                population=population,
                action=act,
                x_curr_cent=x_curr_cent,
                x_prev_cent=x_prev_cent,
            )

            if act.is_noop:
                # Passive no_op has zero interventional gain in our observationally-equivalent set
                eig_val, jsd_val = monte_carlo_eig_and_pairwise_jsd(
                    probs=probs,
                    dists=dists,
                    n_samples=self.n_mc_samples,
                    seed=step_seed * 97 + idx,
                )
            else:
                eig_val, jsd_val = monte_carlo_eig_and_pairwise_jsd(
                    probs=probs,
                    dists=dists,
                    n_samples=self.n_mc_samples,
                    seed=step_seed * 97 + idx,
                )

            # Mean-only disagreement diagnostic: sum_{i,j} p_i p_j ||mu_i - mu_j||^2
            mean_dis = 0.0
            for i in range(k):
                for j in range(i + 1, k):
                    sq = float(torch.sum((dists[i].mean - dists[j].mean) ** 2).item())
                    mean_dis += 2.0 * probs[i] * probs[j] * sq

            if self.selection_mode == "full_eig":
                util = eig_val - self.lambda_cost * act.cost - self.lambda_risk * act.risk
            elif self.selection_mode == "mean_only":
                # Deliberately ignores predictive variance/covariance!
                util = mean_dis - self.lambda_cost * act.cost - self.lambda_risk * act.risk
            elif self.selection_mode == "passive":
                util = 1.0 if act.is_noop else -1e6
            elif self.selection_mode == "random":
                util = eig_val - self.lambda_cost * act.cost - self.lambda_risk * act.risk
            else:
                raise ValueError(f"Unknown selection_mode: {self.selection_mode}")

            evals.append(
                ActionEvaluation(
                    action=act,
                    eig=eig_val,
                    pairwise_jsd=jsd_val,
                    mean_disagreement=mean_dis,
                    cost=act.cost,
                    risk=act.risk,
                    utility=util,
                )
            )
        return evals

    def select(
        self,
        population: HypothesisPopulation,
        posterior: HypothesisPosterior,
        predictor: InterventionPredictor,
        candidates: Sequence[CandidateIntervention],
        x_curr_cent: torch.Tensor,
        x_prev_cent: Optional[torch.Tensor] = None,
        step_seed: int = 0,
    ) -> Tuple[ActionEvaluation, List[ActionEvaluation]]:
        """Evaluates all candidates and selects the winning action under `selection_mode`."""
        evals = self.evaluate_candidates(
            population=population,
            posterior=posterior,
            predictor=predictor,
            candidates=candidates,
            x_curr_cent=x_curr_cent,
            x_prev_cent=x_prev_cent,
            step_seed=step_seed,
        )

        if self.selection_mode == "passive":
            chosen = next(e for e in evals if e.action.is_noop)
            return chosen, evals

        if self.selection_mode == "random":
            # Random intervention baseline: picks uniformly among non-noop interventions while
            # entropy remains above a stopping threshold (0.08 nats), otherwise chooses no_op!
            if posterior.entropy() < 0.08:
                chosen = next(e for e in evals if e.action.is_noop)
                return chosen, evals
            active_evals = [e for e in evals if not e.action.is_noop]
            r_idx = int(torch.randint(0, len(active_evals), (1,), generator=self._rng).item())
            return active_evals[r_idx], evals

        chosen = max(evals, key=lambda e: e.utility)
        return chosen, evals


# =====================================================================
# 9. INTEGRATED ACTIVE WORLD AGENT (NEXUS V0.3 ORGANISM + V6 ORGAN)
# =====================================================================
class NEXUSActiveWorldAgent:
    """Integrates NEXUSOrganismV2 (unsupervised binding + online forecasting + relational graph)
    with the isolated World V6 active causal reasoning organ (`world_hypotheses`).

    Three-stage lifecycle:
      - Stage A (Observational Ambiguity, steps 1..obs_stage_steps):
          * Steps 1..discovery_step: NEXUSOrganismV2 binds entities, learns dynamics, and
            collects observational evidence. At `discovery_step`, `HypothesisPopulation`
            automatically discovers the ambiguous triad (u, w, v) and fits competing worlds.
          * Steps discovery_step+1..obs_stage_steps: Tracks Stage A observational Bayes
            updates online (verifying calibrated observational ignorance).
      - Stage B (Active Experiment Selection, steps obs_stage_steps+1..total_steps):
          * At scheduled experiment slots (spaced by `experiment_interval` steps to allow
            each intervention to propagate and settle without polluting forecasting),
            `ExperimentSelector` chooses a* = argmax [EIG(a) - lambda_c C(a) - lambda_r R(a)].
          * Maps `a*.target_slot` to current observation row via the organism's own
            unsupervised binding `row_to_slot` (ZERO oracle access!).
      - Stage C (Posterior Revision):
          * Observes the realized post-intervention state at step t_int and target response
            at step t_int + 1, updates `HypothesisPosterior`, records realized information
            gain, and updates the resolved structural adjacency without corrupting NEXUS's
            existing observational forecasting weights (predictive preservation!).
    """

    def __init__(
        self,
        nexus_cfg: Optional[NEXUSConfig] = None,
        selection_mode: SelectionMode = "full_eig",
        include_unknown: bool = True,
        lambda_cost: float = 1.0,
        lambda_risk: float = 0.5,
        n_mc_samples: int = 160,
        discovery_step: int = 180,
        obs_stage_steps: int = 240,
        experiment_interval: int = 12,
        max_experiments: int = 6,
        base_cost: float = 0.08,
        amp_cost_weight: float = 0.03,
        risk_threshold: float = 2.6,
        seed: int = 0,
    ):
        self.seed = int(seed)
        self.nexus_cfg = nexus_cfg if nexus_cfg is not None else NEXUSConfig()
        self.organism = NEXUSOrganismV2(self.nexus_cfg)
        self.selection_mode: SelectionMode = selection_mode
        self.include_unknown = include_unknown
        self.discovery_step = discovery_step
        self.obs_stage_steps = obs_stage_steps
        self.experiment_interval = experiment_interval
        self.max_experiments = max_experiments

        self.evidence = WorldEvidence(
            num_entities=self.nexus_cfg.num_entities,
            obs_dim=self.nexus_cfg.obs_dim,
        )
        self.population: Optional[HypothesisPopulation] = None
        self.posterior: Optional[HypothesisPosterior] = None
        self.predictor = InterventionPredictor(
            base_cost=base_cost,
            amp_cost_weight=amp_cost_weight,
            risk_threshold=risk_threshold,
        )
        self.selector = ExperimentSelector(
            lambda_cost=lambda_cost,
            lambda_risk=lambda_risk,
            n_mc_samples=n_mc_samples,
            selection_mode=selection_mode,
            seed=seed,
        )

        # Pending intervention tracking for 2-step (do -> observe outcome) timing
        self._pending_action: Optional[Tuple[int, ActionEvaluation, int, Dict[str, float], float]] = None
        self._active_int_state: Optional[Tuple[int, ActionEvaluation, int, Dict[str, float], float, torch.Tensor, torch.Tensor]] = None
        self._experiments_attempted: int = 0
        self._last_experiment_step: int = -999
        self.first_stage_b_evals: Optional[List[ActionEvaluation]] = None
        self._unknown_detected_both_parents: bool = False

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        torch.manual_seed(self.seed + 4_201)
        self.organism.observe_initial(obs_0)
        x_raw = self.organism._bound_raw_hist[-1]
        x_cent = self.organism._bound_cent_hist[-1]
        self.evidence.add_observation(step=0, x_raw=x_raw, x_cent=x_cent, intervened_slot=None)

    def predict_next(self) -> torch.Tensor:
        return self.organism.predict_next()

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self.organism.get_last_row_to_slot()

    def slot_to_current_row(self, target_slot: int) -> int:
        row_to_slot = self.organism.get_last_row_to_slot()
        matches = (row_to_slot == target_slot).nonzero(as_tuple=False)
        if matches.numel() == 0:
            return int(target_slot)
        return int(matches[0, 0].item())

    def maybe_select_experiment(
        self,
        current_step: int,
    ) -> Optional[Tuple[int, torch.Tensor, ActionEvaluation]]:
        """Called at the end of `current_step` (during Stage B) to decide whether to issue a
        do-intervention for step `current_step + 1`.

        Returns `(obs_row, delta_obs, chosen_eval)` if an active intervention should be executed,
        or `None` if no intervention is scheduled or `no_op` was chosen.
        """
        if current_step < self.obs_stage_steps:
            return None
        if self.population is None or self.posterior is None:
            return None
        if self._pending_action is not None or self._active_int_state is not None:
            return None
        if self._experiments_attempted >= self.max_experiments:
            return None
        if (current_step - self._last_experiment_step) < self.experiment_interval and current_step > self.obs_stage_steps:
            return None

        candidates = self.predictor.propose_candidates(
            evidence=self.evidence,
            round_idx=self._experiments_attempted,
        )
        x_curr = self.evidence.bound_cent[-1]
        x_prev = self.evidence.bound_cent[-2] if len(self.evidence.bound_cent) >= 2 else x_curr

        chosen, all_evals = self.selector.select(
            population=self.population,
            posterior=self.posterior,
            predictor=self.predictor,
            candidates=candidates,
            x_curr_cent=x_curr,
            x_prev_cent=x_prev,
            step_seed=self.seed * 1_000 + current_step,
        )

        if self.first_stage_b_evals is None:
            self.first_stage_b_evals = all_evals

        self._last_experiment_step = current_step
        if chosen.action.is_noop:
            # Record passive stop decision (zero cost, zero realized IG)
            p_now = self.posterior.probabilities()
            h_now = self.posterior.entropy()
            self.evidence.add_intervention_record(
                InterventionRecord(
                    decision_step=current_step,
                    intervention_step=current_step + 1,
                    outcome_step=current_step + 2,
                    action=chosen.action,
                    obs_row_executed=-1,
                    eig_predicted=chosen.eig,
                    jsd_diagnostic=chosen.pairwise_jsd,
                    utility_score=chosen.utility,
                    entropy_before=h_now,
                    entropy_after=h_now,
                    realized_ig=0.0,
                    posterior_before=p_now,
                    posterior_after=p_now,
                    off_manifold_shift=0.0,
                )
            )
            return None

        obs_row = self.slot_to_current_row(chosen.action.target_slot)
        self._experiments_attempted += 1
        self._pending_action = (
            current_step,
            chosen,
            obs_row,
            self.posterior.probabilities(),
            self.posterior.entropy(),
        )
        return obs_row, chosen.action.delta_obs.clone(), chosen

    def update(self, step: int, obs_t: torch.Tensor) -> Dict[str, float]:
        """Processes step `step` observation across NEXUS organism and active causal organ."""
        # Identify whether this step is the direct intervention execution step
        intervened_slot: Optional[int] = None
        if self._pending_action is not None:
            dec_step, chosen_eval, obs_row, p_before, h_before = self._pending_action
            intervened_slot = chosen_eval.action.target_slot
            # Efference copy: update organism's internal binding prediction for the slot WE nudged
            # (uses ONLY our own commanded delta_obs; prevents binding swap during strong do-pulses!)
            if self.organism._last_pred_slot_obs is not None:
                self.organism._last_pred_slot_obs[intervened_slot] = (
                    self.organism._bound_raw_hist[-1][intervened_slot]
                    + chosen_eval.action.delta_obs.detach()
                )

        # Keep base NEXUS forecasting healthy: during direct intervention step or its immediate
        # downstream shock step (if intervened on mediator w), still bind the observation cleanly
        # while avoiding corrupting NEXUS's observational relational weights with out-of-distribution pulses!
        is_int_shock_step = (self._pending_action is not None) or (self._active_int_state is not None)
        if is_int_shock_step:
            # Bind cleanly using organism's own unsupervised matcher without disrupting slow weights
            x_raw_curr, x_cent_curr = self.organism._bind_observations(obs_t.detach())
            with torch.no_grad():
                s_curr = self.organism.entities.encode(x_cent_curr).detach()
                s_prev = self.organism._s_hist[-1]
                ds_curr = s_curr - s_prev
                ctx_new, dctx_new = self.organism.state_cap.step_detached(
                    s_curr,
                    ds_curr,
                    instant_only=self.nexus_cfg.disable_adaptive_timescales,
                )
            self.organism._bound_raw_hist.append(x_raw_curr.clone())
            self.organism._bound_cent_hist.append(x_cent_curr.clone())
            self.organism._s_hist.append(s_curr.clone())
            self.organism._ds_hist.append(ds_curr.clone())
            self.organism._ctx_hist.append(self.organism.state_cap.ctx_state.detach().clone())
            self.organism._dctx_hist.append(dctx_new.clone())
            self.organism._base_plus_rel_hist.append(torch.zeros_like(s_curr))
            org_info: Dict[str, float] = {"fast_loss": 0.0}
        else:
            org_info = self.organism.update(obs_t)
            x_raw_curr = self.organism._bound_raw_hist[-1]
            x_cent_curr = self.organism._bound_cent_hist[-1]

        self.evidence.add_observation(
            step=step,
            x_raw=x_raw_curr,
            x_cent=x_cent_curr,
            intervened_slot=intervened_slot,
        )

        # Stage A -> Hypothesis Discovery at `discovery_step`
        if step == self.discovery_step and self.population is None:
            self.population = HypothesisPopulation.discover_from_evidence(
                evidence=self.evidence,
                include_unknown=self.include_unknown,
            )
            self.posterior = HypothesisPosterior(self.population)
            self.posterior.record_snapshot(step)

        # Stage A Online Observational Posterior Tracking (`discovery_step < step <= obs_stage_steps`)
        elif (
            self.population is not None
            and self.posterior is not None
            and step <= self.obs_stage_steps
            and self.evidence.num_observations >= 3
        ):
            self.posterior.update_observational_step(
                step=step,
                x_t=self.evidence.bound_cent[-1],
                x_tm1=self.evidence.bound_cent[-2],
                x_tm2=self.evidence.bound_cent[-3],
            )

        # Stage C Timing Step 1: Record realized post-intervention state at step t_int
        if self._pending_action is not None:
            dec_step, chosen_eval, obs_row, p_before, h_before = self._pending_action
            x_pre_int = self.evidence.bound_cent[-2].clone()
            x_int_realized = self.evidence.bound_cent[-1].clone()
            self._active_int_state = (
                dec_step,
                chosen_eval,
                obs_row,
                p_before,
                h_before,
                x_pre_int,
                x_int_realized,
            )
            self._pending_action = None

        # Stage C Timing Step 2: Observe downstream target response at step t_int + 1 & update posterior!
        elif self._active_int_state is not None and self.population is not None and self.posterior is not None:
            (
                dec_step,
                chosen_eval,
                obs_row,
                p_before,
                h_before,
                x_pre_int,
                x_int_realized,
            ) = self._active_int_state
            self._active_int_state = None

            x_outcome = self.evidence.bound_cent[-1]
            int_slot = chosen_eval.action.target_slot
            u, w, v = self.population.discovery_info.triad  # type: ignore[union-attr]
            d_off = self.population.hypotheses[0].off_manifold_distance(x_pre_int[u], x_int_realized[w])

            realized_ig, log_liks = self.posterior.update_interventional_outcome(
                step=step,
                x_outcome=x_outcome,
                x_int_step=x_int_realized,
                x_pre_int=x_pre_int,
                intervened_slot=int_slot,
            )

            # Check if Unknown won AND target moved away from BOTH Chain and Fork (indicating dual parents)
            map_name, map_prob = self.posterior.map_hypothesis()
            if map_name == "unknown" and map_prob > 0.70 and int_slot == w:
                h_ch = self.population.get("chain")
                h_fk = self.population.get("fork")
                d_ch = h_ch.predict_target_distribution(x_int_realized[v], x_int_realized[w], x_pre_int[u], True)
                d_fk = h_fk.predict_target_distribution(x_int_realized[v], x_int_realized[w], x_pre_int[u], True)
                # If outcome rejected BOTH Chain (A->C needed) AND Fork (B->C active), both parents are active!
                err_ch = float(torch.norm(x_outcome[v] - d_ch.mean).item())
                err_fk = float(torch.norm(x_outcome[v] - d_fk.mean).item())
                sep = float(torch.norm(d_ch.mean - d_fk.mean).item()) + 1e-6
                if err_ch > 0.45 * sep and err_fk > 0.45 * sep:
                    self._unknown_detected_both_parents = True

            self.evidence.add_intervention_record(
                InterventionRecord(
                    decision_step=dec_step,
                    intervention_step=dec_step + 1,
                    outcome_step=step,
                    action=chosen_eval.action,
                    obs_row_executed=obs_row,
                    eig_predicted=chosen_eval.eig,
                    jsd_diagnostic=chosen_eval.pairwise_jsd,
                    utility_score=chosen_eval.utility,
                    entropy_before=h_before,
                    entropy_after=self.posterior.entropy(),
                    realized_ig=realized_ig,
                    posterior_before=p_before,
                    posterior_after=self.posterior.probabilities(),
                    off_manifold_shift=d_off,
                    realized_target_obs=x_outcome[v].clone(),
                )
            )

        elif self.posterior is not None and step > self.obs_stage_steps:
            # Keep posterior trajectory logged on non-intervention Stage B/C steps
            self.posterior.record_snapshot(step)

        return org_info

    def get_resolved_graph(self, confidence_threshold: float = 0.65) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the inferred [N, N] causal adjacency and lag matrices in bound slot coordinates.

        Before causal ambiguity is resolved (posterior max prob < threshold), returns the
        posterior-weighted structural belief (honestly refraining from premature commitment on
        the ambiguous triad while keeping unambiguous background links active!).
        Once posterior exceeds `confidence_threshold`, commits the resolved causal structure.
        """
        if self.population is None or self.posterior is None or self.population.discovery_info is None:
            return self.organism.get_internal_adjacency()

        n = self.nexus_cfg.num_entities
        probs = self.posterior.probabilities()
        u, w, v = self.population.discovery_info.triad

        map_name, map_prob = self.posterior.map_hypothesis()
        if map_prob >= confidence_threshold:
            h_map = self.population.get(map_name)
            adj = h_map.adj.clone()
            lags = h_map.lags.clone()
            if map_name == "unknown" and self._unknown_detected_both_parents:
                adj[w, v] = 1.0
                lags[w, v] = 1
                adj[u, v] = 1.0
                lags[u, v] = 2
            return adj, lags

        # Unresolved ambiguity: posterior-weighted adjacency (background edges = 1.0,
        # ambiguous triad edges = P(chain) and P(fork), honestly below hard certainty!)
        adj = torch.zeros(n, n, dtype=torch.float32)
        lags = torch.zeros(n, n, dtype=torch.long)
        for src, dst, lag in self.population.discovery_info.background_edges:
            adj[src, dst] = 1.0
            lags[src, dst] = lag
        p_ch = probs.get("chain", 0.0)
        p_fk = probs.get("fork", 0.0)
        adj[w, v] = p_ch
        lags[w, v] = 1 if p_ch > 0.0 else 0
        adj[u, v] = p_fk
        lags[u, v] = 2 if p_fk > 0.0 else 0
        return adj, lags
