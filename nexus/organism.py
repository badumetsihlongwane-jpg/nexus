"""NEXUS V0.3 (V0.2+ Targeted Repairs) — Relational Capsule Organism.

Incorporates all 10 Phase 1 repairs plus three evidence-driven causal upgrades:
  A. Conditional Redundancy & Ancestral Parent-Competition Pruning:
     Tracks unsplit solo predictors W_solo per edge alongside mediated-ancestor hypothesis
     generation (u -> w -> v spawns direct competitor u -> v at lag tau_1 + tau_2) and
     penalizes redundant proxy edges when L(v | u_direct, u_proxy) ~ L(v | u_direct).
  B. Context-Aware No-Relationship Baseline:
     Routes Medium StateCapsule [s_ctx(t-1), delta_s_ctx(t-1)] together with entity AR(2)
     state [s_v(t-1), delta_s_v(t-1)] into an unconditional online RLS baseline predictor
     for birth/promotion testing, absorbing shared slow context oscillations (eliminating
     spurious driver-to-driver R0 -> R3 links).
  4. Sleeping High-Stability Archive & Bayesian Routing Reactivation:
     Preserves crystallized (M_k -> 1) capsules in an immutable low-cost SLEEPING archive
     on the first opposing surprise step (zero weight overwrite) paired with stationary
     entity coordinate anchoring, enabling single-step Bayesian posterior reactivation when
     a previously learned regime returns at t=800.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NEXUSConfig:
    """Hyperparameters and ablation switches for NEXUSOrganismV2."""

    num_entities: int = 6
    obs_dim: int = 8
    latent_dim: int = 8
    hidden_dim: int = 14
    ctx_dim: int = 6
    ctx_modes: int = 2
    max_lag: int = 3
    max_capsules: int = 12
    max_hyp_per_edge: int = 2

    # Multi-timescale clock parameters
    lr_fast: float = 0.0040
    lr_medium: float = 0.0030
    fast_update_every: int = 2
    medium_update_every: int = 4
    # Dual-tap medium context clock: responsive alpha=0.14 for context-modulated relational gates
    # (R3 -> R4), cascaded into alpha_slow=0.06 for ContextAwareBaseline (absorbing 150-step drift)
    ctx_alpha_clock: float = 0.14
    ctx_alpha_slow: float = 0.06
    eta_pred_slow: float = 0.18
    eta_assoc: float = 0.050
    elig_decay: float = 0.82

    # Discovery, conditional redundancy & lifecycle thresholds
    spawn_evidence_thresh: float = 0.31
    spawn_null_ratio: float = 1.32
    min_unexplained_ratio: float = 0.12
    provisional_min_age: int = 20
    provisional_max_age: int = 36
    promote_lcb_thresh: float = 0.042
    redundancy_inc_thresh: float = 0.052
    redundancy_penalty_gain: float = 0.45
    max_dormant_steps: int = 460
    prune_cooldown: int = 45

    # Regularization weights
    lambda_anticollapse: float = 0.08
    lambda_iso_anchor: float = 0.06
    target_std: float = 0.30
    batch_window: int = 12

    # Phase 4 Ablation switches
    enable_slot_binding: bool = True
    disable_routing: bool = False
    disable_hebbian: bool = False
    disable_anticollapse: bool = False
    disable_adaptive_timescales: bool = False
    disable_lifecycle: bool = False


_PERMS_CACHE: Dict[int, torch.Tensor] = {}


def solve_linear_assignment(cost_matrix: torch.Tensor) -> torch.Tensor:
    """Exact minimum-cost bijective assignment row -> col for small N (N <= 7)."""
    n = cost_matrix.shape[0]
    if n not in _PERMS_CACHE:
        perms = list(itertools.permutations(range(n)))
        _PERMS_CACHE[n] = torch.tensor(perms, dtype=torch.long)
    perms_t = _PERMS_CACHE[n]
    rows = torch.arange(n, dtype=torch.long).unsqueeze(0).expand(perms_t.shape[0], n)
    totals = cost_matrix[rows, perms_t].sum(dim=1)
    best_idx = int(torch.argmin(totals).item())
    return perms_t[best_idx]


def vicreg_batched_entities_loss(z_batch: torch.Tensor, target_std: float = 0.30) -> torch.Tensor:
    """Numerically stable live-batch VICReg variance + covariance anti-collapse loss."""
    b, n, d = z_batch.shape
    if b < 4:
        return z_batch.new_zeros(())
    zc = z_batch - z_batch.mean(dim=0, keepdim=True)
    var = (zc * zc).sum(dim=0) / float(b - 1)
    std = torch.sqrt(var.clamp(min=1e-6))
    var_loss = F.relu(target_std - std).mean()

    if d > 1:
        cov = torch.einsum("bnd,bne->nde", zc, zc) / float(b - 1)
        diag = torch.diagonal(cov, dim1=-2, dim2=-1)
        off_sq = (cov * cov).sum(dim=(-2, -1)) - (diag * diag).sum(dim=-1)
        cov_loss = (off_sq / float(d * (d - 1))).mean()
    else:
        cov_loss = z_batch.new_zeros(())
    return var_loss + 0.5 * cov_loss


class ContextAwareBaseline:
    """Apples-to-apples context-only residual comparator predicting res_v from [slow_ctx, dslow_ctx].

    Routes the low-pass Medium StateCapsule [slow_ctx, dslow_ctx] into a linear predictor of
    each entity's self-dynamics residual `res_v = delta_s_v - ds_self_v` (Fix B). Used strictly
    as an unbiased null-hypothesis comparator during birth/promotion testing so shared slow
    context oscillations (R0 <-> R3) fail to beat the context-aware baseline without degrading
    or stealing variance from true fast causal edges.
    """

    def __init__(self, num_entities: int, latent_dim: int, ctx_dim: int, eta: float = 0.06, weight_decay: float = 0.002):
        self.n = num_entities
        self.d = latent_dim
        self.c = ctx_dim
        self.feat_dim = ctx_dim * 2
        self.eta = eta
        self.weight_decay = weight_decay
        self.W = torch.zeros(num_entities, latent_dim, self.feat_dim)

    def reset(self) -> None:
        self.W.zero_()

    def build_features(self, slow_ctx: torch.Tensor, dslow_ctx: torch.Tensor) -> torch.Tensor:
        feat_1d = torch.cat([slow_ctx, 5.0 * dslow_ctx], dim=-1)  # [2C]
        return feat_1d.unsqueeze(0).expand(self.n, -1)           # [N, 2C]

    def predict(self, slow_ctx: torch.Tensor, dslow_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beta = self.build_features(slow_ctx, dslow_ctx)
        pred = torch.einsum("ndf,nf->nd", self.W, beta)
        return pred, beta

    def update(self, beta: torch.Tensor, target_res: torch.Tensor) -> None:
        pred = torch.einsum("ndf,nf->nd", self.W, beta)
        err = target_res - pred
        norm_sq = torch.sum(beta * beta, dim=-1, keepdim=True).unsqueeze(-1) + 1.0
        grad = torch.einsum("nd,nf->ndf", err, beta) / norm_sq
        self.W = (1.0 - self.weight_decay) * self.W + self.eta * grad


class BatchedEntityCapsules(nn.Module):
    """Vectorized per-entity encoders, residual self-predictors, and decoders with isometric anchoring."""

    def __init__(self, num_entities: int, obs_dim: int, latent_dim: int, hidden_dim: int, ctx_dim: int):
        super().__init__()
        self.n = num_entities
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.ctx_dim = ctx_dim

        skip_init = torch.zeros(num_entities, latent_dim, obs_dim)
        dec_skip_init = torch.zeros(num_entities, obs_dim, latent_dim)
        m = min(obs_dim, latent_dim)
        for k in range(num_entities):
            q, _ = torch.linalg.qr(torch.randn(obs_dim, obs_dim))
            skip_init[k, :m, :] = 0.55 * q[:m, :]
            dec_skip_init[k, :, :m] = 1.15 * q[:m, :].T

        self.enc_skip = nn.Parameter(skip_init)
        self.enc_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, obs_dim) * (1.0 / math.sqrt(obs_dim)))
        self.enc_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.enc_w2 = nn.Parameter(torch.randn(num_entities, latent_dim, hidden_dim) * 0.12)
        self.enc_b2 = nn.Parameter(torch.zeros(num_entities, latent_dim))

        # Archive-time coordinate anchor buffers (populated ONLY when an edge archives into SLEEPING!)
        self.register_buffer("anchored_mask", torch.zeros(num_entities))
        self.register_buffer("anchor_enc_skip", torch.zeros_like(skip_init))
        self.register_buffer("anchor_enc_w1", torch.zeros(num_entities, hidden_dim, obs_dim))
        self.register_buffer("anchor_enc_w2", torch.zeros(num_entities, latent_dim, hidden_dim))

        # Per-entity clean self-dynamics predictor (used in forecasting so slow_ctx never steals causal variance)
        sd_in = latent_dim + ctx_dim
        self.sd_lin = nn.Parameter(torch.zeros(num_entities, latent_dim, sd_in))
        self.sd_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, sd_in) * (0.4 / math.sqrt(sd_in)))
        self.sd_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.sd_w2 = nn.Parameter(torch.randn(num_entities, latent_dim, hidden_dim) * 0.06)
        self.sd_b2 = nn.Parameter(torch.zeros(num_entities, latent_dim))

        self.dec_skip = nn.Parameter(dec_skip_init)
        self.dec_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, latent_dim) * (0.5 / math.sqrt(latent_dim)))
        self.dec_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.dec_w2 = nn.Parameter(torch.randn(num_entities, obs_dim, hidden_dim) * 0.06)
        self.dec_b2 = nn.Parameter(torch.zeros(num_entities, obs_dim))

    def encode(self, x_centered: torch.Tensor) -> torch.Tensor:
        if x_centered.dim() == 2:
            skip = torch.einsum("ndo,no->nd", self.enc_skip, x_centered)
            h = F.silu(torch.einsum("nho,no->nh", self.enc_w1, x_centered) + self.enc_b1)
            mlp = torch.einsum("ndh,nh->nd", self.enc_w2, h) + self.enc_b2
            return 1.6 * torch.tanh((skip + mlp) / 1.6)
        skip = torch.einsum("ndo,bno->bnd", self.enc_skip, x_centered)
        h = F.silu(torch.einsum("nho,bno->bnh", self.enc_w1, x_centered) + self.enc_b1.unsqueeze(0))
        mlp = torch.einsum("ndh,bnh->bnd", self.enc_w2, h) + self.enc_b2.unsqueeze(0)
        return 1.6 * torch.tanh((skip + mlp) / 1.6)

    def reset_anchors(self) -> None:
        self.anchored_mask.zero_()

    def snapshot_entity_anchor(self, entity_idx: int) -> None:
        """Snapshots learned encoder weights for `entity_idx` when a regime capsule enters SLEEPING archive."""
        if self.anchored_mask[entity_idx].item() < 0.5:
            with torch.no_grad():
                self.anchor_enc_skip[entity_idx].copy_(self.enc_skip.detach()[entity_idx])
                self.anchor_enc_w1[entity_idx].copy_(self.enc_w1.detach()[entity_idx])
                self.anchor_enc_w2[entity_idx].copy_(self.enc_w2.detach()[entity_idx])
                self.anchored_mask[entity_idx] = 1.0

    def archive_coordinate_anchor_loss(self) -> torch.Tensor:
        """Prevents encoder drift ONLY on entities participating in a SLEEPING regime archive."""
        cnt = float(self.anchored_mask.sum().item())
        if cnt < 0.5:
            return self.enc_skip.new_zeros(())
        m = self.anchored_mask.view(-1, 1, 1)
        l_skip = ((self.enc_skip - self.anchor_enc_skip) ** 2 * m).sum() / (cnt * self.enc_skip[0].numel())
        l_w1 = ((self.enc_w1 - self.anchor_enc_w1) ** 2 * m).sum() / (cnt * self.enc_w1[0].numel())
        l_w2 = ((self.enc_w2 - self.anchor_enc_w2) ** 2 * m).sum() / (cnt * self.enc_w2[0].numel())
        return l_skip + l_w1 + l_w2

    def predict_self_delta(self, s_prev: torch.Tensor, s_ctx: torch.Tensor) -> torch.Tensor:
        if s_prev.dim() == 2:
            ctx_exp = s_ctx.unsqueeze(0).expand(self.n, -1)
            inp = torch.cat([s_prev, ctx_exp], dim=-1)
            lin = torch.einsum("ndi,ni->nd", self.sd_lin, inp)
            h = F.silu(torch.einsum("nhi,ni->nh", self.sd_w1, inp) + self.sd_b1)
            return lin + torch.einsum("ndh,nh->nd", self.sd_w2, h) + self.sd_b2
        b = s_prev.shape[0]
        ctx_exp = s_ctx.unsqueeze(1).expand(b, self.n, -1)
        inp = torch.cat([s_prev, ctx_exp], dim=-1)
        lin = torch.einsum("ndi,bni->bnd", self.sd_lin, inp)
        h = F.silu(torch.einsum("nhi,bni->bnh", self.sd_w1, inp) + self.sd_b1.unsqueeze(0))
        return lin + torch.einsum("ndh,bnh->bnd", self.sd_w2, h) + self.sd_b2.unsqueeze(0)

    def decode_delta_obs(self, delta_s: torch.Tensor) -> torch.Tensor:
        if delta_s.dim() == 2:
            skip = torch.einsum("nod,nd->no", self.dec_skip, delta_s)
            h = F.silu(torch.einsum("nhd,nd->nh", self.dec_w1, delta_s) + self.dec_b1)
            return skip + torch.einsum("noh,nh->no", self.dec_w2, h) + self.dec_b2
        skip = torch.einsum("nod,bnd->bno", self.dec_skip, delta_s)
        h = F.silu(torch.einsum("nhd,bnd->bnh", self.dec_w1, delta_s) + self.dec_b1.unsqueeze(0))
        return skip + torch.einsum("noh,bnh->bno", self.dec_w2, h) + self.dec_b2.unsqueeze(0)


class StateCapsuleV2(nn.Module):
    """Medium-clock context integrator extracting slow global phase/regime state."""

    def __init__(
        self,
        num_entities: int,
        latent_dim: int,
        ctx_dim: int,
        ctx_modes: int = 2,
        alpha_clock: float = 0.14,
        alpha_slow: float = 0.06,
        window_size: int = 16,
    ):
        super().__init__()
        self.num_entities = num_entities
        self.latent_dim = latent_dim
        self.ctx_dim = ctx_dim
        self.ctx_modes = ctx_modes
        self.alpha_clock = alpha_clock
        self.alpha_slow = alpha_slow
        self.window_size = window_size

        in_dim = num_entities * latent_dim * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, ctx_dim * 2),
            nn.SiLU(),
            nn.Linear(ctx_dim * 2, ctx_dim),
        )
        self.mode_head = nn.Linear(ctx_dim, ctx_modes)
        self.regime_pred_head = nn.Linear(ctx_dim * 2, num_entities * latent_dim)

        # Dual-tap context state: responsive `ctx_state` (for bilinear relational gates)
        # cascaded into low-pass `slow_ctx` (for ContextAwareBaseline slow-drift subtraction)
        self.register_buffer("ctx_state", torch.zeros(ctx_dim))
        self.register_buffer("slow_ctx", torch.zeros(ctx_dim))
        self.register_buffer("prev_slow_ctx", torch.zeros(ctx_dim))
        self.feat_history: List[torch.Tensor] = []
        self.anchor_history: List[torch.Tensor] = []

    def reset_state(self) -> None:
        self.ctx_state.zero_()
        self.slow_ctx.zero_()
        self.prev_slow_ctx.zero_()
        self.feat_history.clear()
        self.anchor_history.clear()

    def step_detached(self, s_curr: torch.Tensor, delta_s: torch.Tensor, instant_only: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advances responsive ctx_state and cascaded low-pass slow_ctx with O(1) graph detachment."""
        feat = torch.cat([s_curr.reshape(-1), delta_s.reshape(-1)], dim=0).detach()
        prev_ctx = self.ctx_state.detach().clone()
        prev_slow = self.slow_ctx.detach().clone()

        self.feat_history.append(feat)
        self.anchor_history.append(prev_ctx)
        if len(self.feat_history) > self.window_size:
            self.feat_history.pop(0)
            self.anchor_history.pop(0)

        with torch.no_grad():
            inst = torch.tanh(self.net(feat))
            alpha_f = 1.0 if instant_only else self.alpha_clock
            nxt_ctx = (1.0 - alpha_f) * prev_ctx + alpha_f * inst
            alpha_s = 1.0 if instant_only else self.alpha_slow
            nxt_slow = (1.0 - alpha_s) * prev_slow + alpha_s * nxt_ctx
            self.ctx_state.copy_(nxt_ctx.detach())
            self.prev_slow_ctx.copy_(prev_slow)
            self.slow_ctx.copy_(nxt_slow.detach())
        return self.slow_ctx.clone(), (self.slow_ctx - self.prev_slow_ctx).clone()

    def forward_live(
        self,
        s_prev: torch.Tensor,
        delta_s_prev: torch.Tensor,
        instant_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (ctx_live, slow_ctx_for_baseline, dslow_ctx_for_baseline, responsive_ctx_modes)."""
        feat = torch.cat([s_prev.reshape(-1), delta_s_prev.reshape(-1)], dim=0)
        inst = torch.tanh(self.net(feat))
        if instant_only:
            ctx_live = inst
            slow_live = inst
            dslow_live = torch.zeros_like(inst)
        else:
            base_ctx = self.anchor_history[-1].detach() if self.anchor_history else self.ctx_state.detach()
            ctx_live = (1.0 - self.alpha_clock) * base_ctx + self.alpha_clock * inst
            base_slow = self.slow_ctx.detach()
            slow_live = (1.0 - self.alpha_slow) * base_slow + self.alpha_slow * ctx_live
            dslow_live = slow_live - base_slow
        modes = torch.tanh(self.mode_head(ctx_live))
        return ctx_live, slow_live, dslow_live, modes

    def medium_window_loss(
        self,
        s_targets: List[torch.Tensor],
        instant_only: bool = False,
        use_anticollapse: bool = True,
    ) -> torch.Tensor:
        """Trains StateCapsule to track smoothed slow global drift cleanly across regime shifts."""
        n = min(len(self.feat_history), len(s_targets))
        if n < 6:
            return next(self.parameters()).new_zeros(())

        feats = self.feat_history[-n:]
        targets = s_targets[-n:]
        ctx = self.anchor_history[-n].detach()
        alpha = 1.0 if instant_only else self.alpha_clock

        ctx_seq: List[torch.Tensor] = []
        pred_loss = ctx.new_zeros(())
        slow_loss = ctx.new_zeros(())

        for idx in range(n):
            inst = torch.tanh(self.net(feats[idx]))
            ctx_next = (1.0 - alpha) * ctx + alpha * inst
            dctx = ctx_next - ctx
            if idx > 0:
                slow_loss = slow_loss + F.mse_loss(ctx_next, ctx)
            if idx + 1 < n:
                smooth_targ = 0.5 * (targets[idx].reshape(-1) + targets[idx + 1].reshape(-1)).detach()
                pred_s = self.regime_pred_head(torch.cat([ctx_next, 3.0 * dctx], dim=-1))
                pred_loss = pred_loss + F.mse_loss(pred_s, smooth_targ)
            ctx = ctx_next
            ctx_seq.append(ctx_next)

        loss = pred_loss / max(1, n - 1) + 0.25 * (slow_loss / max(1, n - 1))
        if use_anticollapse and len(ctx_seq) >= 6:
            ctx_b = torch.stack(ctx_seq, dim=0).unsqueeze(1)
            loss = loss + 0.08 * vicreg_batched_entities_loss(ctx_b, target_std=0.22)
        return loss


class RelationalCapsuleV2:
    """Slow relational capsule with predictive/Hebbian separation, solo shadow predictor, and sleeping archive."""

    def __init__(
        self,
        cap_id: int,
        src: int,
        dst: int,
        lag: int,
        latent_dim: int,
        ctx_modes: int = 2,
        init_dir: Optional[torch.Tensor] = None,
    ):
        self.id = cap_id
        self.src = src
        self.dst = dst
        self.lag = lag
        self.dim = latent_dim
        self.ctx_modes = ctx_modes

        self.base_feat_dim = latent_dim * 2
        self.in_features = self.base_feat_dim + latent_dim * ctx_modes

        self.W_pred = torch.zeros(latent_dim, self.in_features)
        if init_dir is not None and init_dir.shape == (latent_dim, self.base_feat_dim):
            norm = float(torch.norm(init_dir).item()) + 1e-6
            self.W_pred[:, : self.base_feat_dim] = 0.18 * (init_dir / norm)
        else:
            self.W_pred[:, : self.base_feat_dim] = torch.randn(latent_dim, self.base_feat_dim) * 0.03

        # Solo unsplit linear operator W_solo [D, in_features] for exact conditional redundancy test L(v | u)
        self.W_solo = self.W_pred.clone()

        self.W_assoc = torch.zeros(latent_dim, self.in_features)
        self.elig_trace = torch.zeros(latent_dim, self.in_features)
        self.post_mean = torch.zeros(latent_dim)

        # Status: PROVISIONAL | ESTABLISHED | DORMANT (disappeared edge) | SLEEPING (immutable regime archive)
        self.status: str = "PROVISIONAL"
        self.frozen_archive: bool = False
        self.age: int = 0
        self.dormant_steps: int = 0
        self.inactive_agree_streak: int = 0
        self.log_evidence: float = 0.0
        self.responsibility: float = 1.0

        self.stability: float = 0.10
        self.peak_stability: float = 0.10
        self.err_slow_ema: Optional[float] = None
        self.err_var_ema: float = 0.05
        self.surprise_cusum: float = 0.0
        self.opposing_shock_streak: int = 0

        # Statistical utility & conditional redundancy metrics
        self.eval_steps: int = 0
        self.util_mean: float = 0.0
        self.peak_util_mean: float = 0.0
        self.util_var: float = 0.04
        # Separate unbiased utility vs Context-Aware shadow baseline (zero Jensen's inequality bias!)
        self.ctx_eval_steps: int = 0
        self.ctx_util_mean: float = 0.0
        self.solo_mse_ema: float = 0.25
        self.redundancy_penalty_ema: float = 0.0
        self.probe_util_mean: float = 0.0
        self.probe_positive_streak: int = 0

    def build_features(self, s_src: torch.Tensor, delta_s_src: torch.Tensor, ctx_modes_vec: torch.Tensor) -> torch.Tensor:
        drive = 0.65 * delta_s_src + 0.35 * s_src
        parts = [s_src, delta_s_src]
        for m in range(self.ctx_modes):
            parts.append(ctx_modes_vec[m] * drive)
        return torch.cat(parts, dim=-1)

    def effective_weights(self, use_hebbian: bool = True) -> torch.Tensor:
        return self.W_pred if (not use_hebbian) else (self.W_pred + 0.40 * self.W_assoc)

    def predict(
        self,
        s_src: torch.Tensor,
        delta_s_src: torch.Tensor,
        ctx_modes_vec: torch.Tensor,
        use_hebbian: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        phi = self.build_features(s_src, delta_s_src, ctx_modes_vec)
        return self.effective_weights(use_hebbian=use_hebbian) @ phi, phi

    def predict_solo(self, phi: torch.Tensor) -> torch.Tensor:
        return self.W_solo @ phi

    def utility_lcb_ucb(self) -> Tuple[float, float, float]:
        n_eff = float(max(1, min(self.eval_steps, 30)))
        se = math.sqrt((self.util_var + 1e-5) / n_eff)
        adj_mean = self.util_mean - self.redundancy_penalty_ema
        return adj_mean, adj_mean - 1.65 * se, adj_mean + 1.65 * se

    def update_plasticity(
        self,
        phi: torch.Tensor,
        full_null_residual: torch.Tensor,
        target_loo_residual: torch.Tensor,
        pred_residual: torch.Tensor,
        effective_gate: float,
        redundancy_penalty: float,
        ctx_baseline_sq: Optional[float] = None,
        allow_archive: bool = True,
        cfg: NEXUSConfig = NEXUSConfig(),
    ) -> bool:
        """Updates statistics and weights. If frozen_archive / SLEEPING, incurs ZERO plasticity cost!"""
        self.age += 1
        phi_d = phi.detach()
        null_d = full_null_residual.detach()
        target_d = target_loo_residual.detach()
        pred_d = pred_residual.detach()

        base_sq = float(torch.sum(target_d * target_d).item())
        pred_sq = float(torch.sum(pred_d * pred_d).item())
        err_vec = target_d - pred_d
        err_sq = float(torch.sum(err_vec * err_vec).item())

        # Unbiased leave-one-out utility (zero Jensen's inequality min-bias!)
        inst_util = max(-1.5, min(1.0, (base_sq - err_sq) / (base_sq + 1e-3)))
        self.redundancy_penalty_ema = 0.85 * self.redundancy_penalty_ema + 0.15 * redundancy_penalty

        # Separate unbiased comparison against Context-Aware shadow baseline (Fix B!)
        if ctx_baseline_sq is not None and self.age > 5 and ctx_baseline_sq > 0.010 and pred_sq > 0.003:
            inst_ctx_util = max(-1.5, min(1.0, (ctx_baseline_sq - err_sq) / (ctx_baseline_sq + 1e-3)))
            self.ctx_eval_steps += 1
            alpha_c = 0.08 if self.ctx_eval_steps > 12 else (1.0 / float(self.ctx_eval_steps))
            self.ctx_util_mean += alpha_c * (inst_ctx_util - self.ctx_util_mean)

        # Counterfactual probe tracking for DORMANT (disappeared) edges
        if pred_sq > 0.008 and base_sq > 0.012:
            self.probe_util_mean = 0.80 * self.probe_util_mean + 0.20 * inst_util
            if inst_util > 0.14:
                self.probe_positive_streak += 1
            else:
                self.probe_positive_streak = max(0, self.probe_positive_streak - 1)

        # Immutable SLEEPING regime archive or DORMANT disappeared capsule: zero weight modification!
        if self.status in ("SLEEPING", "DORMANT"):
            self.dormant_steps += 1
            return False

        # Update unsplit solo predictor W_solo against full null residual r_v^(0) for conditional redundancy tests
        phi_norm_sq = float(torch.sum(phi_d * phi_d).item()) + 0.75
        solo_pred = self.W_solo @ phi_d
        solo_err = null_d - solo_pred
        solo_sq = float(torch.sum(solo_err * solo_err).item())
        self.solo_mse_ema = 0.90 * self.solo_mse_ema + 0.10 * solo_sq
        eta_solo = 0.10 * (1.0 - 0.75 * self.stability) + 0.01
        self.W_solo = 0.9998 * self.W_solo + (eta_solo / phi_norm_sq) * torch.outer(solo_err, phi_d)

        # Disappearance detector: active source push met with near-zero target response
        if pred_sq > 0.015:
            agree_dot = float(torch.sum(target_d * pred_d).item()) / (pred_sq + 0.01)
            if agree_dot < 0.12 and agree_dot > -0.20:
                self.inactive_agree_streak += 1
            else:
                self.inactive_agree_streak = max(0, self.inactive_agree_streak - 2)

        if self.age > 5 and base_sq > 0.010 and pred_sq > 0.003:
            self.eval_steps += 1
            alpha_u = 0.08 if self.eval_steps > 12 else (1.0 / float(self.eval_steps))
            diff_u = inst_util - self.util_mean
            self.util_mean += alpha_u * diff_u
            self.util_var = (1.0 - alpha_u) * self.util_var + alpha_u * (diff_u * diff_u)
            if self.age >= 45 and self.stability >= 0.65:
                self.peak_util_mean = max(self.peak_util_mean, self.util_mean)

        # Scale-invariant surprise & immediate sleeping archive protection (Fix 4)
        norm_err = err_sq / (base_sq + 0.02)
        if self.err_slow_ema is None:
            self.err_slow_ema = norm_err
            self.err_var_ema = 0.08
            z_surprise = 0.0
        else:
            err_std = math.sqrt(self.err_var_ema + 1e-5)
            z_surprise = (norm_err - self.err_slow_ema) / (err_std + 0.06)

        if not cfg.disable_adaptive_timescales:
            # High-margin 2-step consecutive regime-shift detector (works for 90° rotations [util ~ -1.0]
            # and 180° inversions [util ~ -1.5], while ignoring mild noise/context drift [util ~ -0.25]
            # and edge disappearance [base_sq < 0.55 * pred_sq]!):
            is_regime_shock_step = (
                pred_sq > 0.030
                and base_sq > 0.040
                and base_sq >= 0.52 * pred_sq
                and inst_util < -0.42
                and z_surprise > 2.4
            )
            if is_regime_shock_step:
                self.opposing_shock_streak += 1
            elif pred_sq > 0.030:
                # Strict consecutive-step requirement eliminates false sleeps on steady edges!
                self.opposing_shock_streak = 0

            # Zero-overwrite confirmation: step 1 holds crystallized weights untouched;
            # step 2 transfers intact Regime-1 weights directly into isolated `regime_archive`!
            if (
                allow_archive
                and not cfg.disable_lifecycle
                and self.status == "ESTABLISHED"
                and self.age >= 80
                and self.peak_stability >= 0.85
                and self.peak_util_mean >= 0.28
                and self.opposing_shock_streak >= 1
            ):
                if self.opposing_shock_streak >= 2:
                    self.status = "SLEEPING"
                    self.frozen_archive = True
                    self.stability = 0.98
                    self.dormant_steps = 0
                    self.opposing_shock_streak = 0
                    self.responsibility = 0.03
                    self.log_evidence = -3.0
                    return True
                return False

        # Only update error EMA if we did NOT archive on an opposing regime shock
        if self.err_slow_ema is not None:
            delta_e = norm_err - self.err_slow_ema
            self.err_slow_ema += 0.04 * delta_e
            self.err_var_ema = 0.96 * self.err_var_ema + 0.04 * (delta_e * delta_e)

        if pred_sq > 0.015:
            self.surprise_cusum = max(0.0, 0.88 * self.surprise_cusum + z_surprise - 0.65)
        else:
            self.surprise_cusum *= 0.94

        if cfg.disable_adaptive_timescales:
            self.stability = 0.50
        else:
            if inst_util > 0.10 and self.surprise_cusum < 1.1:
                self.stability = min(0.96, self.stability + 0.038)
                self.peak_stability = max(self.peak_stability, self.stability)
            elif self.surprise_cusum > 1.8 and not self.frozen_archive:
                drop = 0.15 * min(3.0, self.surprise_cusum / 1.8)
                self.stability = max(0.05, self.stability - drop)

        if self.frozen_archive:
            # Reactivated archived memory stays high-stability with micro fine-tuning only
            eta_pred = 0.012
        elif cfg.disable_adaptive_timescales:
            eta_pred = cfg.eta_pred_slow * 0.6
        else:
            eta_pred = cfg.eta_pred_slow * (1.0 - 0.86 * self.stability) + 0.008

        gate_w = 0.65 if self.status == "PROVISIONAL" else max(0.10, min(1.0, effective_gate))
        self.W_pred = 0.9999 * self.W_pred + (eta_pred * gate_w / phi_norm_sq) * torch.outer(err_vec, phi_d)

        if not cfg.disable_hebbian and not self.frozen_archive:
            self.post_mean = 0.92 * self.post_mean + 0.08 * target_d
            post_c = target_d - self.post_mean
            pre_u = phi_d / math.sqrt(phi_norm_sq)

            coinc = torch.outer(post_c, pre_u) - self.W_assoc * (pre_u * pre_u).unsqueeze(0)
            self.elig_trace = cfg.elig_decay * self.elig_trace + (1.0 - cfg.elig_decay) * coinc
            t_norm = float(torch.norm(self.elig_trace).item())
            if t_norm > 2.0:
                self.elig_trace = self.elig_trace * (2.0 / t_norm)

            util_std = math.sqrt(self.util_var + 1e-4)
            eff_adv = (inst_util - redundancy_penalty) - max(0.0, self.util_mean * 0.4)
            modulator = math.tanh(eff_adv / (util_std + 0.08))
            eta_h = cfg.eta_assoc * (0.5 if cfg.disable_adaptive_timescales else (1.0 - 0.60 * self.stability))
            self.W_assoc = 0.985 * self.W_assoc + (eta_h * gate_w * modulator) * self.elig_trace

            if self.stability > 0.60 and (self.util_mean - self.redundancy_penalty_ema) > 0.06:
                kappa = 0.020
                self.W_pred = self.W_pred + (kappa * 0.40) * self.W_assoc
                self.W_assoc = (1.0 - kappa) * self.W_assoc

        return False


class NEXUSOrganismV2:
    """Full NEXUS relational learning organism with context-RLS baseline, redundancy pruning, and sleeping archive."""

    def __init__(self, config: Optional[NEXUSConfig] = None, seed: int = 42):
        self.cfg = config if config is not None else NEXUSConfig()
        torch.manual_seed(seed)

        c = self.cfg
        self.entities = BatchedEntityCapsules(
            num_entities=c.num_entities,
            obs_dim=c.obs_dim,
            latent_dim=c.latent_dim,
            hidden_dim=c.hidden_dim,
            ctx_dim=c.ctx_dim,
        )
        self.state_cap = StateCapsuleV2(
            num_entities=c.num_entities,
            latent_dim=c.latent_dim,
            ctx_dim=c.ctx_dim,
            ctx_modes=c.ctx_modes,
            alpha_clock=1.0 if c.disable_adaptive_timescales else c.ctx_alpha_clock,
            alpha_slow=1.0 if c.disable_adaptive_timescales else c.ctx_alpha_slow,
        )
        self.ctx_baseline = ContextAwareBaseline(
            num_entities=c.num_entities,
            latent_dim=c.latent_dim,
            ctx_dim=c.ctx_dim,
        )

        lr_f = c.lr_fast
        lr_m = c.lr_fast if c.disable_adaptive_timescales else c.lr_medium
        self.opt_fast = torch.optim.Adam(self.entities.parameters(), lr=lr_f, weight_decay=4e-4)
        self.opt_medium = torch.optim.Adam(self.state_cap.parameters(), lr=lr_m, weight_decay=2e-4)

        self.step_count: int = 0
        self.pool: List[RelationalCapsuleV2] = []
        # Dedicated low-cost inactive archive of sleeping high-stability (M_k -> 1) regime hypotheses,
        # isolated from active pool eviction so Regime 1 weights survive arbitrarily long regimes (Fix 4)!
        self.regime_archive: Dict[Tuple[int, int, int], RelationalCapsuleV2] = {}
        self.next_cap_id: int = 1
        self.edge_gates: torch.Tensor = torch.zeros(c.num_entities, c.num_entities)

        self._null_mse_ema = torch.full((c.num_entities,), 0.25)
        self._joint_pair_mse: Dict[Tuple[int, int, int], float] = {}
        self._pair_cos_ema: Dict[Tuple[int, int, int], float] = {}

        feat_2d = c.latent_dim * 2
        self._scr_cov = torch.zeros(c.num_entities, c.num_entities, c.max_lag, c.latent_dim, feat_2d)
        self._scr_res_var = torch.full((c.num_entities,), 0.05)
        self._scr_tot_var = torch.full((c.num_entities,), 0.10)
        self._scr_src_var = torch.full((c.num_entities, c.max_lag), 0.10)
        self._cooldown: Dict[Tuple[int, int, int], int] = {}

        self._slot_prototypes: Optional[torch.Tensor] = None
        self._last_row_to_slot: torch.Tensor = torch.arange(c.num_entities, dtype=torch.long)
        self._bound_raw_hist: List[torch.Tensor] = []
        self._bound_cent_hist: List[torch.Tensor] = []
        self._ctx_hist: List[torch.Tensor] = []
        self._dctx_hist: List[torch.Tensor] = []
        self._base_plus_rel_hist: List[torch.Tensor] = []
        self._s_hist: List[torch.Tensor] = []
        self._ds_hist: List[torch.Tensor] = []
        self._s_medium_window: List[torch.Tensor] = []
        self._last_pred_slot_obs: Optional[torch.Tensor] = None

        self.births: int = 0
        self.promotions: int = 0
        self.deaths: int = 0
        self.dormancies: int = 0
        self.recoveries: int = 0

        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self.step_count = 0
        self.pool.clear()
        self.regime_archive.clear()
        self.next_cap_id = 1
        self.edge_gates.zero_()
        self._null_mse_ema.fill_(0.25)
        self._joint_pair_mse.clear()
        self._pair_cos_ema.clear()
        self._scr_cov.zero_()
        self._scr_res_var.fill_(0.05)
        self._scr_tot_var.fill_(0.10)
        self._scr_src_var.fill_(0.10)
        self._cooldown.clear()
        self.entities.reset_anchors()
        self.state_cap.reset_state()
        self.ctx_baseline.reset()

        self._slot_prototypes = None
        self._last_row_to_slot = torch.arange(c.num_entities, dtype=torch.long)
        self._bound_raw_hist.clear()
        self._bound_cent_hist.clear()
        self._ctx_hist.clear()
        self._dctx_hist.clear()
        self._base_plus_rel_hist.clear()
        self._s_hist.clear()
        self._ds_hist.clear()
        self._s_medium_window.clear()
        self._last_pred_slot_obs = None

        self.births = 0
        self.promotions = 0
        self.deaths = 0
        self.dormancies = 0
        self.recoveries = 0

        if c.disable_lifecycle:
            selected: List[Tuple[int, int]] = []
            for offset in range(c.num_entities - 1):
                for dst in range(c.num_entities):
                    src = (dst + offset + 1) % c.num_entities
                    if len(selected) < c.max_capsules:
                        selected.append((src, dst))
            for src, dst in selected:
                cap = RelationalCapsuleV2(
                    self.next_cap_id,
                    src=src,
                    dst=dst,
                    lag=1,
                    latent_dim=c.latent_dim,
                    ctx_modes=c.ctx_modes,
                )
                cap.status = "ESTABLISHED"
                self.edge_gates[src, dst] = 0.50
                self.next_cap_id += 1
                self.pool.append(cap)
                self.births += 1

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        self.reset()
        c = self.cfg
        x0 = obs_0.detach().clone()
        self._slot_prototypes = x0.clone()
        self._last_row_to_slot = torch.arange(c.num_entities, dtype=torch.long)
        x0_cent = x0.clone() if (not c.enable_slot_binding) else torch.zeros_like(x0)

        with torch.no_grad():
            s0 = self.entities.encode(x0_cent)
        ctx0, dctx0 = self.state_cap.step_detached(
            s0,
            torch.zeros_like(s0),
            instant_only=c.disable_adaptive_timescales,
        )

        for _ in range(c.max_lag + 2):
            self._bound_raw_hist.append(x0.clone())
            self._bound_cent_hist.append(x0_cent.clone())
            self._ctx_hist.append(ctx0.clone())
            self._dctx_hist.append(dctx0.clone())
            self._base_plus_rel_hist.append(torch.zeros_like(s0))
            self._s_hist.append(s0.clone())
            self._ds_hist.append(torch.zeros_like(s0))

    def _bind_observations(self, obs_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.cfg.num_entities
        if (not self.cfg.enable_slot_binding) or self.cfg.disable_routing or self._slot_prototypes is None:
            self._last_row_to_slot = torch.arange(n, dtype=torch.long)
            raw = obs_t.clone()
            if not self.cfg.enable_slot_binding:
                return raw, raw
            proto = raw if self._slot_prototypes is None else self._slot_prototypes
            self._slot_prototypes = 0.95 * proto + 0.05 * raw
            return raw, raw - self._slot_prototypes

        proto = self._slot_prototypes
        diff_proto = obs_t.unsqueeze(1) - proto.unsqueeze(0)
        cost = 0.62 * torch.sum(diff_proto * diff_proto, dim=-1)
        if self._last_pred_slot_obs is not None:
            diff_pred = obs_t.unsqueeze(1) - self._last_pred_slot_obs.detach().unsqueeze(0)
            cost = cost + 0.38 * torch.sum(diff_pred * diff_pred, dim=-1)

        row_to_slot = solve_linear_assignment(cost)
        slot_to_row = torch.argsort(row_to_slot)
        bound_raw = obs_t[slot_to_row].clone()

        self._slot_prototypes = 0.95 * self._slot_prototypes + 0.05 * bound_raw
        self._last_row_to_slot = row_to_slot
        return bound_raw, bound_raw - self._slot_prototypes

    def _compute_routed_relational_delta(self, ctx_modes: torch.Tensor) -> torch.Tensor:
        """Computes [N, D] relational prediction using active + Bayesian-weighted sleeping hypotheses."""
        c = self.cfg
        n = c.num_entities
        ds_rel_all = torch.zeros(n, c.latent_dim)

        for dst in range(n):
            by_src: Dict[int, List[RelationalCapsuleV2]] = {}
            for cap in self.pool:
                # Disappeared DORMANT capsules are off; SLEEPING archive capsules have near-zero
                # responsibility (~0.0) until Bayesian reactivation flips them to ESTABLISHED!
                if cap.dst == dst and cap.status in ("ESTABLISHED", "PROVISIONAL"):
                    by_src.setdefault(cap.src, []).append(cap)

            for src, caps in by_src.items():
                est_caps = [z for z in caps if z.status == "ESTABLISHED"]
                use_caps = est_caps if est_caps else caps
                edge_p = torch.zeros(c.latent_dim)

                if c.disable_routing:
                    w_u = 1.0 / float(len(use_caps))
                    for cap in use_caps:
                        p, _ = cap.predict(
                            self._s_hist[-cap.lag][src],
                            self._ds_hist[-cap.lag][src],
                            ctx_modes,
                            use_hebbian=not c.disable_hebbian,
                        )
                        edge_p = edge_p + w_u * p
                    g_eff = 1.0 / float(max(1, n - 1))
                else:
                    r_sum = sum(cap.responsibility for cap in use_caps) + 1e-8
                    for cap in use_caps:
                        p, _ = cap.predict(
                            self._s_hist[-cap.lag][src],
                            self._ds_hist[-cap.lag][src],
                            ctx_modes,
                            use_hebbian=not c.disable_hebbian,
                        )
                        edge_p = edge_p + (cap.responsibility / r_sum) * p
                    raw_g = float(self.edge_gates[src, dst].item())
                    if est_caps:
                        g_eff = raw_g
                    else:
                        warmup = min(1.0, max(z.age for z in use_caps) / 14.0)
                        g_eff = raw_g * warmup * 0.30

                ds_rel_all[dst] = ds_rel_all[dst] + g_eff * edge_p

        return ds_rel_all

    def predict_next(self) -> torch.Tensor:
        """Forecasts step t observations [N, obs_dim] strictly BEFORE world.step()."""
        c = self.cfg
        x_raw_prev = self._bound_raw_hist[-1]
        s_prev = self._s_hist[-1]
        ds_prev = self._ds_hist[-1]

        with torch.no_grad():
            ctx_live, _, _, ctx_modes = self.state_cap.forward_live(
                s_prev,
                ds_prev,
                instant_only=c.disable_adaptive_timescales,
            )
            ds_self = self.entities.predict_self_delta(s_prev, ctx_live)
            ds_rel = self._compute_routed_relational_delta(ctx_modes)
            dx_pred = self.entities.decode_delta_obs(ds_self + ds_rel)
            pred_slot_obs = x_raw_prev + dx_pred

        self._last_pred_slot_obs = pred_slot_obs.clone()
        return pred_slot_obs[self._last_row_to_slot].clone()

    def _spawn_capsule(
        self,
        src: int,
        dst: int,
        lag: int,
        init_dir: Optional[torch.Tensor] = None,
    ) -> Optional[RelationalCapsuleV2]:
        c = self.cfg
        existing_pair = [cap for cap in self.pool if cap.src == src and cap.dst == dst]
        if len(existing_pair) >= c.max_hyp_per_edge:
            return None

        if len(self.pool) >= c.max_capsules:
            # Prefer evicting DORMANT (disappeared) capsules over SLEEPING high-stability regime archives!
            dormant_caps = [cap for cap in self.pool if cap.status == "DORMANT"]
            if dormant_caps:
                evict = max(dormant_caps, key=lambda z: z.dormant_steps)
                self.pool.remove(evict)
                self.deaths += 1
            else:
                sleeping_caps = [cap for cap in self.pool if cap.status == "SLEEPING"]
                if sleeping_caps:
                    evict = max(sleeping_caps, key=lambda z: z.dormant_steps)
                    self.pool.remove(evict)
                    self.deaths += 1
                else:
                    return None

        cap = RelationalCapsuleV2(
            cap_id=self.next_cap_id,
            src=src,
            dst=dst,
            lag=lag,
            latent_dim=c.latent_dim,
            ctx_modes=c.ctx_modes,
            init_dir=init_dir,
        )
        self.next_cap_id += 1
        self.pool.append(cap)
        if self.edge_gates[src, dst].item() < 0.30:
            self.edge_gates[src, dst] = 0.35
        self.births += 1
        return cap

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        """Processes newly arrived observation `obs_t` [N, obs_dim] across fast, medium, and slow clocks."""
        self.step_count += 1
        c = self.cfg
        n = c.num_entities

        for key in list(self._cooldown.keys()):
            if self._cooldown[key] <= 1:
                del self._cooldown[key]
            else:
                self._cooldown[key] -= 1

        # 1. Unsupervised Entity Binding
        x_raw_curr, x_cent_curr = self._bind_observations(obs_t.detach())

        with torch.no_grad():
            ctx_prev_live, _, _, ctx_modes_prev = self.state_cap.forward_live(
                self._s_hist[-1],
                self._ds_hist[-1],
                instant_only=c.disable_adaptive_timescales,
            )
            rel_delta_curr = self._compute_routed_relational_delta(ctx_modes_prev).detach()

        self._bound_raw_hist.append(x_raw_curr.clone())
        self._bound_cent_hist.append(x_cent_curr.clone())
        self._base_plus_rel_hist.append(rel_delta_curr.clone())

        # ------------------------------------------------------------------
        # 2. FAST CLOCK: Stationary Isometric + Predictive Entity Encoders
        # ------------------------------------------------------------------
        fast_loss_val = 0.0
        fast_cadence = 1 if c.disable_adaptive_timescales else c.fast_update_every
        win_len = min(c.batch_window, len(self._bound_cent_hist) - 1)

        if win_len >= 4 and (self.step_count % fast_cadence == 0 or self.step_count <= 20):
            x_cent_seq = torch.stack(self._bound_cent_hist[-(win_len + 1) :], dim=0)
            x_raw_seq = torch.stack(self._bound_raw_hist[-(win_len + 1) :], dim=0)
            dx_true_batch = x_raw_seq[1:] - x_raw_seq[:-1]
            ctx_batch = torch.stack(self._ctx_hist[-win_len:], dim=0).detach()
            rel_batch = torch.stack(self._base_plus_rel_hist[-win_len:], dim=0).detach()

            s_seq_live = self.entities.encode(x_cent_seq)
            s_prev_b = s_seq_live[:-1]
            s_curr_b = s_seq_live[1:]

            ds_self_b = self.entities.predict_self_delta(s_prev_b, ctx_batch)
            ds_tot_b = ds_self_b + rel_batch
            dx_hat_b = self.entities.decode_delta_obs(ds_tot_b)
            dx_self_hat_b = self.entities.decode_delta_obs(ds_self_b)
            x_rec_b = self.entities.decode_delta_obs(s_curr_b)

            # Differentiate gently through active ESTABLISHED operators while isometric anchor
            # prevents regime-shift shocks from rotating the entity coordinate system (Fix 4)!
            rel_align_loss = x_raw_curr.new_zeros(())
            if len(self._bound_cent_hist) > c.max_lag + 1:
                for dst in range(n):
                    if any(z.dst == dst and z.frozen_archive for z in self.pool) or any(
                        a_dst == dst for (_, a_dst, _) in self.regime_archive
                    ):
                        continue
                    est_for_dst = [cap for cap in self.pool if cap.dst == dst and cap.status == "ESTABLISHED"]
                    if not est_for_dst:
                        continue
                    rel_live = x_raw_curr.new_zeros(c.latent_dim)
                    for cap in est_for_dst:
                        s_u_lag = s_seq_live[-(cap.lag + 1), cap.src]
                        s_u_lag_prev = (
                            s_seq_live[-(cap.lag + 2), cap.src]
                            if win_len >= cap.lag + 1
                            else s_u_lag.detach()
                        )
                        phi_l = cap.build_features(s_u_lag, s_u_lag - s_u_lag_prev, ctx_modes_prev.detach())
                        W_f = cap.effective_weights(use_hebbian=not c.disable_hebbian).detach()
                        g_w = float(self.edge_gates[cap.src, dst].item()) * cap.responsibility
                        rel_live = rel_live + g_w * (W_f @ phi_l)
                    ds_dst_l = (ds_self_b[-1, dst] + rel_live).unsqueeze(0).expand(n, -1)
                    dx_dst_live = self.entities.decode_delta_obs(ds_dst_l)[dst]
                    rel_align_loss = rel_align_loss + F.mse_loss(dx_dst_live, dx_true_batch[-1, dst])

            pred_loss = (
                F.mse_loss(dx_hat_b, dx_true_batch)
                + 0.30 * F.mse_loss(s_prev_b + ds_tot_b, s_curr_b.detach())
                + 0.25 * F.mse_loss(x_rec_b, x_cent_seq[1:])
                + 0.15 * F.mse_loss(dx_self_hat_b, dx_true_batch)
                + 0.40 * self.entities.archive_coordinate_anchor_loss()
                + 0.22 * (rel_align_loss / float(n))
            )

            total_fast = pred_loss
            if not c.disable_anticollapse and c.lambda_anticollapse > 0.0:
                total_fast = total_fast + c.lambda_anticollapse * vicreg_batched_entities_loss(
                    s_seq_live, target_std=c.target_std
                )

            self.opt_fast.zero_grad()
            total_fast.backward()
            torch.nn.utils.clip_grad_norm_(self.entities.parameters(), max_norm=2.5)
            self.opt_fast.step()
            fast_loss_val = float(total_fast.detach().item())

        with torch.no_grad():
            s_curr = self.entities.encode(x_cent_curr).detach()
            s_prev = self.entities.encode(self._bound_cent_hist[-2]).detach()
            delta_s_actual = s_curr - s_prev

        # ------------------------------------------------------------------
        # 3. MEDIUM CLOCK: Context State & Context-Aware RLS Baseline (Fix B)
        # ------------------------------------------------------------------
        self._s_medium_window.append(s_curr.clone())
        if len(self._s_medium_window) > self.state_cap.window_size:
            self._s_medium_window.pop(0)

        # Update apples-to-apples Context-Aware Residual Comparator in res_v space (Fix B!)
        with torch.no_grad():
            ctx_prev_d, slow_ctx_d, dslow_ctx_d, ctx_modes_prev = self.state_cap.forward_live(
                s_prev,
                self._ds_hist[-1],
                instant_only=c.disable_adaptive_timescales,
            )
            ds_self_total = self.entities.predict_self_delta(s_prev, ctx_prev_d).detach()
            res_all_true = (delta_s_actual - ds_self_total).detach()
            r_ctx_pred_pre, ctx_beta_now = self.ctx_baseline.predict(slow_ctx_d, dslow_ctx_d)
            self.ctx_baseline.update(ctx_beta_now, res_all_true)
            ctx_shadow_err_sq_all = torch.sum((res_all_true - r_ctx_pred_pre) ** 2, dim=-1)  # [N]
            ds_base_total = ds_self_total

        med_cadence = 1 if c.disable_adaptive_timescales else c.medium_update_every
        if self.step_count % med_cadence == 0 and len(self._s_medium_window) >= 6:
            _, _, _, modes_m = self.state_cap.forward_live(
                s_prev,
                self._ds_hist[-1],
                instant_only=c.disable_adaptive_timescales,
            )
            res_all_m = delta_s_actual - ds_base_total

            ctx_rel_loss = x_raw_curr.new_zeros(())
            num_rel_dst = 0
            for dst in range(n):
                act_caps = [cap for cap in self.pool if cap.dst == dst and cap.status in ("ESTABLISHED", "PROVISIONAL")]
                if not act_caps:
                    continue
                num_rel_dst += 1
                rel_p = torch.zeros(c.latent_dim)
                for cap in act_caps:
                    phi_m = cap.build_features(
                        self._s_hist[-cap.lag][cap.src],
                        self._ds_hist[-cap.lag][cap.src],
                        modes_m,
                    )
                    W_d = cap.effective_weights(use_hebbian=not c.disable_hebbian).detach()
                    g_w = float(self.edge_gates[cap.src, dst].item()) * cap.responsibility
                    rel_p = rel_p + g_w * (W_d @ phi_m)
                ctx_rel_loss = ctx_rel_loss + F.mse_loss(rel_p, res_all_m[dst])

            win_loss = self.state_cap.medium_window_loss(
                self._s_medium_window,
                instant_only=c.disable_adaptive_timescales,
                use_anticollapse=not c.disable_anticollapse,
            )
            med_loss = 0.35 * win_loss + (2.0 * (ctx_rel_loss / float(num_rel_dst)) if num_rel_dst > 0 else 0.0)
            if med_loss.requires_grad:
                self.opt_medium.zero_grad()
                med_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.state_cap.parameters(), max_norm=2.0)
                self.opt_medium.step()

        ctx_new_slow, dctx_new_slow = self.state_cap.step_detached(
            s_curr,
            delta_s_actual,
            instant_only=c.disable_adaptive_timescales,
        )
        self._ctx_hist.append(self.state_cap.ctx_state.detach().clone())
        self._dctx_hist.append(dctx_new_slow.clone())

        # ------------------------------------------------------------------
        # 4. SLOW RELATIONAL CLOCK: Bayesian Archive Reactivation, Routing & Redundancy
        # ------------------------------------------------------------------
        regime_spawns: List[Tuple[int, int, int]] = []
        unexplained_residuals = torch.zeros(n, c.latent_dim)

        # Snapshot current established graph for ancestral mediation checks (u -> w -> v)
        est_lag_lookup: Dict[Tuple[int, int], int] = {}
        for cap in self.pool:
            if cap.status == "ESTABLISHED" and float(self.edge_gates[cap.src, cap.dst].item()) > 0.35:
                est_lag_lookup[(cap.src, cap.dst)] = cap.lag

        for dst in range(n):
            # Context-aware null baseline residual r_v^(0) (Fix B!)
            res_v = (delta_s_actual[dst] - ds_base_total[dst]).detach()
            null_sq = float(torch.sum(res_v * res_v).item())
            self._null_mse_ema[dst] = 0.92 * self._null_mse_ema[dst] + 0.08 * null_sq
            self._scr_tot_var[dst] = 0.94 * self._scr_tot_var[dst] + 0.06 * float(
                torch.sum(delta_s_actual[dst] ** 2).item()
            )

            dst_caps = [cap for cap in self.pool if cap.dst == dst]
            cap_preds: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            solo_preds: Dict[int, torch.Tensor] = {}
            for cap in dst_caps:
                p, phi = cap.predict(
                    self._s_hist[-cap.lag][cap.src],
                    self._ds_hist[-cap.lag][cap.src],
                    ctx_modes_prev,
                    use_hebbian=not c.disable_hebbian,
                )
                cap_preds[cap.id] = (p.detach(), phi.detach())
                solo_preds[cap.id] = cap.predict_solo(phi.detach()).detach()

            # --- FIX 4: Exact HMM Bayesian Switching Filter over Active Capsule + Sleeping Archive ---
            if not c.disable_routing and not c.disable_lifecycle:
                sigma_b_sq = max(0.03, float(self._scr_res_var[dst].item()))
                eps_switch = 0.035  # HMM regime-transition prior
                for (a_src, a_dst, a_lag), arch_cap in list(self.regime_archive.items()):
                    if a_dst != dst:
                        continue
                    arch_cap.dormant_steps += 1
                    # Find active ESTABLISHED or mature PROVISIONAL capsule on the same edge
                    act_matches = [
                        z for z in dst_caps
                        if z.src == a_src and z.lag == a_lag and z.status in ("ESTABLISHED", "PROVISIONAL")
                    ]
                    if not act_matches:
                        continue
                    act_cap = max(act_matches, key=lambda z: z.responsibility)

                    # Compute leave-other-parents-out residual for edge (a_src -> dst)
                    other_p = torch.zeros_like(res_v)
                    for cap_o in dst_caps:
                        if cap_o.src != a_src and cap_o.status == "ESTABLISHED":
                            other_p = other_p + float(self.edge_gates[cap_o.src, dst].item()) * (
                                cap_o.responsibility * cap_preds[cap_o.id][0]
                            )
                    loo_edge = res_v - other_p

                    p_arch, _ = arch_cap.predict(
                        self._s_hist[-arch_cap.lag][a_src],
                        self._ds_hist[-arch_cap.lag][a_src],
                        ctx_modes_prev,
                        use_hebbian=not c.disable_hebbian,
                    )
                    p_arch = p_arch.detach()
                    p_act = cap_preds[act_cap.id][0]

                    max_p_sq = max(float(torch.sum(p_arch ** 2).item()), float(torch.sum(p_act ** 2).item()))
                    if max_p_sq < 0.020:
                        continue

                    # Exact 2-state HMM Bayes predict + step-t Gaussian likelihood update
                    r_tot = act_cap.responsibility + arch_cap.responsibility + 1e-8
                    p_prior_act = (1.0 - eps_switch) * (act_cap.responsibility / r_tot) + 0.5 * eps_switch
                    p_prior_arch = (1.0 - eps_switch) * (arch_cap.responsibility / r_tot) + 0.5 * eps_switch

                    err_act = float(torch.sum((loo_edge - p_act) ** 2).item())
                    err_arch = float(torch.sum((loo_edge - p_arch) ** 2).item())

                    lp_act = math.log(max(1e-6, p_prior_act)) - err_act / (2.0 * sigma_b_sq)
                    lp_arch = math.log(max(1e-6, p_prior_arch)) - err_arch / (2.0 * sigma_b_sq)
                    mx_lp = max(lp_act, lp_arch)
                    e_act = math.exp(max(-16.0, lp_act - mx_lp))
                    e_arch = math.exp(max(-16.0, lp_arch - mx_lp))
                    act_cap.responsibility = e_act / (e_act + e_arch)
                    arch_cap.responsibility = e_arch / (e_act + e_arch)

                    # Instant Bayesian reactivation swap when sleeping archive wins posterior > 0.72!
                    if arch_cap.responsibility > 0.72 and err_arch < float(torch.sum(loo_edge * loo_edge).item()) * 0.70:
                        # Swap: archived Regime 1 returns to active pool, Regime 2 enters sleeping archive!
                        arch_cap.status = "ESTABLISHED"
                        arch_cap.dormant_steps = 0
                        arch_cap.inactive_agree_streak = 0
                        arch_cap.opposing_shock_streak = 0
                        arch_cap.responsibility = 0.97
                        self.pool.append(arch_cap)
                        dst_caps.append(arch_cap)
                        cap_preds[arch_cap.id] = (p_arch, cap_preds[act_cap.id][1])
                        solo_preds[arch_cap.id] = arch_cap.predict_solo(cap_preds[act_cap.id][1]).detach()

                        # Move superseded active capsule into sleeping archive (if crystallized) or remove
                        if act_cap in self.pool:
                            self.pool.remove(act_cap)
                        if act_cap in dst_caps:
                            dst_caps.remove(act_cap)
                        if act_cap.status == "ESTABLISHED" and act_cap.peak_stability >= 0.65:
                            act_cap.status = "SLEEPING"
                            act_cap.frozen_archive = True
                            act_cap.dormant_steps = 0
                            act_cap.responsibility = 0.03
                            self.regime_archive[(a_src, a_dst, a_lag)] = act_cap
                            self.dormancies += 1
                        else:
                            del self.regime_archive[(a_src, a_dst, a_lag)]

                        self.edge_gates[a_src, dst] = max(0.88, float(self.edge_gates[a_src, dst].item()))
                        self.recoveries += 1

            # Partition post-reactivation capsules
            est_by_src: Dict[int, List[RelationalCapsuleV2]] = {}
            prov_by_src: Dict[int, List[RelationalCapsuleV2]] = {}
            dorm_or_sleep: List[RelationalCapsuleV2] = []
            for cap in dst_caps:
                if cap.status == "ESTABLISHED":
                    est_by_src.setdefault(cap.src, []).append(cap)
                elif cap.status == "PROVISIONAL":
                    prov_by_src.setdefault(cap.src, []).append(cap)
                else:
                    dorm_or_sleep.append(cap)

            # --- FIX A: Conditional Redundancy & Parent-Competition Evaluation ---
            # Only test mature capsules (age >= 24) so newborn collider parents aren't penalized before fitting!
            competing_reps: List[RelationalCapsuleV2] = []
            for src, caps in est_by_src.items():
                rep = max(caps, key=lambda z: z.responsibility)
                if rep.age >= 24:
                    competing_reps.append(rep)
            for src, caps in prov_by_src.items():
                if src not in est_by_src:
                    mature = [z for z in caps if z.age >= 18]
                    if mature:
                        competing_reps.append(max(mature, key=lambda z: z.age))

            redundancy_penalties: Dict[int, float] = {cap.id: 0.0 for cap in dst_caps}
            if len(competing_reps) >= 2 and not c.disable_lifecycle:
                l0_ema = float(self._null_mse_ema[dst].item()) + 1e-3
                for cap_k in competing_reps:
                    max_pen = 0.0
                    p_k_solo = solo_preds[cap_k.id]
                    pk_norm = float(torch.norm(p_k_solo).item())

                    for cap_m in competing_reps:
                        if cap_m.src == cap_k.src:
                            continue
                        p_m_solo = solo_preds[cap_m.id]
                        pm_norm = float(torch.norm(p_m_solo).item())

                        res_after_m = res_v - p_m_solo
                        if pk_norm > 1e-4:
                            proj_g = max(
                                0.0,
                                min(1.2, float(torch.sum(res_after_m * p_k_solo).item()) / (pk_norm * pk_norm + 0.01)),
                            )
                            joint_err_sq = float(torch.sum((res_after_m - proj_g * p_k_solo) ** 2).item())
                        else:
                            joint_err_sq = float(torch.sum(res_after_m * res_after_m).item())

                        pair_key = (dst, cap_m.id, cap_k.id)
                        prev_jmse = self._joint_pair_mse.get(pair_key, cap_m.solo_mse_ema)
                        jmse = 0.90 * prev_jmse + 0.10 * joint_err_sq
                        self._joint_pair_mse[pair_key] = jmse

                        if pk_norm > 0.025 and pm_norm > 0.025:
                            inst_cos = abs(float(torch.sum(p_k_solo * p_m_solo).item())) / (pk_norm * pm_norm + 1e-5)
                            cos_ema = 0.90 * self._pair_cos_ema.get(pair_key, 0.0) + 0.10 * inst_cos
                            self._pair_cos_ema[pair_key] = cos_ema
                        else:
                            cos_ema = self._pair_cos_ema.get(pair_key, 0.0)

                        inc_reduction = max(0.0, (cap_m.solo_mse_ema - jmse) / l0_ema)
                        tau_mk = est_lag_lookup.get((cap_m.src, cap_k.src), 0)
                        is_mediated_fork = (
                            (tau_mk > 0)
                            and (cap_m.lag == tau_mk + cap_k.lag)
                            and (cap_m.util_mean > 0.14)
                        )

                        # Fork vs Chain Causal Symmetry: ALWAYS require cap_m to be the strictly better
                        # solo predictor (solo_mse_ema <= cap_k * 0.98)!
                        #   - Fork (R0->R1, R0->R2): R0->R2 has lower solo MSE -> displaces proxy R1->R2!
                        #   - Chain (R0->R1->R4):    R1->R4 has lower solo MSE -> displaces indirect R0->R4!
                        m_strictly_better = cap_m.solo_mse_ema <= cap_k.solo_mse_ema * 0.98
                        m_dominates = m_strictly_better and (is_mediated_fork or cos_ema > 0.42)
                        if m_dominates and inc_reduction < c.redundancy_inc_thresh:
                            shortfall = (c.redundancy_inc_thresh - inc_reduction) / c.redundancy_inc_thresh
                            anc_boost = 1.75 if is_mediated_fork else 1.0
                            pen = c.redundancy_penalty_gain * anc_boost * shortfall
                            max_pen = max(max_pen, pen)

                    for z in dst_caps:
                        if z.src == cap_k.src and z.lag == cap_k.lag:
                            redundancy_penalties[z.id] = max_pen

            est_edge_preds: Dict[int, torch.Tensor] = {}
            for src, caps in est_by_src.items():
                r_sum = sum(z.responsibility for z in caps) + 1e-8
                ep = torch.zeros_like(res_v)
                for cap in caps:
                    w_h = (1.0 / len(caps)) if c.disable_routing else (cap.responsibility / r_sum)
                    ep = ep + w_h * cap_preds[cap.id][0]
                est_edge_preds[src] = ep

            # Leave-one-out routing by agreement among ESTABLISHED parents (incorporating redundancy suppression!)
            if est_by_src and not c.disable_routing:
                routed_g = {src: float(self.edge_gates[src, dst].item()) for src in est_by_src}
                for _ in range(3):
                    for src in est_by_src:
                        other = sum(routed_g[s2] * est_edge_preds[s2] for s2 in est_by_src if s2 != src)
                        loo = res_v - other
                        ep = est_edge_preds[src]
                        ep_sq = float(torch.sum(ep * ep).item())
                        rep_cap = max(est_by_src[src], key=lambda z: z.responsibility)
                        red_pen = redundancy_penalties.get(rep_cap.id, 0.0)
                        if red_pen > 0.12:
                            # Displace redundant proxy gate smoothly so direct cause takes full 1.0 gain!
                            routed_g[src] = max(0.0, routed_g[src] * (1.0 - 0.45 * min(1.5, red_pen)))
                        elif ep_sq > 0.012:
                            alpha = float(torch.sum(loo * ep).item()) / (ep_sq + 0.012)
                            routed_g[src] = max(0.0, min(1.0, alpha))

                for src, g_target in routed_g.items():
                    ep_sq = float(torch.sum(est_edge_preds[src] ** 2).item())
                    rep_cap = max(est_by_src[src], key=lambda z: z.responsibility)
                    if ep_sq > 0.012 or redundancy_penalties.get(rep_cap.id, 0.0) > 0.12:
                        self.edge_gates[src, dst] = 0.80 * float(self.edge_gates[src, dst].item()) + 0.20 * g_target

            sigma_sq = max(0.02, float(self._scr_res_var[dst].item()))
            for src, caps in est_by_src.items():
                other_est = sum(
                    float(self.edge_gates[s2, dst].item()) * est_edge_preds[s2]
                    for s2 in est_by_src
                    if s2 != src
                )
                loo_est = res_v - other_est
                if not c.disable_routing:
                    for cap in caps:
                        sq_e = float(torch.sum((loo_est - cap_preds[cap.id][0]) ** 2).item())
                        cap.log_evidence = 0.82 * cap.log_evidence - 0.18 * (sq_e / sigma_sq)
                    mx = max(z.log_evidence for z in caps)
                    exps = [math.exp(max(-12.0, z.log_evidence - mx)) for z in caps]
                    s_ex = sum(exps) + 1e-8
                    for cap, ex in zip(caps, exps):
                        cap.responsibility = ex / s_ex

                g_uv = float(self.edge_gates[src, dst].item())
                has_sleep_sib = (src, dst, caps[0].lag) in self.regime_archive
                # When this edge is the sole active parent of dst, test against Context-Aware shadow baseline (Fix B)!
                ctx_sq_for_est = float(ctx_shadow_err_sq_all[dst].item()) if len(est_by_src) == 1 else None
                for cap in caps:
                    p_c, phi_c = cap_preds[cap.id]
                    archived_now = cap.update_plasticity(
                        phi_c,
                        res_v,
                        loo_est,
                        p_c,
                        g_uv * cap.responsibility,
                        redundancy_penalties.get(cap.id, 0.0),
                        ctx_baseline_sq=ctx_sq_for_est,
                        allow_archive=not has_sleep_sib,
                        cfg=c,
                    )
                    if archived_now:
                        has_sleep_sib = True
                        # Move crystallized capsule cleanly into isolated regime_archive (zero eviction risk!)
                        self.regime_archive[(cap.src, cap.dst, cap.lag)] = cap
                        if cap in self.pool:
                            self.pool.remove(cap)
                        self.entities.snapshot_entity_anchor(cap.src)
                        self.entities.snapshot_entity_anchor(cap.dst)
                        self.dormancies += 1
                        regime_spawns.append((cap.src, cap.dst, cap.lag))

            est_explained = sum(
                (1.0 / max(1, n - 1) if c.disable_routing else float(self.edge_gates[src, dst].item()))
                * est_edge_preds[src]
                for src in est_by_src
                    if any(z.status == "ESTABLISHED" for z in est_by_src[src])
            )
            res_after_est = res_v - est_explained

            # Update PROVISIONAL candidates:
            # Note: If a provisional candidate is a direct upstream ancestor competing against an
            # already-established mediated proxy w -> dst, evaluate it against the unmasked residual
            # excluding only non-descendant parents so the proxy cannot block its own ancestor's promotion!
            for src, caps in prov_by_src.items():
                # Check if `src` is an established upstream parent of any established parent `w` of `dst`
                non_desc_explained = torch.zeros_like(res_v)
                for s_est, ep_est in est_edge_preds.items():
                    tau_sw = est_lag_lookup.get((src, s_est), 0)
                    est_rep = max(est_by_src[s_est], key=lambda z: z.responsibility)
                    is_proxy_of_src = any(
                        tau_sw > 0 and cap_p.lag == tau_sw + est_rep.lag for cap_p in caps
                    )
                    if not is_proxy_of_src:
                        g_e = 1.0 / max(1, n - 1) if c.disable_routing else float(self.edge_gates[s_est, dst].item())
                        non_desc_explained = non_desc_explained + g_e * ep_est
                target_for_prov = res_v - non_desc_explained

                if not c.disable_routing:
                    for cap in caps:
                        sq_e = float(torch.sum((target_for_prov - cap_preds[cap.id][0]) ** 2).item())
                        cap.log_evidence = 0.82 * cap.log_evidence - 0.18 * (sq_e / sigma_sq)
                    mx = max(z.log_evidence for z in caps)
                    exps = [math.exp(max(-12.0, z.log_evidence - mx)) for z in caps]
                    s_ex = sum(exps) + 1e-8
                    for cap, ex in zip(caps, exps):
                        cap.responsibility = ex / s_ex

                    best_p = sum(cap.responsibility * cap_preds[cap.id][0] for cap in caps)
                    bp_sq = float(torch.sum(best_p * best_p).item())
                    if bp_sq > 0.008 and src not in est_by_src:
                        alpha_p = max(
                            0.0,
                            min(1.0, float(torch.sum(target_for_prov * best_p).item()) / (bp_sq + 0.015)),
                        )
                        self.edge_gates[src, dst] = 0.80 * float(self.edge_gates[src, dst].item()) + 0.20 * alpha_p

                ctx_sq_for_prov = float(ctx_shadow_err_sq_all[dst].item()) if not est_by_src else None
                for cap in caps:
                    p_c, phi_c = cap_preds[cap.id]
                    cap.update_plasticity(
                        phi_c,
                        res_v,
                        target_for_prov,
                        p_c,
                        0.55 * cap.responsibility,
                        redundancy_penalties.get(cap.id, 0.0),
                        ctx_baseline_sq=ctx_sq_for_prov,
                        allow_archive=False,
                        cfg=c,
                    )

            for cap in dorm_or_sleep:
                other_est = sum(
                    float(self.edge_gates[s2, dst].item()) * est_edge_preds[s2]
                    for s2 in est_by_src
                    if s2 != cap.src
                )
                loo_dorm = res_v - other_est
                p_c, phi_c = cap_preds[cap.id]
                cap.update_plasticity(phi_c, res_v, loo_dorm, p_c, 0.0, 0.0, allow_archive=False, cfg=c)

            unexplained_residuals[dst] = res_after_est
            self._scr_res_var[dst] = 0.94 * self._scr_res_var[dst] + 0.06 * float(
                torch.sum(res_after_est * res_after_est).item()
            )

        # Spawn competing plastic regime hypothesis when high-stability capsule entered SLEEPING archive
        if not c.disable_lifecycle:
            for src_s, dst_s, lag_s in regime_spawns:
                # Check if another SLEEPING archive on (src_s, dst_s) already matches the new regime;
                # if no active ESTABLISHED/PROVISIONAL hypothesis exists, spawn plastic Regime 2 learner
                active_same = [
                    cap for cap in self.pool
                    if cap.src == src_s and cap.dst == dst_s and cap.status in ("ESTABLISHED", "PROVISIONAL")
                ]
                if not active_same:
                    spawned = self._spawn_capsule(src_s, dst_s, lag_s)
                    if spawned is not None:
                        self.edge_gates[src_s, dst_s] = 0.55

        # ------------------------------------------------------------------
        # 5. EVIDENCE-BASED SCREENER + ANCESTRAL DIRECT-CAUSE PROPOSALS
        # ------------------------------------------------------------------
        if not c.disable_lifecycle and self.step_count >= c.max_lag + 4:
            # 5a. Multi-lag unexplained residual cross-covariance screener first so true unexplained
            # direct parents (e.g., R3 -> R4) are never blocked by mediated-chain checks!
            for lag_idx in range(c.max_lag):
                lag = lag_idx + 1
                psi_all = torch.cat([self._s_hist[-lag], self._ds_hist[-lag]], dim=-1)
                psi_sq = torch.sum(psi_all * psi_all, dim=-1)
                self._scr_src_var[:, lag_idx] = 0.94 * self._scr_src_var[:, lag_idx] + 0.06 * psi_sq
                cov_step = torch.einsum("vd,uf->vudf", unexplained_residuals, psi_all)
                self._scr_cov[:, :, lag_idx] = 0.94 * self._scr_cov[:, :, lag_idx] + 0.06 * cov_step

            for dst in range(n):
                if any(cap.dst == dst and cap.status == "PROVISIONAL" for cap in self.pool):
                    continue

                unexp_ratio = float(self._scr_res_var[dst].item()) / (float(self._scr_tot_var[dst].item()) + 1e-4)
                if unexp_ratio < c.min_unexplained_ratio:
                    continue

                channel_scores: List[Tuple[float, int, int, torch.Tensor]] = []
                all_raw_scores: List[float] = []
                res_sd = math.sqrt(float(self._scr_res_var[dst].item()) + 1e-4)

                for src in range(n):
                    if src == dst:
                        continue
                    pair_all = [cap for cap in self.pool if cap.src == src and cap.dst == dst]
                    for lag_idx in range(c.max_lag):
                        lag = lag_idx + 1
                        cov_m = self._scr_cov[dst, src, lag_idx]
                        src_sd = math.sqrt(float(self._scr_src_var[src, lag_idx].item()) + 1e-4)
                        sc = float(torch.norm(cov_m).item()) / (res_sd * src_sd + 1e-5)
                        all_raw_scores.append(sc)

                        if len(pair_all) >= c.max_hyp_per_edge:
                            continue
                        if (src, dst, lag) in self._cooldown:
                            continue
                        if any(cap.lag == lag and cap.status in ("ESTABLISHED", "PROVISIONAL") for cap in pair_all):
                            continue
                        channel_scores.append((sc, src, lag, cov_m))

                if not channel_scores or not all_raw_scores:
                    continue

                sorted_null = sorted(all_raw_scores)
                median_null = sorted_null[len(sorted_null) // 2]
                dyn_thresh = max(c.spawn_evidence_thresh, c.spawn_null_ratio * median_null)

                channel_scores.sort(key=lambda item: item[0], reverse=True)
                best_sc, b_src, b_lag, b_cov = channel_scores[0]
                if best_sc > dyn_thresh:
                    self._spawn_capsule(b_src, dst, b_lag, init_dir=b_cov.clone())
                    self._scr_cov[dst, b_src, b_lag - 1].zero_()

            # 5b. Mediated Ancestor Check (Fix A): only spawn u -> v (tau1+tau2) if u has NOT already
            # failed on (u -> v) recently AND has non-trivial lagged covariance with v (avoiding chain spam!)
            for (u_anc, w_mid), tau1 in list(est_lag_lookup.items()):
                for (w2, v_targ), tau2 in list(est_lag_lookup.items()):
                    if w_mid != w2 or u_anc == v_targ:
                        continue
                    tot_lag = tau1 + tau2
                    if tot_lag > c.max_lag:
                        continue
                    if (u_anc, v_targ, tot_lag) in self._cooldown:
                        continue
                    already = any(
                        z.src == u_anc and z.dst == v_targ and z.lag == tot_lag and z.status != "DORMANT"
                        for z in self.pool
                    )
                    if already or any(z.dst == v_targ and z.status == "PROVISIONAL" for z in self.pool):
                        continue
                    # Only test direct ancestor if v_targ actually has unexplained variance left
                    # OR the suspected proxy w_mid -> v_targ has non-trivial residual error (> 0.20)
                    res_sd_v = math.sqrt(float(self._scr_res_var[v_targ].item()) + 1e-4)
                    src_sd_u = math.sqrt(float(self._scr_src_var[u_anc, tot_lag - 1].item()) + 1e-4)
                    sc_anc = float(torch.norm(self._scr_cov[v_targ, u_anc, tot_lag - 1]).item()) / (res_sd_v * src_sd_u + 1e-5)
                    if sc_anc > 0.22:
                        self._spawn_capsule(u_anc, v_targ, tot_lag)

        # ------------------------------------------------------------------
        # 6. STATISTICAL LIFECYCLE AUDIT (Promotion, Disappearance, Redundancy Pruning)
        # ------------------------------------------------------------------
        if not c.disable_lifecycle:
            surviving: List[RelationalCapsuleV2] = []
            for cap in self.pool:
                mean_u, lcb_u, ucb_u = cap.utility_lcb_ucb()
                g_uv = float(self.edge_gates[cap.src, cap.dst].item())

                if cap.status == "PROVISIONAL":
                    # Fix B: Must beat the Context-Aware shadow baseline on average (Delta E_k > 0) when standalone!
                    beats_ctx_baseline = (cap.ctx_eval_steps < 6) or (cap.ctx_util_mean > 0.005)
                    if (
                        cap.age >= c.provisional_min_age
                        and cap.eval_steps >= 10
                        and lcb_u > c.promote_lcb_thresh
                        and beats_ctx_baseline
                        and g_uv > 0.22
                        and cap.responsibility > 0.35
                    ):
                        cap.status = "ESTABLISHED"
                        self.edge_gates[cap.src, cap.dst] = max(0.58, g_uv)
                        self.promotions += 1
                        surviving.append(cap)
                        continue

                    if cap.age >= c.provisional_max_age:
                        self.deaths += 1
                        self._cooldown[(cap.src, cap.dst, cap.lag)] = c.prune_cooldown
                        continue

                    surviving.append(cap)
                    continue

                if cap.status == "ESTABLISHED":
                    # Prune conditionally redundant proxy edges displaced by direct causes (Fix A)!
                    if cap.age > 28 and cap.redundancy_penalty_ema > 0.16 and (lcb_u < 0.02 or g_uv < 0.24):
                        self.deaths += 1
                        self.edge_gates[cap.src, cap.dst] = 0.0
                        # Extended cooldown prevents confounded proxy from re-spawning while direct cause holds
                        self._cooldown[(cap.src, cap.dst, cap.lag)] = c.prune_cooldown * 3
                        continue

                    # Disappearance -> DORMANT (target ceased responding while source remained active)
                    if (
                        cap.age > 35
                        and (cap.inactive_agree_streak >= 14 or cap.responsibility < 0.18)
                        and g_uv < 0.22
                    ):
                        cap.status = "DORMANT"
                        cap.dormant_steps = 0
                        cap.inactive_agree_streak = 0
                        cap.probe_positive_streak = 0
                        self.dormancies += 1
                        surviving.append(cap)
                        continue

                    if cap.eval_steps >= 22 and ucb_u < -0.02:
                        self.deaths += 1
                        self._cooldown[(cap.src, cap.dst, cap.lag)] = c.prune_cooldown
                        continue

                    surviving.append(cap)
                    continue

                if cap.status == "SLEEPING":
                    # High-stability sleeping archive persists across entire multi-regime horizon!
                    surviving.append(cap)
                    continue

                if cap.status == "DORMANT":
                    # Returning disappeared edge wakeup (guarded against waking redundant confounded proxies!)
                    is_redundant_proxy = False
                    for (u_anc, w_mid), tau1 in est_lag_lookup.items():
                        if w_mid == cap.src and (u_anc, cap.dst) in est_lag_lookup:
                            if est_lag_lookup[(u_anc, cap.dst)] == tau1 + cap.lag:
                                is_redundant_proxy = True
                                break

                    active_sibs = [
                        sib for sib in self.pool
                        if sib.id != cap.id and sib.src == cap.src and sib.dst == cap.dst and sib.status == "ESTABLISHED"
                    ]
                    sib_best_util = max((sib.probe_util_mean for sib in active_sibs), default=-1.0)
                    if (
                        not is_redundant_proxy
                        and cap.probe_positive_streak >= 5
                        and cap.probe_util_mean > 0.18
                        and (not active_sibs or cap.probe_util_mean > sib_best_util + 0.14)
                    ):
                        for sib in active_sibs:
                            sib.status = "DORMANT"
                            sib.dormant_steps = 0
                            sib.probe_positive_streak = 0
                        cap.status = "ESTABLISHED"
                        cap.dormant_steps = 0
                        cap.inactive_agree_streak = 0
                        cap.util_mean = max(0.12, cap.probe_util_mean)
                        cap.log_evidence = 0.40
                        cap.responsibility = 0.88
                        self.edge_gates[cap.src, cap.dst] = max(0.68, g_uv)
                        self.recoveries += 1
                        surviving.append(cap)
                        continue

                    if cap.dormant_steps >= c.max_dormant_steps:
                        self.deaths += 1
                        continue

                    surviving.append(cap)

            self.pool = surviving
            for u in range(n):
                for v in range(n):
                    if not any(cap.src == u and cap.dst == v and cap.status == "ESTABLISHED" for cap in self.pool):
                        if not any(cap.src == u and cap.dst == v and cap.status == "PROVISIONAL" for cap in self.pool):
                            self.edge_gates[u, v] *= 0.70

        self._s_hist.append(s_curr.clone())
        self._ds_hist.append(delta_s_actual.clone())
        max_buf = max(c.batch_window + 3, c.max_lag + 4)
        while len(self._bound_raw_hist) > max_buf:
            self._bound_raw_hist.pop(0)
            self._bound_cent_hist.pop(0)
            self._ctx_hist.pop(0)
            self._dctx_hist.pop(0)
            self._base_plus_rel_hist.pop(0)
        while len(self._s_hist) > c.max_lag + 4:
            self._s_hist.pop(0)
            self._ds_hist.pop(0)

        return {
            "fast_loss": fast_loss_val,
            "active_established": float(sum(1 for z in self.pool if z.status == "ESTABLISHED")),
            "active_provisional": float(sum(1 for z in self.pool if z.status == "PROVISIONAL")),
            "dormant_capsules": float(
                sum(1 for z in self.pool if z.status == "DORMANT") + len(self.regime_archive)
            ),
        }

    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.cfg.num_entities
        adj = torch.zeros(n, n, dtype=torch.float32)
        lags = torch.zeros(n, n, dtype=torch.long)
        for cap in self.pool:
            if cap.status != "ESTABLISHED":
                continue
            score = float(self.edge_gates[cap.src, cap.dst].item()) * cap.responsibility
            if score > adj[cap.src, cap.dst].item():
                adj[cap.src, cap.dst] = score
                lags[cap.src, cap.dst] = cap.lag
        return adj, lags

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self._last_row_to_slot.clone()

    def get_latent_states(self) -> torch.Tensor:
        return self._s_hist[-1].clone()

    def parameter_count(self) -> int:
        nn_params = (
            sum(p.numel() for p in self.entities.parameters())
            + sum(p.numel() for p in self.state_cap.parameters())
            + self.ctx_baseline.W.numel()
        )
        # Active communicating relational capsules (SLEEPING archives have zero active plasticity/communication cost)
        rel_params = sum(
            cap.W_pred.numel() + (0 if self.cfg.disable_hebbian else cap.W_assoc.numel())
            for cap in self.pool
            if cap.status != "SLEEPING"
        )
        return int(nn_params + rel_params)

    def snapshot_dict(self) -> Dict[str, object]:
        caps_info = []
        for cap in self.pool:
            mean_u, lcb_u, ucb_u = cap.utility_lcb_ucb()
            caps_info.append(
                {
                    "id": cap.id,
                    "src_slot": cap.src,
                    "dst_slot": cap.dst,
                    "lag": cap.lag,
                    "status": cap.status,
                    "frozen_archive": cap.frozen_archive,
                    "age": cap.age,
                    "dormant_steps": cap.dormant_steps,
                    "gate": round(float(self.edge_gates[cap.src, cap.dst].item()), 4),
                    "responsibility": round(cap.responsibility, 4),
                    "stability": round(cap.stability, 4),
                    "util_adj_mean": round(mean_u, 4),
                    "redundancy_pen": round(cap.redundancy_penalty_ema, 4),
                    "util_lcb95": round(lcb_u, 4),
                    "util_ucb95": round(ucb_u, 4),
                    "w_pred_norm": round(float(torch.norm(cap.W_pred).item()), 4),
                    "w_assoc_norm": round(float(torch.norm(cap.W_assoc).item()), 4),
                }
            )
        return {
            "step": self.step_count,
            "active_parameter_count": self.parameter_count(),
            "births": self.births,
            "promotions": self.promotions,
            "deaths": self.deaths,
            "dormancies": self.dormancies,
            "recoveries": self.recoveries,
            "num_capsules_in_pool": len(self.pool),
            "num_sleeping_archives": len(self.regime_archive),
            "sleeping_archives": [
                {
                    "id": cap.id,
                    "src_slot": cap.src,
                    "dst_slot": cap.dst,
                    "lag": cap.lag,
                    "dormant_steps": cap.dormant_steps,
                    "stability": round(cap.stability, 4),
                    "responsibility": round(cap.responsibility, 4),
                }
                for cap in self.regime_archive.values()
            ],
            "capsules": caps_info,
        }
