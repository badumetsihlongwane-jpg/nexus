"""NEXUS V0.2 — Phase 4 Comparable-Budget Baseline Architectures (Vectorized).

Implements four baselines with identical observation access (`observe_initial`,
`predict_next` strictly before `world.step()`, and `update(obs_t)`) and matched
parameter (~12k-14.2k scalars) & single-step compute budgets:

  A. FixedMLPBaseline        — Monolithic multi-lag MLP trained online with sliding-window Adam.
  B. StandardCapsuleBaseline — Vectorized entity capsules + Sabour squash & softmax dynamic routing + Adam.
  C. HebbianOnlyBaseline     — Gradient-free Oja feature learning + 3-factor eligibility traces.
  D. CapsuleHebbianBaseline  — Fixed-graph capsules + routing + 3-factor Hebbian plasticity
                               (no lifecycle, no multi-hypothesis regime bank, no medium state clock).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus.organism import solve_linear_assignment


def squash(tensor: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Standard capsule squash activation (Sabour et al., 2017)."""
    sq_norm = torch.sum(tensor * tensor, dim=dim, keepdim=True)
    scale = sq_norm / (1.0 + sq_norm)
    return scale * tensor / torch.sqrt(sq_norm + eps)


# =====================================================================
# A. FIXED MLP BASELINE
# =====================================================================
class FixedMLPBaseline(nn.Module):
    """Monolithic fixed-topology multi-lag MLP trained online via sliding-window Adam."""

    def __init__(self, num_entities: int = 6, obs_dim: int = 8, lr: float = 0.0040, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.num_entities = num_entities
        self.obs_dim = obs_dim
        self.flat_dim = num_entities * obs_dim  # 48

        # Input: [x(t-1), dx(t-1), dx(t-2)] -> 144 dims; 13,594 params total
        in_dim = self.flat_dim * 3
        self.fc1 = nn.Linear(in_dim, 58)
        self.fc2 = nn.Linear(58, 48)
        self.fc3 = nn.Linear(48, self.flat_dim)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

        self._obs_hist: List[torch.Tensor] = []
        self._feat_buf: List[torch.Tensor] = []
        self._targ_buf: List[torch.Tensor] = []
        self._last_hidden: torch.Tensor = torch.zeros(num_entities, obs_dim)
        self.step_count: int = 0

    def reset(self) -> None:
        self._obs_hist.clear()
        self._feat_buf.clear()
        self._targ_buf.clear()
        self._last_hidden = torch.zeros(self.num_entities, self.obs_dim)
        self.step_count = 0

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        self.reset()
        x0 = obs_0.detach().clone()
        for _ in range(4):
            self._obs_hist.append(x0.clone())

    def _build_input(self) -> torch.Tensor:
        x1 = self._obs_hist[-1]
        dx1 = self._obs_hist[-1] - self._obs_hist[-2]
        dx2 = self._obs_hist[-2] - self._obs_hist[-3]
        return torch.cat([x1, dx1, dx2], dim=-1).reshape(-1)  # [144]

    def _forward_delta(self, inp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.fc1(inp))
        h2 = torch.tanh(self.fc2(h1))
        out = self.fc3(h2)
        return out, h2

    def predict_next(self) -> torch.Tensor:
        with torch.no_grad():
            inp = self._build_input()
            delta_flat, h2 = self._forward_delta(inp)
            self._last_hidden = h2.reshape(self.num_entities, self.obs_dim).detach().clone()
            return (self._obs_hist[-1] + delta_flat.reshape(self.num_entities, self.obs_dim)).clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        self.step_count += 1
        x_curr = obs_t.detach().clone()
        inp = self._build_input()
        dx_true = (x_curr - self._obs_hist[-1]).reshape(-1)
        pred_delta, h2 = self._forward_delta(inp)
        loss = F.mse_loss(pred_delta, dx_true)

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.5)
        self.opt.step()

        self._last_hidden = h2.reshape(self.num_entities, self.obs_dim).detach().clone()
        self._obs_hist.append(x_curr)
        if len(self._obs_hist) > 5:
            self._obs_hist.pop(0)
        return {"loss": float(loss.detach().item())}

    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            w_eff = self.fc3.weight @ self.fc2.weight @ self.fc1.weight  # [48, 144]
            n, d = self.num_entities, self.obs_dim
            in_per_ent = d * 3
            raw = torch.zeros(n, n)
            lags = torch.ones(n, n, dtype=torch.long)
            for u in range(n):
                for v in range(n):
                    if u == v:
                        continue
                    block = w_eff[v * d : (v + 1) * d, u * in_per_ent : (u + 1) * in_per_ent]
                    b_l1 = torch.norm(block[:, : 2 * d]).item()
                    b_l2 = torch.norm(block[:, 2 * d :]).item() * math.sqrt(2.0)
                    raw[u, v] = float(torch.norm(block).item())
                    lags[u, v] = 2 if b_l2 > b_l1 else 1
            off_vals = raw[raw > 0]
            if off_vals.numel() > 0:
                med = float(off_vals.median().item()) + 1e-6
                scores = torch.clamp((raw / (med * 2.1)) - 0.35, 0.0, 1.0)
            else:
                scores = raw
            return scores, lags

    def get_last_row_to_slot(self) -> torch.Tensor:
        return torch.arange(self.num_entities, dtype=torch.long)

    def get_latent_states(self) -> torch.Tensor:
        return self._last_hidden.clone()

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def snapshot_dict(self) -> Dict[str, object]:
        return {"step": self.step_count, "parameter_count": self.parameter_count()}


# =====================================================================
# B. STANDARD CAPSULE NETWORK BASELINE (VECTORIZED)
# =====================================================================
class StandardCapsuleBaseline(nn.Module):
    """Vectorized fixed all-to-all capsule network with squash nonlinearity and softmax dynamic routing."""

    def __init__(
        self,
        num_entities: int = 6,
        obs_dim: int = 8,
        latent_dim: int = 8,
        hidden_dim: int = 16,
        routing_iters: int = 3,
        lr: float = 0.0045,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.n = num_entities
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.routing_iters = routing_iters

        # Vectorized per-entity encoder, self-dynamics, and decoder tensors (~5,856 params)
        self.enc_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, obs_dim) * (1.0 / math.sqrt(obs_dim)))
        self.enc_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.enc_w2 = nn.Parameter(torch.randn(num_entities, latent_dim, hidden_dim) * 0.25)
        self.enc_b2 = nn.Parameter(torch.zeros(num_entities, latent_dim))

        self.sd_w = nn.Parameter(torch.zeros(num_entities, latent_dim, latent_dim))
        self.dec_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, latent_dim) * 0.35)
        self.dec_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.dec_w2 = nn.Parameter(torch.randn(num_entities, obs_dim, hidden_dim) * 0.25)
        self.dec_b2 = nn.Parameter(torch.zeros(num_entities, obs_dim))

        # All-to-all pairwise transformation W[src, dst, D, 3D] (6*6*8*24 = 6,912 params; total = 12,768)
        self.rel_W = nn.Parameter(torch.randn(num_entities, num_entities, latent_dim, latent_dim * 3) * 0.05)
        mask = 1.0 - torch.eye(num_entities)
        self.register_buffer("off_mask", mask)

        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

        self._slot_prototypes: Optional[torch.Tensor] = None
        self._last_row_to_slot: torch.Tensor = torch.arange(num_entities, dtype=torch.long)
        self._last_pred_slot_obs: Optional[torch.Tensor] = None
        self._raw_hist: List[torch.Tensor] = []
        self._cent_hist: List[torch.Tensor] = []
        self._v_hist: List[torch.Tensor] = []
        self._coupling = torch.zeros(num_entities, num_entities)
        self.step_count: int = 0

    def reset(self) -> None:
        self._slot_prototypes = None
        self._last_row_to_slot = torch.arange(self.n, dtype=torch.long)
        self._last_pred_slot_obs = None
        self._raw_hist.clear()
        self._cent_hist.clear()
        self._v_hist.clear()
        self._coupling.zero_()
        self.step_count = 0

    def _encode(self, x_cent: torch.Tensor) -> torch.Tensor:
        if x_cent.dim() == 2:
            h = F.silu(torch.einsum("nho,no->nh", self.enc_w1, x_cent) + self.enc_b1)
            raw = torch.einsum("ndh,nh->nd", self.enc_w2, h) + self.enc_b2
            return squash(raw, dim=-1)
        h = F.silu(torch.einsum("nho,bno->bnh", self.enc_w1, x_cent) + self.enc_b1.unsqueeze(0))
        raw = torch.einsum("ndh,bnh->bnd", self.enc_w2, h) + self.enc_b2.unsqueeze(0)
        return squash(raw, dim=-1)

    def _decode_dx(self, ds: torch.Tensor) -> torch.Tensor:
        if ds.dim() == 2:
            h = F.silu(torch.einsum("nhd,nd->nh", self.dec_w1, ds) + self.dec_b1)
            return torch.einsum("noh,nh->no", self.dec_w2, h) + self.dec_b2
        h = F.silu(torch.einsum("nhd,bnd->bnh", self.dec_w1, ds) + self.dec_b1.unsqueeze(0))
        return torch.einsum("noh,bnh->bno", self.dec_w2, h) + self.dec_b2.unsqueeze(0)

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        self.reset()
        x0 = obs_0.detach().clone()
        self._slot_prototypes = x0.clone()
        xc0 = torch.zeros_like(x0)
        with torch.no_grad():
            v0 = self._encode(xc0)
        for _ in range(4):
            self._raw_hist.append(x0.clone())
            self._cent_hist.append(xc0.clone())
            self._v_hist.append(v0.clone())

    def _bind(self, obs_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._slot_prototypes is None:
            return obs_t.clone(), torch.zeros_like(obs_t)
        diff_p = obs_t.unsqueeze(1) - self._slot_prototypes.unsqueeze(0)
        cost = 0.65 * torch.sum(diff_p * diff_p, dim=-1)
        if self._last_pred_slot_obs is not None:
            diff_y = obs_t.unsqueeze(1) - self._last_pred_slot_obs.detach().unsqueeze(0)
            cost = cost + 0.35 * torch.sum(diff_y * diff_y, dim=-1)
        row_to_slot = solve_linear_assignment(cost)
        slot_to_row = torch.argsort(row_to_slot)
        bound = obs_t[slot_to_row].clone()
        self._slot_prototypes = 0.95 * self._slot_prototypes + 0.05 * bound
        self._last_row_to_slot = row_to_slot
        return bound, bound - self._slot_prototypes

    def _route_step(self, v_l1: torch.Tensor, v_l2: torch.Tensor, v_l3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized Sabour softmax dynamic routing across all (src, dst) simultaneously."""
        u_feats = torch.cat([v_l1, v_l1 - v_l2, v_l2 - v_l3], dim=-1)  # [N, 3D] or [B, N, 3D]
        single = u_feats.dim() == 2
        if single:
            u_feats = u_feats.unsqueeze(0)
            v_l1_b = v_l1.unsqueeze(0)
        else:
            v_l1_b = v_l1

        bsz = u_feats.shape[0]
        # votes[b, src, dst, d]
        votes = torch.einsum("uvdf,buf->buvd", self.rel_W, u_feats)
        votes = votes * self.off_mask.view(1, self.n, self.n, 1)

        b_logits = votes.new_zeros(bsz, self.n, self.n)
        # Mask diagonal logits to -1e9 so softmax is strictly over src != dst
        diag_mask = torch.eye(self.n, device=votes.device, dtype=torch.bool).unsqueeze(0)
        c_weights = votes.new_zeros(bsz, self.n, self.n)
        v_routed = votes.new_zeros(bsz, self.n, self.latent_dim)

        for r in range(self.routing_iters):
            masked_logits = b_logits.masked_fill(diag_mask, -1e9)
            c_weights = F.softmax(masked_logits, dim=1)  # Softmax across parents src into each dst!
            s_sum = torch.einsum("buv,buvd->bvd", c_weights, votes)
            v_routed = squash(s_sum, dim=-1)
            if r + 1 < self.routing_iters:
                b_logits = b_logits + torch.einsum("buvd,bvd->buv", votes, v_routed)

        ds_self = torch.einsum("nde,bne->bnd", self.sd_w, v_l1_b)
        dx_pred = self._decode_dx(ds_self + v_routed)

        vote_mag = torch.tanh(torch.norm(votes[-1], dim=-1))  # [N, N]
        coup = (c_weights[-1] * vote_mag * self.off_mask).detach()
        if single:
            return dx_pred[0], coup
        return dx_pred, coup

    def predict_next(self) -> torch.Tensor:
        with torch.no_grad():
            dx_pred, _ = self._route_step(self._v_hist[-1], self._v_hist[-2], self._v_hist[-3])
            pred_slot = self._raw_hist[-1] + dx_pred
            self._last_pred_slot_obs = pred_slot.clone()
            return pred_slot[self._last_row_to_slot].clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        self.step_count += 1
        x_raw, x_cent = self._bind(obs_t.detach())
        self._raw_hist.append(x_raw.clone())
        self._cent_hist.append(x_cent.clone())

        loss_val = 0.0
        win = min(8, len(self._cent_hist) - 3)
        if win >= 2 and (self.step_count % 2 == 0 or self.step_count <= 20):
            c_seq = torch.stack(self._cent_hist[-(win + 3) :], dim=0)  # [W+3, N, O]
            r_seq = torch.stack(self._raw_hist[-(win + 1) :], dim=0)   # [W+1, N, O]
            dx_true = r_seq[1:] - r_seq[:-1]                           # [W, N, O]

            v_seq = self._encode(c_seq)  # [W+3, N, D]
            v_l1 = v_seq[2:-1]
            v_l2 = v_seq[1:-2]
            v_l3 = v_seq[:-3]
            dx_hat, coup = self._route_step(v_l1, v_l2, v_l3)
            loss = F.mse_loss(dx_hat, dx_true)

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.5)
            self.opt.step()
            self._coupling = 0.85 * self._coupling + 0.15 * coup
            loss_val = float(loss.detach().item())

        with torch.no_grad():
            v_curr = self._encode(x_cent).detach()
        self._v_hist.append(v_curr)

        while len(self._raw_hist) > 14:
            self._raw_hist.pop(0)
            self._cent_hist.pop(0)
        while len(self._v_hist) > 6:
            self._v_hist.pop(0)
        return {"loss": loss_val}

    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lags = torch.ones(self.n, self.n, dtype=torch.long)
        scores = torch.clamp(self._coupling * 1.45, 0.0, 1.0)
        return scores.clone(), lags

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self._last_row_to_slot.clone()

    def get_latent_states(self) -> torch.Tensor:
        return self._v_hist[-1].clone()

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def snapshot_dict(self) -> Dict[str, object]:
        return {"step": self.step_count, "parameter_count": self.parameter_count()}


# =====================================================================
# C. HEBBIAN-ONLY NETWORK BASELINE
# =====================================================================
class HebbianOnlyBaseline:
    """Gradient-free local Oja representation + 3-factor modulated Hebbian associative network."""

    def __init__(
        self,
        num_entities: int = 6,
        obs_dim: int = 8,
        latent_dim: int = 8,
        max_lag: int = 3,
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        self.num_entities = num_entities
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.max_lag = max_lag

        self.W_enc = torch.zeros(num_entities, latent_dim, obs_dim)
        for k in range(num_entities):
            q, _ = torch.linalg.qr(torch.randn(obs_dim, obs_dim))
            self.W_enc[k] = q[:latent_dim]

        # 6 * 6 * 3 * 8 * 16 = 13,824 + 384 = 14,208 total parameters
        self.W_syn = torch.zeros(num_entities, num_entities, max_lag, obs_dim, latent_dim * 2)
        self.elig = torch.zeros_like(self.W_syn)
        self.err_ema = torch.full((num_entities,), 0.25)
        self.mean_obs = torch.zeros(num_entities, obs_dim)

        self._obs_hist: List[torch.Tensor] = []
        self._s_hist: List[torch.Tensor] = []
        self._ds_hist: List[torch.Tensor] = []
        self.step_count: int = 0

    def reset(self) -> None:
        self.W_syn.zero_()
        self.elig.zero_()
        self.err_ema.fill_(0.25)
        self.mean_obs.zero_()
        self._obs_hist.clear()
        self._s_hist.clear()
        self._ds_hist.clear()
        self.step_count = 0

    def _encode(self, x_cent: torch.Tensor) -> torch.Tensor:
        return torch.tanh(torch.einsum("kdo,ko->kd", self.W_enc, x_cent))

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        self.reset()
        x0 = obs_0.detach().clone()
        self.mean_obs = x0.clone()
        s0 = self._encode(torch.zeros_like(x0))
        for _ in range(self.max_lag + 2):
            self._obs_hist.append(x0.clone())
            self._s_hist.append(s0.clone())
            self._ds_hist.append(torch.zeros_like(s0))

    def _predict_delta(self) -> torch.Tensor:
        dx_pred = torch.zeros(self.num_entities, self.obs_dim)
        for lag_idx in range(self.max_lag):
            lag = lag_idx + 1
            feat = torch.cat([self._s_hist[-lag], self._ds_hist[-lag]], dim=-1)
            dx_pred = dx_pred + torch.einsum("vsof,sf->vo", self.W_syn[:, :, lag_idx], feat)
        return dx_pred

    def predict_next(self) -> torch.Tensor:
        return (self._obs_hist[-1] + self._predict_delta()).clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        self.step_count += 1
        x_curr = obs_t.detach().clone()
        self.mean_obs = 0.95 * self.mean_obs + 0.05 * x_curr
        x_cent = x_curr - self.mean_obs

        x_prev = self._obs_hist[-1]
        dx_actual = x_curr - x_prev
        dx_pred = self._predict_delta()
        err = dx_actual - dx_pred

        s_curr = self._encode(x_cent)
        eta_oja = 0.006
        dW = torch.einsum("kd,ko->kdo", s_curr, x_cent) - (s_curr * s_curr).unsqueeze(-1) * self.W_enc
        self.W_enc = self.W_enc + eta_oja * dW

        s_curr = self._encode(x_cent)
        ds_curr = s_curr - self._s_hist[-1]

        for lag_idx in range(self.max_lag):
            lag = lag_idx + 1
            pre = torch.cat([self._s_hist[-lag], self._ds_hist[-lag]], dim=-1)
            pre_norm = pre / (torch.norm(pre, dim=-1, keepdim=True) + 1.0)
            coincidence = torch.einsum("vo,sf->vsof", err, pre_norm) + 0.12 * torch.einsum(
                "vo,sf->vsof", dx_actual, pre_norm
            )
            self.elig[:, :, lag_idx] = 0.80 * self.elig[:, :, lag_idx] + 0.20 * coincidence

        for dst in range(self.num_entities):
            err_mag = float(torch.sum(err[dst] * err[dst]).item())
            base_mag = float(torch.sum(dx_actual[dst] * dx_actual[dst]).item()) + 1e-4
            self.err_ema[dst] = 0.90 * float(self.err_ema[dst].item()) + 0.10 * err_mag
            improvement = (base_mag - err_mag) / base_mag
            mod = 0.55 + 0.45 * math.tanh(improvement)
            self.W_syn[dst] = 0.994 * self.W_syn[dst] + (0.055 * mod) * self.elig[dst]

        self._obs_hist.append(x_curr)
        self._s_hist.append(s_curr)
        self._ds_hist.append(ds_curr)
        if len(self._obs_hist) > self.max_lag + 3:
            self._obs_hist.pop(0)
            self._s_hist.pop(0)
            self._ds_hist.pop(0)
        return {"loss": float(torch.mean(err * err).item())}

    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.num_entities
        scores = torch.zeros(n, n)
        lags = torch.ones(n, n, dtype=torch.long)
        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                norms = [float(torch.norm(self.W_syn[v, u, l_idx]).item()) for l_idx in range(self.max_lag)]
                best_l = int(max(range(self.max_lag), key=lambda idx: norms[idx]))
                scores[u, v] = norms[best_l]
                lags[u, v] = best_l + 1
        off = scores[scores > 0]
        if off.numel() > 0:
            scale = float(off.mean().item()) * 1.65 + 1e-5
            scores = torch.clamp((scores / scale) - 0.32, 0.0, 1.0)
        return scores, lags

    def get_last_row_to_slot(self) -> torch.Tensor:
        return torch.arange(self.num_entities, dtype=torch.long)

    def get_latent_states(self) -> torch.Tensor:
        return self._s_hist[-1].clone()

    def parameter_count(self) -> int:
        return int(self.W_enc.numel() + self.W_syn.numel())

    def snapshot_dict(self) -> Dict[str, object]:
        return {"step": self.step_count, "parameter_count": self.parameter_count()}


# =====================================================================
# D. CAPSULE + HEBBIAN NETWORK BASELINE (VECTORIZED FIXED GRAPH)
# =====================================================================
class CapsuleHebbianBaseline(nn.Module):
    """Vectorized entity capsules + agreement routing + 3-factor Hebbian plasticity on a fixed graph.

    Lacks NEXUS's dynamic birth/promotion/dormancy/death lifecycle, multi-hypothesis regime bank,
    medium-clock StateCapsule context gating, and live-batch VICReg anti-collapse.
    """

    def __init__(
        self,
        num_entities: int = 6,
        obs_dim: int = 8,
        latent_dim: int = 8,
        hidden_dim: int = 14,
        lr: float = 0.0045,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.n = num_entities
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim

        skip_init = torch.zeros(num_entities, latent_dim, obs_dim)
        dec_init = torch.zeros(num_entities, obs_dim, latent_dim)
        for k in range(num_entities):
            q, _ = torch.linalg.qr(torch.randn(obs_dim, obs_dim))
            skip_init[k] = 0.55 * q[:latent_dim]
            dec_init[k] = 1.15 * q[:latent_dim].T

        self.enc_skip = nn.Parameter(skip_init)
        self.enc_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, obs_dim) * 0.35)
        self.enc_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.enc_w2 = nn.Parameter(torch.randn(num_entities, latent_dim, hidden_dim) * 0.12)
        self.enc_b2 = nn.Parameter(torch.zeros(num_entities, latent_dim))

        self.sd_w = nn.Parameter(torch.zeros(num_entities, latent_dim, latent_dim))
        self.dec_skip = nn.Parameter(dec_init)
        self.dec_w1 = nn.Parameter(torch.randn(num_entities, hidden_dim, latent_dim) * 0.25)
        self.dec_b1 = nn.Parameter(torch.zeros(num_entities, hidden_dim))
        self.dec_w2 = nn.Parameter(torch.randn(num_entities, obs_dim, hidden_dim) * 0.10)
        self.dec_b2 = nn.Parameter(torch.zeros(num_entities, obs_dim))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

        # Fixed all-to-all (30 edges) predictive + associative matrices (30 * 8 * 16 * 2 = 7,680 + ~4,400 = 12,080 params)
        self.feat_dim = latent_dim * 2
        self.W_pred = torch.randn(num_entities, num_entities, latent_dim, self.feat_dim) * 0.03
        self.W_assoc = torch.zeros(num_entities, num_entities, latent_dim, self.feat_dim)
        self.elig = torch.zeros_like(self.W_assoc)
        self.gates = torch.full((num_entities, num_entities), 0.25)
        for idx in range(num_entities):
            self.gates[idx, idx] = 0.0

        self._slot_prototypes: Optional[torch.Tensor] = None
        self._last_row_to_slot: torch.Tensor = torch.arange(num_entities, dtype=torch.long)
        self._last_pred_slot_obs: Optional[torch.Tensor] = None
        self._raw_hist: List[torch.Tensor] = []
        self._cent_hist: List[torch.Tensor] = []
        self._rel_hist: List[torch.Tensor] = []
        self._s_hist: List[torch.Tensor] = []
        self._ds_hist: List[torch.Tensor] = []
        self.step_count: int = 0

    def reset(self) -> None:
        self.W_pred = torch.randn_like(self.W_pred) * 0.03
        self.W_assoc.zero_()
        self.elig.zero_()
        self.gates.fill_(0.25)
        for idx in range(self.n):
            self.gates[idx, idx] = 0.0
        self._slot_prototypes = None
        self._last_row_to_slot = torch.arange(self.n, dtype=torch.long)
        self._last_pred_slot_obs = None
        self._raw_hist.clear()
        self._cent_hist.clear()
        self._rel_hist.clear()
        self._s_hist.clear()
        self._ds_hist.clear()
        self.step_count = 0

    def _encode(self, x_cent: torch.Tensor) -> torch.Tensor:
        if x_cent.dim() == 2:
            skip = torch.einsum("ndo,no->nd", self.enc_skip, x_cent)
            h = F.silu(torch.einsum("nho,no->nh", self.enc_w1, x_cent) + self.enc_b1)
            return 1.6 * torch.tanh((skip + torch.einsum("ndh,nh->nd", self.enc_w2, h) + self.enc_b2) / 1.6)
        skip = torch.einsum("ndo,bno->bnd", self.enc_skip, x_cent)
        h = F.silu(torch.einsum("nho,bno->bnh", self.enc_w1, x_cent) + self.enc_b1.unsqueeze(0))
        return 1.6 * torch.tanh((skip + torch.einsum("ndh,bnh->bnd", self.enc_w2, h) + self.enc_b2.unsqueeze(0)) / 1.6)

    def _decode_dx(self, ds: torch.Tensor) -> torch.Tensor:
        if ds.dim() == 2:
            skip = torch.einsum("nod,nd->no", self.dec_skip, ds)
            h = F.silu(torch.einsum("nhd,nd->nh", self.dec_w1, ds) + self.dec_b1)
            return skip + torch.einsum("noh,nh->no", self.dec_w2, h) + self.dec_b2
        skip = torch.einsum("nod,bnd->bno", self.dec_skip, ds)
        h = F.silu(torch.einsum("nhd,bnd->bnh", self.dec_w1, ds) + self.dec_b1.unsqueeze(0))
        return skip + torch.einsum("noh,bnh->bno", self.dec_w2, h) + self.dec_b2.unsqueeze(0)

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        self.reset()
        x0 = obs_0.detach().clone()
        self._slot_prototypes = x0.clone()
        xc0 = torch.zeros_like(x0)
        with torch.no_grad():
            s0 = self._encode(xc0)
        for _ in range(4):
            self._raw_hist.append(x0.clone())
            self._cent_hist.append(xc0.clone())
            self._rel_hist.append(torch.zeros_like(s0))
            self._s_hist.append(s0.clone())
            self._ds_hist.append(torch.zeros_like(s0))

    def _bind(self, obs_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._slot_prototypes is None:
            return obs_t.clone(), torch.zeros_like(obs_t)
        diff_p = obs_t.unsqueeze(1) - self._slot_prototypes.unsqueeze(0)
        cost = 0.65 * torch.sum(diff_p * diff_p, dim=-1)
        if self._last_pred_slot_obs is not None:
            diff_y = obs_t.unsqueeze(1) - self._last_pred_slot_obs.detach().unsqueeze(0)
            cost = cost + 0.35 * torch.sum(diff_y * diff_y, dim=-1)
        row_to_slot = solve_linear_assignment(cost)
        slot_to_row = torch.argsort(row_to_slot)
        bound = obs_t[slot_to_row].clone()
        self._slot_prototypes = 0.95 * self._slot_prototypes + 0.05 * bound
        self._last_row_to_slot = row_to_slot
        return bound, bound - self._slot_prototypes

    def _compute_rel_delta(self) -> torch.Tensor:
        u_feat = torch.cat([self._s_hist[-1], self._ds_hist[-1]], dim=-1)  # [N, 2D]
        W_eff = self.W_pred + 0.45 * self.W_assoc
        votes = torch.einsum("uvdf,uf->uvd", W_eff, u_feat)
        return torch.einsum("uv,uvd->vd", self.gates, votes)

    def predict_next(self) -> torch.Tensor:
        with torch.no_grad():
            s_prev = self._s_hist[-1]
            ds_self = torch.einsum("nde,ne->nd", self.sd_w, s_prev)
            ds_rel = self._compute_rel_delta()
            pred_slot = self._raw_hist[-1] + self._decode_dx(ds_self + ds_rel)
            self._last_pred_slot_obs = pred_slot.clone()
            return pred_slot[self._last_row_to_slot].clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        self.step_count += 1
        n = self.n
        x_raw, x_cent = self._bind(obs_t.detach())
        with torch.no_grad():
            rel_d = self._compute_rel_delta().detach()

        self._raw_hist.append(x_raw.clone())
        self._cent_hist.append(x_cent.clone())
        self._rel_hist.append(rel_d.clone())

        loss_val = 0.0
        win = min(10, len(self._cent_hist) - 1)
        if win >= 4 and (self.step_count % 2 == 0 or self.step_count <= 20):
            c_seq = torch.stack(self._cent_hist[-(win + 1) :], dim=0)
            r_seq = torch.stack(self._raw_hist[-(win + 1) :], dim=0)
            rel_b = torch.stack(self._rel_hist[-win:], dim=0)
            dx_true = r_seq[1:] - r_seq[:-1]

            s_seq = self._encode(c_seq)
            ds_self_b = torch.einsum("nde,bne->bnd", self.sd_w, s_seq[:-1])
            dx_hat = self._decode_dx(ds_self_b + rel_b)
            loss = F.mse_loss(dx_hat, dx_true) + 0.25 * F.mse_loss(self._decode_dx(s_seq[1:]), c_seq[1:])

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.5)
            self.opt.step()
            loss_val = float(loss.detach().item())

        with torch.no_grad():
            s_curr = self._encode(x_cent).detach()
            s_prev = self._encode(self._cent_hist[-2]).detach()
            ds_actual = s_curr - s_prev
            ds_self_now = torch.einsum("nde,ne->nd", self.sd_w, s_prev)
            res_all = ds_actual - ds_self_now

            u_feat = torch.cat([s_prev, self._ds_hist[-1]], dim=-1)  # [N, 2D]
            W_eff = self.W_pred + 0.45 * self.W_assoc
            votes = torch.einsum("uvdf,uf->uvd", W_eff, u_feat)      # [src, dst, D]

            for dst in range(n):
                res_v = res_all[dst]
                g_loc = {src: float(self.gates[src, dst].item()) for src in range(n) if src != dst}
                for _ in range(2):
                    for src in g_loc:
                        other = sum(g_loc[s2] * votes[s2, dst] for s2 in g_loc if s2 != src)
                        loo = res_v - other
                        vp = votes[src, dst]
                        en = float(torch.sum(vp * vp).item())
                        if en > 0.01:
                            g_loc[src] = max(0.0, min(1.0, float(torch.sum(loo * vp).item()) / (en + 0.015)))

                for src in g_loc:
                    vp = votes[src, dst]
                    if float(torch.sum(vp * vp).item()) > 0.01:
                        self.gates[src, dst] = 0.84 * self.gates[src, dst] + 0.16 * g_loc[src]
                    other = sum(float(self.gates[s2, dst].item()) * votes[s2, dst] for s2 in g_loc if s2 != src)
                    loo = res_v - other
                    err_vec = loo - vp

                    base_sq = float(torch.sum(loo * loo).item())
                    err_sq = float(torch.sum(err_vec * err_vec).item())
                    util = max(-1.0, min(1.0, (base_sq - err_sq) / (base_sq + 1e-3)))

                    u_src = u_feat[src]
                    unorm_sq = float(torch.sum(u_src * u_src).item()) + 0.75
                    gw = max(0.10, float(self.gates[src, dst].item()))

                    self.W_pred[src, dst] = 0.9995 * self.W_pred[src, dst] + (0.09 * gw / unorm_sq) * torch.outer(
                        err_vec, u_src
                    )
                    u_unit = u_src / math.sqrt(unorm_sq)
                    coinc = torch.outer(loo, u_unit) - self.W_assoc[src, dst] * (u_unit * u_unit).unsqueeze(0)
                    self.elig[src, dst] = 0.82 * self.elig[src, dst] + 0.18 * coinc
                    self.W_assoc[src, dst] = 0.985 * self.W_assoc[src, dst] + (0.045 * gw * util) * self.elig[src, dst]

        self._s_hist.append(s_curr.clone())
        self._ds_hist.append(ds_actual.clone())
        while len(self._raw_hist) > 14:
            self._raw_hist.pop(0)
            self._cent_hist.pop(0)
            self._rel_hist.pop(0)
        while len(self._s_hist) > 6:
            self._s_hist.pop(0)
            self._ds_hist.pop(0)
        return {"loss": loss_val}

    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lags = torch.ones(self.n, self.n, dtype=torch.long)
        return self.gates.clone(), lags

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self._last_row_to_slot.clone()

    def get_latent_states(self) -> torch.Tensor:
        return self._s_hist[-1].clone()

    def parameter_count(self) -> int:
        nn_p = sum(p.numel() for p in self.parameters())
        # Count off-diagonal active relational matrices (30 * 8 * 16 * 2 = 7,680)
        rel_p = 30 * self.latent_dim * self.feat_dim * 2
        return int(nn_p + rel_p)

    def snapshot_dict(self) -> Dict[str, object]:
        return {"step": self.step_count, "parameter_count": self.parameter_count()}
