"""NEXUS World V6 — Observationally Equivalent Causal Worlds & Active Intervention Benchmark.

Keeps the exact 6-entity, 8-dimensional orthogonally-entangled observation space of World V2
(preserving identity binding without entity birth/death) while constructing mathematically
OBSERVATIONALLY EQUIVALENT causal structures over the ambiguous triad (A, B, C):

  - 'chain'   (World A): A --(lag 1)--> B --(lag 1)--> C        (mediated influence)
  - 'fork'    (World B): A --(lag 1)--> B,  A --(lag 2)--> C    (common cause)
  - 'unknown' (World U): A --(lag 1)--> B,  C driven by -0.8*T_BC*B(t-1) + 1.8*(T_BC@T_AB)*A(t-2)
                         (antagonistic triangle outside {chain, fork} hypothesis set!)

Mathematical Guarantee of Observational Equivalence:
  In latent dynamics, B_t = Q_AB @ A_{t-1} with orthogonal Q_AB in O(4) and zero latent
  process noise on B (sensor noise sigma_obs is added equally to all entities in observation
  space, preserving exact SNR under orthogonal Q_AB!). Under observational trajectories
  (no interventions on B), B_{t-1} == Q_AB @ A_{t-2} identically, so:
      Chain:   T_BC @ B_{t-1}                                     = (T_BC @ Q_AB) @ A_{t-2}
      Fork:    (T_BC @ Q_AB) @ A_{t-2}                            = (T_BC @ Q_AB) @ A_{t-2}
      Unknown: -0.8 * T_BC @ B_{t-1} + 1.8 * (T_BC @ Q_AB) @ A_{t-2} = (T_BC @ Q_AB) @ A_{t-2}
  Consequently, for identical RNG seed, ALL THREE worlds produce bit-for-bit IDENTICAL
  observational trajectories X_{0:T} (KL(P_A || P_B) = 0.0 identically), and are ONLY
  distinguishable via active do(B = v) interventions!

Also includes a 3-entity background sub-world (D --(lag 1)--> E, plus independent distractor F)
so the learner must select which entity out of all 6 to intervene on while respecting
per-entity intervention costs and risk penalties.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch

from nexus.world_v2 import _mild_rotation, _random_orthogonal


WorldV6Mode = Literal["chain", "fork", "unknown"]


@dataclass(frozen=True)
class WorldV6Config:
    """Configuration for NEXUS World V6."""

    world_mode: WorldV6Mode = "chain"
    num_entities: int = 6
    dyn_dim: int = 4
    sig_dim: int = 4
    obs_stage_steps: int = 240
    exp_stage_steps: int = 120
    shuffle_prob: float = 0.10
    obs_noise_std: float = 0.040
    dyn_noise_std: float = 0.045
    sig_noise_std: float = 0.045
    sig_scale: float = 1.15
    # Intervention cost & safety parameters
    base_intervention_cost: float = 0.08
    amplitude_cost_weight: float = 0.03
    risk_threshold_norm: float = 2.6

    @property
    def obs_dim(self) -> int:
        return self.dyn_dim + self.sig_dim


@dataclass(frozen=True)
class OracleV6Snapshot:
    """Evaluation-only ground-truth snapshot for World V6. NEVER exposed to models."""

    step: int
    world_mode: WorldV6Mode
    active_adj: torch.Tensor            # [6, 6] binary true active causal graph (canonical entities)
    active_lags: torch.Tensor           # [6, 6] long true causal lags
    obs_perm: torch.Tensor              # [6] row m -> canonical entity obs_perm[m]
    prev_obs_perm: torch.Tensor         # [6] prev row m -> canonical entity prev_obs_perm[m]
    true_entity_obs: torch.Tensor       # [6, obs_dim]
    prev_entity_obs: torch.Tensor       # [6, obs_dim]
    aligned_target_obs: torch.Tensor    # [6, obs_dim] true next obs for entities in prev rows
    entity_roles: Dict[int, str]        # canonical entity id -> semantic role label
    triad_entities: Tuple[int, int, int]  # canonical (e_A, e_B, e_C)
    intervened_entities: List[int]


class NEXUSWorldV6:
    """Six-entity causal world with exact observational equivalence across Chain, Fork, and Unknown modes.

    Semantic Roles (randomly assigned to canonical IDs 0..5 per seed):
      - A_Driver:      Root autonomous driver of the ambiguous triad.
      - B_Mediator:    Driven by A at lag 1 via orthogonal Q_AB (zero latent process noise so
                       observational trajectories of Chain, Fork, and Unknown are bit-identical!).
      - C_Target:      Target whose structural mechanism depends on `world_mode`:
                         * 'chain':   0.55*C_{t-1} + T_BC @ B_{t-1} + eps_C
                         * 'fork':    0.55*C_{t-1} + (T_BC @ Q_AB) @ A_{t-2} + eps_C
                         * 'unknown': 0.55*C_{t-1} - 0.85*T_BC @ B_{t-1} + 1.85*(T_BC @ Q_AB) @ A_{t-2} + eps_C
      - D_BgDriver:    Independent background driver (lag 1 -> E_BgChild).
      - E_BgChild:     Background child driven by D_BgDriver at lag 1.
      - F_Distractor:  Completely independent noisy distractor.
    """

    ROLE_LABELS = (
        "A_Driver",
        "B_Mediator",
        "C_Target",
        "D_BgDriver",
        "E_BgChild",
        "F_Distractor",
    )

    def __init__(self, seed: int = 601, config: Optional[WorldV6Config] = None):
        self.seed = int(seed)
        self.config = config if config is not None else WorldV6Config()
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        o_dim = self.config.obs_dim

        # Random role assignment per world seed (identical across modes for the same seed!)
        self._role_to_entity: torch.Tensor = torch.randperm(6, generator=self.rng)
        self._entity_to_role: torch.Tensor = torch.argsort(self._role_to_entity)
        self._Q_obs: torch.Tensor = _random_orthogonal(o_dim, self.rng)

        # Separated entity signatures rotated into R^4
        base_proto = torch.zeros(6, s_dim)
        axes = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)]
        for idx, (ax, sign) in enumerate(axes):
            base_proto[idx, ax % s_dim] = sign
            if s_dim >= 4:
                base_proto[idx, 3] = 0.35 * (1.0 if idx % 2 == 0 else -1.0)
        base_proto = base_proto / torch.norm(base_proto, dim=1, keepdim=True)
        q_sig = _random_orthogonal(s_dim, self.rng)
        self._prototypes = (base_proto @ q_sig.T) * self.config.sig_scale

        # Dynamical operators (drawn identically regardless of world_mode!)
        self._rot_A = _mild_rotation(d, 0.30, self.rng)
        self._rot_D = _mild_rotation(d, -0.38, self.rng)
        self._rot_F = _mild_rotation(d, 0.50, self.rng)

        # Orthogonal Q_AB preserves exact Euclidean norm & observation-noise SNR between A and B!
        self._Q_AB = _random_orthogonal(d, self.rng)
        self._T_BC = 0.92 * _random_orthogonal(d, self.rng)
        self._T_AC_equiv = self._T_BC @ self._Q_AB  # Exact observational equivalent operator!
        self._T_DE = 0.88 * _random_orthogonal(d, self.rng)

        # Per-entity intervention cost multipliers (in canonical coordinates; observable to agent via row query)
        self._entity_cost_mult = torch.ones(6)

        self.t: int = 0
        self._z_hist: List[torch.Tensor] = []
        self._sig_state: torch.Tensor = torch.zeros(6, s_dim)
        self._obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._curr_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        # Pending observation-space or dynamical do-interventions:
        # canonical_entity -> (target_dyn_z, remaining_steps)
        self._interventions: Dict[int, Tuple[torch.Tensor, int]] = {}
        self._last_intervened: List[int] = []

        self.reset()

    def reset(self) -> torch.Tensor:
        """Resets deterministically so 'chain', 'fork', and 'unknown' share identical initial state & RNG."""
        self.rng.manual_seed(self.seed + 50_000)
        self.t = 0
        self._interventions.clear()
        self._last_intervened = []

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())

        z_init = torch.randn(6, d, generator=self.rng) * 0.40
        # Enforce B_0 == Q_AB @ A_0 on warm-start history so observational equivalence holds from t=1!
        z_init[eB] = self._Q_AB @ z_init[eA]
        self._z_hist = [z_init.clone() for _ in range(4)]

        self._sig_state = self._prototypes + torch.randn(6, s_dim, generator=self.rng) * self.config.sig_noise_std
        self._obs_perm = torch.randperm(6, generator=self.rng)
        self._prev_obs_perm = self._obs_perm.clone()

        self._curr_entity_obs = self._compose_entity_obs(z_init, self._sig_state)
        self._prev_entity_obs = self._curr_entity_obs.clone()
        return self._curr_entity_obs[self._obs_perm].clone()

    def clone_world(self) -> "NEXUSWorldV6":
        rng_state = self.rng.get_state()
        saved_rng = self.rng
        self.rng = None  # type: ignore[assignment]
        try:
            cloned = copy.deepcopy(self)
        finally:
            self.rng = saved_rng
        cloned.rng = torch.Generator()
        cloned.rng.set_state(rng_state)
        return cloned

    def _compose_entity_obs(self, z: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([z, sig], dim=1)
        obs_noise = torch.randn(joint.shape, generator=self.rng) * self.config.obs_noise_std
        return (joint @ self._Q_obs.T) + obs_noise

    def apply_row_intervention(self, obs_row: int, delta_obs: torch.Tensor) -> float:
        """Agent-facing physical intervention actuator: nudges the entity currently in row `obs_row`
        by observation-space vector `delta_obs` [obs_dim], severing its incoming causal parents on
        the next step!

        Crucially, the agent specifies ONLY the current observation row `obs_row` (0..5) and a
        continuous perturbation vector `delta_obs` — NEVER accessing oracle canonical entity IDs
        or `Q_obs`! Returns the scalar intervention cost C(a).
        """
        if not (0 <= obs_row < 6):
            raise ValueError(f"obs_row must be in 0..5, got {obs_row}")
        canon_e = int(self._obs_perm[obs_row].item())
        d = self.config.dyn_dim
        delta_vec = delta_obs.detach().clone().float().reshape(self.config.obs_dim)

        # Project observation-space perturbation into the world's physical dynamical subspace
        # (inverse of orthogonal Q_obs applied internally by the physical environment!)
        phys_delta = self._Q_obs.T @ delta_vec
        dyn_delta = phys_delta[:d]
        z_target = self._z_hist[-1][canon_e] + dyn_delta
        z_target = 2.6 * torch.tanh(z_target / 2.6)

        self._interventions[canon_e] = (z_target, 1)
        amp = float(torch.norm(delta_vec).item())
        cost = (
            self.config.base_intervention_cost * float(self._entity_cost_mult[canon_e].item())
            + self.config.amplitude_cost_weight * amp
        )
        return cost

    def apply_canonical_intervention(self, canonical_entity: int, target_z: torch.Tensor) -> float:
        """Direct canonical intervention helper for evaluation/oracle tests."""
        val = target_z.detach().clone().float().reshape(self.config.dyn_dim)
        self._interventions[canonical_entity] = (val, 1)
        amp = float(torch.norm(val - self._z_hist[-1][canonical_entity]).item())
        return self.config.base_intervention_cost + self.config.amplitude_cost_weight * amp

    def step(self) -> torch.Tensor:
        """Advances World V6 by 1 step and returns ONLY `obs_t` [6, obs_dim]."""
        self.t += 1
        d = self.config.dyn_dim
        cfg = self.config

        self._prev_entity_obs = self._curr_entity_obs.clone()
        self._prev_obs_perm = self._obs_perm.clone()

        z_prev = self._z_hist[-1]
        z_lag2 = self._z_hist[-2]
        z_next = torch.zeros_like(z_prev)

        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())
        eC = int(self._role_to_entity[2].item())
        eD = int(self._role_to_entity[3].item())
        eE = int(self._role_to_entity[4].item())
        eF = int(self._role_to_entity[5].item())

        # Draw all noise terms in identical order regardless of world_mode so observational RNG aligns!
        imp_A_scale = 0.62 if (self.t % 6 == 0) else 0.28
        eps_A = torch.randn(d, generator=self.rng) * imp_A_scale
        eps_C = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        imp_D_scale = 0.52 if (self.t % 7 == 2) else 0.22
        eps_D = torch.randn(d, generator=self.rng) * imp_D_scale
        eps_E = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_F = torch.randn(d, generator=self.rng) * (0.58 if (self.t % 5 == 1) else 0.26)

        # 1. A: Autonomous driver (linearly bounded so B == Q_AB @ A_{t-1} holds cleanly)
        z_next[eA] = 0.72 * (self._rot_A @ z_prev[eA]) + eps_A
        z_next[eA] = torch.clamp(z_next[eA], -2.6, 2.6)

        # 2. B: Exact orthogonal lag-1 response to A (zero latent noise -> exact obs equivalence!)
        z_next[eB] = self._Q_AB @ z_prev[eA]

        # 3. C: Structural mechanism determined by world_mode (all 3 IDENTICAL when B_{t-1} == Q_AB @ A_{t-2}!)
        if cfg.world_mode == "chain":
            drive_C = self._T_BC @ z_prev[eB]
        elif cfg.world_mode == "fork":
            drive_C = self._T_AC_equiv @ z_lag2[eA]
        elif cfg.world_mode == "unknown":
            # Observationally: -0.85 * T_BC @ (Q_AB @ A_{t-2}) + 1.85 * (T_BC @ Q_AB) @ A_{t-2} == +1.0 * drive!
            # Under do(B = v): shifts OPPOSITE to Chain AND strongly away from Fork!
            drive_C = -0.85 * (self._T_BC @ z_prev[eB]) + 1.85 * (self._T_AC_equiv @ z_lag2[eA])
        else:
            raise ValueError(f"Unknown world_mode: {cfg.world_mode}")
        z_next[eC] = 0.55 * z_prev[eC] + drive_C + eps_C

        # 4. D -> E: Background causal pair (lag 1)
        z_next[eD] = 0.74 * (self._rot_D @ z_prev[eD]) + eps_D
        z_next[eD] = torch.clamp(z_next[eD], -2.6, 2.6)
        z_next[eE] = 0.58 * z_prev[eE] + (self._T_DE @ z_prev[eD]) + eps_E

        # 5. F: Independent bursty distractor
        z_next[eF] = 0.65 * (self._rot_F @ z_prev[eF]) + eps_F
        z_next[eF] = torch.clamp(z_next[eF], -2.6, 2.6)

        # Apply active do-interventions (severing incoming parents for intervened entities!)
        intervened_now: List[int] = []
        expired: List[int] = []
        for ent_idx, (target_val, rem) in list(self._interventions.items()):
            z_next[ent_idx] = target_val.clone()
            intervened_now.append(ent_idx)
            if rem <= 1:
                expired.append(ent_idx)
            else:
                self._interventions[ent_idx] = (target_val, rem - 1)
        for ent_idx in expired:
            del self._interventions[ent_idx]
        self._last_intervened = intervened_now

        self._z_hist.append(z_next)
        if len(self._z_hist) > 6:
            self._z_hist.pop(0)

        sig_innov = torch.randn(self._sig_state.shape, generator=self.rng) * cfg.sig_noise_std
        self._sig_state = self._prototypes + 0.72 * (self._sig_state - self._prototypes) + sig_innov
        self._curr_entity_obs = self._compose_entity_obs(z_next, self._sig_state)

        # Randomized observation slot ordering
        if cfg.shuffle_prob >= 1.0:
            self._obs_perm = torch.randperm(6, generator=self.rng)
        elif cfg.shuffle_prob > 0.0:
            if float(torch.rand(1, generator=self.rng).item()) < cfg.shuffle_prob:
                self._obs_perm = torch.randperm(6, generator=self.rng)

        return self._curr_entity_obs[self._obs_perm].clone()

    # ------------------------------------------------------------------
    # EVALUATION-ONLY ORACLE INTERFACE (Never exposed to learner)
    # ------------------------------------------------------------------
    def get_oracle_snapshot(self) -> OracleV6Snapshot:
        adj = torch.zeros(6, 6, dtype=torch.float32)
        lags = torch.zeros(6, 6, dtype=torch.long)

        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())
        eC = int(self._role_to_entity[2].item())
        eD = int(self._role_to_entity[3].item())
        eE = int(self._role_to_entity[4].item())

        adj[eA, eB] = 1.0
        lags[eA, eB] = 1

        if self.config.world_mode == "chain":
            adj[eB, eC] = 1.0
            lags[eB, eC] = 1
        elif self.config.world_mode == "fork":
            adj[eA, eC] = 1.0
            lags[eA, eC] = 2
        elif self.config.world_mode == "unknown":
            adj[eB, eC] = 1.0
            lags[eB, eC] = 1
            adj[eA, eC] = 1.0
            lags[eA, eC] = 2

        adj[eD, eE] = 1.0
        lags[eD, eE] = 1

        for v_int in self._last_intervened:
            adj[:, v_int] = 0.0
            lags[:, v_int] = 0

        roles_map = {
            int(self._role_to_entity[r].item()): self.ROLE_LABELS[r]
            for r in range(6)
        }

        return OracleV6Snapshot(
            step=self.t,
            world_mode=self.config.world_mode,
            active_adj=adj,
            active_lags=lags,
            obs_perm=self._obs_perm.clone(),
            prev_obs_perm=self._prev_obs_perm.clone(),
            true_entity_obs=self._curr_entity_obs.clone(),
            prev_entity_obs=self._prev_entity_obs.clone(),
            aligned_target_obs=self._curr_entity_obs[self._prev_obs_perm].clone(),
            entity_roles=roles_map,
            triad_entities=(eA, eB, eC),
            intervened_entities=list(self._last_intervened),
        )


WORLD_V6_SEEDS: Dict[str, List[int]] = {
    "val": [501, 502, 503],
    "test": [601, 602, 603, 604, 605, 606],
}
