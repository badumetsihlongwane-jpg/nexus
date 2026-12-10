"""NEXUS World V46 — Observationally Equivalent Mechanism Classes & Active Mechanism Discrimination.

Unifies the core scientific challenges of World V4 (higher-order & conditional mechanisms)
and World V6 (exact observational equivalence + active causal experimentation) in the exact
same 6-entity, 8-dimensional orthogonally-entangled observation space (zero oracle leakage).

Six randomly permuted entities rotated by unknown orthogonal Q_obs in O(8):
  - R0_DriverA:          Zero-mean symmetric autonomous driver A.
  - R1_ModulatorB:       Homeostatically regulated modulator B whose physical state lies at
                         z_B(t) = +1.0 * v_g + V_perp @ z_{B,perp}(t) during passive Stage A
                         (pinned along coupling axis v_g = +1.0 while fluctuating freely in the
                         3D orthogonal subspace V_perp so B is fully dynamic and observable!).
  - R2_AmbiguousTarget:  Target C whose true mechanism depends on `world_mode`:
                           * 'pairwise':         0.48*C + T @ A + eps_C
                           * 'conditional_gate': 0.48*C + gate(v_g^T B) * (T @ A) + eps_C
                                                 where smoothstep gate(s)=1 for s>=0.6, 0 for s<=-0.4
                           * 'bilinear_synergy': 0.48*C + (v_g^T B) * (T @ A) + eps_C
                           * 'unknown':          0.48*C + h_unk(v_g^T B, T @ A) + eps_C
                                                 (equals T @ A for s>=0.6; jumps to orthogonal
                                                  +1.8 * Q_perp @ (T @ A) when s<0.6!)
  - R3_BgDriver:         Zero-mean background driver D (lag 1 -> R4_BgChild).
  - R4_BgChild:          Pure pairwise background target E (always PAIRWISE D -> E, never
                         modulated by B—tests whether the learner resolves BOTH A->C and D->E
                         without oracle knowledge of which edge is modulated!).
  - R5_Distractor:       Independent zero-mean noisy distractor F.

Mathematical Guarantee of Exact 4-Way Observational Equivalence:
  Because v_g^T z_B(t) == +1.0 identically during passive Stage A trajectories, ALL FOUR
  mechanism worlds ('pairwise', 'conditional_gate', 'bilinear_synergy', 'unknown') produce
  BIT-FOR-BIT IDENTICAL observational trajectories X_{0:T} for identical RNG seed (KL = 0.0)!
  Under an active negative-flip intervention do(B = -mu_B) (v_g^T B = -1.0), they diverge
  maximally in 4 distinct directions:
    * pairwise:         +1.0 * T @ A  (unchanged)
    * conditional_gate:  0.0          (completely suppressed / shut OFF!)
    * bilinear_synergy: -1.0 * T @ A  (exact sign inversion!)
    * unknown:          +1.8 * Q_perp @ (T @ A)  (orthogonal out-of-set mechanism!)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch

from nexus.world_v2 import _mild_rotation, _random_orthogonal


WorldV46Mode = Literal["pairwise", "conditional_gate", "bilinear_synergy", "unknown"]


def _smooth_gate(s: float, lo: float = -0.4, hi: float = 0.6) -> float:
    """C^1-smooth threshold gate: identically 1.0 for s >= hi, identically 0.0 for s <= lo."""
    if s >= hi:
        return 1.0
    if s <= lo:
        return 0.0
    u = (s - lo) / (hi - lo)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class WorldV46Config:
    """Configuration for unified NEXUS World V46."""

    world_mode: WorldV46Mode = "pairwise"
    num_entities: int = 6
    dyn_dim: int = 4
    sig_dim: int = 4
    obs_stage_steps: int = 180
    exp_stage_steps: int = 72
    shuffle_prob: float = 0.10
    obs_noise_std: float = 0.035
    dyn_noise_std: float = 0.045
    sig_noise_std: float = 0.040
    sig_scale: float = 1.25
    # Intervention cost & risk parameters
    base_intervention_cost: float = 0.08
    amplitude_cost_weight: float = 0.03
    risk_threshold_norm: float = 3.2

    @property
    def obs_dim(self) -> int:
        return self.dyn_dim + self.sig_dim


@dataclass(frozen=True)
class OracleV46Snapshot:
    """Evaluation-only ground-truth snapshot for World V46. NEVER exposed to learners."""

    step: int
    world_mode: WorldV46Mode
    obs_perm: torch.Tensor                  # [6] row -> canonical entity
    prev_obs_perm: torch.Tensor
    true_entity_obs: torch.Tensor           # [6, obs_dim]
    prev_entity_obs: torch.Tensor
    aligned_target_obs: torch.Tensor
    entity_roles: Dict[int, str]
    role_to_canonical: Dict[str, int]
    triad_entities: Tuple[int, int, int]    # canonical (eA, eB, eC)
    bg_pair_entities: Tuple[int, int]       # canonical (eD, eE)
    v_gate_z: torch.Tensor                  # [dyn_dim] unit modulator setpoint axis
    intervened_entities: List[int]


class NEXUSWorldV46:
    """Six-entity causal world where Pairwise, Conditional Gate, Bilinear Synergy, and Unknown
    mechanisms are bit-for-bit observationally equivalent during Stage A and diverge maximally
    under active do(B = -mu_B) interventions.
    """

    ROLE_LABELS = (
        "R0_DriverA",
        "R1_ModulatorB",
        "R2_AmbiguousTarget",
        "R3_BgDriver",
        "R4_BgChild",
        "R5_Distractor",
    )

    def __init__(self, seed: int = 1001, config: Optional[WorldV46Config] = None):
        self.seed = int(seed)
        self.config = config if config is not None else WorldV46Config()
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        o_dim = self.config.obs_dim

        # Identical random structural draws regardless of world_mode!
        self._role_to_entity: torch.Tensor = torch.randperm(6, generator=self.rng)
        self._entity_to_role: torch.Tensor = torch.argsort(self._role_to_entity)
        self._Q_obs: torch.Tensor = _random_orthogonal(o_dim, self.rng)

        # Zero-mean symmetric signature prototypes rotated into R^4
        base_proto = torch.zeros(6, s_dim)
        axes = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)]
        for idx, (ax, sign) in enumerate(axes):
            base_proto[idx, ax % s_dim] = sign
            if s_dim >= 4:
                base_proto[idx, 3] = 0.35 * (1.0 if idx % 2 == 0 else -1.0)
        base_proto = base_proto / torch.norm(base_proto, dim=1, keepdim=True)
        q_sig = _random_orthogonal(s_dim, self.rng)
        self._prototypes = (base_proto @ q_sig.T) * self.config.sig_scale

        # Orthogonal frame for modulator B: column 0 is coupling axis v_g; columns 1..3 are V_perp!
        Q_B_frame = _random_orthogonal(d, self.rng)
        self._v_g: torch.Tensor = Q_B_frame[:, 0].contiguous()     # [4] unit vector
        self._V_perp: torch.Tensor = Q_B_frame[:, 1:].contiguous() # [4, 3] orthonormal complement
        self._mu_B: torch.Tensor = 1.0 * self._v_g

        # Autonomous driver rotations
        self._rot_A = _mild_rotation(d, 0.30, self.rng)
        self._rot_B_perp = _mild_rotation(d - 1, -0.35, self.rng)
        self._rot_D = _mild_rotation(d, -0.38, self.rng)
        self._rot_F = _mild_rotation(d, 0.50, self.rng)

        # Shared primary operator T_AC (identical across all 4 modes at v_g^T z_B = +1.0!)
        self._T_AC = 1.05 * _random_orthogonal(d, self.rng)
        # Orthogonal 90-degree rotation for out-of-set 'unknown' mechanism when v_g^T z_B < 0.6!
        # Construct exact 90-degree skew-orthogonal rotation so <Q_perp x, x> == 0 for ALL x!
        J_90 = torch.tensor(
            [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        Q_u = _random_orthogonal(d, self.rng)
        self._Q_orth_90 = Q_u @ J_90 @ Q_u.T

        # Background pairwise operator D -> E (always pure PAIRWISE!)
        self._T_DE = 0.92 * _random_orthogonal(d, self.rng)

        self.t: int = 0
        self._z_curr: torch.Tensor = torch.zeros(6, d)
        self._z_B_perp: torch.Tensor = torch.zeros(d - 1)
        self._sig_state: torch.Tensor = torch.zeros(6, s_dim)
        self._obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._curr_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._interventions: Dict[int, Tuple[torch.Tensor, int]] = {}
        self._last_intervened: List[int] = []

        self.reset()

    def reset(self) -> torch.Tensor:
        """Deterministic reset: all 4 modes start with bit-identical state and RNG."""
        self.rng.manual_seed(self.seed + 90_000)
        self.t = 0
        self._interventions.clear()
        self._last_intervened = []

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        eB = int(self._role_to_entity[1].item())

        z_init = torch.randn(6, d, generator=self.rng) * 0.50
        self._z_B_perp = torch.randn(d - 1, generator=self.rng) * 0.50
        # Pin B's v_g component to +1.0 identically while preserving 3D orthogonal fluctuations!
        z_init[eB] = self._mu_B + (self._V_perp @ self._z_B_perp)
        self._z_curr = z_init

        self._sig_state = self._prototypes + torch.randn(6, s_dim, generator=self.rng) * self.config.sig_noise_std
        self._obs_perm = torch.randperm(6, generator=self.rng)
        self._prev_obs_perm = self._obs_perm.clone()

        self._curr_entity_obs = self._compose_entity_obs(self._z_curr, self._sig_state)
        self._prev_entity_obs = self._curr_entity_obs.clone()
        return self._curr_entity_obs[self._obs_perm].clone()

    def clone_world(self) -> "NEXUSWorldV46":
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

    def apply_row_interventions(self, actions: Sequence[Tuple[int, torch.Tensor]]) -> float:
        """Agent-facing physical actuator supporting single-entity OR coordinated multi-entity
        do-interventions specified strictly via `(obs_row, delta_obs)` — ZERO oracle leakage!
        """
        d = self.config.dyn_dim
        total_cost = 0.0
        for obs_row, delta_obs in actions:
            if not (0 <= obs_row < 6):
                raise ValueError(f"obs_row must be in 0..5, got {obs_row}")
            canon_e = int(self._obs_perm[obs_row].item())
            delta_vec = delta_obs.detach().clone().float().reshape(self.config.obs_dim)
            phys_delta = self._Q_obs.T @ delta_vec
            dyn_delta = phys_delta[:d]
            z_target = self._z_curr[canon_e] + dyn_delta
            z_target = 3.2 * torch.tanh(z_target / 3.2)
            self._interventions[canon_e] = (z_target, 1)
            amp = float(torch.norm(delta_vec).item())
            total_cost += self.config.base_intervention_cost + self.config.amplitude_cost_weight * amp
        return total_cost

    def apply_canonical_intervention(self, canonical_entity: int, target_z: torch.Tensor, duration: int = 1) -> float:
        """Evaluation-only canonical do-intervention helper."""
        val = target_z.detach().clone().float().reshape(self.config.dyn_dim)
        self._interventions[int(canonical_entity)] = (val, int(duration))
        amp = float(torch.norm(val - self._z_curr[int(canonical_entity)]).item())
        return self.config.base_intervention_cost + self.config.amplitude_cost_weight * amp

    def step(self) -> torch.Tensor:
        """Advances World V46 by 1 step and returns ONLY `obs_t` [6, obs_dim]."""
        self.t += 1
        d = self.config.dyn_dim
        cfg = self.config

        self._prev_entity_obs = self._curr_entity_obs.clone()
        self._prev_obs_perm = self._obs_perm.clone()

        z_prev = self._z_curr
        z_next = torch.zeros_like(z_prev)

        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())
        eC = int(self._role_to_entity[2].item())
        eD = int(self._role_to_entity[3].item())
        eE = int(self._role_to_entity[4].item())
        eF = int(self._role_to_entity[5].item())

        # Identical RNG draw order across all 4 modes guarantees exact passive equivalence!
        eps_A = torch.randn(d, generator=self.rng) * (0.68 if (self.t % 5 == 0) else 0.42)
        eps_B_perp = torch.randn(d - 1, generator=self.rng) * 0.44
        eps_C = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_D = torch.randn(d, generator=self.rng) * (0.62 if (self.t % 6 == 2) else 0.38)
        eps_E = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_F = torch.randn(d, generator=self.rng) * (0.58 if (self.t % 7 == 1) else 0.34)

        # 1. R0_DriverA: Zero-mean symmetric driver
        z_next[eA] = torch.clamp(0.68 * (self._rot_A @ z_prev[eA]) + eps_A, -2.5, 2.5)

        # 2. R1_ModulatorB: Pinned at +1.0 along v_g on natural steps + 3D orthogonal oscillations
        self._z_B_perp = torch.clamp(0.66 * (self._rot_B_perp @ self._z_B_perp) + eps_B_perp, -2.2, 2.2)
        z_next[eB] = self._mu_B + (self._V_perp @ self._z_B_perp)

        # 3. R2_AmbiguousTarget: Exact 4-way equivalence when s_B = v_g^T z_B(t-1) == +1.0!
        s_B = float(torch.dot(self._v_g, z_prev[eB]).item())
        base_drive = self._T_AC @ z_prev[eA]

        if cfg.world_mode == "pairwise":
            drive_C = base_drive
        elif cfg.world_mode == "conditional_gate":
            drive_C = _smooth_gate(s_B, lo=-0.4, hi=0.6) * base_drive
        elif cfg.world_mode == "bilinear_synergy":
            drive_C = s_B * base_drive
        elif cfg.world_mode == "unknown":
            # Identical to base_drive for s_B >= 0.6; off-manifold switches smoothly to an
            # orthogonal 90-degree amplified mechanism outside {+1, 0, -1} * base_drive!
            g_on = _smooth_gate(s_B, lo=-0.4, hi=0.6)
            drive_C = g_on * base_drive + (1.0 - g_on) * (1.75 * (self._Q_orth_90 @ base_drive))
        else:
            raise ValueError(f"Unknown world_mode: {cfg.world_mode}")

        z_next[eC] = torch.clamp(0.48 * z_prev[eC] + drive_C + eps_C, -4.5, 4.5)

        # 4. R3_BgDriver -> R4_BgChild: Always pure PAIRWISE (never modulated by B)
        z_next[eD] = torch.clamp(0.68 * (self._rot_D @ z_prev[eD]) + eps_D, -2.5, 2.5)
        z_next[eE] = torch.clamp(0.48 * z_prev[eE] + (self._T_DE @ z_prev[eD]) + eps_E, -4.5, 4.5)

        # 5. R5_Distractor: Independent zero-mean noise
        z_next[eF] = torch.clamp(0.62 * (self._rot_F @ z_prev[eF]) + eps_F, -2.5, 2.5)

        # Apply active do-interventions (severing incoming parents / homeostatic regulation!)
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

        self._z_curr = z_next
        sig_innov = torch.randn(self._sig_state.shape, generator=self.rng) * cfg.sig_noise_std
        self._sig_state = self._prototypes + 0.72 * (self._sig_state - self._prototypes) + sig_innov
        self._curr_entity_obs = self._compose_entity_obs(z_next, self._sig_state)

        if cfg.shuffle_prob >= 1.0:
            self._obs_perm = torch.randperm(6, generator=self.rng)
        elif cfg.shuffle_prob > 0.0:
            if float(torch.rand(1, generator=self.rng).item()) < cfg.shuffle_prob:
                self._obs_perm = torch.randperm(6, generator=self.rng)

        return self._curr_entity_obs[self._obs_perm].clone()

    # ------------------------------------------------------------------
    # EVALUATION-ONLY ORACLE INTERFACE (Never exposed to learners)
    # ------------------------------------------------------------------
    def get_oracle_snapshot(self) -> OracleV46Snapshot:
        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())
        eC = int(self._role_to_entity[2].item())
        eD = int(self._role_to_entity[3].item())
        eE = int(self._role_to_entity[4].item())

        roles_map = {int(self._role_to_entity[r].item()): self.ROLE_LABELS[r] for r in range(6)}
        role_to_canon = {self.ROLE_LABELS[r]: int(self._role_to_entity[r].item()) for r in range(6)}

        return OracleV46Snapshot(
            step=self.t,
            world_mode=self.config.world_mode,
            obs_perm=self._obs_perm.clone(),
            prev_obs_perm=self._prev_obs_perm.clone(),
            true_entity_obs=self._curr_entity_obs.clone(),
            prev_entity_obs=self._prev_entity_obs.clone(),
            aligned_target_obs=self._curr_entity_obs[self._prev_obs_perm].clone(),
            entity_roles=roles_map,
            role_to_canonical=role_to_canon,
            triad_entities=(eA, eB, eC),
            bg_pair_entities=(eD, eE),
            v_gate_z=self._v_g.clone(),
            intervened_entities=list(self._last_intervened),
        )


WORLD_V46_SEEDS: Dict[str, List[int]] = {
    "val": [901, 902, 903],
    "test": [1001, 1002, 1003, 1004, 1005, 1006],
}
