"""NEXUS World V4 — Higher-Order Causality, Conditional Gating & Reusable Mechanisms Benchmark.

Keeps the exact 6-entity, 8-dimensional orthogonally-entangled observation interface and
randomized row shuffling of Worlds V2 & V6 (zero oracle leakage) while introducing four
distinct causal mechanism classes over the 6 semantic entities:

  - R0_DriverA:        Symmetric zero-mean autonomous driver A.
  - R1_DriverB:        Independent symmetric zero-mean autonomous driver B.
  - R2_SynergyTarget:  PURE BILINEAR SYNERGY ({A, B} => C):
                           z_C(t) = 0.48 * z_C(t-1) + T_syn @ ((U_A z_A(t-1)) * (U_B z_B(t-1))) + eps_C
                       Mathematically guarantees ZERO marginal pairwise correlation between A->C
                       and ZERO between B->C (E[z_A] = E[z_B] = 0, independent), so every
                       pairwise-only relational learner fails completely on R2!
  - R3_CondTarget:     CONDITIONAL THRESHOLD-GATED MECHANISM (A --[gated by B]--> D):
                           g(B) = sigmoid(6.0 * (v_gate^T z_B(t-1)))
                           z_D(t) = 0.50 * z_D(t-1) + g(B) * (T_AD @ z_A(t-1)) + eps_D
                       Asymmetric causal roles: A is the 4D content driver, B is the scalar
                       activating/suppressing gate (suppressing A->D when v_gate^T z_B < 0).
  - R4_AdditiveCtrl:   PURE ADDITIVE TWO-PARENT CONTROL (A + B -> E):
                           z_E(t) = 0.50 * z_E(t-1) + T_AE @ z_A(t-1) + T_BE @ z_B(t-1) + eps_E
                       Shares the exact same parents {A, B} as R2 and R3 but with ZERO higher-order
                       interaction—testing whether a learner rejects spurious synergy/gating!
  - R5_Distractor:     Independent noisy distractor (in 'discovery' mode), OR target of a
                       novel emerging mechanism at `reuse_onset_step` driven by a DIFFERENT
                       entity pair {R2, R4} in 'reuse_match' (same canonical synergy operator
                       core with entity-specific gain) and 'reuse_mismatch' (new independent
                       orthogonal synergy operator—negative transfer control!).

Also provides exact evaluation-only oracle snapshots and structured counterfactual do-probes:
  1. Synergy joint vs marginal sign-flip probe on R2_SynergyTarget,
  2. Conditional gate ON vs OFF suppression probe on R3_CondTarget,
  3. Additive independence probe on R4_AdditiveCtrl.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch

from nexus.world_v2 import _mild_rotation, _random_orthogonal


WorldV4Mode = Literal["discovery", "reuse_match", "reuse_mismatch"]
MechanismTruthType = Literal["NONE", "PAIRWISE_ADD", "CONDITIONAL_GATE", "BILINEAR_SYNERGY"]


@dataclass(frozen=True)
class WorldV4Config:
    """Configuration for NEXUS World V4."""

    world_mode: WorldV4Mode = "discovery"
    num_entities: int = 6
    dyn_dim: int = 4
    sig_dim: int = 4
    total_steps: int = 360
    reuse_onset_step: int = 240
    shuffle_prob: float = 0.10
    obs_noise_std: float = 0.035
    dyn_noise_std: float = 0.045
    sig_noise_std: float = 0.040
    sig_scale: float = 1.25
    gate_steepness: float = 6.0

    @property
    def obs_dim(self) -> int:
        return self.dyn_dim + self.sig_dim


@dataclass(frozen=True)
class GroundTruthMechanism:
    """Evaluation-only structural description of one target entity's causal mechanism."""

    target_canonical: int
    mech_type: MechanismTruthType
    parents_canonical: Tuple[int, ...]
    driver_canonical: Optional[int] = None   # populated for CONDITIONAL_GATE
    gate_canonical: Optional[int] = None     # populated for CONDITIONAL_GATE
    lags: Tuple[int, ...] = ()


@dataclass(frozen=True)
class OracleV4Snapshot:
    """Evaluation-only ground-truth snapshot for World V4. NEVER exposed to learners."""

    step: int
    world_mode: WorldV4Mode
    obs_perm: torch.Tensor                  # [6] row m -> canonical entity obs_perm[m]
    prev_obs_perm: torch.Tensor             # [6] prev row m -> canonical entity
    true_entity_obs: torch.Tensor           # [6, obs_dim]
    prev_entity_obs: torch.Tensor           # [6, obs_dim]
    aligned_target_obs: torch.Tensor        # [6, obs_dim]
    entity_roles: Dict[int, str]            # canonical id -> semantic role label
    role_to_canonical: Dict[str, int]       # semantic role label -> canonical id
    mechanisms: Dict[int, GroundTruthMechanism]
    gate_vector_z: torch.Tensor             # [dyn_dim] true gate direction in latent z space
    intervened_entities: List[int]


class NEXUSWorldV4:
    """Six-entity causal world benchmarking higher-order synergy, conditional gating,
    additive control separation, and few-shot mechanism template reuse.
    """

    ROLE_LABELS = (
        "R0_DriverA",
        "R1_DriverB",
        "R2_SynergyTarget",
        "R3_CondTarget",
        "R4_AdditiveCtrl",
        "R5_Distractor",
    )

    def __init__(self, seed: int = 801, config: Optional[WorldV4Config] = None):
        self.seed = int(seed)
        self.config = config if config is not None else WorldV4Config()
        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        o_dim = self.config.obs_dim

        # Random canonical role permutation & orthogonal sensor mixing Q_obs in O(8)
        self._role_to_entity: torch.Tensor = torch.randperm(6, generator=self.rng)
        self._entity_to_role: torch.Tensor = torch.argsort(self._role_to_entity)
        self._Q_obs: torch.Tensor = _random_orthogonal(o_dim, self.rng)

        # Well-separated entity signature prototypes rotated into R^4
        base_proto = torch.zeros(6, s_dim)
        axes = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)]
        for idx, (ax, sign) in enumerate(axes):
            base_proto[idx, ax % s_dim] = sign
            if s_dim >= 4:
                base_proto[idx, 3] = 0.35 * (1.0 if idx % 2 == 0 else -1.0)
        base_proto = base_proto / torch.norm(base_proto, dim=1, keepdim=True)
        q_sig = _random_orthogonal(s_dim, self.rng)
        self._prototypes = (base_proto @ q_sig.T) * self.config.sig_scale

        # Autonomous driver rotations (zero-mean symmetric stationary distributions!)
        self._rot_A = _mild_rotation(d, 0.32, self.rng)
        self._rot_B = _mild_rotation(d, -0.41, self.rng)
        self._rot_F = _mild_rotation(d, 0.55, self.rng)

        # 1. Pure Bilinear Synergy Operator on R2_SynergyTarget: T_syn @ ((U_A z_A) * (U_B z_B))
        self._U_A = _random_orthogonal(d, self.rng)
        self._U_B = _random_orthogonal(d, self.rng)
        self._T_syn = 1.15 * _random_orthogonal(d, self.rng)

        # 2. Conditional Threshold-Gated Operator on R3_CondTarget: sigmoid(6 v_gate^T z_B) * (T_AD z_A)
        vg_raw = torch.randn(d, generator=self.rng)
        self._v_gate = vg_raw / (torch.norm(vg_raw) + 1e-8)
        self._T_AD = 1.15 * _random_orthogonal(d, self.rng)

        # 3. Pure Additive Two-Parent Control on R4_AdditiveCtrl: T_AE z_A + T_BE z_B
        self._T_AE = 0.72 * _random_orthogonal(d, self.rng)
        self._T_BE = 0.72 * _random_orthogonal(d, self.rng)

        # 4. Few-shot Reuse / Negative-Transfer Control parameters for R5 after reuse_onset_step
        #    - reuse_match:    reuses exact physical operator core (U_A, U_B, T_syn) with entity-specific gain!
        #    - reuse_mismatch: completely new orthogonal synergy operator (negative transfer control!)
        self._reuse_gain = 0.85 + 0.35 * float(torch.rand(1, generator=self.rng).item())
        self._U_new1 = _random_orthogonal(d, self.rng)
        self._U_new2 = _random_orthogonal(d, self.rng)
        self._T_syn_new = 1.15 * _random_orthogonal(d, self.rng)

        self.t: int = 0
        self._z_curr: torch.Tensor = torch.zeros(6, d)
        self._sig_state: torch.Tensor = torch.zeros(6, s_dim)
        self._obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_obs_perm: torch.Tensor = torch.arange(6, dtype=torch.long)
        self._prev_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._curr_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._interventions: Dict[int, Tuple[torch.Tensor, int]] = {}
        self._last_intervened: List[int] = []

        self.reset()

    def reset(self) -> torch.Tensor:
        self.rng.manual_seed(self.seed + 70_000)
        self.t = 0
        self._interventions.clear()
        self._last_intervened = []

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        self._z_curr = torch.randn(6, d, generator=self.rng) * 0.55
        self._sig_state = self._prototypes + torch.randn(6, s_dim, generator=self.rng) * self.config.sig_noise_std
        self._obs_perm = torch.randperm(6, generator=self.rng)
        self._prev_obs_perm = self._obs_perm.clone()

        self._curr_entity_obs = self._compose_entity_obs(self._z_curr, self._sig_state)
        self._prev_entity_obs = self._curr_entity_obs.clone()
        return self._curr_entity_obs[self._obs_perm].clone()

    def clone_world(self) -> "NEXUSWorldV4":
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

    def set_canonical_intervention(self, canonical_entity: int, target_z: torch.Tensor, duration: int = 1) -> None:
        """Evaluation-only counterfactual do-intervention in canonical dynamical coordinates."""
        val = target_z.detach().clone().float().reshape(self.config.dyn_dim)
        self._interventions[int(canonical_entity)] = (val, int(duration))

    def _synergy_drive(
        self,
        z_u: torch.Tensor,
        z_w: torch.Tensor,
        U1: torch.Tensor,
        U2: torch.Tensor,
        T_out: torch.Tensor,
    ) -> torch.Tensor:
        prod = (U1 @ z_u) * (U2 @ z_w)
        return T_out @ prod

    def step(self) -> torch.Tensor:
        """Advances World V4 by 1 step and returns ONLY `obs_t` [6, obs_dim]."""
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

        # Independent symmetric zero-mean innovations for drivers A and B
        scale_A = 0.72 if (self.t % 5 == 0) else 0.44
        scale_B = 0.72 if (self.t % 6 == 2) else 0.44
        eps_A = torch.randn(d, generator=self.rng) * scale_A
        eps_B = torch.randn(d, generator=self.rng) * scale_B
        eps_C = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_D = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_E = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        eps_F_dist = torch.randn(d, generator=self.rng) * (0.55 if (self.t % 7 == 1) else 0.34)
        eps_F_mech = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std

        # 1. Autonomous symmetric drivers A and B (clipped symmetrically to preserve E[z]=0)
        z_next[eA] = torch.clamp(0.66 * (self._rot_A @ z_prev[eA]) + eps_A, -2.2, 2.2)
        z_next[eB] = torch.clamp(0.66 * (self._rot_B @ z_prev[eB]) + eps_B, -2.2, 2.2)

        # 2. R2_SynergyTarget: Pure bilinear synergy ({A, B} => C)
        syn_C = self._synergy_drive(z_prev[eA], z_prev[eB], self._U_A, self._U_B, self._T_syn)
        z_next[eC] = torch.clamp(0.45 * z_prev[eC] + syn_C + eps_C, -4.5, 4.5)

        # 3. R3_CondTarget: Conditional threshold-gated mechanism (A --[gated by B]--> D)
        gate_logit = cfg.gate_steepness * float(torch.dot(self._v_gate, z_prev[eB]).item())
        gate_val = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, gate_logit))))
        z_next[eD] = torch.clamp(0.48 * z_prev[eD] + gate_val * (self._T_AD @ z_prev[eA]) + eps_D, -4.5, 4.5)

        # 4. R4_AdditiveCtrl: Pure additive two-parent control (A + B -> E, zero synergy!)
        z_next[eE] = torch.clamp(
            0.48 * z_prev[eE] + (self._T_AE @ z_prev[eA]) + (self._T_BE @ z_prev[eB]) + eps_E,
            -4.5,
            4.5,
        )

        # 5. R5_Distractor (or emerging few-shot reuse / mismatch target after reuse_onset_step!)
        reuse_active = (cfg.world_mode in ("reuse_match", "reuse_mismatch")) and (self.t >= cfg.reuse_onset_step)
        if not reuse_active:
            z_next[eF] = torch.clamp(0.60 * (self._rot_F @ z_prev[eF]) + eps_F_dist, -2.2, 2.2)
        elif cfg.world_mode == "reuse_match":
            # Different entity pair (R2_SynergyTarget, R4_AdditiveCtrl) -> R5 using the SAME
            # canonical physical synergy core (U_A, U_B, T_syn) scaled by entity-specific gain!
            syn_F = (0.65 * self._reuse_gain) * self._synergy_drive(
                z_prev[eC], z_prev[eE], self._U_A, self._U_B, self._T_syn
            )
            z_next[eF] = torch.clamp(0.45 * z_prev[eF] + syn_F + eps_F_mech, -4.5, 4.5)
        elif cfg.world_mode == "reuse_mismatch":
            # Negative transfer control: same entity pair (R2, R4) -> R5, but with an
            # INDEPENDENT orthogonal synergy operator (old template must be rejected!).
            syn_F = 0.65 * self._synergy_drive(
                z_prev[eC], z_prev[eE], self._U_new1, self._U_new2, self._T_syn_new
            )
            z_next[eF] = torch.clamp(0.45 * z_prev[eF] + syn_F + eps_F_mech, -4.5, 4.5)

        # Apply active counterfactual do-interventions (severing incoming parents!)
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
    def get_oracle_snapshot(self) -> OracleV4Snapshot:
        eA = int(self._role_to_entity[0].item())
        eB = int(self._role_to_entity[1].item())
        eC = int(self._role_to_entity[2].item())
        eD = int(self._role_to_entity[3].item())
        eE = int(self._role_to_entity[4].item())
        eF = int(self._role_to_entity[5].item())

        reuse_active = (
            self.config.world_mode in ("reuse_match", "reuse_mismatch")
            and self.t >= self.config.reuse_onset_step
        )

        mechs: Dict[int, GroundTruthMechanism] = {
            eA: GroundTruthMechanism(target_canonical=eA, mech_type="NONE", parents_canonical=()),
            eB: GroundTruthMechanism(target_canonical=eB, mech_type="NONE", parents_canonical=()),
            eC: GroundTruthMechanism(
                target_canonical=eC,
                mech_type="BILINEAR_SYNERGY",
                parents_canonical=tuple(sorted((eA, eB))),
                lags=(1, 1),
            ),
            eD: GroundTruthMechanism(
                target_canonical=eD,
                mech_type="CONDITIONAL_GATE",
                parents_canonical=(eA, eB),
                driver_canonical=eA,
                gate_canonical=eB,
                lags=(1, 1),
            ),
            eE: GroundTruthMechanism(
                target_canonical=eE,
                mech_type="PAIRWISE_ADD",
                parents_canonical=tuple(sorted((eA, eB))),
                lags=(1, 1),
            ),
            eF: (
                GroundTruthMechanism(
                    target_canonical=eF,
                    mech_type="BILINEAR_SYNERGY",
                    parents_canonical=tuple(sorted((eC, eE))),
                    lags=(1, 1),
                )
                if reuse_active
                else GroundTruthMechanism(target_canonical=eF, mech_type="NONE", parents_canonical=())
            ),
        }

        roles_map = {int(self._role_to_entity[r].item()): self.ROLE_LABELS[r] for r in range(6)}
        role_to_canon = {self.ROLE_LABELS[r]: int(self._role_to_entity[r].item()) for r in range(6)}

        return OracleV4Snapshot(
            step=self.t,
            world_mode=self.config.world_mode,
            obs_perm=self._obs_perm.clone(),
            prev_obs_perm=self._prev_obs_perm.clone(),
            true_entity_obs=self._curr_entity_obs.clone(),
            prev_entity_obs=self._prev_entity_obs.clone(),
            aligned_target_obs=self._curr_entity_obs[self._prev_obs_perm].clone(),
            entity_roles=roles_map,
            role_to_canonical=role_to_canon,
            mechanisms=mechs,
            gate_vector_z=self._v_gate.clone(),
            intervened_entities=list(self._last_intervened),
        )


WORLD_V4_SEEDS: Dict[str, List[int]] = {
    "val": [701, 702, 703],
    "test": [801, 802, 803, 804, 805, 806],
}
