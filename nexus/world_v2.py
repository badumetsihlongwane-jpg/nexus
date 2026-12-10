"""NEXUS World V2 — Non-Stationary 6-Entity Causal Benchmark Environment.

Implements a reproducible, continuous multidimensional dynamical world with:
  - 6 entities whose semantic roles are randomly assigned per world seed.
  - Multiple simultaneous causal relationships (multi-parent colliders).
  - Hidden continuous context-dependent transformations.
  - Delayed interactions (lags tau = 1, 2, 3).
  - Common-cause confounding (lagged fork R0 -> R1 [tau=1] and R0 -> R2 [tau=2]).
  - Independent high-variance bursty distractor (R5).
  - Temporary relationship disappearance and later return (R1 -> R4).
  - Transient regime-specific delayed edge birth and termination (R3 -> R2).
  - Hidden regime shifts and return (R0 -> R1 switches T^(1) -> T^(2) -> T^(1)).
  - Randomized observation ordering (per-world role permutation + configurable
    dynamic slot shuffling across steps).
  - Independent do-interventions (severing incoming causal parents).
  - Strict oracle isolation: `step()` returns ONLY the [6, obs_dim] observation tensor.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch


DifficultyLevel = Literal["easy", "standard", "hard"]
SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class WorldConfig:
    """Configuration for NEXUS World V2."""

    num_entities: int = 6
    dyn_dim: int = 4
    sig_dim: int = 4
    horizon: int = 1200
    difficulty: DifficultyLevel = "standard"
    shuffle_prob: float = 0.12
    obs_noise_std: float = 0.045
    dyn_noise_std: float = 0.045
    sig_noise_std: float = 0.055
    sig_scale: float = 1.10
    regime_shift_1: int = 400
    regime_shift_2: int = 800
    disappear_start: int = 450
    disappear_end: int = 750

    @property
    def obs_dim(self) -> int:
        return self.dyn_dim + self.sig_dim

    @classmethod
    def from_difficulty(cls, difficulty: DifficultyLevel = "standard", horizon: int = 1200) -> "WorldConfig":
        if difficulty == "easy":
            return cls(
                horizon=horizon,
                difficulty="easy",
                shuffle_prob=0.0,       # Random per-world entity ordering, stable across steps
                obs_noise_std=0.025,
                dyn_noise_std=0.030,
                sig_noise_std=0.035,
                sig_scale=1.20,
            )
        if difficulty == "standard":
            return cls(
                horizon=horizon,
                difficulty="standard",
                shuffle_prob=0.12,      # Periodic/stochastic randomized observation slot shuffles
                obs_noise_std=0.045,
                dyn_noise_std=0.045,
                sig_noise_std=0.055,
                sig_scale=1.10,
            )
        if difficulty == "hard":
            return cls(
                horizon=horizon,
                difficulty="hard",
                shuffle_prob=1.0,       # Every single step presents a fresh random permutation
                obs_noise_std=0.065,
                dyn_noise_std=0.065,
                sig_noise_std=0.085,
                sig_scale=0.95,
            )
        raise ValueError(f"Unknown difficulty: {difficulty}")


@dataclass(frozen=True)
class OracleSnapshot:
    """Evaluation-only ground-truth snapshot. NEVER pass to any model."""

    step: int
    active_adj: torch.Tensor          # [6, 6] float {0, 1}, canonical entity u -> v
    active_lags: torch.Tensor         # [6, 6] long {0, 1, 2, 3}, lag tau for u -> v
    obs_perm: torch.Tensor            # [6] long, row m of current obs_t is entity obs_perm[m]
    prev_obs_perm: torch.Tensor       # [6] long, row m of prev obs_{t-1} was entity prev_obs_perm[m]
    true_entity_obs: torch.Tensor     # [6, obs_dim], unpermuted canonical entity observations at t
    prev_entity_obs: torch.Tensor     # [6, obs_dim], unpermuted canonical entity observations at t-1
    aligned_target_obs: torch.Tensor  # [6, obs_dim], true next obs at t for entities in prev_obs_{t-1} rows
    regime_id: int                    # 0 (Regime 1), 1 (Regime 2), 2 (Regime 1 Return)
    hidden_context: float             # Continuous latent context h_ctx(t) in [-1, 1]
    disappeared_edge_active: bool     # Whether R1 -> R4 is currently active
    confounded_pair: Tuple[int, int]  # Canonical entity pair (e_R1, e_R2) confounded by e_R0
    entity_roles: Dict[int, str]      # Canonical entity index -> semantic role label
    intervened_entities: List[int]    # Canonical entities under active do-intervention at step t


def _random_orthogonal(dim: int, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn(dim, dim, generator=gen)
    q, r = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign[diag_sign == 0] = 1.0
    return q * diag_sign.unsqueeze(0)


def _mild_rotation(dim: int, angle: float, gen: torch.Generator) -> torch.Tensor:
    """Constructs a smooth orthogonal rotation in random 2D planes."""
    q = _random_orthogonal(dim, gen)
    c, s = math.cos(angle), math.sin(angle)
    block = torch.eye(dim)
    for idx in range(0, dim - 1, 2):
        rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
        block[idx : idx + 2, idx : idx + 2] = rot
    return q @ block @ q.T


class NEXUSWorldV2:
    """Six-entity non-stationary causal dynamical environment.

    Semantic Roles (randomly assigned to canonical entity IDs 0..5 per world seed):
      - R0 ('Driver_Confounder'): Autonomous driver; common cause of R1 (lag 1) and R2 (lag 2).
      - R1 ('Regime_Mediator'): Driven by R0 (lag 1) with regime switch at t=400 and return at t=800;
            also drives R4 (lag 1) except during disappearance window [450, 750).
      - R2 ('Delayed_Confounded'): Driven by R0 at delay tau=2 (confounded with R1 at lag 1),
            plus transient delayed link from R3 at delay tau=3 during [400, 800).
      - R3 ('Context_Driver'): Secondary driver modulated by latent context; drives R4 via
            context-dependent transformation (lag 1) and transiently drives R2 (lag 3).
      - R4 ('MultiParent_Collider'): Simultaneously driven by R1 (lag 1, disappearing/returning)
            and R3 (lag 1, hidden context-dependent transformation).
      - R5 ('Bursty_Distractor'): High-variance independent distractor with zero causal edges.
    """

    ROLE_LABELS = (
        "R0_DriverConfounder",
        "R1_RegimeMediator",
        "R2_DelayedConfounded",
        "R3_ContextDriver",
        "R4_ContextCollider",
        "R5_Distractor",
    )

    def __init__(self, seed: int = 42, config: Optional[WorldConfig] = None):
        self.seed = int(seed)
        self.config = config if config is not None else WorldConfig.from_difficulty("standard")
        if self.config.num_entities != 6:
            raise ValueError("NEXUSWorldV2 requires exactly 6 entities.")

        self.rng = torch.Generator()
        self.rng.manual_seed(self.seed)

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim
        o_dim = self.config.obs_dim

        # Random assignment of semantic roles R0..R5 -> canonical entity indices 0..5
        self._role_to_entity: torch.Tensor = torch.randperm(6, generator=self.rng)
        self._entity_to_role: torch.Tensor = torch.argsort(self._role_to_entity)

        # Global orthogonal observation mixing matrix entangling dynamics + signature
        self._Q_obs = _random_orthogonal(o_dim, self.rng)

        # Distinct entity signature prototypes in R^{sig_dim} rotated randomly
        base_proto = torch.zeros(6, s_dim)
        axes = [
            (0, 1.0),
            (0, -1.0),
            (1, 1.0),
            (1, -1.0),
            (2, 1.0),
            (2, -1.0),
        ]
        for idx, (ax, sign) in enumerate(axes):
            base_proto[idx, ax % s_dim] = sign
            if s_dim >= 4:
                base_proto[idx, 3] = 0.35 * (1.0 if idx % 2 == 0 else -1.0)
        base_proto = base_proto / torch.norm(base_proto, dim=1, keepdim=True)
        q_sig = _random_orthogonal(s_dim, self.rng)
        self._prototypes = (base_proto @ q_sig.T) * self.config.sig_scale

        # Internal dynamical rotation matrices for autonomous drivers & distractor
        self._rot_r0 = _mild_rotation(d, 0.28, self.rng)
        self._rot_r3 = _mild_rotation(d, -0.36, self.rng)
        self._rot_r5 = _mild_rotation(d, 0.52, self.rng)

        # Causal transformation matrices
        # R0 -> R1: Regime 1 vs Regime 2 (guaranteed opposing hemisphere)
        q_01_a = _random_orthogonal(d, self.rng)
        q_01_b = _random_orthogonal(d, self.rng)
        if torch.sum(q_01_a * (-q_01_b)) > 0.15 * d:
            q_01_b = q_01_a  # Ensure -q_01_b strongly opposes q_01_a
        self._T_01_reg1 = 0.96 * q_01_a
        self._T_01_reg2 = -0.96 * q_01_b

        # R0 -> R2 (delayed tau=2)
        self._T_02 = 0.92 * _random_orthogonal(d, self.rng)

        # R3 -> R2 (transient delayed tau=3 active during [400, 800))
        self._T_32 = 0.88 * _random_orthogonal(d, self.rng)

        # R1 -> R4 (disappearing [450, 750) and returning [750, 1200), tau=1)
        self._T_14 = 0.90 * _random_orthogonal(d, self.rng)

        # R3 -> R4 (hidden context-dependent transformation, tau=1)
        q_34_a = _random_orthogonal(d, self.rng)
        # Construct orthogonal basis matrix q_34_b nearly Frobenius-orthogonal to q_34_a
        skew = torch.zeros(d, d)
        for idx in range(0, d - 1, 2):
            skew[idx, idx + 1] = 1.0
            skew[idx + 1, idx] = -1.0
        q_34_b = q_34_a @ skew
        self._T_34_a = 0.92 * q_34_a
        self._T_34_b = 0.92 * q_34_b

        # Context observable coupling vectors on drivers R0 & R3
        self._ctx_vec_0 = torch.randn(d, generator=self.rng)
        self._ctx_vec_0 = self._ctx_vec_0 / torch.norm(self._ctx_vec_0)
        self._ctx_vec_3 = torch.randn(d, generator=self.rng)
        self._ctx_vec_3 = self._ctx_vec_3 / torch.norm(self._ctx_vec_3)
        self._ctx_phase = float(torch.rand(1, generator=self.rng).item() * 2.0 * math.pi)

        # Dynamic state buffers
        self.t: int = 0
        self._ctx_drift: float = 0.0
        self._hidden_ctx: float = 0.0
        self._z_hist: List[torch.Tensor] = []       # History of [6, dyn_dim] canonical states
        self._dz_hist: List[torch.Tensor] = []      # History of [6, dyn_dim] canonical state deltas
        self._sig_state: torch.Tensor = torch.zeros(6, s_dim)

        # Observation ordering permutations
        self._obs_perm: torch.Tensor = torch.randperm(6, generator=self.rng)
        self._prev_obs_perm: torch.Tensor = self._obs_perm.clone()

        # Cached canonical entity observations
        self._prev_entity_obs: torch.Tensor = torch.zeros(6, o_dim)
        self._curr_entity_obs: torch.Tensor = torch.zeros(6, o_dim)

        # Active interventions: canonical_entity_idx -> (target_dyn_vector, remaining_steps)
        self._interventions: Dict[int, Tuple[torch.Tensor, int]] = {}
        self._last_intervened: List[int] = []

        self.reset()

    def reset(self) -> torch.Tensor:
        """Resets world to t=0 using deterministic seed and returns initial observation [6, obs_dim]."""
        self.rng.manual_seed(self.seed + 10_000)
        self.t = 0
        self._ctx_drift = 0.0
        self._interventions.clear()
        self._last_intervened = []

        d = self.config.dyn_dim
        s_dim = self.config.sig_dim

        # Warm-start 4 lag buffers so delayed interactions (tau <= 3) are well-defined at t=1
        z_init = torch.randn(6, d, generator=self.rng) * 0.35
        self._z_hist = [z_init.clone() for _ in range(4)]
        self._dz_hist = [torch.zeros(6, d) for _ in range(4)]

        self._sig_state = self._prototypes + torch.randn(6, s_dim, generator=self.rng) * self.config.sig_noise_std
        self._hidden_ctx = math.tanh(1.20 * math.sin(self._ctx_phase))

        self._obs_perm = torch.randperm(6, generator=self.rng)
        self._prev_obs_perm = self._obs_perm.clone()

        self._curr_entity_obs = self._compose_entity_obs(z_init, self._sig_state)
        self._prev_entity_obs = self._curr_entity_obs.clone()
        return self._curr_entity_obs[self._obs_perm].clone()

    def clone_world(self) -> "NEXUSWorldV2":
        """Creates a deep copy of the world (including RNG state) for counterfactual/interventional evaluation."""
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

    def set_intervention(self, canonical_entity: int, dyn_value: torch.Tensor, duration: int = 1) -> None:
        """Applies an independent do(z_e = dyn_value) intervention on canonical entity `canonical_entity`."""
        if not (0 <= canonical_entity < 6):
            raise ValueError(f"canonical_entity must be in 0..5, got {canonical_entity}")
        val = dyn_value.detach().clone().float().reshape(self.config.dyn_dim)
        self._interventions[canonical_entity] = (val, int(max(1, duration)))

    def clear_interventions(self) -> None:
        self._interventions.clear()

    def _compose_entity_obs(self, z: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([z, sig], dim=1)  # [6, obs_dim]
        obs_noise = torch.randn(joint.shape, generator=self.rng) * self.config.obs_noise_std
        return (joint @ self._Q_obs.T) + obs_noise

    def _current_regime_id(self) -> int:
        if self.t < self.config.regime_shift_1:
            return 0
        if self.t < self.config.regime_shift_2:
            return 1
        return 2

    def _disappeared_edge_active(self) -> bool:
        return not (self.config.disappear_start <= self.t < self.config.disappear_end)

    def _transient_delayed_edge_active(self) -> bool:
        return self.config.regime_shift_1 <= self.t < self.config.regime_shift_2

    def _causal_signal(self, entity_idx: int, lag: int) -> torch.Tensor:
        """Causal source drive from `lag` steps ago (lag >= 1)."""
        z_lag = self._z_hist[-lag][entity_idx]
        dz_lag = self._dz_hist[-lag][entity_idx]
        return 0.65 * dz_lag + 0.35 * z_lag

    def step(self) -> torch.Tensor:
        """Advances the environment by 1 step and returns ONLY `obs_t` [6, obs_dim]."""
        self.t += 1
        d = self.config.dyn_dim
        cfg = self.config

        # Save previous state and permutation
        self._prev_entity_obs = self._curr_entity_obs.clone()
        self._prev_obs_perm = self._obs_perm.clone()

        # Update hidden continuous context h_ctx(t)
        drift_noise = float(torch.randn(1, generator=self.rng).item()) * 0.05
        self._ctx_drift = 0.94 * self._ctx_drift + drift_noise
        raw_ctx = 1.25 * math.sin(2.0 * math.pi * self.t / 150.0 + self._ctx_phase) + self._ctx_drift
        self._hidden_ctx = math.tanh(raw_ctx)
        h_ctx = self._hidden_ctx

        z_prev = self._z_hist[-1]
        z_next = torch.zeros_like(z_prev)

        e0 = int(self._role_to_entity[0].item())  # R0: Driver & Common-Cause Confounder
        e1 = int(self._role_to_entity[1].item())  # R1: Regime-Switching Mediator
        e2 = int(self._role_to_entity[2].item())  # R2: Delayed & Confounded Target
        e3 = int(self._role_to_entity[3].item())  # R3: Context-Linked Driver
        e4 = int(self._role_to_entity[4].item())  # R4: Multi-Parent Context Collider
        e5 = int(self._role_to_entity[5].item())  # R5: Independent Bursty Distractor

        # 1. R0: Autonomous oscillatory + broadband impulse driver
        imp0_scale = 0.52 if (self.t % 7 == 0) else 0.18
        imp0 = torch.randn(d, generator=self.rng) * imp0_scale
        osc0 = torch.tensor(
            [
                math.sin(0.11 * self.t),
                math.cos(0.11 * self.t),
                math.sin(0.07 * self.t + 0.6 * h_ctx),
                math.cos(0.07 * self.t + 0.6 * h_ctx),
            ],
            dtype=torch.float32,
        )[:d]
        raw_e0 = 0.76 * (self._rot_r0 @ z_prev[e0]) + 0.24 * osc0 + 0.16 * h_ctx * self._ctx_vec_0 + imp0
        z_next[e0] = 2.4 * torch.tanh(raw_e0 / 2.4)

        # 2. R3: Secondary autonomous driver carrying complementary context signature
        imp3_scale = 0.48 if (self.t % 9 == 3) else 0.17
        imp3 = torch.randn(d, generator=self.rng) * imp3_scale
        osc3 = torch.tensor(
            [
                math.cos(0.15 * self.t - 0.5 * h_ctx),
                math.sin(0.15 * self.t - 0.5 * h_ctx),
                math.cos(0.09 * self.t),
                -math.sin(0.09 * self.t),
            ],
            dtype=torch.float32,
        )[:d]
        raw_e3 = 0.74 * (self._rot_r3 @ z_prev[e3]) + 0.24 * osc3 + 0.20 * h_ctx * self._ctx_vec_3 + imp3
        z_next[e3] = 2.4 * torch.tanh(raw_e3 / 2.4)

        # 3. R1: Driven by R0 at lag tau=1 with hidden regime shift (0 -> 1 at 400, 1 -> 0 at 800)
        regime_id = self._current_regime_id()
        T_01 = self._T_01_reg2 if regime_id == 1 else self._T_01_reg1
        u0_lag1 = self._causal_signal(e0, lag=1)
        noise1 = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        raw_e1 = 0.62 * z_prev[e1] + (T_01 @ u0_lag1) + noise1
        z_next[e1] = 2.4 * torch.tanh(raw_e1 / 2.4)

        # 4. R2: Delayed target driven by R0 at lag tau=2 (confounded with R1!) + transient R3 at lag tau=3
        u0_lag2 = self._causal_signal(e0, lag=2)
        effect_02 = self._T_02 @ u0_lag2
        if self._transient_delayed_edge_active():
            u3_lag3 = self._causal_signal(e3, lag=3)
            effect_32 = self._T_32 @ u3_lag3
        else:
            effect_32 = torch.zeros(d)
        noise2 = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        raw_e2 = 0.58 * z_prev[e2] + effect_02 + effect_32 + noise2
        z_next[e2] = 2.4 * torch.tanh(raw_e2 / 2.4)

        # 5. R4: Multi-parent collider driven simultaneously by R1 (lag 1, disappearing/returning)
        #        and R3 (lag 1, continuous hidden context-dependent transformation)
        u1_lag1 = self._causal_signal(e1, lag=1)
        u3_lag1 = self._causal_signal(e3, lag=1)
        effect_14 = (self._T_14 @ u1_lag1) if self._disappeared_edge_active() else torch.zeros(d)
        angle_ctx = 0.5 * math.pi * h_ctx
        T_34_ctx = math.cos(angle_ctx) * self._T_34_a + math.sin(angle_ctx) * self._T_34_b
        effect_34 = T_34_ctx @ u3_lag1
        noise4 = torch.randn(d, generator=self.rng) * cfg.dyn_noise_std
        raw_e4 = 0.56 * z_prev[e4] + effect_14 + effect_34 + noise4
        z_next[e4] = 2.4 * torch.tanh(raw_e4 / 2.4)

        # 6. R5: Independent high-variance bursty distractor
        burst5 = 0.70 if (self.t % 6 == 2) else 0.28
        noise5 = torch.randn(d, generator=self.rng) * burst5
        raw_e5 = 0.66 * (self._rot_r5 @ z_prev[e5]) + noise5
        z_next[e5] = 2.4 * torch.tanh(raw_e5 / 2.4)

        # Apply active do-interventions (severing incoming parents for intervened entities)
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

        # Update dynamic lag histories (keep window of 6 steps)
        dz_curr = z_next - z_prev
        self._z_hist.append(z_next)
        self._dz_hist.append(dz_curr)
        if len(self._z_hist) > 6:
            self._z_hist.pop(0)
            self._dz_hist.pop(0)

        # Update intrinsic continuous signature state (mean-reverting around prototypes)
        sig_innov = torch.randn(self._sig_state.shape, generator=self.rng) * cfg.sig_noise_std
        self._sig_state = self._prototypes + 0.72 * (self._sig_state - self._prototypes) + sig_innov

        # Compose canonical entity observations [6, obs_dim]
        self._curr_entity_obs = self._compose_entity_obs(z_next, self._sig_state)

        # Randomized observation slot ordering for current step
        if cfg.shuffle_prob >= 1.0:
            self._obs_perm = torch.randperm(6, generator=self.rng)
        elif cfg.shuffle_prob > 0.0:
            draw = float(torch.rand(1, generator=self.rng).item())
            if draw < cfg.shuffle_prob:
                self._obs_perm = torch.randperm(6, generator=self.rng)

        # Return ONLY the observed tensor [6, obs_dim]
        return self._curr_entity_obs[self._obs_perm].clone()

    # ------------------------------------------------------------------
    # EVALUATION-ONLY ORACLE INTERFACE (Strictly forbidden to models)
    # ------------------------------------------------------------------
    def get_oracle_snapshot(self) -> OracleSnapshot:
        """Returns ground-truth causal graph and permutation mapping exclusively for evaluation."""
        adj = torch.zeros(6, 6, dtype=torch.float32)
        lags = torch.zeros(6, 6, dtype=torch.long)

        e0 = int(self._role_to_entity[0].item())
        e1 = int(self._role_to_entity[1].item())
        e2 = int(self._role_to_entity[2].item())
        e3 = int(self._role_to_entity[3].item())
        e4 = int(self._role_to_entity[4].item())

        # True active causal graph before interventions
        adj[e0, e1] = 1.0
        lags[e0, e1] = 1

        adj[e0, e2] = 1.0
        lags[e0, e2] = 2

        if self._transient_delayed_edge_active():
            adj[e3, e2] = 1.0
            lags[e3, e2] = 3

        if self._disappeared_edge_active():
            adj[e1, e4] = 1.0
            lags[e1, e4] = 1

        adj[e3, e4] = 1.0
        lags[e3, e4] = 1

        # Sever incoming causal edges into any entity intervened via do(z_v = val)
        for v_int in self._last_intervened:
            adj[:, v_int] = 0.0
            lags[:, v_int] = 0

        roles_map = {
            int(self._role_to_entity[r].item()): self.ROLE_LABELS[r]
            for r in range(6)
        }

        return OracleSnapshot(
            step=self.t,
            active_adj=adj,
            active_lags=lags,
            obs_perm=self._obs_perm.clone(),
            prev_obs_perm=self._prev_obs_perm.clone(),
            true_entity_obs=self._curr_entity_obs.clone(),
            prev_entity_obs=self._prev_entity_obs.clone(),
            aligned_target_obs=self._curr_entity_obs[self._prev_obs_perm].clone(),
            regime_id=self._current_regime_id(),
            hidden_context=self._hidden_ctx,
            disappeared_edge_active=self._disappeared_edge_active(),
            confounded_pair=(e1, e2),
            entity_roles=roles_map,
            intervened_entities=list(self._last_intervened),
        )


WORLD_SPLITS: Dict[SplitName, List[int]] = {
    "train": [101, 102, 103],
    "val": [201, 202],
    "test": [301, 302, 303, 304, 305],
}


def make_world_split(
    split: SplitName,
    difficulty: DifficultyLevel = "standard",
    horizon: int = 1200,
) -> List[NEXUSWorldV2]:
    """Creates deterministic train, validation, or test world instances."""
    if split not in WORLD_SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(WORLD_SPLITS.keys())}.")
    cfg = WorldConfig.from_difficulty(difficulty=difficulty, horizon=horizon)
    return [NEXUSWorldV2(seed=s, config=cfg) for s in WORLD_SPLITS[split]]
