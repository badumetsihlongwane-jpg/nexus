import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Set seed for reproducibility
torch.manual_seed(42)


# =====================================================================
# 1. SYNTHETIC NON-STATIONARY ENVIRONMENT
# =====================================================================
class RegimeSwitchingWorld:
    """
    3 Entities (A, B, C) in R^4:
      - A: Active driver (smoothly oscillating + perturbations)
      - B: Driven by A via a hidden causal transformation that shifts at t=400
      - C: Pure noise distractor (tests whether system prunes spurious links)
    """
    def __init__(self, dim=4, shift_step=400):
        self.dim = dim
        self.shift_step = shift_step
        self.t = 0

        # Regime 1 transformation: orthogonal rotation + scaling
        q1, _ = torch.linalg.qr(torch.randn(dim, dim))
        self.T_regime1 = 0.85 * q1

        # Regime 2 transformation: inverted & shifted dynamics
        q2, _ = torch.linalg.qr(torch.randn(dim, dim))
        self.T_regime2 = -0.90 * q2

        self.state = torch.randn(3, dim) * 0.5

    def step(self):
        prev_state = self.state.clone()
        T_active = self.T_regime1 if self.t < self.shift_step else self.T_regime2

        # Entity A evolves smoothly with occasional impulses
        impulse = torch.randn(self.dim) * (0.6 if self.t % 15 == 0 else 0.15)
        next_A = 0.92 * prev_state[0] + impulse
        delta_A = next_A - prev_state[0]

        # Entity B responds causally to delta_A + slight mean reversion + small noise
        next_B = 0.85 * prev_state[1] + (T_active @ delta_A) + torch.randn(self.dim) * 0.03

        # Entity C is completely unrelated random walk / noise
        next_C = 0.5 * prev_state[2] + torch.randn(self.dim) * 0.4

        self.state = torch.stack([next_A, next_B, next_C], dim=0)
        self.t += 1
        return prev_state, self.state.clone()


# =====================================================================
# 2. FAST ENTITY CAPSULE + INTRA-CAPSULE ANTI-COLLAPSE (VICReg-style)
# =====================================================================
class EntityCapsule(nn.Module):
    def __init__(self, in_dim=4, latent_dim=6, buffer_size=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh()
        )
        self.latent_dim = latent_dim
        self.buffer = []
        self.buffer_size = buffer_size

    def forward(self, x):
        s = self.encoder(x)
        # Maintain rolling buffer for intra-capsule variance/covariance regularization
        self.buffer.append(s.detach())
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)
        return s

    def anti_collapse_loss(self, current_s, target_std=0.4):
        if len(self.buffer) < 8:
            return torch.tensor(0.0)
        Z = torch.stack(self.buffer[:-1] + [current_s], dim=0)  # [T, D]
        Z_centered = Z - Z.mean(dim=0, keepdim=True)

        # 1. Variance loss: keep each dimension active above target_std
        std = torch.sqrt(Z_centered.var(dim=0) + 1e-4)
        var_loss = F.relu(target_std - std).mean()

        # 2. Covariance loss: decorrelate dimensions *within* this capsule
        cov = (Z_centered.T @ Z_centered) / (Z.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag ** 2).mean()

        return var_loss + 0.5 * cov_loss


# =====================================================================
# 3. MEDIUM STATE CAPSULE (SLOW-ROLLING CONTEXT INTEGRATOR)
# =====================================================================
class StateCapsule(nn.Module):
    def __init__(self, entity_dim=6, num_entities=3, ctx_dim=6, alpha_clock=0.15):
        super().__init__()
        self.alpha_clock = alpha_clock
        self.proj = nn.Linear(entity_dim * num_entities, ctx_dim)
        self.register_buffer("ctx_state", torch.zeros(ctx_dim))

    def step(self, entity_states):
        flat = entity_states.reshape(-1)
        instant_ctx = torch.tanh(self.proj(flat))
        # Medium timescale leaky integration
        self.ctx_state = (1.0 - self.alpha_clock) * self.ctx_state + self.alpha_clock * instant_ctx
        return self.ctx_state


# =====================================================================
# 4. SLOW RELATIONAL CAPSULE (TRANSFORMATION + METAPLASTICITY + LIFECYCLE)
# =====================================================================
class RelationalCapsule:
    def __init__(self, cap_id, src_idx, dst_idx, latent_dim=6, ctx_dim=6):
        self.id = cap_id
        self.src = src_idx
        self.dst = dst_idx
        self.dim = latent_dim

        # Transformation weights: predicts delta_s_dst from [s_src, delta_s_src, s_ctx]
        in_features = latent_dim * 2 + ctx_dim
        self.W = torch.randn(latent_dim, in_features) * 0.1

        # Lifecycle & Metaplasticity states
        self.status = "PROVISIONAL"   # PROVISIONAL -> ESTABLISHED -> PRUNED
        self.age = 0
        self.confidence = 0.5         # Multi-hypothesis belief score c_k
        self.stability = 0.1          # Metaplasticity M_k in [0, 1] (0=plastic, 1=rigid)
        self.ema_error = 0.25         # Exponential moving average of prediction error
        self.cum_value_added = 0.0    # Cumulative improvement over baseline
        self.vitality = 1.0           # Health score driven by utility - decay

    def predict(self, s_src, delta_s_src, s_ctx):
        inp = torch.cat([s_src, delta_s_src, s_ctx], dim=0)
        return self.W @ inp, inp

    def update(self, inp, delta_s_dst_actual, pred_delta, baseline_error,
               eta_base=0.08, alpha=0.2, beta=0.6, gamma=0.2, decay=0.005):
        self.age += 1
        err_vec = delta_s_dst_actual - pred_delta
        err_mag = torch.norm(err_vec).item()

        # Value added over simple baseline (e.g., predicting zero change)
        value_added = baseline_error - err_mag
        self.cum_value_added += value_added
        self.ema_error = 0.85 * self.ema_error + 0.15 * err_mag

        # --- Adaptive Metaplasticity ---
        # Accurate predictions crystallize stability; sustained surprise unlocks plasticity
        if err_mag < 0.15:
            self.stability = min(0.95, self.stability + 0.03)
        elif self.ema_error > 0.22:
            self.stability = max(0.05, self.stability - 0.12)

        eta_eff = eta_base * (1.0 - self.stability) + 0.005

        # --- Three-Factor Local Modulated Plasticity Rule ---
        # C_ij: Hebbian correlation (outer product of error-aligned output & input)
        C_ij = torch.outer(delta_s_dst_actual, inp)
        # P_ij: Predictive alignment gradient
        P_ij = torch.outer(err_vec, inp)
        # U_ij: Utility modulation (positive if beating baseline, negative otherwise)
        utility_scalar = max(-1.0, min(1.0, value_added * 5.0))
        U_ij = utility_scalar * torch.outer(pred_delta, inp)

        # Modulated update gated by confidence c_k and metaplastic learning rate
        delta_W = (eta_eff * self.confidence) * (alpha * C_ij + beta * P_ij + gamma * U_ij) - (decay * self.W)
        self.W += delta_W

        # Update structural vitality (birth/death metric)
        self.vitality = 0.95 * self.vitality + 0.05 * (1.0 + utility_scalar * 2.0) - decay


# =====================================================================
# 5. FULL ORGANISM CONTROLLER (DISCOVERY, MULTI-HYPOTHESIS ROUTING, LIFECYCLE)
# =====================================================================
class RelationalCapsuleOrganism:
    def __init__(self, obs_dim=4, latent_dim=6, ctx_dim=6, max_capsules=12):
        self.entities = nn.ModuleList([EntityCapsule(obs_dim, latent_dim) for _ in range(3)])
        self.state_cap = StateCapsule(latent_dim, 3, ctx_dim)
        self.opt_fast = torch.optim.Adam(
            list(self.entities.parameters()) + list(self.state_cap.parameters()), lr=0.01
        )

        self.latent_dim = latent_dim
        self.ctx_dim = ctx_dim
        self.max_capsules = max_capsules
        self.pool = []
        self.next_id = 1
        self.prev_s = None

        # Telemetry counters
        self.births = 0
        self.promotions = 0
        self.deaths = 0

    def _spawn_candidate(self, src, dst):
        if len(self.pool) >= self.max_capsules:
            return
        cap = RelationalCapsule(self.next_id, src, dst, self.latent_dim, self.ctx_dim)
        self.next_id += 1
        self.pool.append(cap)
        self.births += 1

    def step(self, raw_obs):
        # 1. Fast Clock: Encode Entity States
        s_curr = torch.stack([self.entities[i](raw_obs[i]) for i in range(3)], dim=0)

        # Anti-collapse & self-representation consistency update for Fast/Medium clocks
        anti_collapse = sum(self.entities[i].anti_collapse_loss(s_curr[i]) for i in range(3))
        if anti_collapse.requires_grad:
            self.opt_fast.zero_grad()
            anti_collapse.backward()
            self.opt_fast.step()
            s_curr = torch.stack([self.entities[i](raw_obs[i]) for i in range(3)], dim=0).detach()

        # 2. Medium Clock: Update Context State
        s_ctx = self.state_cap.step(s_curr).detach()

        if self.prev_s is None:
            self.prev_s = s_curr.detach()
            return 0.0

        delta_s_actual = s_curr.detach() - self.prev_s

        # 3. Stage A (Candidate Discovery) & Stage B (Multi-Hypothesis Routing)
        total_sys_err = 0.0
        for dst in range(3):
            actual_d = delta_s_actual[dst]
            baseline_err = torch.norm(actual_d).item()  # Null baseline: predict 0 change

            # Find competing hypotheses targeting `dst`
            candidates = [c for c in self.pool if c.dst == dst]

            if candidates:
                preds, inputs, losses = [], [], []
                for c in candidates:
                    p, inp = c.predict(self.prev_s[c.src], delta_s_actual[c.src], s_ctx)
                    preds.append(p)
                    inputs.append(inp)
                    losses.append(torch.sum((actual_d - p) ** 2).item())

                # Bayesian multi-hypothesis confidence update (no premature winner-take-all)
                weights = []
                for c, loss in zip(candidates, losses):
                    likelihood = math.exp(-loss / (2.0 * 0.05))
                    weights.append(c.confidence * likelihood + 1e-4)
                w_sum = sum(weights)
                for c, w in zip(candidates, weights):
                    c.confidence = 0.8 * c.confidence + 0.2 * (w / w_sum)

                # Ensemble prediction weighted by hypothesis confidences
                ens_pred = sum(c.confidence * p for c, p in zip(candidates, preds))
                sys_err = torch.norm(actual_d - ens_pred).item()
                total_sys_err += sys_err

                # Update each relational capsule via three-factor rule + metaplasticity
                for c, p, inp in zip(candidates, preds, inputs):
                    c.update(inp, actual_d, p, baseline_err)
            else:
                sys_err = baseline_err
                total_sys_err += sys_err

            # 4. Birth Trigger: Unexplained prediction error spawns provisional hypotheses
            if sys_err > 0.18 and baseline_err > 0.15:
                for src in range(3):
                    if src == dst:
                        continue
                    # Allow up to 2 competing hypotheses per (src, dst) pair
                    existing = [c for c in self.pool if c.src == src and c.dst == dst]
                    if len(existing) < 2 and torch.rand(1).item() < 0.35:
                        self._spawn_candidate(src, dst)

        # 5. Lifecycle Audit: Promotion & Pruning (Death)
        surviving = []
        for c in self.pool:
            if c.status == "PROVISIONAL" and c.age >= 25:
                if c.cum_value_added > 0.5:
                    c.status = "ESTABLISHED"
                    self.promotions += 1
                else:
                    self.deaths += 1
                    continue  # Prune failed provisional hypothesis

            if c.vitality < 0.25 or (c.status == "ESTABLISHED" and c.age > 60 and c.cum_value_added < -1.0):
                self.deaths += 1
                continue  # Prune obsolete / noisy capsule

            surviving.append(c)

        self.pool = surviving
        self.prev_s = s_curr.detach()
        return total_sys_err


# =====================================================================
# 6. RUN SIMULATION & TELEMETRY
# =====================================================================
if __name__ == "__main__":
    world = RegimeSwitchingWorld(dim=4, shift_step=400)
    organism = RelationalCapsuleOrganism(obs_dim=4, latent_dim=6, ctx_dim=6, max_capsules=12)

    names = ["A", "B", "C"]
    err_window = []

    print(f"{'Step':<6} | {'SysErr':<7} | {'Birth/Prom/Death':<18} | Active Relational Capsules (Src->Dst)")
    print("-" * 88)

    for step in range(1, 801):
        _, obs = world.step()
        err = organism.step(obs)
        err_window.append(err)

        if step == 400:
            print("-" * 88)
            print(">>> REGIME SHIFT AT STEP 400: Causal transformation A -> B inverted! <<<")
            print("-" * 88)

        if step % 100 == 0:
            avg_err = sum(err_window[-50:]) / 50.0
            lifecycle = f"{organism.births}/{organism.promotions}/{organism.deaths}"
            caps_desc = [
                f"{names[c.src]}->{names[c.dst]}[{c.status[:3]}, c={c.confidence:.2f}, M={c.stability:.2f}]"
                for c in organism.pool
            ]
            print(f"{step:<6} | {avg_err:<7.4f} | {lifecycle:<18} | {', '.join(caps_desc) if caps_desc else 'None'}")
