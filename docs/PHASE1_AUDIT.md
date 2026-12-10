# NEXUS V0.2 — Phase 1 Technical Audit of Prototype V0.1

This document audits the ten structural, mathematical, and implementation defects in `prototype_v01.py` and specifies the exact repairs implemented in NEXUS V0.2.

---

## 1. Entity Representations Lack Predictive Learning Signals
- **Defect in V0.1**: `EntityCapsule` parameters are updated solely on `anti_collapse_loss` (`prototype_v01.py`, lines 187–192), after which `s_curr` is immediately `.detach()`ed. No predictive loss from future states or relational transformations ever reaches the entity encoders. Moreover, evaluating prediction error purely in latent space (`||delta_s_actual - ens_pred||`) permits trivial metric gaming by scaling latent norms.
- **Repair in V0.2**:
  - Couple entity encoding $s_{i,t} = f_\theta(x_{i,t})$ with observation-space decoding / delta-observation projection and latent predictive alignment.
  - Backpropagate one-step observation prediction loss $\mathcal{L}_{\text{pred}}$ (from self-dynamics + routed active relational predictions) jointly with $\lambda_{\text{ac}} \mathcal{L}_{\text{anti-collapse}}$ into the fast entity clock.
  - Measure all external prediction benchmarks in **observation space** ($\Delta x_{i,t}$ MSE / normalized MSE) so latent scale cannot game evaluation.

## 2. State Capsule Has Zero Learning Objective
- **Defect in V0.1**: Although `self.state_cap.parameters()` are passed to `self.opt_fast` (line 167), `self.state_cap.step(s_curr)` is executed *after* `opt_fast.step()` and its output is immediately `.detach()`ed (line 195). Consequently, `state_cap.proj` receives zero gradients across the entire run and remains a fixed random projection.
- **Repair in V0.2**:
  - Train `StateCapsule` on the **medium clock** with a dedicated predictive regime objective: $s_{\text{ctx}, t-1}$ modulates entity and relational transition predictions (via FiLM / context gating) so downstream transition prediction error backpropagates directly into `StateCapsule`, paired with a slow-feature temporal coherence regularizer $\|s_{\text{ctx}, t} - s_{\text{ctx}, t-1}\|_2^2$ and context anti-collapse so $s_{\text{ctx}}$ tracks hidden regime/context variables rather than fast noise.

## 3. Unbounded Graph Accumulation in Persistent Context State
- **Defect in V0.1**: In `StateCapsule.step` (line 97):
  `self.ctx_state = (1.0 - self.alpha_clock) * self.ctx_state + self.alpha_clock * instant_ctx`
  `self.ctx_state` is overwritten with a non-detached tensor carrying autograd history. The only reason V0.1 did not raise `RuntimeError: Trying to backward through the graph a second time` is Defect #2 (no backward pass ever touched `s_ctx`).
- **Repair in V0.2**:
  - Explicitly detach recurrent state before leaky integration:
    `ctx_next = (1.0 - alpha) * self.ctx_state.detach() + alpha * instant_ctx`
    and store `self.ctx_state.copy_(ctx_next.detach())`, returning `ctx_next` for current-step gradient computation with $O(1)$ graph depth.

## 4. Missing Eligibility Traces in Three-Factor Hebbian Plasticity
- **Defect in V0.1**: `RelationalCapsule.update` (lines 140–149) computes instantaneous outer products `torch.outer(delta_s_dst_actual, inp)` at a single step $t$ and labels it a "Three-Factor Local Modulated Plasticity Rule". True three-factor plasticity requires a decaying synaptic **eligibility trace** $E_{ij}(t) = \gamma_e E_{ij}(t-1) + \psi(\text{pre}_j, \text{post}_i)$ bridged over time before modulation by a delayed or filtered third-factor neuromodulatory signal $M(t)$ (surprise / utility advantage). Without eligibility traces, delayed interactions ($\tau > 1$) and temporally extended credit assignment fail.
- **Repair in V0.2**:
  - Maintain explicit decaying synaptic eligibility trace matrices $E_k(t) = \lambda_e E_k(t-1) + (1 - \lambda_e)\, \text{post}_k(t) \otimes \text{pre}_k(t)^\top$ (with trace clipping / spectral normalization for stability), modulated by a centered utility/advantage neuromodulator $m_k(t)$ (improvement over baseline EMA).

## 5. Conflation of Predictive Gradient Updates and Associative Plasticity Updates
- **Defect in V0.1**: Line 149 mixes raw Hebbian correlation `alpha * outer(actual, inp)`, delta-rule gradient `beta * outer(err_vec, inp)`, and signed prediction reinforcement `gamma * utility * outer(pred, inp)` into a single weight matrix `self.W` at the same step. Because `outer(actual, inp)` is uncentered and unbounded in scale relative to the supervised error gradient, associative updates corrupt converged predictive weights even when `err_vec == 0`!
- **Repair in V0.2**:
  - Decompose relational transformation parameters into a **slow predictive weight component** $W_k^{\text{pred}}$ (updated strictly by local predictive error gradient / RLS-normalized delta rule) and a **fast/medium associative plasticity trace weight** $W_k^{\text{assoc}}$ (updated via three-factor eligibility trace $m_k(t) E_k(t)$ with homeostatic decay, plus slow consolidation into $W_k^{\text{pred}}$ when stability is high). When error vanishes, predictive gradient vanishes cleanly without Hebbian drift.

## 6. Broken Confidence Normalization and Hypothesis Competition
- **Defect in V0.1**:
  - Line 218–225 normalizes `weights` across *all* capsules targeting `dst`, regardless of whether they share the same `(src, dst)` pair or represent **simultaneous distinct parents** $A \to D$ and $B \to D$! Forcing $\sum_{c \in \text{pool}(dst)} c.\text{confidence} = 1$ makes it mathematically impossible to represent $D = f(A) + g(B)$ with full confidence on both causal parents (each gets capped at $0.5$, systematically attenuating predictions by $50\%$).
  - Additionally, smoothing `c.confidence = 0.8 * c.confidence + 0.2 * (w / w_sum)` ceases to sum to 1 when capsules are born or pruned.
- **Repair in V0.2**:
  - **Hierarchical Competition + Additive Routing by Agreement**:
    1. *Intra-edge hypothesis competition*: Competing hypotheses $h \in \mathcal{H}_{u \to v}$ (e.g., different lags or context-specialized transformations for the *same* ordered pair $(u, v)$) normalize posterior responsibility $\pi_{u \to v}^{(h)}$ via softmax/Bayesian log-likelihood with temperature calibration ($\sum_h \pi_{u \to v}^{(h)} = 1$).
    2. *Inter-parent routing by agreement*: Distinct source edges $u \to v$ hold independent causal gate beliefs $g_{u \to v} \in [0, 1]$ inferred via iterative routing-by-agreement / residual explanation against a null baseline, allowing multiple simultaneous parents ($u_1 \to v$ and $u_2 \to v$) to both reach $g \approx 1.0$ while distractors decay to $0$.

## 7. Random Relationship Spawning Instead of Evidence-Based Discovery
- **Defect in V0.1**: Line 242 spawns candidates blindly via `torch.rand(1).item() < 0.35` across all `src != dst` whenever `sys_err > 0.18`. In a 6-entity world with lags ($30 \times L$ candidate channels), random spawning floods the capsule pool with distractor edges and starves true delayed or confounded edges.
- **Repair in V0.2**:
  - Maintain a lightweight online **directed lagged cross-covariance / residual predictability screener** between source activity histories $(s_{u, t-\tau}, \Delta s_{u, t-\tau})$ for $\tau \in \{1, \dots, \tau_{\max}\}$ and unexplained target residual $r_{v, t}$.
  - Spawn a provisional relational hypothesis $(u \xrightarrow{\tau} v)$ when residual error exceeds noise floor **and** empirical lagged residual correlation / partial predictability score exceeds an adaptive threshold (with cooldown and capacity prioritization).

## 8. Arbitrary, Non-Statistical Promotion and Pruning Criteria
- **Defect in V0.1**: Promotion checks `c.age >= 25 and c.cum_value_added > 0.5` (an unnormalized cumulative sum of L2 norm differences that depends arbitrarily on observation dimension, signal amplitude, and age), while pruning uses heuristic magic numbers (`vitality < 0.25`, `cum_value_added < -1.0`). Furthermore, temporary relationship disappearance kills established capsules immediately rather than allowing dormant survival for returning relationships.
- **Repair in V0.2**:
  - Track running mean and variance (Welford / EMA) of **relative squared error reduction** $\Delta \ell_{k,t} = \ell_{\text{without } k, t} - \ell_{\text{with } k, t}$ over an evaluation window, computing an online $t$-statistic / Lower Confidence Bound ($\text{LCB}_k = \hat{\mu}_{\Delta \ell} - z_\alpha \hat{\sigma}_{\Delta \ell} / \sqrt{n_{\text{eff}}}$).
  - **Promote** `PROVISIONAL -> ESTABLISHED` when $n_k \ge N_{\min}$ and $\text{LCB}_k > 0$ (statistically significant predictive utility over the leave-one-out / no-edge baseline).
  - Support a **DORMANT** state when an established edge's source becomes inactive or temporarily disappears (low routing gain without negative interference), versus **regime-shift / harmful pruning** when $\text{UCB}_k < 0$ or sustained negative utility occurs, enabling fast recovery when returning relationships reappear!

## 9. Hardcoded Thresholds in Relationship Stability (Metaplasticity)
- **Defect in V0.1**: Lines 133–136 adjust `self.stability` using hardcoded raw L2 thresholds (`if err_mag < 0.15` / `elif self.ema_error > 0.22`). If signal variance changes across entities or dimensions, `err_mag` may permanently stay above `0.22` (never stabilizing) or permanently stay below `0.15` even after a regime shift (never unlocking plasticity!).
- **Repair in V0.2**:
  - Drive metaplasticity via a scale-invariant **surprise $z$-score**: track each capsule's baseline error scale $\bar{e}_k$ and dispersion $\sigma_{e,k}$. Define standardized surprise $z_k(t) = (e_k(t) - \bar{e}_k) / (\sigma_{e,k} + \epsilon)$ and fast-vs-slow error ratio $R_k = \text{EMA}_{\text{fast}}(e_k) / (\text{EMA}_{\text{slow}}(e_k) + \epsilon)$.
  - Low surprise ($R_k \le 1$) smoothly consolidates stability $M_k \to M_{\max}$; sustained surprise ($R_k > 1 + \delta$, tracked by a cumulative CUSUM / surprise integrator $S_k$) rapidly unlocks plasticity ($M_k \downarrow$) and, if sustained while error remains high, spawns a competing regime hypothesis for $(u, v)$!

## 10. Invalid Batch Statistics and Numerical Fragility in Anti-Collapse Loss
- **Defect in V0.1**:
  - Line 68: `Z = torch.stack(self.buffer[:-1] + [current_s], dim=0)` has gradients **only on the final row** (`current_s`, $1/32$ of the batch), while `self.buffer` holds stale representations produced by *older encoder weights*!
  - Line 67: Returns `torch.tensor(0.0)` without `device` inheritance, and computes `Z_centered.var(dim=0)` (which defaults to `correction=1` in PyTorch and can produce `NaN` if $T=1$ or poorly conditioned gradients near zero).
  - `EntityCapsule` applies `nn.LayerNorm(latent_dim)` followed by `Tanh()` right before `anti_collapse_loss(..., target_std=0.4)`: LayerNorm forces *per-sample across-feature* unit variance (even for constant temporal input!), which can mask temporal collapse along a constant vector while fighting `target_std`.
- **Repair in V0.2**:
  - Compute anti-collapse statistics over a **live mini-batch / temporal window of raw observations** re-encoded through current weights $f_\theta(X_{t-W+1:t})$ (valid true batch statistics under identical parameters $\theta$, across both entities and time steps), using unbiased variance with safe clamping `torch.sqrt(var.clamp(min=1e-6))` and dimension-normalized off-diagonal covariance $\frac{1}{D(D-1)} \sum_{i \neq j} C_{ij}^2$, without per-feature LayerNorm before `Tanh` masking temporal collapse.
