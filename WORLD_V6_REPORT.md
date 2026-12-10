# NEXUS World V6 — Active Causal Experimentation & Competing World Hypotheses Report

## 1. Research Question & Experimental Scope

**Question**: *Can NEXUS maintain calibrated uncertainty across genuinely observationally equivalent causal explanations, select cost- and risk-penalized interventions via full-distribution Expected Information Gain, revise its beliefs accurately—including recognizing when reality lies outside its explicit hypothesis set—and recover the true causal graph without degrading its existing forecasting capability?*

To isolate active causal reasoning from representation or population changes, World V6 keeps the **exact 6-entity, 8-dimensional orthogonally entangled observation interface and unsupervised entity binding** of [NEXUS World V2](nexus/world_v2.py) and [NEXUSOrganismV2](nexus/organism.py) (zero entity birth/death or architectural rewriting yet) and adds one isolated organ: [`nexus/world_hypotheses.py`](nexus/world_hypotheses.py).

```mermaid
flowchart LR
    Obs["Unordered Observations [6, 8]"] --> Bind["NEXUSOrganismV2 (Binding + Online Forecasting)"]
    Bind --> Ev["WorldEvidence (Bound Trajectories & Outcomes)"]
    Ev --> Pop["HypothesisPopulation (Auto-Discovered Chain, Fork + W_unknown)"]
    Pop --> Post["HypothesisPosterior P(W | D)"]
    Pop --> Pred["InterventionPredictor P(Y | do(a), w_i)"]
    Post --> Sel["ExperimentSelector: argmax EIG(a) - lambda_c C(a) - lambda_r R(a)"]
    Pred --> Sel
    Sel -->|"obs_row, delta_obs (Zero Oracle)"| Sim["NEXUSWorldV6 Actuator"]
    Sim -->|"Realized Outcome y_{t+2}"| Post
```

---

## 2. Exact Observational Equivalence in NEXUS World V6

[`nexus/world_v6.py`](nexus/world_v6.py) constructs three causal ground-truth worlds over a randomly assigned triad $(A, B, C)$ alongside a background causal pair $(D \xrightarrow{1} E)$ and independent distractor $F$:

| Ground-Truth Mode | Structural Mechanism for Target $C_t$ | Active Triad Edges | Observational Equivalence |
|---|---|---|---|
| **World A (`chain`)** | $0.55\,C_{t-1} + T_{BC} B_{t-1} + \epsilon_C$ | $A \xrightarrow{1} B \xrightarrow{1} C$ | Identical to `fork` & `unknown` |
| **World B (`fork`)** | $0.55\,C_{t-1} + (T_{BC} Q_{AB}) A_{t-2} + \epsilon_C$ | $A \xrightarrow{1} B,\; A \xrightarrow{2} C$ | Identical to `chain` & `unknown` |
| **World U (`unknown`)** | $0.55\,C_{t-1} - 0.85\,T_{BC} B_{t-1} + 1.85\,(T_{BC} Q_{AB}) A_{t-2} + \epsilon_C$ | Both $B \xrightarrow{1} C$ and $A \xrightarrow{2} C$ (antagonistic) | Identical to `chain` & `fork` |

Because $B_t = Q_{AB} A_{t-1}$ with orthogonal $Q_{AB} \in O(4)$ and zero latent process noise on $B$ (while equal additive sensor noise $\sigma_{\text{obs}}$ is applied in observation space to all six entities), all three modes yield **bit-for-bit identical passive trajectories** ($\max |X_{\text{chain}} - X_{\text{fork}}| = \max |X_{\text{chain}} - X_{\text{unknown}}| = 0.0$ across all 240 passive steps, verified in [`tests/test_world_v6.py`](tests/test_world_v6.py)). They diverge **exclusively** under `do(B)` interventions that sever $A \to B$.

---

## 3. Isolated Organ Architecture (`nexus/world_hypotheses.py`)

| Component | Responsibility |
|---|---|
| `WorldEvidence` | Records bound centered trajectories, intervention commands, costs, risks, and outcomes. |
| `WorldHypothesis` | Stores causal structure, conjugate Bayesian linear operators yielding full Gaussian predictive distributions $\mathcal{N}(\mu_i, (1 + \phi^T V \phi)\Sigma_{\text{aleatoric}})$, an exact errors-in-variables observational filter on passive data, Pearl graph mutilation under `do(w)`, and unit-trace off-manifold variance expansion for `W_unknown`. |
| `HypothesisPopulation` | Unsupervised discovery of the ambiguous triad $(u, w, v)$ and unambiguous background skeleton strictly from bound Stage A observations (`100%` discovery rate across all held-out seeds), spawning `{chain, fork, unknown}` (or `{chain, fork}` in `NoUnknown_Ablation`). |
| `HypothesisPosterior` | Maintains calibrated probabilities $P(W \mid D)$ and Shannon entropy $H(W \mid D)$ across Stages A, B, and C. |
| `InterventionPredictor` | Extracts empirical dynamical axes via per-slot SVD (zero access to $Q_{\text{obs}}$), proposes cost/risk-annotated candidates across all 6 entities plus `no_op`, and propagates full predictive distributions under `do(a)`. |
| `ExperimentSelector` | Maximizes $U(a) = \text{EIG}(a) - \lambda_c C(a) - \lambda_r R(a)$ via antithetic Monte Carlo over full multivariate Gaussians, and computes the pairwise full-distribution Jensen–Shannon divergence diagnostic $\text{JSD}_{\text{pair}}(a) = \sum_{i,j} p_i p_j D_{JS}(P_i \,\|\, P_j)$. |

### Two Empirical Revisions Made During Development (Evidence-Driven)

1. **Errors-in-Variables Stage A Collapse (Fixed)**: Initial testing on validation seed `501` revealed Stage A normalized entropy collapsing to `0.087` on passive data. Root cause: both $x_B(t-1)$ and $x_A(t-2)$ carry independent sensor noise around the same latent state, so naive single-parent residual regression created a shared-noise correlation (`+0.50`) and gave `W_unknown`'s averaged mean an accidental denoising advantage. Implementing the exact errors-in-variables joint observational filter (verified via paired MSE t-test) restored exact Stage A observational ignorance (`1.000`) while keeping full interventional separation under `do(B)`.
2. **High-Noise `W_unknown` Covariance Over-Inflation (Fixed via Validation Seeds `501–503`)**: In our 10x high-noise stress test (`dyn_std=0.45, obs_std=0.14`), the initial `W_unknown` prior accidentally multiplied a trace-4 covariance by `2.6` (total variance `10.4 d_off^2`), imposing an excessive 4D log-determinant Occam penalty that reduced noisy `unknown` accuracy to `0/3` on validation (`Brier=0.658`) and `2/6` on test (`Brier=0.445`). Normalizing `target_dyn_cov` to **unit trace** (`unknown_var_gain = 1.80`, physically $O(1)$ operator norm) with a neutral zero-effect interventional prior mean improved noisy validation accuracy to `9/9` (`Brier=0.002`) and generalized out-of-sample on held-out noisy test worlds to `17/18` (`94.4%`, `Unk=100%`, `Brier=0.059`, `ECE=0.069`).

---

## 4. Empirical Results (Held-Out Test Seeds `601–606`)

All methods share exact paired Stage A checkpoints (`obs_stage_steps=180`, `discovery_step=130`, `exp_stage_steps=72`, zero oracle access) across `6 seeds x 3 modes = 18` held-out test worlds.

### 4.1 Standard World V6 Suite — All 7 Required Metrics

| Method | Obs Ignorance ($H/\log K$, $\uparrow$) | Disc Acc All ($\uparrow$) | Chain/Fork Acc ($\uparrow$) | Unknown Acc ($\uparrow$) | Brier ($\downarrow$) | ECE ($\downarrow$) | Realized IG (nats, $\uparrow$) | Total Cost ($\downarrow$) | IG / Cost ($\uparrow$) | Struct F1 Pre $\to$ Post ($\uparrow$) | Obs Forecast nMSE ($\downarrow$) | Binding Acc ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full_NEXUS_V6** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **1.10** | 0.11 | **9.70** | 0.756 $\to$ **1.000** | 0.577 | **1.000** |
| **Passive_NEXUS** | **1.000** | 0.333 | 0.500 | 0.000 | 0.667 | **0.000** | 0.00 | **0.00** | 0.00 | 0.756 $\to$ 0.756 | **0.570** | **1.000** |
| **Random_Intervention** | **1.000** | 0.778 | 0.750 | 0.833 | 0.185 | 0.037 | 0.79 | 0.50 | 1.57 | 0.756 $\to$ 0.937 | **0.570** | **1.000** |
| **MeanOnly_Selector** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **1.10** | 0.13 | 8.28 | 0.756 $\to$ **1.000** | 0.579 | **1.000** |
| **NoUnknown_Ablation** | 0.976 | 0.667 | **1.000** | **0.000** | 0.667 | 0.333 | 0.68 | 0.11 | 5.98 | 0.894 $\to$ 0.952 | 0.577 | **1.000** |

**Key Takeaways (Standard Suite)**:
- **Calibrated Observational Ignorance**: Across 50 passive Stage A tracking steps, `Full_NEXUS_V6` maintains `1.000` normalized entropy (exact `1/3, 1/3, 1/3` posterior) without false correlation commitment.
- **Exact Mediator Targeting & Cost-Optimal Amplitude**: On `18/18` worlds (`100%`), Stage B selects `do(B)` at the lower-cost amplitude (`amp = 1.1`, `cost = 0.113`, `EIG = 1.090 nats`, `Pairwise JSD = 0.459 nats`) and stops immediately (`1.0` intervention total) via `U(a) < U(no_op) = 0`. `MeanOnly_Selector` blindly picks the higher-cost amplitude (`amp = 1.75`, `cost = 0.133`, `IG/cost = 8.28` vs **`9.70`**), and `Random_Intervention` spends **4.4x more cost** (`0.50`, `4.1` interventions) for lower accuracy (`77.8%`) and **6.2x worse efficiency** (`1.57 nats/cost`).
- **Mandatory Unknown-World Hypothesis**: Removing `W_unknown` (`NoUnknown_Ablation`) collapses accuracy on Unknown worlds to `0%`, inflating Brier score from `0.000` to `0.667` and ECE to `0.333` (confidently committing `P > 0.99` to a false mechanism).
- **Structural Recovery & Predictive Preservation**: Structural Edge F1 rises from `0.756` (ambiguous Stage A) to `1.000` across all 18 worlds (`1.000` on Chain/Fork, `1.000` on Unknown), while post-intervention observational forecasting (`nMSE = 0.577`) stays virtually unchanged relative to `Passive_NEXUS` (`0.570`, `Binding = 1.000`).

### 4.2 Stage B Role Diagnostics Across All 6 Entities (Held-Out Mean)

| Candidate Action | EIG(a) [nats] | Pairwise JSD Diagnostic [nats] | Cost $C(a)$ | Penalized Utility $U(a)$ |
|---|---:|---:|---:|---:|
| `do(B_Mediator)` | **1.0897** | **0.4591** | 0.113 | **+0.9767** |
| `no_op` (Passive) | 0.0000 | 0.0000 | 0.000 | 0.0000 |
| `do(A_Driver)` / `C` / `D` / `E` / `F` (each) | 0.0000 | 0.0000 | 0.113 | -0.1130 |

### 4.3 High-Noise Calibration Stress Test (`dyn_std = 0.45`, `obs_std = 0.14`, 18 Held-Out Worlds)

| Method | Obs Ignorance | Disc Acc All | Chain/Fork Acc | Unknown Acc | Brier ($\downarrow$) | ECE ($\downarrow$) | Active Interv. | IG / Cost | Struct F1 Post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full_NEXUS_V6** | **1.000** | **0.944** | 0.917 | **1.000** | **0.059** | 0.069 | 2.06 | 3.51 | **0.992** |
| **Passive_NEXUS** | **1.000** | 0.333 | 0.500 | 0.000 | 0.667 | **0.000** | 0.00 | 0.00 | 0.756 |
| **Random_Intervention** | **1.000** | 0.667 | 0.833 | 0.333 | 0.369 | 0.102 | 5.94 | 0.48 | 0.859 |
| **MeanOnly_Selector** | **1.000** | **0.944** | **1.000** | 0.833 | 0.111 | 0.060 | 1.50 | 4.18 | 0.974 |
| **NoUnknown_Ablation** | **1.000** | 0.667 | **1.000** | 0.000 | 0.665 | 0.330 | 1.22 | 4.26 | 0.887 |

Under **10x dynamical noise**, `Full_NEXUS_V6` automatically escalates from `1.0` to `2.06` sequential interventions when a single noisy intervention leaves residual uncertainty, achieving `94.4%` (`17/18`) accuracy, `100%` Unknown detection, and the best Brier calibration (`0.059`, nearly **2x better** than `MeanOnly_Selector`'s `0.111` and **11x better** than `NoUnknown_Ablation`'s `0.665`). Notably, on its single miss (`seed=601, fork`), `Full_NEXUS_V6` did not jump to `Chain` (`P=0.0006`) or 100% false certainty, instead reporting calibrated residual uncertainty (`P(unknown)=0.701, P(fork)=0.298`).

### 4.4 Equal-Mean Heteroscedastic & Unreliable-Prediction Benchmark (30 Trials)

| Method | Discrimination Acc ($\uparrow$) | Variance-Only Probe Rate ($\uparrow$) | Noisy-Mean Trap Rate ($\downarrow$) | Selected EIG | Selected Pairwise JSD | Realized IG | IG / Cost ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full_EIG** | **1.000** | **1.00** | **0.00** | **0.645** | **0.322** | **0.678** | **5.65** |
| **MeanOnly_Selector** | 0.500 | 0.00 | 1.00 | 0.012 | 0.006 | 0.008 | 0.07 |
| **Random_Intervention** | 0.700 | 0.47 | 0.53 | 0.307 | 0.153 | 0.321 | 2.67 |
| **Passive** | 0.500 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.00 |

When two competing worlds share **identical predicted means** ($\mu_1 = \mu_2 = 0$) under `var_probe` but distinct covariances ($\Sigma_1 = 0.08 I$ vs $\Sigma_2 = 2.20 I$), while `noisy_mean_trap` separates means ($\|\mu_1 - \mu_2\| = 1.6$) under unreliable variance ($\Sigma = 25 I$), `Full_EIG` achieves `100%` accuracy and `80x` higher efficiency (`5.65` vs `0.07`), whereas `MeanOnly_Selector` is fooled on `100%` of trials and performs at random chance (`50%`).

---

## 5. Visualizations

![Stage A -> B -> C Posterior & Entropy Trajectories (Seed 601)](results_v6/figures/v6_stage_trajectories.png)

![Stage B Action EIG/JSD Diagnostics & Heteroscedastic Benchmark](results_v6/figures/v6_action_eig_diagnostics.png)

![World V6 Comprehensive Benchmark Summary](results_v6/figures/v6_benchmark_summary.png)

---

## 6. Documented Limitations & Next Scientific Steps

To maintain strict scientific clarity, the following limitations remain in World V6:

1. **Linear-Gaussian Triad Scope**: `HypothesisPopulation` currently discovers linear-Gaussian chain-vs-fork triads (`lag 1 -> lag 1` vs `lag 2`). Generalizing to nonlinear mechanisms (World V5), 3+ parent synergistic interactions (World V4), and arbitrary multi-hop DAG hypothesis generation remains future work.
2. **Fixed Entity Population**: World V6 deliberately freezes entity count at $N = 6$ with bijective binding to isolate active causal reasoning. Open-ended entity birth, death, splitting, and merging (World V3) is not yet integrated.
3. **Unknown Mechanism Refinement**: When `W_unknown` wins, NEXUS reliably detects that reality violates both `Chain` and `Fork` and tests whether both triad parents are active, but it does not yet synthesize an arbitrary new nonlinear operator class from scratch (planned for structural/architectural evolution in World V8).
4. **High-Noise Sensitivity of `W_unknown` Prior Scale**: While unit-trace normalization (`unknown_var_gain = 1.80`) generalized well from validation (`501–503`) to held-out test (`601–606`), under extreme noise (`dyn_std=0.45`) 1 of 12 `chain/fork` worlds (`seed=601, fork`) was absorbed by `W_unknown` (`P=0.70`). Empirically adapting `unknown_var_gain` via hierarchical Bayes over multi-step interventional evidence is a clean next upgrade.
