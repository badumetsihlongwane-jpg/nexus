# NEXUS — Multi-Timescale Relational Capsule Learning

**NEXUS** is a modular, multi-timescale relational learning architecture and causal benchmark suite for online discovery, tracking, and adaptation of causal relationships between continuous entities in non-stationary environments—without oracle entity IDs or oracle causal graphs.

---

## Overview

Real-world dynamical systems often present **unordered entity observations**, **delayed multi-parent causal interactions**, **hidden slow context**, **common-cause confounding**, **independent distractors**, and **abrupt regime shifts** (including disappearing and returning relationships). NEXUS addresses these challenges by separating entity representation, global context integration, and pairwise causal transformations across three distinct learning clocks:

- **Unsupervised Entity Binding**: Maps unordered incoming observations (`[6, 8]`) 1-to-1 to persistent internal entity slots via exact linear assignment (`solve_linear_assignment`) combining invariant slot signature prototypes and forward predictions.
- **Fast Clock — Entity Capsules (`BatchedEntityCapsules`)**: Learns centered latent entity representations and intrinsic self-dynamics from sliding-window observation-space forecasting (`Δx` prediction) regularized by live-batch **VICReg anti-collapse**.
- **Medium Clock — State Capsule (`StateCapsuleV2`)**: Integrates global multi-entity activity with explicit recurrent graph detachment ($O(1)$ autograd depth) using a dual-tap filter: responsive context gating modes ($c_0, c_1$) for context-dependent relational operators and a low-pass tap routed into a read-only **Context-Aware Baseline** (`ContextAwareBaseline`) for promotion testing.
- **Slow Clock — Relational Capsules (`RelationalCapsuleV2`)**:
  - Explicitly separates slow predictive weights ($W_{\text{pred}}$) from three-factor associative plasticity weights ($W_{\text{assoc}}$) driven by Oja-stabilized decaying synaptic **eligibility traces**.
  - Spawns `PROVISIONAL` multi-lag hypotheses ($\tau \in \{1, 2, 3\}$) via a residual cross-covariance screener calibrated against per-target null dispersion, promoting only when passing a 95% Lower Confidence Bound (`LCB`) utility test and beating the context-aware baseline.
  - Uses **hierarchical routing-by-agreement** (intra-edge softmax competition + independent inter-parent additive gates) and **conditional redundancy pruning** ($L(v \mid u_m)$ vs $L(v \mid u_m, u_k)$) to displace confounded proxy links.
  - Retains crystallized ($M_k \to 1$) capsules in an eviction-proof **Sleeping Regime Archive** (`regime_archive`) upon confirmed regime shocks, enabling fast **HMM Bayesian switching reactivation** when a previously learned regime returns.

- **Higher-Order Mechanism Organ & Reusable Template Library (`nexus/mechanisms.py`, World V4)**:
  - Upgrades from pairwise edges to first-class `MechanismCapsule` objects carrying all 8 structural components (participants, operator, gating condition, temporal lags, causal roles, predictive uncertainty, evidence, and lifecycle).
  - Extracts a shared unsupervised dynamical subspace via pooled SVD and runs joint self-AR + outlier-robust held-out BIC competition across `PAIRWISE`, `CONDITIONAL_GATE` (SVD-initialized Variable Projection identifying driver vs gate), `BILINEAR_SYNERGY` (discovering pure zero-marginal interactions), and `REUSED_TEMPLATE` (1-parameter few-shot transfer with validation gating that rejects negative transfer).
- **Active Causal Experimentation & Unified V4+V6 Mechanistic Hypotheses (`nexus/world_hypotheses.py`, Worlds V6 & V46)**:
  - Supports both structural graph ambiguity (World V6: mediated chain vs common-cause fork + `W_unknown`) and **unified V4+V6 mechanism-class ambiguity** (World V46: competing `MechanisticWorldHypothesis` models built directly from V4 `MechanismCapsule` objects—`PAIRWISE`, `CONDITIONAL_GATE`, `BILINEAR_SYNERGY` + `unknown`).
  - Uses exact errors-in-variables filtering / signature-orthogonal physical coordinates to maintain calibrated **observational ignorance** during Stage A, propagates analytical Jacobian + Gauss-Hermite threshold epistemic uncertainty during Stage B full-distribution EIG & pairwise $D_{JS}$ selection (choosing both *which entity* and *which direction* to intervene on), and commits the winning V4 `MechanismCapsule` directly into live forecasting & `MechanismTemplateLibrary`.

---

## Repository Structure

```text
nexus/
├── nexus/
│   ├── world_v2.py           # 6-entity non-stationary causal benchmark (NEXUS World V2)
│   ├── world_v4.py           # Higher-order synergy, conditional gating & reuse (World V4)
│   ├── world_v6.py           # Exact observationally-equivalent worlds (Chain, Fork, Unknown)
│   ├── world_v46.py          # Unified V4+V6: 4 observationally equivalent mechanism classes
│   ├── organism.py           # Repaired NEXUS V0.2/V0.3 multi-clock relational organism
│   ├── mechanisms.py         # World V4 MechanismCapsule organ & reusable template library
│   ├── world_hypotheses.py   # V6 & Unified V4+V6 MechanisticWorldHypothesis + EIG organ
│   ├── baselines.py          # Parameter-matched baselines (A-D) for World V2
│   ├── metrics.py            # Vectorized evaluation suite & counterfactual do(·) probes
│   ├── visualize.py          # World V2 graph evolution, trajectory, and summary plotting
│   ├── visualize_v4.py       # World V4 mechanism breakdown, efficiency & reuse plotting
│   ├── visualize_v6.py       # World V6 posterior, EIG/JSD, and benchmark visualizations
│   └── visualize_v46.py      # Unified V4+V6 4-world trajectories & direction EIG plots
├── tests/
│   ├── test_nexus_v02.py     # Automated Phase 1, Phase 2, and V0.3 invariant tests
│   ├── test_world_v4.py      # Pure synergy, gate suppression, role & reuse invariant tests
│   ├── test_world_v6.py      # Observational equivalence, variance-only EIG, & V6 E2E tests
│   └── test_world_v46.py     # Unified V4+V6 4-way equivalence & active commit E2E tests
├── docs/
│   └── PHASE1_AUDIT.md       # Code-level audit of the 10 defects in prototype_v01.py
├── results/                  # World V2 CSVs, JSON snapshots, and PNG figures
├── results_v4/               # World V4 CSVs, JSON snapshots, and PNG figures
├── results_v6/               # World V6 CSVs, JSON snapshots, and PNG figures
├── results_v46/              # Unified V4+V6 CSVs, JSON snapshots, and PNG figures
├── prototype_v01.py          # Original 3-entity prototype preserved for audit comparison
├── run_experiments.py        # Reproducible World V2 benchmark & ablation runner
├── run_world_v4.py           # Reproducible World V4 higher-order & template-reuse runner
├── run_world_v6.py           # Reproducible World V6 active-experimentation benchmark runner
├── run_world_v46.py          # Reproducible Unified V4+V6 benchmark runner (48 worlds)
├── EXPERIMENT_REPORT.md      # Full World V2 scientific report
├── WORLD_V4_REPORT.md        # Full World V4 higher-order mechanism discovery report
├── WORLD_V6_REPORT.md        # Full World V6 active causal experimentation report
├── WORLD_V46_REPORT.md       # Full Unified V4+V6 active mechanism discrimination report
└── requirements.txt
```

---

## Benchmark Results (Held-Out Test Split, Seeds `301–305`)

All models are evaluated under strict pre-step forward forecasting (`predict_next()` executes before `world.step()`), identical observation access, and comparable active parameter budgets (`~10.7k–14.2k` parameters) on **NEXUS World V2** (`standard` difficulty, $T = 1200$ steps, 12% dynamic slot shuffling):

| Model | Params | Overall $\Delta x$ nMSE ($\downarrow$) | Driven Targets nMSE ($\downarrow$) | Interventional `do(·)` nMSE ($\downarrow$) | Binding Acc ($\uparrow$) | Edge Prec ($\uparrow$) | Edge Rec ($\uparrow$) | Edge F1 ($\uparrow$) | Lag Acc ($\uparrow$) | Confound Reject ($\uparrow$) | Forgetting ($t=800$, $\downarrow$) | Retention Gain ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Fixed MLP** | 13,594 | 1.0851 | 1.1024 | 1.0092 | 0.220 | 0.451 | 0.054 | 0.068 | 0.80 | **0.971** | +0.016* | +0.041 |
| **B. Standard Capsule** | **10,656** | 0.8797 | 0.8374 | 0.8801 | **1.000** | **0.884** | 0.504 | 0.588 | 0.64 | 0.802 | +0.161 | +0.061 |
| **C. Hebbian-Only** | 14,208 | 1.1196 | 1.1394 | 1.0267 | 0.220 | 0.139 | 0.791 | 0.236 | 0.46 | 0.262 | +0.083* | -0.114 |
| **D. Capsule + Hebbian** | 11,784 | 0.8375 | 0.7871 | 0.7493 | **1.000** | 0.264 | **0.879** | 0.404 | 0.71 | 0.099 | +0.407 | +0.127 |
| **E. Full NEXUS** | 10,978 | **0.8102** | **0.6780** | **0.6469** | **1.000** | 0.830 | 0.741 | **0.768** | **1.00** | 0.652 | **+0.027** | **+0.520** |

*\*`FixedMLP` and `HebbianOnly` show low forgetting index solely because pre-shift error is already worse than the `1.0` zero-change persistence baseline.*

### Visual Highlights

![Causal Graph Evolution on Test Seed 301](results/figures/graph_evolution_nexus.png)

![Online Trajectories: Prediction Error, Regime Return at t=800, and Edge F1](results/figures/benchmark_trajectories.png)

![Benchmark and Architectural Ablations Summary](results/figures/benchmark_comparison.png)

See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) for the complete World V2 analysis across `easy`, `standard`, and `hard` difficulty tiers, all five architectural ablations, and documented limitations.

---

## World V6 Results — Active Causal Experimentation (Held-Out Seeds `601–606`)

Evaluated across **18 held-out observationally equivalent worlds** (`6 seeds × {chain, fork, unknown}`), **18 high-noise stress-test worlds** (`dyn_std=0.45, obs_std=0.14`), and a **30-trial heteroscedastic equal-mean benchmark** (zero oracle access; see [`WORLD_V6_REPORT.md`](WORLD_V6_REPORT.md)):

| Method | Obs Ignorance ($\uparrow$) | Disc Acc All ($\uparrow$) | Chain/Fork Acc ($\uparrow$) | Unknown Acc ($\uparrow$) | Brier ($\downarrow$) | ECE ($\downarrow$) | IG / Cost ($\uparrow$) | Struct F1 Pre $\to$ Post | Obs nMSE ($\downarrow$) | High-Noise Acc / Brier | Heteroscedastic Equal-Mean Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full_NEXUS_V6** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | **9.70** | 0.756 $\to$ **1.000** | 0.577 | **0.944** / **0.059** | **1.000** |
| **Passive_NEXUS** | **1.000** | 0.333 | 0.500 | 0.000 | 0.667 | **0.000** | 0.00 | 0.756 $\to$ 0.756 | **0.570** | 0.333 / 0.667 | 0.500 |
| **Random_Intervention** | **1.000** | 0.778 | 0.750 | 0.833 | 0.185 | 0.037 | 1.57 | 0.756 $\to$ 0.937 | **0.570** | 0.667 / 0.369 | 0.700 |
| **MeanOnly_Selector** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **0.000** | 8.28 | 0.756 $\to$ **1.000** | 0.579 | **0.944** / 0.111 | 0.500 |
| **NoUnknown_Ablation** | 0.976 | 0.667 | **1.000** | **0.000** | 0.667 | 0.333 | 5.98 | 0.894 $\to$ 0.952 | 0.577 | 0.667 / 0.665 | — |

![World V6 Stage A -> B -> C Posterior & Entropy Trajectories](results_v6/figures/v6_stage_trajectories.png)

![World V6 Benchmark Summary](results_v6/figures/v6_benchmark_summary.png)

---

## World V4 Results — Higher-Order Mechanisms & Template Reuse (Held-Out Seeds `801–806`)

Evaluated across **6 held-out worlds** testing simultaneous pure bilinear synergy (`R2`, zero pairwise marginals), asymmetric conditional threshold gating (`R3`), pure additive two-parent control (`R4`), and distractor rejection (`R5`), plus **positive (`reuse_match`) and negative (`reuse_mismatch`) few-shot template-reuse controls** (all methods achieve `1.000` binding accuracy; see [`WORLD_V4_REPORT.md`](WORLD_V4_REPORT.md)):

| Method | Overall nMSE ($\downarrow$) | R2 Synergy nMSE | R3 CondGate nMSE | R4 Additive nMSE | 4-Way Type Acc ($\uparrow$) | HO F1 ($\uparrow$) | Driver-vs-Gate Role Acc | Add. False-Syn Reject | `do`-Synergy nMSE | `do`-CondGate nMSE | Active Params | Gain / 1k Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NEXUS_V4_Full** | **0.394** | 0.055 | **0.046** | **0.022** | **1.000** | **1.000** | **1.000** | **1.000** | 0.032 | **0.014** | **404** | **2.38** |
| **NEXUS_V03_Pairwise** | 0.713 | 0.948 | 0.801 | 0.235 | 0.667 | 0.000 | 0.000 | **1.000** | 0.927 | 0.705 | 10,535 | 0.04 |
| **NoCondGate_Ablation** | 0.405 | 0.055 | 0.140 | **0.022** | 0.833 | **1.000** | 0.000 | **1.000** | 0.032 | 0.170 | 510 | 1.84 |
| **DenseBilinear_NoLifecycle** | 0.617 | **0.045** | 0.143 | 0.025 | 0.167 | 0.500 | 0.000 | 0.000 | **0.023** | 0.171 | 1,166 | 0.81 |
| **Bound_MLP_Baseline** | 1.131 | 1.463 | 0.889 | 0.361 | 0.000 | 0.000 | 0.000 | 0.000 | 1.229 | 0.619 | 13,642 | 0.01 |

**Template Reuse (`reuse_match` / `reuse_mismatch`, `t_onset=240`)**: `V4_TemplateReuse` achieves **`0.199` few-shot nMSE** in **`16.0` steps** (`100%` template adoption) vs **`1.409` few-shot nMSE** and **`71.0` steps** for `V4_ColdStart_NoReuse`, while rejecting **`100%` (`6/6`)** of incompatible operators on `reuse_mismatch` with zero negative transfer.

![World V4 Per-Mechanism Error & Counterfactual Probes](results_v4/figures/v4_mechanism_breakdown.png)

![World V4 Few-Shot Template Reuse vs Negative-Transfer Control](results_v4/figures/v4_template_reuse_curves.png)

---

## Unified V4 + V6 Results (World V46) — Active Mechanism Discrimination (48 Held-Out Worlds)

Unifies V4 `MechanismCapsule` objects directly inside V6 `MechanisticWorldHypothesis` populations across **24 standard** and **24 high-noise** held-out worlds (`seeds 1001–1006 × {pairwise, conditional_gate, bilinear_synergy, unknown}`; zero oracle access; see [`WORLD_V46_REPORT.md`](WORLD_V46_REPORT.md)):

| Method | Obs Ignorance | Acc All (24) | Acc 3 Explicit (18) | Acc Unknown (6) | Bg `D->E` Pairwise | Brier ($\downarrow$) | IG / Cost ($\uparrow$) | Post-Commit `do(B=-mu)` nMSE ($\downarrow$) | High-Noise Acc / Brier (24) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unified_NEXUS_V46** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | **13.28** | **0.114** | **1.000** / **0.000** |
| **Passive_V4_Only** | **1.000** | 0.250 | 0.333 | 0.000 | **1.000** | 0.750 | 0.00 | 2.199 | 0.250 / 0.750 |
| **Random_Intervention** | **1.000** | 0.875 | 0.944 | 0.667 | 0.958 | 0.137 | 4.49 | **0.114** | 0.792 / 0.261 |
| **WrongDir_BoostPos** | **1.000** | 0.500 | 0.667 | 0.000 | 0.333 | 0.625 | 2.36 | 1.298 | 0.500 / 0.625 |
| **NoUnknown_Ablation** | **1.000** | 0.750 | **1.000** | 0.000 | **1.000** | 0.500 | 10.51 | **0.114** | 0.750 / 0.495 |

![Unified V4+V6 4-World Posterior & Entropy Trajectories](results_v46/figures/v46_four_world_trajectories.png)

![Unified V4+V6 Stage B Entity & Direction EIG Diagnostics](results_v46/figures/v46_action_direction_eig.png)

---

## Quickstart & Reproduction

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated invariant tests (V0.3, World V4, World V6, and Unified V4+V6)
PYTHONPATH=. python tests/test_nexus_v02.py
PYTHONPATH=. python tests/test_world_v4.py
PYTHONPATH=. python tests/test_world_v6.py
PYTHONPATH=. python tests/test_world_v46.py

# 3. Reproduce the World V2 held-out benchmark and ablation suite
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_experiments.py \
    --split test --workers 2 --out-dir results

# 4. Reproduce the World V4 higher-order mechanism & template-reuse suite
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_world_v4.py \
    --workers 2 --out-dir results_v4

# 5. Reproduce the World V6 active causal experimentation suite
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_world_v6.py \
    --workers 2 --out-dir results_v6

# 6. Reproduce the Unified V4+V6 (World V46) 48-world benchmark suite
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_world_v46.py \
    --workers 2 --out-dir results_v46
```

To re-evaluate only NEXUS and its five ablations while reusing cached deterministic baseline runs:

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_experiments.py \
    --split test --workers 2 --reuse-baselines --out-dir results
```
