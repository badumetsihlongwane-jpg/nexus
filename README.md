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

---

## Repository Structure

```text
nexus/
├── nexus/
│   ├── world_v2.py        # 6-entity non-stationary causal benchmark (NEXUS World V2)
│   ├── organism.py        # Repaired NEXUS V0.2/V0.3 multi-clock relational organism
│   ├── baselines.py       # Parameter-matched baselines (A. Fixed MLP, B. Std Capsule,
│   │                      #   C. Hebbian-Only, D. Capsule + Hebbian)
│   ├── metrics.py         # Vectorized evaluation suite & counterfactual do(·) probes
│   └── visualize.py       # Graph evolution, trajectory, and summary plotting
├── tests/
│   └── test_nexus_v02.py  # Automated Phase 1, Phase 2, and V0.3 invariant tests
├── docs/
│   └── PHASE1_AUDIT.md    # Code-level audit of the 10 defects in prototype_v01.py
├── results/
│   ├── csv/               # Per-seed, aggregated, ablation, and step-telemetry CSVs
│   ├── snapshots/         # JSON capsule-pool and summary snapshots
│   └── figures/           # Generated PNG visualizations
├── prototype_v01.py       # Original 3-entity prototype preserved for audit comparison
├── run_experiments.py     # Reproducible end-to-end benchmark & ablation runner
├── EXPERIMENT_REPORT.md   # Full scientific report documenting successes & limitations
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

See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) for the complete analysis across `easy`, `standard`, and `hard` difficulty tiers, all five architectural ablations (`NoRouting`, `NoHebbian`, `NoAntiCollapse`, `NoAdaptiveTimescales`, `NoLifecycle`), and documented limitations (including CPU step latency, precision–recall trade-offs, and indirect chain shortcuts from purely observational data).

---

## Quickstart & Reproduction

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run automated invariant tests (Phase 1, World V2, and V0.3 upgrades)
PYTHONPATH=. python tests/test_nexus_v02.py

# 3. Reproduce the full held-out test benchmark and ablation suite
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_experiments.py \
    --split test --workers 2 --out-dir results
```

To re-evaluate only NEXUS and its five ablations while reusing cached deterministic baseline runs:

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python run_experiments.py \
    --split test --workers 2 --reuse-baselines --out-dir results
```
