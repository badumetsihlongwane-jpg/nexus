# NEXUS World V4 — Higher-Order Causality, Conditional Gating & Reusable Mechanisms Report

## 1. Research Question & Experimental Scope

**Question**: *Can NEXUS move beyond pairwise relational edges to discover, classify, and reuse higher-order and conditional causal mechanisms—where three or more entities jointly determine an outcome—while accurately distinguishing pure synergy, asymmetric conditional gating, additive two-parent summation, and noise distractors under zero oracle access?*

World V4 preserves the **6-entity, 8-dimensional orthogonally entangled observation interface and dynamic row shuffling** of [NEXUS World V2](nexus/world_v2.py) and [World V6](nexus/world_v6.py), reusing `NEXUSOrganismV2`'s unsupervised identity binding while introducing one isolated mechanism organ: [`nexus/mechanisms.py`](nexus/mechanisms.py).

```mermaid
flowchart LR
    Obs["Unordered Observations [6, 8]"] --> Bind["NEXUSOrganismV2 Unsupervised Binding"]
    Bind --> Sub["SharedSubspaceProjector (Pooled SVD -> R^4)"]
    Sub --> Eng["MechanismDiscoveryEngine (Joint Self-AR + Held-Out BIC)"]
    Eng --> Caps["MechanismCapsules (Pairwise, CondGate VarPro, Bilinear Synergy, Reused Template)"]
    Caps --> Lib["MechanismTemplateLibrary (Crystallized Cores + Reject Tracking)"]
    Lib -->|"1-Param Few-Shot Gain + Validation Gate"| Eng
```

---

## 2. Benchmark World Design (`nexus/world_v4.py`)

Six randomly permuted entities rotated by an unknown orthogonal sensor matrix $Q_{\text{obs}} \in O(8)$ (with 10% dynamic row shuffling) test all four causal archetypes simultaneously:

| Semantic Role | Ground-Truth Generating Law | What It Tests |
|---|---|---|
| `R0_DriverA`, `R1_DriverB` | Independent zero-mean symmetric autonomous drivers | Shared parents for `R2`, `R3`, and `R4` |
| `R2_SynergyTarget` | $0.45\,z_C + T_{\text{syn}}((U_A z_A) \odot (U_B z_B)) + \epsilon_C$ | **Pure Bilinear Synergy**: marginal pairwise $R^2(A \to C) \approx 0$ and $R^2(B \to C) \approx 0$, yet joint $R^2 > 0.95$! |
| `R3_CondTarget` | $0.48\,z_D + \sigma(6 v_{\text{gate}}^T z_B)\cdot(T_{AD} z_A) + \epsilon_D$ | **Conditional Threshold Gating**: asymmetric roles (`A` = 4D content driver, `B` = scalar ON/OFF suppressing gate). |
| `R4_AdditiveCtrl` | $0.48\,z_E + T_{AE} z_A + T_{BE} z_B + \epsilon_E$ | **Pure Additive Control**: same parents `{A, B}` with zero higher-order interaction—tests false-synergy rejection! |
| `R5_Distractor` | Independent AR noise (`discovery`), OR emerging `(R2, R4) -> R5` synergy at $t=240$ (`reuse_match` / `reuse_mismatch`) | Distractor rejection (`discovery`), few-shot template reuse (`reuse_match`), and negative-transfer resistance (`reuse_mismatch`). |

---

## 3. Mechanism Organ Architecture (`nexus/mechanisms.py`)

Each `MechanismCapsule` carries all eight structural components: **Participants** (`src_slots`, `dst_slot`, `driver_slot`, `gate_slot`), **Operator** (pairwise linear, conditional sigmoid-gated linear, bilinear Kronecker, or frozen template core + scalar gain adapter), **Conditions** (`gate_vec`, `gate_bias`, `gate_steepness`), **Temporal Structure** (`lags`), **Directionality** (explicit `roles` map), **Uncertainty** (`noise_cov`, `param_cov`, `confidence`), **Evidence** (`val_r2_gain`, `delta_bic`, `supported_steps`, `contradicted_steps`), and **Lifecycle** (`PROVISIONAL -> ESTABLISHED -> DORMANT / INVALIDATED`).

### Three Evidence-Driven Scientific Revisions Made During Development

1. **Joint Self-AR + Mechanism Fitting (Eliminating Omitted-Variable Bias)**: Fitting unconditional self-AR(1) before mechanism operators caused autocorrelated drivers `(A, B)` to leak ~25% of their variance into `A_self`, capping synergy $R^2$ at `0.81–0.85`. Jointly estimating `[A_self, b_self]` alongside every candidate mechanism (including inside Variable Projection for `CONDITIONAL_GATE`) raised joint synergy $R^2$ from `0.84` to `> 0.95` and slashed counterfactual error to `0.014–0.032`.
2. **Apples-to-Apples Isotropic Self-AR Baseline for Short Few-Shot Windows**: On 15-step training windows during periodic rescreening, an overfitted 20-parameter full self-AR baseline allowed a 2-parameter isotropic self-AR + template to win on distractor `R5` even with `gain ~ 0`. Comparing `REUSED_TEMPLATE` against the identical isotropic self-AR baseline (`gain = 0`) eliminated all false positives on `R5_Distractor` (`100%` distractor rejection).
3. **Outlier-Robust Validation BIC (`0.5 * cov_train + 0.5 * cov_val_emp`)**: Under heavy-tailed product synergy on `R5` emergence, a single validation outlier exploded thin-tail training Gaussian log-likelihood to `-3619` nats despite an 82% MSE drop (`1.31 -> 0.24`), blocking cold-start recovery (`SynRec = 0.00/0.33`). Blending training and empirical validation residual covariances restored `100%` cold-start recovery on `reuse_match` and `83%` (`5/6`) on `reuse_mismatch` while preserving `100%` false-synergy and false-transfer rejection.

---

## 4. Empirical Results (Held-Out Test Seeds `801–806`)

### 4.1 Suite 1 — Higher-Order Mechanism Discovery, Counterfactual Probes & Efficiency

All 5 architectures achieve **`1.000` entity binding accuracy** under 10% dynamic row shuffling (including `Bound_MLP_Baseline`, which receives the exact same unsupervised slot matcher as NEXUS). Post-discovery observational forecasting is evaluated strictly pre-step on `t = 181..360`; counterfactual `do`-probes run on cloned worlds at `t = 340`.

| Method | Overall nMSE ($\downarrow$) | R2 Synergy nMSE ($\downarrow$) | R3 CondGate nMSE ($\downarrow$) | R4 Additive nMSE ($\downarrow$) | R5 Distractor nMSE ($\downarrow$) | 4-Way Type Acc ($\uparrow$) | HO Prec / Rec / F1 ($\uparrow$) | Driver-vs-Gate Role Acc ($\uparrow$) | Add. False-Syn Reject ($\uparrow$) | `do`-Synergy nMSE ($\downarrow$) | `do`-CondGate nMSE ($\downarrow$) | Gate Suppress Ratio ($\uparrow$) | Active Params | Gain / 1k Params ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NEXUS_V4_Full** | **0.394** | 0.055 | **0.046** | **0.022** | **0.682** | **1.000** | **1.000 / 1.000 / 1.000** | **1.000** | **1.000** | 0.032 | **0.014** | **50.00+** (`100%`) | **404** | **2.38** |
| **NEXUS_V03_Pairwise** | 0.713 | 0.948 | 0.801 | 0.235 | 0.746 | 0.667 | 0.000 / 0.000 / 0.000 | 0.000 | **1.000** | 0.927 | 0.705 | 0.84 (`0%`) | 10,535 | 0.04 |
| **NoCondGate_Ablation** | 0.405 | 0.055 | 0.140 | **0.022** | **0.682** | 0.833 | **1.000 / 1.000 / 1.000** | 0.000 | **1.000** | 0.032 | 0.170 | 3.90 (`100%`) | 510 | 1.84 |
| **DenseBilinear_NoLifecycle** | 0.617 | **0.045** | 0.143 | 0.025 | 1.144 | 0.167 | 0.333 / **1.000** / 0.500 | 0.000 | 0.000 | **0.023** | 0.171 | 3.87 (`100%`) | 1,166 | 0.81 |
| **Bound_MLP_Baseline** | 1.131 | 1.463 | 0.889 | 0.361 | 1.425 | 0.000 | 0.000 / 0.000 / 0.000 | 0.000 | 0.000 | 1.229 | 0.619 | 1.26 (`0%`) | 13,642 | 0.01 |

**Key Takeaways (Discovery Suite)**:
- **Pairwise Learners Fail on Pure Synergy & Conditional Gating**: `NEXUS_V03_Pairwise` scores `0.948` nMSE on `R2` (nearly zero gain over persistence), `0.801` on `R3`, `0.000` Higher-Order F1, and `0.84` gate suppression ratio. `NEXUS_V4_Full` reduces `R2` error **17x** (`0.055`), `R3` error **17x** (`0.046`), and counterfactual `do`-CondGate error **50x** (`0.014` vs `0.705`).
- **Explicit Conditional Gating Beats Generic Bilinear**: Removing dedicated `CONDITIONAL_GATE` (`NoCondGate_Ablation`) degrades `R3` observational error **3x** (`0.140` vs `0.046`), degrades counterfactual `do(B=ON/OFF)` error **12x** (`0.170` vs `0.014`), collapses gate suppression ratio from `>50x` to `3.90x`, and loses all driver-vs-gate role identification (`0.000` vs `1.000`).
- **Lifecycle/BIC Pruning Prevents False Synergy & Overfitting**: `DenseBilinear_NoLifecycle` achieves low error on `R2` (`0.045`) only by fitting higher-order interactions blindly to every target—collapsing higher-order precision to `0.333`, false-synergy rejection on `R4` to `0.000`, and degrading distractor `R5` error to `1.144` (worse than persistence!).
- **Strong Entity-Bound MLP Fails Out-of-Distribution & Online**: Even with `1.000` binding accuracy and `13,642` parameters (`33.8x` more active inference parameters than `NEXUS_V4_Full`'s `404`), online sliding-window `Bound_MLP_Baseline` fails on synergy (`1.463` obs, `1.229` `do`-probe) and conditional gate suppression (`supR = 1.26`). *(Note: `NEXUS_V4_Full` uses `NEXUSOrganismV2`'s ~10.5k warm-start parameters during steps `1..180` before crystallizing into `404` active post-discovery inference parameters.)*

### 4.2 Suite 2 — Few-Shot Mechanism Template Reuse & Negative-Transfer Control (`t_onset = 240`, Seeds `801–806`)

| Mode | Method | Few-Shot `R5` nMSE (`+18..+55`, $\downarrow$) | Late `R5` nMSE (`+70..+120`, $\downarrow$) | Template Adopted Rate | Synergy Recovered Rate | Mean Steps to Discover ($\downarrow$) |
|---|---|---:|---:|---:|---:|---:|
| **`reuse_match`** (Same Core, New Pair `(R2,R4)->R5`) | **V4_TemplateReuse** | **0.199** | **0.174** | **1.00** (`6/6`) | **1.00** (`6/6`) | **16.0** |
| **`reuse_match`** | **V4_ColdStart_NoReuse** | 1.409 | 0.502 | 0.00 | **1.00** (`6/6`) | 71.0 |
| **`reuse_match`** | **NEXUS_V03_Pairwise** | 1.070 | 1.023 | 0.00 | 0.00 | 120.0 |
| **`reuse_mismatch`** (New Orthogonal Core — Negative Control) | **V4_TemplateReuse** | 1.439 | **0.810** | **0.00** (`0/6` false) | **0.83** (`5/6`) | **87.0** |
| **`reuse_mismatch`** | **V4_ColdStart_NoReuse** | 1.439 | **0.810** | 0.00 | **0.83** (`5/6`) | **87.0** |
| **`reuse_mismatch`** | **NEXUS_V03_Pairwise** | 1.038 | 1.066 | 0.00 | 0.00 | 120.0 |

On **`reuse_match`**, reusing the crystallized `BILINEAR_SYNERGY` core with a single adapted scalar gain identifies the emerging mechanism on `(R2, R4) -> R5` **4.4x faster** (`16.0` vs `71.0` steps) with **7.1x lower few-shot error** (`0.199` vs `1.409`). On **`reuse_mismatch`**, held-out validation gating rejects the incompatible template on **`6/6` (`100%`) seeds**—exhibiting **zero negative transfer** and matching cold-start recovery bit-for-bit.

---

## 5. Visualizations

![Per-Mechanism Forecast Error & Counterfactual Interventional Probes](results_v4/figures/v4_mechanism_breakdown.png)

![Structural Mechanism Recovery & Architecture Efficiency](results_v4/figures/v4_structure_and_efficiency.png)

![Few-Shot Mechanism Template Reuse vs Negative-Transfer Resistance](results_v4/figures/v4_template_reuse_curves.png)

---

## 6. Documented Limitations & Next Scientific Steps

1. **Same-Frame Physical Basis for Parametric Template Reuse**: `MechanismTemplateLibrary` achieves 1-parameter transfer because all 6 entities share the same sensor projection $Q_{\text{obs}}$, allowing pooled SVD to recover a shared dynamical coordinate frame up to one global rotation. Transferring a template across *different worlds with unrelated observation rotations* (World V7: Structural Transfer) will require learning a lightweight orthogonal alignment adapter $R \in O(r)$ rather than a single scalar gain.
2. **Batch Warm-Start + Periodic Rescreening vs Fully Incremental Online Updates**: While `MechanismDiscoveryEngine` discovers mechanisms in `<20 ms` per pass without oracle timestamps, cold-start 64-parameter bilinear discovery on `reuse_mismatch` still needed ~87 steps on average (and missed 1 of 6 seeds within the 120-step post-onset horizon). Factorized low-rank online updates or active interventional probing (combining World V4 mechanisms with World V6 `ExperimentSelector`!) could accelerate novel mechanism discovery further.
3. **Lag-1 Higher-Order Screening & 3-Entity Arity**: Current higher-order screening evaluates lag-1 entity pairs (`(u, w) -> v`, 3 entities total). Supporting heterogeneous multi-lag higher-order interactions (`(u_{t-1}, w_{t-2}) -> v_t`), hidden unobserved gating contexts (World V5), and open-ended entity populations (World V3) remain next benchmarks.
