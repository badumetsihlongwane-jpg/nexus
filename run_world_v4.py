"""Reproducible Benchmark, Ablation & Template-Reuse Runner for NEXUS World V4.

Evaluates 5 architectures across 6 held-out test worlds (seeds 801..806) with ZERO oracle
leakage:
  1. NEXUS_V4_Full              (Pairwise + CondGate VarPro + Bilinear Synergy + BIC + Templates)
  2. NEXUS_V03_Pairwise         (Existing V0.3 pairwise-only relational capsule organism)
  3. NoCondGate_Ablation        (V4 without explicit CONDITIONAL_GATE mechanism)
  4. DenseBilinear_NoLifecycle  (V4 fitting unpruned dense linear + bilinear on every target)
  5. Bound_MLP_Baseline         (13.6k black-box MLP given the exact same unsupervised binding!)

Plus Suite 2 — Few-Shot Mechanism Template Reuse & Negative Transfer Control on
'reuse_match' and 'reuse_mismatch' across all 6 held-out seeds (801..806).

Exports:
  - results_v4/csv/world_v4_per_seed.csv
  - results_v4/csv/world_v4_summary.csv
  - results_v4/csv/world_v4_reuse_summary.csv
  - results_v4/snapshots/world_v4_results.json
  - results_v4/figures/v4_mechanism_breakdown.png
  - results_v4/figures/v4_structure_and_efficiency.png
  - results_v4/figures/v4_template_reuse_curves.png
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus.mechanisms import NEXUSMechanismOrganism
from nexus.organism import NEXUSConfig, NEXUSOrganismV2, solve_linear_assignment
from nexus.visualize_v4 import (
    plot_mechanism_breakdown,
    plot_structure_and_efficiency,
    plot_template_reuse_curves,
)
from nexus.world_v4 import NEXUSWorldV4, WORLD_V4_SEEDS, WorldV4Config, WorldV4Mode


def _set_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)


# =====================================================================
# STRONG BLACK-BOX BASELINE: ENTITY-BOUND MLP (~13.6k PARAMS)
# =====================================================================
class BoundMLPBaseline(nn.Module):
    """Strong black-box MLP given the EXACT SAME unsupervised entity slot binding as NEXUS
    so performance gaps isolate causal mechanism discovery, sample efficiency, and
    interventional generalization—not observation row shuffling!
    """

    def __init__(self, num_entities: int = 6, obs_dim: int = 8, lr: float = 0.0040, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.num_entities = num_entities
        self.obs_dim = obs_dim
        self.flat_dim = num_entities * obs_dim  # 48

        # Input: [x_cent(t-1), dx(t-1), dx(t-2)] -> 144 dims; 13,594 params total
        in_dim = self.flat_dim * 3
        self.fc1 = nn.Linear(in_dim, 58)
        self.fc2 = nn.Linear(58, 48)
        self.fc3 = nn.Linear(48, self.flat_dim)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

        self._slot_prototypes: Optional[torch.Tensor] = None
        self._last_row_to_slot: torch.Tensor = torch.arange(num_entities, dtype=torch.long)
        self._last_pred_slot_obs: Optional[torch.Tensor] = None
        self._raw_hist: List[torch.Tensor] = []
        self._cent_hist: List[torch.Tensor] = []
        self._feat_buf: List[torch.Tensor] = []
        self._targ_buf: List[torch.Tensor] = []

    def observe_initial(self, obs_0: torch.Tensor) -> None:
        x0 = obs_0.detach().clone()
        self._slot_prototypes = x0.clone()
        self._last_row_to_slot = torch.arange(self.num_entities, dtype=torch.long)
        self._last_pred_slot_obs = None
        self._raw_hist = [x0.clone() for _ in range(4)]
        self._cent_hist = [torch.zeros_like(x0) for _ in range(4)]
        self._feat_buf.clear()
        self._targ_buf.clear()

    def _bind(self, obs_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._slot_prototypes is not None
        diff_p = obs_t.unsqueeze(1) - self._slot_prototypes.unsqueeze(0)
        cost = 0.65 * torch.sum(diff_p * diff_p, dim=-1)
        if self._last_pred_slot_obs is not None:
            diff_pr = obs_t.unsqueeze(1) - self._last_pred_slot_obs.unsqueeze(0)
            cost = cost + 0.35 * torch.sum(diff_pr * diff_pr, dim=-1)
        r2s = solve_linear_assignment(cost)
        s2r = torch.argsort(r2s)
        bound_raw = obs_t[s2r].clone()
        self._slot_prototypes = 0.95 * self._slot_prototypes + 0.05 * bound_raw
        self._last_row_to_slot = r2s
        return bound_raw, bound_raw - self._slot_prototypes

    def _build_feat(self) -> torch.Tensor:
        xc1 = self._cent_hist[-1]
        dx1 = self._raw_hist[-1] - self._raw_hist[-2]
        dx2 = self._raw_hist[-2] - self._raw_hist[-3]
        return torch.cat([xc1, dx1, dx2], dim=-1).reshape(-1)

    def _forward_delta(self, inp: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(inp))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)

    def predict_next(self) -> torch.Tensor:
        with torch.no_grad():
            delta = self._forward_delta(self._build_feat()).reshape(self.num_entities, self.obs_dim)
            pred_slot = self._raw_hist[-1] + delta
        self._last_pred_slot_obs = pred_slot.clone()
        return pred_slot[self._last_row_to_slot].clone()

    def update(self, obs_t: torch.Tensor) -> Dict[str, float]:
        x_raw, x_cent = self._bind(obs_t.detach())
        feat = self._build_feat()
        dx_true = (x_raw - self._raw_hist[-1]).reshape(-1)

        self._feat_buf.append(feat.detach())
        self._targ_buf.append(dx_true.detach())
        if len(self._feat_buf) > 24:
            self._feat_buf.pop(0)
            self._targ_buf.pop(0)

        X_b = torch.stack(self._feat_buf, dim=0)
        Y_b = torch.stack(self._targ_buf, dim=0)
        pred_b = self._forward_delta(X_b)
        loss = F.mse_loss(pred_b, Y_b)

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.5)
        self.opt.step()

        self._raw_hist.append(x_raw)
        self._cent_hist.append(x_cent)
        if len(self._raw_hist) > 6:
            self._raw_hist.pop(0)
            self._cent_hist.pop(0)
        return {"loss": float(loss.detach().item())}

    def get_last_row_to_slot(self) -> torch.Tensor:
        return self._last_row_to_slot.clone()

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()) + self.num_entities * self.obs_dim)


# =====================================================================
# EVALUATION HELPERS (ALIGNMENT, STRUCTURE & COUNTERFACTUAL DO-PROBES)
# =====================================================================
def _fit_slot_alignment(
    r2s_hist: List[torch.Tensor],
    perm_hist: List[torch.Tensor],
    n: int = 6,
) -> Tuple[torch.Tensor, float]:
    counts = torch.zeros(n, n, dtype=torch.float32)
    for r2s, perm in zip(r2s_hist, perm_hist):
        for r in range(n):
            counts[int(perm[r].item()), int(r2s[r].item())] += 1.0
    c2s = solve_linear_assignment(-counts)
    matched = sum(float(counts[c, int(c2s[c].item())].item()) for c in range(n))
    return c2s, matched / (float(counts.sum().item()) + 1e-8)


def _extract_model_mechanisms(model: object, c2s: torch.Tensor) -> Dict[int, Dict[str, object]]:
    """Extracts canonical-indexed inferred mechanism summaries for any tested architecture."""
    s2c = {int(c2s[c].item()): c for c in range(6)}

    if isinstance(model, NEXUSMechanismOrganism):
        slot_sum = model.get_target_mechanism_summary()
        out: Dict[int, Dict[str, object]] = {}
        for slot_v, info in slot_sum.items():
            cv = s2c[slot_v]
            parents_c = tuple(sorted(s2c[s] for s in info["parents"]))  # type: ignore[arg-type]
            drv_c = s2c[info["driver"]] if info["driver"] is not None else None  # type: ignore[index]
            gate_c = s2c[info["gate"]] if info["gate"] is not None else None  # type: ignore[index]
            out[cv] = {
                "mech_type": info["mech_type"],
                "parents": parents_c,
                "driver": drv_c,
                "gate": gate_c,
                "reused_template": info["reused_template"],
            }
        return out

    if isinstance(model, NEXUSOrganismV2):
        adj, _ = model.get_internal_adjacency()
        out = {}
        for cv in range(6):
            sv = int(c2s[cv].item())
            parents_c = tuple(
                sorted(
                    cu for cu in range(6)
                    if cu != cv and float(adj[int(c2s[cu].item()), sv].item()) >= 0.45
                )
            )
            out[cv] = {
                "mech_type": "PAIRWISE_ADD" if parents_c else "NONE",
                "parents": parents_c,
                "driver": None,
                "gate": None,
                "reused_template": False,
            }
        return out

    # Black-box MLP provides no mechanism discovery
    return {
        cv: {"mech_type": "BLACKBOX", "parents": (), "driver": None, "gate": None, "reused_template": False}
        for cv in range(6)
    }


def _evaluate_structure(
    inferred: Dict[int, Dict[str, object]],
    oracle_mechs: Dict[int, object],
    role_to_canon: Dict[str, int],
) -> Dict[str, float]:
    """Computes 4-way mechanism type accuracy, higher-order Precision/Recall/F1,
    driver-vs-gate role accuracy on R3, and false-synergy rejection on R4 & R5.
    """
    type_hits = 0
    ho_tp = ho_fp = ho_fn = 0

    for cv, gt in oracle_mechs.items():
        inf = inferred[cv]
        gt_type = gt.mech_type
        inf_type = inf["mech_type"]
        gt_parents = tuple(sorted(gt.parents_canonical))
        inf_parents = tuple(sorted(inf["parents"]))

        # Exact 4-way mechanism type + parent-set match
        if inf_type == gt_type and inf_parents == gt_parents:
            type_hits += 1

        is_gt_ho = gt_type in ("BILINEAR_SYNERGY", "CONDITIONAL_GATE")
        is_inf_ho = inf_type in ("BILINEAR_SYNERGY", "CONDITIONAL_GATE")
        if is_gt_ho and is_inf_ho and inf_parents == gt_parents:
            ho_tp += 1
        elif is_inf_ho and (not is_gt_ho or inf_parents != gt_parents):
            ho_fp += 1
        elif is_gt_ho and (not is_inf_ho or inf_parents != gt_parents):
            ho_fn += 1

    ho_prec = ho_tp / float(ho_tp + ho_fp) if (ho_tp + ho_fp) > 0 else 0.0
    ho_rec = ho_tp / float(ho_tp + ho_fn) if (ho_tp + ho_fn) > 0 else 0.0
    ho_f1 = (2.0 * ho_prec * ho_rec / (ho_prec + ho_rec)) if (ho_prec + ho_rec) > 1e-8 else 0.0

    # Driver-vs-Gate role attribution on R3_CondTarget
    eA = role_to_canon["R0_DriverA"]
    eB = role_to_canon["R1_DriverB"]
    eD = role_to_canon["R3_CondTarget"]
    eE = role_to_canon["R4_AdditiveCtrl"]
    eF = role_to_canon["R5_Distractor"]

    inf_d = inferred[eD]
    gate_role_acc = (
        1.0
        if (inf_d["mech_type"] == "CONDITIONAL_GATE" and inf_d["driver"] == eA and inf_d["gate"] == eB)
        else 0.0
    )

    # False-synergy rejection on R4_AdditiveCtrl and R5_Distractor (not assigned higher-order)
    inf_e = inferred[eE]
    inf_f = inferred[eF]
    rej_e = 1.0 if (inf_e["mech_type"] == "PAIRWISE_ADD") else 0.0
    rej_f = 1.0 if (inf_f["mech_type"] == "NONE") else 0.0
    # Note: for blackbox MLP, it has no structured rejection -> 0.0
    if inf_e["mech_type"] == "BLACKBOX":
        rej_e = 0.0
        rej_f = 0.0

    return {
        "mech_type_acc": type_hits / 6.0,
        "higher_order_prec": ho_prec,
        "higher_order_rec": ho_rec,
        "higher_order_f1": ho_f1,
        "gate_role_acc": gate_role_acc,
        "additive_false_syn_reject": rej_e,
        "distractor_reject": rej_f,
    }


def _run_counterfactual_probes(
    world: NEXUSWorldV4,
    model: object,
) -> Dict[str, float]:
    """Runs 3 structured evaluation-only counterfactual do-intervention probes on cloned
    world & model (ZERO leakage into training!):
      1. Synergy Joint Probe on R2: do(A=+v, B=+w) vs do(A=+v, B=-w) -> R2 dx nMSE
      2. Conditional Gate Suppression Probe on R3: do(A=+v, B=gate_ON) vs do(A=+v, B=gate_OFF)
         -> R3 dx nMSE & predicted gate suppression accuracy!
      3. Additive Independence Probe on R4: do(A=+v, B=+w) vs do(A=+v, B=-w) -> R4 dx nMSE
    """
    oracle = world.get_oracle_snapshot()
    eA = oracle.role_to_canonical["R0_DriverA"]
    eB = oracle.role_to_canonical["R1_DriverB"]
    eC = oracle.role_to_canonical["R2_SynergyTarget"]
    eD = oracle.role_to_canonical["R3_CondTarget"]
    eE = oracle.role_to_canonical["R4_AdditiveCtrl"]
    v_gate = oracle.gate_vector_z

    a_probe = torch.tensor([1.3, -0.7, 0.8, -0.5])
    b_on = 1.5 * v_gate
    b_off = -1.5 * v_gate

    def probe_once(z_a: torch.Tensor, z_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_cl = world.clone_world()
        m_cl = copy.deepcopy(model)
        w_cl.set_canonical_intervention(eA, z_a, duration=1)
        w_cl.set_canonical_intervention(eB, z_b, duration=1)
        _ = m_cl.predict_next()  # type: ignore[attr-defined]
        obs_int = w_cl.step()
        m_cl.update(obs_int)     # type: ignore[attr-defined]

        # Predict target response strictly BEFORE step t+2!
        pred_t2_rows = m_cl.predict_next()  # type: ignore[attr-defined]
        _ = w_cl.step()
        snap = w_cl.get_oracle_snapshot()

        # Align both pred_t2 and true_t2 by canonical entity via prev_obs_perm
        inv_prev = torch.argsort(snap.prev_obs_perm)
        pred_canon = pred_t2_rows[inv_prev]
        prev_canon = snap.prev_entity_obs
        true_canon = snap.true_entity_obs
        return (pred_canon - prev_canon), (true_canon - prev_canon)

    dx_pred_on, dx_true_on = probe_once(a_probe, b_on)
    dx_pred_off, dx_true_off = probe_once(a_probe, b_off)
    dx_pred_neg_on, dx_true_neg_on = probe_once(-a_probe, b_on)
    dx_pred_neg_off, dx_true_neg_off = probe_once(-a_probe, b_off)

    def nmse_for(ent: int) -> float:
        err = sum(
            float(torch.sum((p[ent] - tr[ent]) ** 2).item())
            for p, tr in (
                (dx_pred_on, dx_true_on),
                (dx_pred_off, dx_true_off),
                (dx_pred_neg_on, dx_true_neg_on),
                (dx_pred_neg_off, dx_true_neg_off),
            )
        )
        base = sum(
            float(torch.sum(tr[ent] ** 2).item())
            for tr in (dx_true_on, dx_true_off, dx_true_neg_on, dx_true_neg_off)
        )
        return err / (base + 1e-8)

    # Gate suppression ratio: ||pred(A+,B_on) - pred(A-,B_on)|| / ||pred(A+,B_off) - pred(A-,B_off)||
    pred_eff_on = float(torch.norm(dx_pred_on[eD] - dx_pred_neg_on[eD]).item())
    pred_eff_off = float(torch.norm(dx_pred_off[eD] - dx_pred_neg_off[eD]).item())
    # True suppression shuts OFF A->D when B=OFF (ratio >> 3); compute normalized suppression score in [0, 1]
    suppression_ratio = pred_eff_on / (pred_eff_off + 1e-4)
    gate_suppress_detected = 1.0 if suppression_ratio > 3.0 else 0.0

    return {
        "do_nmse_synergy": nmse_for(eC),
        "do_nmse_condgate": nmse_for(eD),
        "do_nmse_additive": nmse_for(eE),
        "gate_suppression_ratio": min(50.0, suppression_ratio),
        "gate_suppress_detected": gate_suppress_detected,
    }


# =====================================================================
# SUITE 1 WORKER: MAIN MECHANISM DISCOVERY BENCHMARK
# =====================================================================
def _run_discovery_seed(seed: int, total_steps: int, discovery_step: int) -> List[Dict[str, object]]:
    _set_single_thread()
    cfg = WorldV4Config(world_mode="discovery", total_steps=total_steps)
    base_world = NEXUSWorldV4(seed=seed, config=cfg)

    method_specs = [
        "NEXUS_V4_Full",
        "NEXUS_V03_Pairwise",
        "NoCondGate_Ablation",
        "DenseBilinear_NoLifecycle",
        "Bound_MLP_Baseline",
    ]

    rows: List[Dict[str, object]] = []
    for m_name in method_specs:
        t0 = time.perf_counter()
        world = NEXUSWorldV4(seed=seed, config=cfg)
        obs_0 = world.reset()

        if m_name == "NEXUS_V4_Full":
            model: object = NEXUSMechanismOrganism(
                discovery_step=discovery_step,
                rescreen_interval=10,
                enable_conditional_gate=True,
                enable_template_reuse=True,
                dense_no_lifecycle=False,
                seed=seed,
            )
        elif m_name == "NoCondGate_Ablation":
            model = NEXUSMechanismOrganism(
                discovery_step=discovery_step,
                rescreen_interval=10,
                enable_conditional_gate=False,
                enable_template_reuse=True,
                dense_no_lifecycle=False,
                seed=seed,
            )
        elif m_name == "DenseBilinear_NoLifecycle":
            model = NEXUSMechanismOrganism(
                discovery_step=discovery_step,
                rescreen_interval=0,
                enable_conditional_gate=False,
                enable_template_reuse=False,
                dense_no_lifecycle=True,
                seed=seed,
            )
        elif m_name == "NEXUS_V03_Pairwise":
            torch.manual_seed(seed + 14_201)
            model = NEXUSOrganismV2(NEXUSConfig())
        elif m_name == "Bound_MLP_Baseline":
            model = BoundMLPBaseline(seed=seed + 14_201)
        else:
            raise ValueError(m_name)

        model.observe_initial(obs_0)  # type: ignore[attr-defined]

        r2s_hist: List[torch.Tensor] = []
        perm_hist: List[torch.Tensor] = []
        err_sq_by_ent = torch.zeros(6, dtype=torch.float64)
        base_sq_by_ent = torch.zeros(6, dtype=torch.float64)

        do_metrics: Dict[str, float] = {}
        probe_step = total_steps - 20

        for t in range(1, total_steps + 1):
            pred_rows = model.predict_next()  # type: ignore[attr-defined]
            obs_t = world.step()
            oracle = world.get_oracle_snapshot()
            model.update(obs_t)               # type: ignore[attr-defined]

            r2s_hist.append(model.get_last_row_to_slot().clone())  # type: ignore[attr-defined]
            perm_hist.append(oracle.obs_perm.clone())

            # Evaluate strictly post-discovery observational forecasting (t > discovery_step)
            if t > discovery_step:
                inv_prev = torch.argsort(oracle.prev_obs_perm)
                pred_c = pred_rows[inv_prev]
                dx_pred = pred_c - oracle.prev_entity_obs
                dx_true = oracle.true_entity_obs - oracle.prev_entity_obs
                err_sq_by_ent += torch.sum((dx_pred - dx_true) ** 2, dim=-1).double()
                base_sq_by_ent += torch.sum(dx_true * dx_true, dim=-1).double()

            if t == probe_step:
                do_metrics = _run_counterfactual_probes(world, model)

        oracle_end = world.get_oracle_snapshot()
        c2s, bind_acc = _fit_slot_alignment(r2s_hist, perm_hist)
        inferred = _extract_model_mechanisms(model, c2s)
        struct_m = _evaluate_structure(inferred, oracle_end.mechanisms, oracle_end.role_to_canonical)

        r2c = oracle_end.role_to_canonical
        eC = r2c["R2_SynergyTarget"]
        eD = r2c["R3_CondTarget"]
        eE = r2c["R4_AdditiveCtrl"]
        eF = r2c["R5_Distractor"]

        nmse_ent = err_sq_by_ent / (base_sq_by_ent + 1e-8)
        nmse_overall = float(err_sq_by_ent.sum().item()) / (float(base_sq_by_ent.sum().item()) + 1e-8)
        driven_err = float((err_sq_by_ent[eC] + err_sq_by_ent[eD] + err_sq_by_ent[eE]).item())
        driven_base = float((base_sq_by_ent[eC] + base_sq_by_ent[eD] + base_sq_by_ent[eE]).item())
        nmse_driven = driven_err / (driven_base + 1e-8)

        active_params = float(model.parameter_count())  # type: ignore[attr-defined]
        gain_per_1k = max(0.0, 1.0 - nmse_driven) / (active_params / 1000.0)

        rows.append(
            {
                "seed": seed,
                "method": m_name,
                "nmse_overall": nmse_overall,
                "nmse_driven": nmse_driven,
                "nmse_synergy": float(nmse_ent[eC].item()),
                "nmse_condgate": float(nmse_ent[eD].item()),
                "nmse_additive": float(nmse_ent[eE].item()),
                "nmse_distractor": float(nmse_ent[eF].item()),
                "binding_acc": bind_acc,
                "active_params": active_params,
                "gain_per_1k_params": gain_per_1k,
                **struct_m,
                **do_metrics,
                "runtime_sec": time.perf_counter() - t0,
            }
        )
    return rows


# =====================================================================
# SUITE 2 WORKER: FEW-SHOT TEMPLATE REUSE & NEGATIVE TRANSFER CONTROL
# =====================================================================
def _run_reuse_seed(seed: int, total_steps: int = 360, discovery_step: int = 180, onset_step: int = 240) -> Dict[str, object]:
    _set_single_thread()
    records: List[Dict[str, object]] = []
    curves: Dict[str, Dict[str, List[float]]] = {"reuse_match": {}, "reuse_mismatch": {}}

    for mode in ("reuse_match", "reuse_mismatch"):
        mode_t: WorldV4Mode = mode  # type: ignore[assignment]
        cfg = WorldV4Config(world_mode=mode_t, total_steps=total_steps, reuse_onset_step=onset_step)

        for m_name in ("V4_TemplateReuse", "V4_ColdStart_NoReuse", "NEXUS_V03_Pairwise"):
            world = NEXUSWorldV4(seed=seed, config=cfg)
            obs_0 = world.reset()
            if m_name == "V4_TemplateReuse":
                model: object = NEXUSMechanismOrganism(
                    discovery_step=discovery_step,
                    rescreen_interval=6,
                    enable_conditional_gate=True,
                    enable_template_reuse=True,
                    seed=seed,
                )
            elif m_name == "V4_ColdStart_NoReuse":
                model = NEXUSMechanismOrganism(
                    discovery_step=discovery_step,
                    rescreen_interval=6,
                    enable_conditional_gate=True,
                    enable_template_reuse=False,
                    seed=seed,
                )
            else:
                torch.manual_seed(seed + 14_201)
                model = NEXUSOrganismV2(NEXUSConfig())

            model.observe_initial(obs_0)  # type: ignore[attr-defined]
            r2s_hist: List[torch.Tensor] = []
            perm_hist: List[torch.Tensor] = []

            f_err_series: List[float] = []
            f_base_series: List[float] = []
            steps_to_discover: Optional[int] = None

            for t in range(1, total_steps + 1):
                pred_rows = model.predict_next()  # type: ignore[attr-defined]
                obs_t = world.step()
                oracle = world.get_oracle_snapshot()
                model.update(obs_t)               # type: ignore[attr-defined]

                r2s_hist.append(model.get_last_row_to_slot().clone())  # type: ignore[attr-defined]
                perm_hist.append(oracle.obs_perm.clone())

                eF = oracle.role_to_canonical["R5_Distractor"]
                inv_prev = torch.argsort(oracle.prev_obs_perm)
                pred_c = pred_rows[inv_prev]
                dx_p = pred_c[eF] - oracle.prev_entity_obs[eF]
                dx_t = oracle.true_entity_obs[eF] - oracle.prev_entity_obs[eF]
                f_err_series.append(float(torch.sum((dx_p - dx_t) ** 2).item()))
                f_base_series.append(float(torch.sum(dx_t * dx_t).item()))

                if t >= onset_step and steps_to_discover is None and isinstance(model, NEXUSMechanismOrganism):
                    c2s_cur, _ = _fit_slot_alignment(r2s_hist, perm_hist)
                    sF = int(c2s_cur[eF].item())
                    if model.engine.mechanisms_by_target[sF]:
                        steps_to_discover = t - onset_step

            c2s, _ = _fit_slot_alignment(r2s_hist, perm_hist)
            oracle_end = world.get_oracle_snapshot()
            eF = oracle_end.role_to_canonical["R5_Distractor"]
            eC = oracle_end.role_to_canonical["R2_SynergyTarget"]
            eE = oracle_end.role_to_canonical["R4_AdditiveCtrl"]
            inferred = _extract_model_mechanisms(model, c2s)
            inf_f = inferred[eF]

            # Rolling 10-step nMSE curve from t = onset_step - 20 to total_steps
            curve_steps: List[int] = []
            curve_vals: List[float] = []
            for t_idx in range(onset_step - 20, total_steps):
                lo = max(0, t_idx - 9)
                e_win = sum(f_err_series[lo : t_idx + 1])
                b_win = sum(f_base_series[lo : t_idx + 1])
                curve_steps.append(t_idx + 1)
                curve_vals.append(min(1.5, e_win / (b_win + 1e-8)))

            curves[mode]["steps"] = curve_steps  # type: ignore[assignment]
            curves[mode][m_name] = curve_vals

            def window_nmse(t_lo: int, t_hi: int) -> float:
                e_s = sum(f_err_series[t_lo - 1 : t_hi])
                b_s = sum(f_base_series[t_lo - 1 : t_hi])
                return e_s / (b_s + 1e-8)

            records.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "method": m_name,
                    "fewshot_nmse": window_nmse(onset_step + 18, onset_step + 55),
                    "late_nmse": window_nmse(onset_step + 70, total_steps),
                    "template_adopted": 1.0 if inf_f["reused_template"] else 0.0,
                    "synergy_recovered": (
                        1.0
                        if (
                            inf_f["mech_type"] == "BILINEAR_SYNERGY"
                            and tuple(sorted(inf_f["parents"])) == tuple(sorted((eC, eE)))  # type: ignore[arg-type]
                        )
                        else 0.0
                    ),
                    "steps_to_discover": float(steps_to_discover) if steps_to_discover is not None else float(total_steps - onset_step),
                }
            )
    return {"records": records, "curves": curves}


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEXUS World V4 benchmark & ablations.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default="/Users/zack/nexus/results_v4")
    parser.add_argument("--total-steps", type=int, default=360)
    parser.add_argument("--discovery-step", type=int, default=180)
    args = parser.parse_args()

    _set_single_thread()
    out_dir = Path(args.out_dir)
    csv_dir = out_dir / "csv"
    snap_dir = out_dir / "snapshots"
    fig_dir = out_dir / "figures"

    test_seeds = WORLD_V4_SEEDS["test"]
    t0 = time.perf_counter()

    # Suite 1: Main Discovery Benchmark
    print(f"Running NEXUS World V4 Discovery Benchmark ({len(test_seeds)} held-out seeds x 5 methods)...")
    disc_records: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {ex.submit(_run_discovery_seed, s, args.total_steps, args.discovery_step): s for s in test_seeds}
        for fut in as_completed(futs):
            s = futs[fut]
            disc_records.extend(fut.result())
            print(f"  [Discovery] Seed {s} completed.")

    # Suite 2: Few-Shot Template Reuse & Negative Transfer Control
    print(f"Running NEXUS World V4 Template Reuse & Negative Transfer Suite ({len(test_seeds)} seeds x 2 modes x 3 methods)...")
    reuse_records: List[Dict[str, object]] = []
    curve_accum: Dict[str, Dict[str, List[List[float]]]] = {
        "reuse_match": {"V4_TemplateReuse": [], "V4_ColdStart_NoReuse": [], "NEXUS_V03_Pairwise": []},
        "reuse_mismatch": {"V4_TemplateReuse": [], "V4_ColdStart_NoReuse": [], "NEXUS_V03_Pairwise": []},
    }
    curve_steps_ref: List[int] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs_r = {ex.submit(_run_reuse_seed, s, 360, 180, 240): s for s in test_seeds}
        for fut in as_completed(futs_r):
            s = futs_r[fut]
            res = fut.result()
            reuse_records.extend(res["records"])  # type: ignore[arg-type]
            for mode_k in ("reuse_match", "reuse_mismatch"):
                curve_steps_ref = res["curves"][mode_k]["steps"]  # type: ignore[index]
                for m_k in ("V4_TemplateReuse", "V4_ColdStart_NoReuse", "NEXUS_V03_Pairwise"):
                    curve_accum[mode_k][m_k].append(res["curves"][mode_k][m_k])  # type: ignore[index]
            print(f"  [Reuse] Seed {s} completed.")

    # Aggregate Suite 1
    method_order = [
        "NEXUS_V4_Full",
        "NEXUS_V03_Pairwise",
        "NoCondGate_Ablation",
        "DenseBilinear_NoLifecycle",
        "Bound_MLP_Baseline",
    ]
    metric_keys = [
        "nmse_overall",
        "nmse_driven",
        "nmse_synergy",
        "nmse_condgate",
        "nmse_additive",
        "nmse_distractor",
        "mech_type_acc",
        "higher_order_prec",
        "higher_order_rec",
        "higher_order_f1",
        "gate_role_acc",
        "additive_false_syn_reject",
        "distractor_reject",
        "do_nmse_synergy",
        "do_nmse_condgate",
        "do_nmse_additive",
        "gate_suppression_ratio",
        "gate_suppress_detected",
        "binding_acc",
        "active_params",
        "gain_per_1k_params",
    ]
    disc_summary: Dict[str, Dict[str, float]] = {}
    for m in method_order:
        sub = [r for r in disc_records if r["method"] == m]
        disc_summary[m] = {k: float(np.mean([float(r[k]) for r in sub])) for k in metric_keys}

    # Aggregate Suite 2
    reuse_summary_rows: List[Dict[str, object]] = []
    for mode_k in ("reuse_match", "reuse_mismatch"):
        for m_k in ("V4_TemplateReuse", "V4_ColdStart_NoReuse", "NEXUS_V03_Pairwise"):
            sub = [r for r in reuse_records if r["mode"] == mode_k and r["method"] == m_k]
            reuse_summary_rows.append(
                {
                    "mode": mode_k,
                    "method": m_k,
                    "fewshot_nmse": float(np.mean([float(r["fewshot_nmse"]) for r in sub])),
                    "late_nmse": float(np.mean([float(r["late_nmse"]) for r in sub])),
                    "template_adopted_rate": float(np.mean([float(r["template_adopted"]) for r in sub])),
                    "synergy_recovered_rate": float(np.mean([float(r["synergy_recovered"]) for r in sub])),
                    "steps_to_discover": float(np.mean([float(r["steps_to_discover"]) for r in sub])),
                }
            )

    mean_curves: Dict[str, Dict[str, List[float]]] = {}
    for mode_k in ("reuse_match", "reuse_mismatch"):
        mean_curves[mode_k] = {"steps": curve_steps_ref}  # type: ignore[dict-item]
        for m_k in ("V4_TemplateReuse", "V4_ColdStart_NoReuse", "NEXUS_V03_Pairwise"):
            arr = np.array(curve_accum[mode_k][m_k], dtype=np.float64)
            mean_curves[mode_k][m_k] = [float(x) for x in np.mean(arr, axis=0).tolist()]

    # Export CSVs & JSON
    disc_records.sort(key=lambda r: (int(r["seed"]), str(r["method"])))
    _write_csv(csv_dir / "world_v4_per_seed.csv", disc_records)
    _write_csv(csv_dir / "world_v4_summary.csv", [{"method": m, **vals} for m, vals in disc_summary.items()])
    _write_csv(csv_dir / "world_v4_reuse_summary.csv", reuse_summary_rows)

    snap_dir.mkdir(parents=True, exist_ok=True)
    with (snap_dir / "world_v4_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_seeds": test_seeds,
                "discovery_summary": disc_summary,
                "reuse_summary": reuse_summary_rows,
            },
            f,
            indent=2,
        )

    # Render Figures
    plot_mechanism_breakdown(disc_summary, fig_dir / "v4_mechanism_breakdown.png")
    plot_structure_and_efficiency(disc_summary, fig_dir / "v4_structure_and_efficiency.png")
    plot_template_reuse_curves(mean_curves, onset_step=240, out_path=fig_dir / "v4_template_reuse_curves.png")

    # Print formatted tables
    print("\n" + "=" * 124)
    print("WORLD V4 HIGHER-ORDER MECHANISM DISCOVERY SUMMARY (Held-Out Seeds 801-806)")
    print("=" * 124)
    hdr = (
        f"{'Method':<25} | {'Ovr':>5} | {'Syn':>5} | {'CG':>5} | {'Add':>5} | "
        f"{'Type':>5} | {'HO-F1':>5} | {'Role':>5} | {'RejE':>5} | "
        f"{'doSyn':>5} | {'doCG':>5} | {'Sup%':>5} | {'Params':>7} | {'G/1k':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m in method_order:
        v = disc_summary[m]
        print(
            f"{m:<25} | {v['nmse_overall']:>5.3f} | {v['nmse_synergy']:>5.3f} | "
            f"{v['nmse_condgate']:>5.3f} | {v['nmse_additive']:>5.3f} | "
            f"{v['mech_type_acc']:>5.3f} | {v['higher_order_f1']:>5.3f} | "
            f"{v['gate_role_acc']:>5.3f} | {v['additive_false_syn_reject']:>5.3f} | "
            f"{v['do_nmse_synergy']:>5.3f} | {v['do_nmse_condgate']:>5.3f} | "
            f"{v['gate_suppress_detected']:>5.2f} | {int(round(v['active_params'])):>7,d} | "
            f"{v['gain_per_1k_params']:>5.2f}"
        )

    print("\n" + "=" * 106)
    print("WORLD V4 FEW-SHOT TEMPLATE REUSE & NEGATIVE-TRANSFER CONTROL (Held-Out Seeds 801-806)")
    print("=" * 106)
    for r in reuse_summary_rows:
        print(
            f"{str(r['mode']):<15} | {str(r['method']):<21} | FewShot nMSE={float(r['fewshot_nmse']):.3f} | "
            f"Late nMSE={float(r['late_nmse']):.3f} | TplAdopt={float(r['template_adopted_rate']):.2f} | "
            f"SynRec={float(r['synergy_recovered_rate']):.2f} | Steps={float(r['steps_to_discover']):.1f}"
        )

    print(f"\nTotal benchmark elapsed: {time.perf_counter() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
