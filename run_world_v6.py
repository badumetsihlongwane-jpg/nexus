"""Reproducible Benchmark & Ablation Runner for NEXUS World V6.

Evaluates 5 causal reasoning variants across 18 held-out test worlds (seeds 601..606 x
3 observationally equivalent ground-truth modes: 'chain', 'fork', 'unknown'), plus:
  - Controlled Heteroscedastic Equal-Mean & Unreliable-Prediction Suite (30 trials),
  - High-Noise Calibration & Sequential Multi-Intervention Stress Test (18 noisy worlds).

Uses paired common-random-numbers Stage A checkpoints per (seed, mode) so all 5 methods
begin Stage B from the exact identical unsupervised NEXUS organism state (zero oracle leakage).

Exports:
  - results_v6/csv/world_v6_per_world.csv
  - results_v6/csv/world_v6_summary.csv
  - results_v6/csv/world_v6_noisy_summary.csv
  - results_v6/csv/world_v6_heteroscedastic.csv
  - results_v6/snapshots/world_v6_results.json
  - results_v6/figures/v6_stage_trajectories.png
  - results_v6/figures/v6_action_eig_diagnostics.png
  - results_v6/figures/v6_benchmark_summary.png
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from nexus.organism import NEXUSConfig, solve_linear_assignment
from nexus.visualize_v6 import (
    plot_action_eig_and_heteroscedastic,
    plot_benchmark_summary,
    plot_stage_trajectories,
)
from nexus.world_hypotheses import (
    CandidateIntervention,
    ExperimentSelector,
    HypothesisPopulation,
    HypothesisPosterior,
    InterventionPredictor,
    NEXUSActiveWorldAgent,
    PredictiveGaussian,
    SelectionMode,
    WorldHypothesis,
)
from nexus.world_v6 import NEXUSWorldV6, WORLD_V6_SEEDS, WorldV6Config, WorldV6Mode


METHODS: List[Tuple[str, SelectionMode, bool]] = [
    ("Full_NEXUS_V6", "full_eig", True),
    ("Passive_NEXUS", "passive", True),
    ("Random_Intervention", "random", True),
    ("MeanOnly_Selector", "mean_only", True),
    ("NoUnknown_Ablation", "full_eig", False),
]


def _set_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _fit_slot_alignment(
    row_to_slot_hist: List[torch.Tensor],
    obs_perm_hist: List[torch.Tensor],
    n: int = 6,
) -> Tuple[torch.Tensor, float]:
    """Finds optimal bijective alignment `canon_to_slot` [N] via exact Hungarian matching
    over trajectory co-occurrence counts, returning (canon_to_slot, binding_accuracy).
    """
    counts = torch.zeros(n, n, dtype=torch.float32)  # [canon, slot]
    for r2s, perm in zip(row_to_slot_hist, obs_perm_hist):
        for r in range(n):
            counts[int(perm[r].item()), int(r2s[r].item())] += 1.0
    canon_to_slot = solve_linear_assignment(-counts)
    matched = sum(float(counts[c, int(canon_to_slot[c].item())].item()) for c in range(n))
    total = float(counts.sum().item()) + 1e-8
    return canon_to_slot, matched / total


def _compute_canonical_graph_metrics(
    inferred_adj: torch.Tensor,
    inferred_lags: torch.Tensor,
    true_adj: torch.Tensor,
    true_lags: torch.Tensor,
    canon_to_slot: torch.Tensor,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Maps inferred slot-space adjacency to canonical entities and computes Precision/Recall/F1."""
    n = true_adj.shape[0]
    pred_bin = torch.zeros(n, n, dtype=torch.float32)
    lag_hits = 0
    tp = 0
    fp = 0
    fn = 0
    for cu in range(n):
        su = int(canon_to_slot[cu].item())
        for cv in range(n):
            if cu == cv:
                continue
            sv = int(canon_to_slot[cv].item())
            is_pred = float(inferred_adj[su, sv].item()) >= threshold
            is_true = float(true_adj[cu, cv].item()) >= 0.5
            if is_pred:
                pred_bin[cu, cv] = 1.0
            if is_pred and is_true:
                tp += 1
                if int(inferred_lags[su, sv].item()) == int(true_lags[cu, cv].item()):
                    lag_hits += 1
            elif is_pred and not is_true:
                fp += 1
            elif (not is_pred) and is_true:
                fn += 1

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-8 else 0.0
    lag_acc = lag_hits / float(tp) if tp > 0 else 0.0
    return {"edge_precision": prec, "edge_recall": rec, "edge_f1": f1, "lag_acc": lag_acc}


def _compute_brier_and_ece(
    probs_list: List[Dict[str, float]],
    true_modes: List[str],
    n_bins: int = 5,
) -> Tuple[float, float]:
    """Computes multi-class Brier score and top-label Expected Calibration Error (ECE)."""
    classes = ("chain", "fork", "unknown")
    brier_vals: List[float] = []
    confs: List[float] = []
    corrects: List[float] = []

    for p_dict, y_true in zip(probs_list, true_modes):
        sq = 0.0
        for c in classes:
            p_c = float(p_dict.get(c, 0.0))
            target = 1.0 if y_true == c else 0.0
            sq += (p_c - target) ** 2
        brier_vals.append(sq)

        best_c = max(p_dict, key=lambda k: p_dict[k])
        confs.append(float(p_dict[best_c]))
        corrects.append(1.0 if best_c == y_true else 0.0)

    brier = float(np.mean(brier_vals)) if brier_vals else 0.0

    # Top-confidence ECE
    conf_arr = np.array(confs, dtype=np.float64)
    corr_arr = np.array(corrects, dtype=np.float64)
    ece = 0.0
    n_tot = len(confs)
    if n_tot > 0:
        edges = np.linspace(0.0, 1.0 + 1e-9, n_bins + 1)
        for b in range(n_bins):
            mask = (conf_arr >= edges[b]) & (conf_arr < edges[b + 1])
            cnt = int(np.sum(mask))
            if cnt > 0:
                ece += (cnt / float(n_tot)) * abs(float(np.mean(corr_arr[mask])) - float(np.mean(conf_arr[mask])))
    return brier, ece


def _run_seed_suite(
    seed: int,
    obs_stage_steps: int,
    exp_stage_steps: int,
    discovery_step: int,
    obs_noise_std: float,
    dyn_noise_std: float,
    suite_tag: str,
    save_trajectory: bool = False,
) -> Dict[str, object]:
    """Runs all 3 ground-truth modes x 5 methods for one world seed using paired Stage A checkpoints."""
    _set_single_thread()

    # Stage A is bit-for-bit identical across ('chain', 'fork', 'unknown') for a fixed seed!
    # Run base NEXUS organism once through Stage A up to obs_stage_steps, verifying exact obs equivalence.
    base_cfg = WorldV6Config(
        world_mode="chain",
        obs_stage_steps=obs_stage_steps,
        exp_stage_steps=exp_stage_steps,
        obs_noise_std=obs_noise_std,
        dyn_noise_std=dyn_noise_std,
    )
    base_world = NEXUSWorldV6(seed=seed, config=base_cfg)
    base_agent = NEXUSActiveWorldAgent(
        nexus_cfg=NEXUSConfig(),
        selection_mode="full_eig",
        include_unknown=True,
        discovery_step=discovery_step,
        obs_stage_steps=obs_stage_steps,
        experiment_interval=10,
        max_experiments=6,
        seed=seed,
    )
    obs_0 = base_world.reset()
    base_agent.observe_initial(obs_0)

    stage_a_r2s_hist: List[torch.Tensor] = []
    stage_a_perm_hist: List[torch.Tensor] = []
    stage_a_pred_sq: List[float] = []
    stage_a_true_sq: List[float] = []

    for t in range(1, obs_stage_steps + 1):
        pred_obs = base_agent.predict_next()
        obs_t = base_world.step()
        oracle = base_world.get_oracle_snapshot()
        base_agent.update(t, obs_t)

        r2s = base_agent.get_last_row_to_slot()
        # Evaluate forecasting on Stage A steps > 40
        if t > 40:
            prev_true = oracle.prev_entity_obs[oracle.prev_obs_perm]
            dx_pred = pred_obs - prev_true
            dx_true = oracle.aligned_target_obs - prev_true
            stage_a_pred_sq.append(float(torch.mean((dx_pred - dx_true) ** 2).item()))
            stage_a_true_sq.append(float(torch.mean(dx_true ** 2).item()))
        stage_a_r2s_hist.append(r2s.clone())
        stage_a_perm_hist.append(oracle.obs_perm.clone())

    canon_to_slot_a, _ = _fit_slot_alignment(stage_a_r2s_hist, stage_a_perm_hist)

    # Capture Stage A checkpoint (shared across all 5 methods for exact paired evaluation!)
    # Also prepare an identical Stage A checkpoint for include_unknown=False
    base_agent_no_unk = copy.deepcopy(base_agent)
    base_agent_no_unk.include_unknown = False
    base_agent_no_unk.population = HypothesisPopulation.discover_from_evidence(
        evidence=base_agent_no_unk.evidence,
        include_unknown=False,
    )
    base_agent_no_unk.posterior = HypothesisPosterior(base_agent_no_unk.population)
    # Replay Stage A observational steps (discovery_step..obs_stage_steps) so history matches identically
    base_agent_no_unk.posterior.record_snapshot(discovery_step)
    for idx_s in range(discovery_step + 1, obs_stage_steps + 1):
        base_agent_no_unk.posterior.update_observational_step(
            step=idx_s,
            x_t=base_agent_no_unk.evidence.bound_cent[idx_s],
            x_tm1=base_agent_no_unk.evidence.bound_cent[idx_s - 1],
            x_tm2=base_agent_no_unk.evidence.bound_cent[idx_s - 2],
        )

    records: List[Dict[str, object]] = []
    trajectories: Dict[str, Dict[str, object]] = {}
    role_diag_samples: List[Dict[str, Dict[str, float]]] = []

    for mode in ("chain", "fork", "unknown"):
        mode_typed: WorldV6Mode = mode  # type: ignore[assignment]
        # Clone exact Stage A world state and switch ground-truth world_mode!
        # (Valid because Stage A trajectories of chain/fork/unknown are bit-for-bit identical!)
        world_stage_a = base_world.clone_world()
        world_stage_a.config = WorldV6Config(
            world_mode=mode_typed,
            obs_stage_steps=obs_stage_steps,
            exp_stage_steps=exp_stage_steps,
            obs_noise_std=obs_noise_std,
            dyn_noise_std=dyn_noise_std,
        )

        if save_trajectory:
            trajectories[mode] = {}

        for m_name, sel_mode, inc_unk in METHODS:
            t0_m = time.perf_counter()
            world = world_stage_a.clone_world()
            agent = copy.deepcopy(base_agent if inc_unk else base_agent_no_unk)
            agent.selection_mode = sel_mode
            agent.selector = ExperimentSelector(
                lambda_cost=1.0,
                lambda_risk=0.5,
                n_mc_samples=160,
                selection_mode=sel_mode,
                seed=seed * 17 + hash(mode) % 97,
            )

            assert agent.posterior is not None and agent.population is not None
            stage_a_probs = agent.posterior.probabilities()
            stage_a_entropy = agent.posterior.entropy()
            stage_a_norm_entropy = agent.posterior.normalized_entropy()

            # Pre-intervention structural recovery (at end of Stage A)
            oracle_pre = world.get_oracle_snapshot()
            adj_pre, lags_pre = agent.get_resolved_graph(confidence_threshold=0.65)
            g_pre = _compute_canonical_graph_metrics(
                inferred_adj=adj_pre,
                inferred_lags=lags_pre,
                true_adj=oracle_pre.active_adj,
                true_lags=oracle_pre.active_lags,
                canon_to_slot=canon_to_slot_a,
                threshold=0.50,
            )

            # Check whether unsupervised triad discovery matched the true oracle triad
            slot_to_role = {
                int(canon_to_slot_a[e].item()): role_lbl
                for e, role_lbl in oracle_pre.entity_roles.items()
            }
            true_triad_slots = tuple(int(canon_to_slot_a[e].item()) for e in oracle_pre.triad_entities)
            triad_discovered_exact = (
                agent.population.discovery_info is not None
                and agent.population.discovery_info.triad == true_triad_slots
            )

            # Run Stage B & C (t = obs_stage_steps + 1 .. obs_stage_steps + exp_stage_steps)
            stage_bc_r2s: List[torch.Tensor] = []
            stage_bc_perms: List[torch.Tensor] = []
            obs_pred_sq: List[float] = []
            obs_true_sq: List[float] = []
            int_steps_executed: List[int] = []

            # Trigger first Stage B decision right at t = obs_stage_steps
            cmd0 = agent.maybe_select_experiment(obs_stage_steps)
            if cmd0 is not None:
                obs_row0, delta0, _ = cmd0
                world.apply_row_intervention(obs_row0, delta0)
                int_steps_executed.append(obs_stage_steps + 1)

            for t in range(obs_stage_steps + 1, obs_stage_steps + exp_stage_steps + 1):
                pred_obs = agent.predict_next()
                obs_t = world.step()
                oracle = world.get_oracle_snapshot()
                was_int_step = len(oracle.intervened_entities) > 0
                prev_was_int = (t - 1) in int_steps_executed
                agent.update(t, obs_t)

                r2s = agent.get_last_row_to_slot()
                stage_bc_r2s.append(r2s.clone())
                stage_bc_perms.append(oracle.obs_perm.clone())

                # Predictive preservation: evaluate observational dx nMSE on non-intervened steps
                if (not was_int_step) and (not prev_was_int):
                    prev_true = oracle.prev_entity_obs[oracle.prev_obs_perm]
                    dx_pred = pred_obs - prev_true
                    dx_true = oracle.aligned_target_obs - prev_true
                    obs_pred_sq.append(float(torch.mean((dx_pred - dx_true) ** 2).item()))
                    obs_true_sq.append(float(torch.mean(dx_true ** 2).item()))

                if t < obs_stage_steps + exp_stage_steps - 2:
                    cmd = agent.maybe_select_experiment(t)
                    if cmd is not None:
                        obs_row, delta_obs, _ = cmd
                        world.apply_row_intervention(obs_row, delta_obs)
                        int_steps_executed.append(t + 1)

            # Collect Stage B action diagnostics across semantic roles once per seed (from Full_NEXUS_V6 on chain)
            if mode == "chain" and m_name == "Full_NEXUS_V6" and agent.first_stage_b_evals is not None:
                best_by_role: Dict[str, Dict[str, float]] = {}
                for ev in agent.first_stage_b_evals:
                    rlbl = "no_op" if ev.action.is_noop else slot_to_role[ev.action.target_slot]
                    cur = best_by_role.get(rlbl)
                    if cur is None or ev.utility > cur["utility"]:
                        best_by_role[rlbl] = {
                            "eig": ev.eig,
                            "jsd": ev.pairwise_jsd,
                            "utility": ev.utility,
                            "cost": ev.cost,
                        }
                role_diag_samples.append(best_by_role)

            # Post-intervention evaluation
            oracle_post = world.get_oracle_snapshot()
            canon_to_slot_all, bind_acc = _fit_slot_alignment(
                stage_a_r2s_hist + stage_bc_r2s,
                stage_a_perm_hist + stage_bc_perms,
            )
            adj_post, lags_post = agent.get_resolved_graph(confidence_threshold=0.65)
            g_post = _compute_canonical_graph_metrics(
                inferred_adj=adj_post,
                inferred_lags=lags_post,
                true_adj=oracle_post.active_adj,
                true_lags=oracle_post.active_lags,
                canon_to_slot=canon_to_slot_all,
                threshold=0.50,
            )

            post_probs = agent.posterior.probabilities()
            post_entropy = agent.posterior.entropy()
            post_norm_entropy = agent.posterior.normalized_entropy()
            map_name, map_prob = agent.posterior.map_hypothesis()
            disc_correct = 1.0 if map_name == mode else 0.0

            active_recs = [r for r in agent.evidence.interventions if not r.action.is_noop]
            num_active = len(active_recs)
            total_cost = agent.evidence.total_intervention_cost()
            realized_ig_total = max(0.0, stage_a_entropy - post_entropy)
            ig_per_cost = realized_ig_total / total_cost if total_cost > 1e-8 else 0.0
            first_eig = active_recs[0].eig_predicted if active_recs else 0.0
            first_jsd = active_recs[0].jsd_diagnostic if active_recs else 0.0
            first_target_mediator = (
                1.0 if (active_recs and active_recs[0].action.target_slot == true_triad_slots[1]) else 0.0
            )
            obs_nmse_post = (
                float(np.sum(obs_pred_sq)) / (float(np.sum(obs_true_sq)) + 1e-8)
                if obs_true_sq
                else float("nan")
            )
            obs_nmse_pre = (
                float(np.sum(stage_a_pred_sq)) / (float(np.sum(stage_a_true_sq)) + 1e-8)
                if stage_a_true_sq
                else float("nan")
            )
            elapsed_s = time.perf_counter() - t0_m

            records.append(
                {
                    "suite": suite_tag,
                    "seed": seed,
                    "world_mode": mode,
                    "method": m_name,
                    "triad_discovered": 1.0 if triad_discovered_exact else 0.0,
                    "stage_a_entropy": stage_a_entropy,
                    "stage_a_norm_entropy": stage_a_norm_entropy,
                    "stage_a_p_chain": stage_a_probs.get("chain", 0.0),
                    "stage_a_p_fork": stage_a_probs.get("fork", 0.0),
                    "stage_a_p_unknown": stage_a_probs.get("unknown", 0.0),
                    "post_entropy": post_entropy,
                    "post_norm_entropy": post_norm_entropy,
                    "post_p_chain": post_probs.get("chain", 0.0),
                    "post_p_fork": post_probs.get("fork", 0.0),
                    "post_p_unknown": post_probs.get("unknown", 0.0),
                    "map_hypothesis": map_name,
                    "map_prob": map_prob,
                    "disc_correct": disc_correct,
                    "realized_ig": realized_ig_total,
                    "first_eig_pred": first_eig,
                    "first_jsd_diag": first_jsd,
                    "first_target_mediator": first_target_mediator,
                    "num_active_int": float(num_active),
                    "total_cost": total_cost,
                    "ig_per_cost": ig_per_cost,
                    "struct_f1_pre": float(g_pre["edge_f1"]),
                    "struct_f1_post": float(g_post["edge_f1"]),
                    "struct_prec_post": float(g_post["edge_precision"]),
                    "struct_rec_post": float(g_post["edge_recall"]),
                    "obs_nmse_pre": obs_nmse_pre,
                    "obs_nmse_post": obs_nmse_post,
                    "binding_acc": bind_acc,
                    "runtime_sec": elapsed_s,
                }
            )

            if save_trajectory:
                trajectories[mode][m_name] = {
                    "posterior_history": agent.posterior.history,
                    "intervention_steps": int_steps_executed,
                }

    return {
        "records": records,
        "trajectories": trajectories if save_trajectory else None,
        "role_diag_samples": role_diag_samples,
    }


def run_heteroscedastic_benchmark(n_trials: int = 30) -> Dict[str, Dict[str, float]]:
    """Controlled 30-trial benchmark isolating full-distribution EIG & JSD vs Mean-Only disagreement.

    Two equal-prior worlds W_low_var and W_high_var:
      - Action 'var_probe' (cost 0.12): IDENTICAL mean (0.0), different variance (0.08*I vs 2.20*I).
      - Action 'noisy_mean_trap' (cost 0.12): DIFFERENT means (+0.4 vs -0.4), huge unreliable variance (25*I).
      - Action 'no_op' (cost 0.0): zero information gain.
    """
    _set_single_thread()
    d = 4
    mu_zero = torch.zeros(d)

    def pred_w1(act: CandidateIntervention) -> PredictiveGaussian:
        if act.action_id == "var_probe":
            return PredictiveGaussian(mu_zero, 0.08 * torch.eye(d))
        if act.action_id == "noisy_mean_trap":
            return PredictiveGaussian(torch.full((d,), 0.4), 25.0 * torch.eye(d))
        return PredictiveGaussian(mu_zero, 1.0 * torch.eye(d))

    def pred_w2(act: CandidateIntervention) -> PredictiveGaussian:
        if act.action_id == "var_probe":
            return PredictiveGaussian(mu_zero, 2.20 * torch.eye(d))
        if act.action_id == "noisy_mean_trap":
            return PredictiveGaussian(torch.full((d,), -0.4), 25.0 * torch.eye(d))
        return PredictiveGaussian(mu_zero, 1.0 * torch.eye(d))

    candidates = [
        CandidateIntervention("no_op", -1, torch.zeros(d), 0.0, 0.0, 0.0, is_noop=True),
        CandidateIntervention("var_probe", 0, torch.ones(d), 1.0, 0.12, 0.0, is_noop=False),
        CandidateIntervention("noisy_mean_trap", 1, torch.ones(d), 1.0, 0.12, 0.0, is_noop=False),
    ]
    x_dummy = torch.zeros(6, d)
    predictor = InterventionPredictor()

    modes: List[Tuple[str, SelectionMode]] = [
        ("Full_EIG", "full_eig"),
        ("MeanOnly_Selector", "mean_only"),
        ("Random_Intervention", "random"),
        ("Passive", "passive"),
    ]

    summary: Dict[str, Dict[str, float]] = {}
    for m_name, sel_mode in modes:
        hits: List[float] = []
        var_chosen: List[float] = []
        trap_chosen: List[float] = []
        eig_vals: List[float] = []
        jsd_vals: List[float] = []
        realized_igs: List[float] = []
        costs: List[float] = []

        for trial in range(n_trials):
            true_world = "W_low_var" if (trial % 2 == 0) else "W_high_var"
            h1 = WorldHypothesis("W_low_var", "custom", obs_dim=d, custom_predictor=pred_w1)
            h2 = WorldHypothesis("W_high_var", "custom", obs_dim=d, custom_predictor=pred_w2)
            pop = HypothesisPopulation([h1, h2])
            post = HypothesisPosterior(pop)
            selector = ExperimentSelector(
                lambda_cost=1.0,
                n_mc_samples=240,
                selection_mode=sel_mode,
                seed=trial * 31 + 11,
            )

            chosen, _ = selector.select(pop, post, predictor, candidates, x_dummy, step_seed=trial + 100)
            var_chosen.append(1.0 if chosen.action.action_id == "var_probe" else 0.0)
            trap_chosen.append(1.0 if chosen.action.action_id == "noisy_mean_trap" else 0.0)
            eig_vals.append(chosen.eig)
            jsd_vals.append(chosen.pairwise_jsd)
            costs.append(chosen.cost)

            if not chosen.action.is_noop:
                gen = torch.Generator()
                gen.manual_seed(trial * 997 + 5)
                true_dist = pred_w1(chosen.action) if true_world == "W_low_var" else pred_w2(chosen.action)
                y_obs = true_dist.sample(1, generator=gen)[0]
                ig_r, _ = post.update_from_distributions(
                    step=1,
                    outcome=y_obs,
                    pred_dists={"W_low_var": pred_w1(chosen.action), "W_high_var": pred_w2(chosen.action)},
                )
                realized_igs.append(max(0.0, ig_r))
            else:
                realized_igs.append(0.0)

            map_w, _ = post.map_hypothesis()
            hits.append(1.0 if map_w == true_world else 0.0)

        mean_ig = float(np.mean(realized_igs))
        mean_cost = float(np.mean(costs))
        summary[m_name] = {
            "discrimination_acc": float(np.mean(hits)),
            "var_probe_rate": float(np.mean(var_chosen)),
            "noisy_trap_rate": float(np.mean(trap_chosen)),
            "eig_selected": float(np.mean(eig_vals)),
            "jsd_selected": float(np.mean(jsd_vals)),
            "realized_ig": mean_ig,
            "cost_mean": mean_cost,
            "ig_per_cost": mean_ig / mean_cost if mean_cost > 1e-8 else 0.0,
        }
    return summary


def aggregate_records(records: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Aggregates per-world records by method across all 7 World V6 metrics."""
    out: Dict[str, Dict[str, float]] = {}
    for m_name, _, _ in METHODS:
        rows = [r for r in records if r["method"] == m_name]
        if not rows:
            continue
        cf_rows = [r for r in rows if r["world_mode"] in ("chain", "fork")]
        un_rows = [r for r in rows if r["world_mode"] == "unknown"]

        stage_a_probs = [
            {
                "chain": float(r["stage_a_p_chain"]),
                "fork": float(r["stage_a_p_fork"]),
                "unknown": float(r["stage_a_p_unknown"]),
            }
            for r in rows
        ]
        post_probs = [
            {
                "chain": float(r["post_p_chain"]),
                "fork": float(r["post_p_fork"]),
                "unknown": float(r["post_p_unknown"]),
            }
            for r in rows
        ]
        true_modes = [str(r["world_mode"]) for r in rows]

        brier_pre, ece_pre = _compute_brier_and_ece(stage_a_probs, true_modes)
        brier_post, ece_post = _compute_brier_and_ece(post_probs, true_modes)

        tot_ig = float(np.sum([float(r["realized_ig"]) for r in rows]))
        tot_cost = float(np.sum([float(r["total_cost"]) for r in rows]))

        out[m_name] = {
            "triad_disc_rate": float(np.mean([float(r["triad_discovered"]) for r in rows])),
            "stage_a_norm_entropy": float(np.mean([float(r["stage_a_norm_entropy"]) for r in rows])),
            "post_norm_entropy": float(np.mean([float(r["post_norm_entropy"]) for r in rows])),
            "brier_pre": brier_pre,
            "ece_pre": ece_pre,
            "brier_post": brier_post,
            "ece_post": ece_post,
            "disc_acc_all": float(np.mean([float(r["disc_correct"]) for r in rows])),
            "disc_acc_chain_fork": float(np.mean([float(r["disc_correct"]) for r in cf_rows])),
            "disc_acc_unknown": float(np.mean([float(r["disc_correct"]) for r in un_rows])),
            "realized_ig_mean": float(np.mean([float(r["realized_ig"]) for r in rows])),
            "first_eig_pred_mean": float(np.mean([float(r["first_eig_pred"]) for r in rows])),
            "first_jsd_diag_mean": float(np.mean([float(r["first_jsd_diag"]) for r in rows])),
            "mediator_target_rate": float(np.mean([float(r["first_target_mediator"]) for r in rows])),
            "num_active_int_mean": float(np.mean([float(r["num_active_int"]) for r in rows])),
            "total_cost_mean": float(np.mean([float(r["total_cost"]) for r in rows])),
            "ig_per_cost": tot_ig / tot_cost if tot_cost > 1e-8 else 0.0,
            "struct_f1_pre": float(np.mean([float(r["struct_f1_pre"]) for r in rows])),
            "struct_f1_post": float(np.mean([float(r["struct_f1_post"]) for r in rows])),
            "struct_f1_post_cf": float(np.mean([float(r["struct_f1_post"]) for r in cf_rows])),
            "struct_f1_post_unk": float(np.mean([float(r["struct_f1_post"]) for r in un_rows])),
            "obs_nmse_pre": float(np.mean([float(r["obs_nmse_pre"]) for r in rows])),
            "obs_nmse_post": float(np.mean([float(r["obs_nmse_post"]) for r in rows])),
            "binding_acc": float(np.mean([float(r["binding_acc"]) for r in rows])),
        }
    return out


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEXUS World V6 benchmark & ablations.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes (max 2 on 2-core Mac).")
    parser.add_argument("--out-dir", type=str, default="/Users/zack/nexus/results_v6", help="Output directory.")
    parser.add_argument("--obs-steps", type=int, default=180, help="Stage A observational steps.")
    parser.add_argument("--exp-steps", type=int, default=72, help="Stage B/C active experimentation steps.")
    parser.add_argument("--discovery-step", type=int, default=130, help="Step to discover ambiguous triad.")
    args = parser.parse_args()

    _set_single_thread()
    out_dir = Path(args.out_dir)
    csv_dir = out_dir / "csv"
    snap_dir = out_dir / "snapshots"
    fig_dir = out_dir / "figures"

    test_seeds = WORLD_V6_SEEDS["test"]
    t_start = time.perf_counter()
    print(f"Running NEXUS World V6 Held-Out Suite ({len(test_seeds)} seeds x 3 modes x 5 methods = {len(test_seeds)*15} runs)...")

    # 1. Standard Held-Out Test Suite (seeds 601..606)
    std_records: List[Dict[str, object]] = []
    trajectories_seed0: Dict[str, Dict[str, object]] = {}
    all_role_diags: List[Dict[str, Dict[str, float]]] = []

    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {
            ex.submit(
                _run_seed_suite,
                seed=s,
                obs_stage_steps=args.obs_steps,
                exp_stage_steps=args.exp_steps,
                discovery_step=args.discovery_step,
                obs_noise_std=0.040,
                dyn_noise_std=0.045,
                suite_tag="standard",
                save_trajectory=(s == test_seeds[0]),
            ): s
            for s in test_seeds
        }
        for fut in as_completed(futs):
            s = futs[fut]
            res = fut.result()
            std_records.extend(res["records"])  # type: ignore[arg-type]
            all_role_diags.extend(res["role_diag_samples"])  # type: ignore[arg-type]
            if res["trajectories"] is not None:
                trajectories_seed0 = res["trajectories"]  # type: ignore[assignment]
            print(f"  [Standard] Seed {s} completed.")

    # 2. High-Noise Calibration & Sequential Multi-Intervention Stress Test (seeds 601..606)
    print(f"Running High-Noise Calibration Stress Test ({len(test_seeds)} seeds x 3 modes x 5 methods)...")
    noisy_records: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs_n = {
            ex.submit(
                _run_seed_suite,
                seed=s,
                obs_stage_steps=args.obs_steps,
                exp_stage_steps=args.exp_steps,
                discovery_step=args.discovery_step,
                obs_noise_std=0.14,
                dyn_noise_std=0.45,
                suite_tag="high_noise",
                save_trajectory=False,
            ): s
            for s in test_seeds
        }
        for fut in as_completed(futs_n):
            s = futs_n[fut]
            res = fut.result()
            noisy_records.extend(res["records"])  # type: ignore[arg-type]
            print(f"  [High-Noise] Seed {s} completed.")

    # 3. Heteroscedastic Equal-Mean & Unreliable-Prediction Benchmark (30 trials)
    print("Running Heteroscedastic Equal-Mean & Unreliable-Prediction Benchmark (30 trials)...")
    hetero_summary = run_heteroscedastic_benchmark(n_trials=30)

    # Aggregate results
    std_summary = aggregate_records(std_records)
    noisy_summary = aggregate_records(noisy_records)

    roles = ["A_Driver", "B_Mediator", "C_Target", "D_BgDriver", "E_BgChild", "F_Distractor", "no_op"]
    role_diagnostics: Dict[str, Dict[str, float]] = {}
    for r in roles:
        role_diagnostics[r] = {
            "eig_mean": float(np.mean([d[r]["eig"] for d in all_role_diags if r in d])),
            "jsd_mean": float(np.mean([d[r]["jsd"] for d in all_role_diags if r in d])),
            "utility_mean": float(np.mean([d[r]["utility"] for d in all_role_diags if r in d])),
            "cost_mean": float(np.mean([d[r]["cost"] for d in all_role_diags if r in d])),
        }

    # Export CSVs
    std_records.sort(key=lambda r: (int(r["seed"]), str(r["world_mode"]), str(r["method"])))
    noisy_records.sort(key=lambda r: (int(r["seed"]), str(r["world_mode"]), str(r["method"])))
    _write_csv(csv_dir / "world_v6_per_world.csv", std_records + noisy_records)
    _write_csv(
        csv_dir / "world_v6_summary.csv",
        [{"method": m, **vals} for m, vals in std_summary.items()],
    )
    _write_csv(
        csv_dir / "world_v6_noisy_summary.csv",
        [{"method": m, **vals} for m, vals in noisy_summary.items()],
    )
    _write_csv(
        csv_dir / "world_v6_heteroscedastic.csv",
        [{"method": m, **vals} for m, vals in hetero_summary.items()],
    )

    # Export JSON snapshot
    snap_dir.mkdir(parents=True, exist_ok=True)
    with (snap_dir / "world_v6_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "test_seeds": test_seeds,
                    "obs_stage_steps": args.obs_steps,
                    "exp_stage_steps": args.exp_steps,
                    "discovery_step": args.discovery_step,
                },
                "standard_summary": std_summary,
                "high_noise_summary": noisy_summary,
                "heteroscedastic_summary": hetero_summary,
                "stage_b_role_diagnostics": role_diagnostics,
            },
            f,
            indent=2,
        )

    # Generate figures
    if trajectories_seed0:
        plot_stage_trajectories(
            trajectories=trajectories_seed0,
            obs_stage_steps=args.obs_steps,
            out_path=fig_dir / "v6_stage_trajectories.png",
        )
    plot_action_eig_and_heteroscedastic(
        role_diagnostics=role_diagnostics,
        hetero_summary=hetero_summary,
        out_path=fig_dir / "v6_action_eig_diagnostics.png",
    )
    plot_benchmark_summary(
        std_summary=std_summary,
        noisy_summary=noisy_summary,
        out_path=fig_dir / "v6_benchmark_summary.png",
    )

    # Print concise summary tables
    print("\n" + "=" * 112)
    print("WORLD V6 STANDARD HELD-OUT SUMMARY (18 Worlds: Seeds 601-606 x {chain, fork, unknown})")
    print("=" * 112)
    hdr = (
        f"{'Method':<20} | {'ObsIgn':>6} | {'AccAll':>6} | {'AccCF':>5} | {'AccUnk':>6} | "
        f"{'Brier':>5} | {'ECE':>5} | {'IG':>5} | {'Cost':>5} | {'IG/$':>5} | "
        f"{'F1Pre':>5} | {'F1Pst':>5} | {'nMSE':>6} | {'Bind':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m, v in std_summary.items():
        print(
            f"{m:<20} | {v['stage_a_norm_entropy']:>6.3f} | {v['disc_acc_all']:>6.3f} | "
            f"{v['disc_acc_chain_fork']:>5.3f} | {v['disc_acc_unknown']:>6.3f} | "
            f"{v['brier_post']:>5.3f} | {v['ece_post']:>5.3f} | {v['realized_ig_mean']:>5.2f} | "
            f"{v['total_cost_mean']:>5.2f} | {v['ig_per_cost']:>5.2f} | "
            f"{v['struct_f1_pre']:>5.3f} | {v['struct_f1_post']:>5.3f} | "
            f"{v['obs_nmse_post']:>6.3f} | {v['binding_acc']:>5.3f}"
        )

    print("\n" + "=" * 102)
    print("WORLD V6 HIGH-NOISE CALIBRATION STRESS TEST (18 Noisy Worlds: dyn_std=0.45, obs_std=0.14)")
    print("=" * 102)
    for m, v in noisy_summary.items():
        print(
            f"{m:<20} | ObsIgn={v['stage_a_norm_entropy']:.3f} | AccAll={v['disc_acc_all']:.3f} "
            f"(CF={v['disc_acc_chain_fork']:.3f}, Unk={v['disc_acc_unknown']:.3f}) | "
            f"Brier={v['brier_post']:.3f} | ECE={v['ece_post']:.3f} | "
            f"Int={v['num_active_int_mean']:.2f} | IG/$={v['ig_per_cost']:.2f} | F1={v['struct_f1_post']:.3f}"
        )

    print("\n" + "=" * 96)
    print("HETEROSCEDASTIC EQUAL-MEAN & UNRELIABLE-PREDICTION BENCHMARK (30 Trials)")
    print("=" * 96)
    for m, v in hetero_summary.items():
        print(
            f"{m:<20} | Acc={v['discrimination_acc']:.3f} | VarProbe={v['var_probe_rate']:.2f} | "
            f"Trap={v['noisy_trap_rate']:.2f} | EIG={v['eig_selected']:.3f} | "
            f"JSD={v['jsd_selected']:.3f} | RealIG={v['realized_ig']:.3f} | IG/$={v['ig_per_cost']:.2f}"
        )

    print("\nSTAGE B ROLE DIAGNOSTICS (Held-Out Mean):")
    for r in roles:
        v = role_diagnostics[r]
        print(f"  {r:<14}: EIG={v['eig_mean']:.4f} | PairwiseJSD={v['jsd_mean']:.4f} | Utility={v['utility_mean']:+.4f} | Cost={v['cost_mean']:.3f}")

    print(f"\nTotal benchmark elapsed: {time.perf_counter() - t_start:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
