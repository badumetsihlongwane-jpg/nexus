"""Reproducible Benchmark & Ablation Runner for Unified NEXUS V4 + V6 (World V46).

Evaluates 5 causal experimentation variants across:
  - 24 Standard Held-Out Worlds (seeds 1001..1006 x 4 observationally equivalent
    mechanism classes: 'pairwise', 'conditional_gate', 'bilinear_synergy', 'unknown'),
  - 24 High-Noise Calibration Worlds (dyn_std=0.35, obs_std=0.10, same 6 seeds x 4 modes).

Uses paired common-random-numbers Stage A checkpoints per seed (exact 4-way passive
equivalence guarantees all 4 modes and 5 methods start Stage B from identical learned
representations and zero oracle leakage!).

Exports:
  - results_v46/csv/world_v46_per_world.csv
  - results_v46/csv/world_v46_summary.csv
  - results_v46/csv/world_v46_noisy_summary.csv
  - results_v46/snapshots/world_v46_results.json
  - results_v46/figures/v46_four_world_trajectories.png
  - results_v46/figures/v46_action_direction_eig.png
  - results_v46/figures/v46_benchmark_summary.png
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
from typing import Dict, List, Tuple

import numpy as np
import torch

from nexus.organism import NEXUSConfig, solve_linear_assignment
from nexus.visualize_v46 import (
    plot_action_direction_eig,
    plot_four_world_trajectories,
    plot_v46_benchmark_summary,
)
from nexus.world_hypotheses import (
    NEXUSUnifiedCausalAgent,
    UnifiedExperimentSelector,
    UnifiedSelectionMode,
)
from nexus.world_v46 import NEXUSWorldV46, WORLD_V46_SEEDS, WorldV46Config, WorldV46Mode


METHODS: List[Tuple[str, UnifiedSelectionMode, bool]] = [
    ("Unified_NEXUS_V46", "full_eig", True),
    ("Passive_V4_Only", "passive", True),
    ("Random_Intervention", "random", True),
    ("WrongDir_BoostPos", "boost_pos_only", True),
    ("NoUnknown_Ablation", "full_eig", False),
]

MODES: Tuple[WorldV46Mode, ...] = ("pairwise", "conditional_gate", "bilinear_synergy", "unknown")


def _set_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)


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


def _compute_brier_and_ece_4way(
    probs_list: List[Dict[str, float]],
    true_modes: List[str],
    n_bins: int = 5,
) -> Tuple[float, float]:
    brier_vals: List[float] = []
    confs: List[float] = []
    corrs: List[float] = []
    for p_dict, y_true in zip(probs_list, true_modes):
        sq = sum((float(p_dict.get(c, 0.0)) - (1.0 if y_true == c else 0.0)) ** 2 for c in MODES)
        brier_vals.append(sq)
        best_c = max(p_dict, key=lambda k: p_dict[k])
        confs.append(float(p_dict[best_c]))
        corrs.append(1.0 if best_c == y_true else 0.0)

    brier = float(np.mean(brier_vals)) if brier_vals else 0.0
    conf_arr = np.array(confs, dtype=np.float64)
    corr_arr = np.array(corrs, dtype=np.float64)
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


def _run_post_commit_counterfactual_probe(
    world: NEXUSWorldV46,
    agent: NEXUSUnifiedCausalAgent,
) -> float:
    """Evaluates live committed V4 MechanismCapsule accuracy on target C under an unseen
    counterfactual do(A = +/-v, B = -mu_B) test intervention (cloned world, ZERO leakage!).
    """
    orcl = world.get_oracle_snapshot()
    eA, eB, eC = orcl.triad_entities
    vg = orcl.v_gate_z
    a_vecs = [torch.tensor([1.2, -0.7, 0.8, -0.5]), torch.tensor([-1.1, 0.8, -0.6, 0.7])]

    err_sq = 0.0
    base_sq = 0.0
    for a_v in a_vecs:
        w_cl = world.clone_world()
        ag_cl = copy.deepcopy(agent)
        w_cl.apply_canonical_intervention(eA, a_v)
        w_cl.apply_canonical_intervention(eB, -1.0 * vg)
        _ = ag_cl.predict_next()
        obs_1 = w_cl.step()
        ag_cl.update(w_cl.t, obs_1)

        pred_rows = ag_cl.predict_next()
        _ = w_cl.step()
        snap = w_cl.get_oracle_snapshot()
        inv_prev = torch.argsort(snap.prev_obs_perm)
        pred_c = pred_rows[inv_prev]
        dx_p = pred_c[eC] - snap.prev_entity_obs[eC]
        dx_t = snap.true_entity_obs[eC] - snap.prev_entity_obs[eC]
        err_sq += float(torch.sum((dx_p - dx_t) ** 2).item())
        base_sq += float(torch.sum(dx_t * dx_t).item())

    return err_sq / (base_sq + 1e-8)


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
    _set_single_thread()

    # Stage A is bit-for-bit identical across all 4 mechanism modes for a fixed seed!
    base_cfg = WorldV46Config(
        world_mode="pairwise",
        obs_stage_steps=obs_stage_steps,
        exp_stage_steps=exp_stage_steps,
        obs_noise_std=obs_noise_std,
        dyn_noise_std=dyn_noise_std,
    )
    base_world = NEXUSWorldV46(seed=seed, config=base_cfg)
    base_agent = NEXUSUnifiedCausalAgent(
        nexus_cfg=NEXUSConfig(),
        selection_mode="full_eig",
        include_unknown=True,
        discovery_step=discovery_step,
        obs_stage_steps=obs_stage_steps,
        experiment_interval=10,
        max_experiments=6,
        seed=seed,
    )
    base_agent.observe_initial(base_world.reset())

    stage_a_r2s: List[torch.Tensor] = []
    stage_a_perms: List[torch.Tensor] = []
    for t in range(1, obs_stage_steps + 1):
        _ = base_agent.predict_next()
        obs_t = base_world.step()
        orcl = base_world.get_oracle_snapshot()
        base_agent.update(t, obs_t)
        stage_a_r2s.append(base_agent.get_last_row_to_slot().clone())
        stage_a_perms.append(orcl.obs_perm.clone())

    c2s_a, _ = _fit_slot_alignment(stage_a_r2s, stage_a_perms)

    # Prepare paired NoUnknown Stage A checkpoint
    base_agent_no_unk = copy.deepcopy(base_agent)
    base_agent_no_unk.include_unknown = False
    base_agent_no_unk._discover_stage_a_mechanistic_worlds()
    # Replay Stage A observational steps (discovery_step+1..obs_stage_steps) cleanly
    for idx_s in range(discovery_step + 1, obs_stage_steps + 1):
        zc_p, zp_p = base_agent_no_unk._current_z_states(base_agent_no_unk._raw_hist[idx_s - 1])
        zc_c, _ = base_agent_no_unk._current_z_states(base_agent_no_unk._raw_hist[idx_s])
        for grp in base_agent_no_unk.groups:
            dists = {
                h.name: h.predict_z_distribution(zc_p, zp_p[grp.modulator_slot], m_intervened=False)  # type: ignore[attr-defined]
                for h in grp.population.hypotheses
            }
            grp.posterior.update_from_distributions(idx_s, zc_c[grp.target_slot], dists)

    records: List[Dict[str, object]] = []
    trajectories: Dict[str, Dict[str, object]] = {}
    action_diag_samples: List[Dict[str, Dict[str, float]]] = []

    for mode in MODES:
        world_a = base_world.clone_world()
        world_a.config = WorldV46Config(
            world_mode=mode,
            obs_stage_steps=obs_stage_steps,
            exp_stage_steps=exp_stage_steps,
            obs_noise_std=obs_noise_std,
            dyn_noise_std=dyn_noise_std,
        )
        if save_trajectory:
            trajectories[mode] = {}

        for m_name, sel_mode, inc_unk in METHODS:
            t0_m = time.perf_counter()
            world = world_a.clone_world()
            agent = copy.deepcopy(base_agent if inc_unk else base_agent_no_unk)
            agent.selection_mode = sel_mode
            agent.selector = UnifiedExperimentSelector(
                lambda_cost=1.0,
                lambda_risk=0.5,
                n_mc_samples=160,
                selection_mode=sel_mode,
                seed=seed * 23 + hash(mode) % 97,
            )

            orcl_pre = world.get_oracle_snapshot()
            eA, eB, eC = orcl_pre.triad_entities
            eD, eE = orcl_pre.bg_pair_entities
            sB = int(c2s_a[eB].item())
            sC = int(c2s_a[eC].item())
            sE = int(c2s_a[eE].item())

            slot_to_short_role = {
                int(c2s_a[orcl_pre.role_to_canonical["R0_DriverA"]].item()): "A",
                int(c2s_a[orcl_pre.role_to_canonical["R1_ModulatorB"]].item()): "B",
                int(c2s_a[orcl_pre.role_to_canonical["R2_AmbiguousTarget"]].item()): "C",
                int(c2s_a[orcl_pre.role_to_canonical["R3_BgDriver"]].item()): "D",
                int(c2s_a[orcl_pre.role_to_canonical["R4_BgChild"]].item()): "E",
                int(c2s_a[orcl_pre.role_to_canonical["R5_Distractor"]].item()): "F",
            }

            grp_c_pre = agent.get_group_for_target(sC)
            grp_e_pre = agent.get_group_for_target(sE)
            assert grp_c_pre is not None and grp_e_pre is not None

            stage_a_h_tot = sum(g.posterior.entropy() for g in agent.groups)
            stage_a_norm_h_c = grp_c_pre.posterior.normalized_entropy()

            stage_bc_r2s: List[torch.Tensor] = []
            stage_bc_perms: List[torch.Tensor] = []
            obs_pred_sq: List[float] = []
            obs_true_sq: List[float] = []
            int_steps_exec: List[int] = []

            cmd0 = agent.maybe_select_experiment(obs_stage_steps)
            if cmd0 is not None:
                row_acts0, _ = cmd0
                world.apply_row_interventions(row_acts0)
                int_steps_exec.append(obs_stage_steps + 1)

            for t in range(obs_stage_steps + 1, obs_stage_steps + exp_stage_steps + 1):
                pred_rows = agent.predict_next()
                obs_t = world.step()
                orcl = world.get_oracle_snapshot()
                was_int = len(orcl.intervened_entities) > 0
                prev_was_int = (t - 1) in int_steps_exec
                agent.update(t, obs_t)

                stage_bc_r2s.append(agent.get_last_row_to_slot().clone())
                stage_bc_perms.append(orcl.obs_perm.clone())

                if (not was_int) and (not prev_was_int):
                    inv_prev = torch.argsort(orcl.prev_obs_perm)
                    pred_c = pred_rows[inv_prev]
                    dx_p = pred_c - orcl.prev_entity_obs
                    dx_t = orcl.true_entity_obs - orcl.prev_entity_obs
                    obs_pred_sq.append(float(torch.mean((dx_p - dx_t) ** 2).item()))
                    obs_true_sq.append(float(torch.mean(dx_t * dx_t).item()))

                if t < obs_stage_steps + exp_stage_steps - 2:
                    cmd = agent.maybe_select_experiment(t)
                    if cmd is not None:
                        row_acts, _ = cmd
                        world.apply_row_interventions(row_acts)
                        int_steps_exec.append(t + 1)

            # Capture Stage B action/direction diagnostics once per seed
            if mode == "pairwise" and m_name == "Unified_NEXUS_V46" and agent.first_stage_b_evals is not None:
                diag_s: Dict[str, Dict[str, float]] = {}
                for ev in agent.first_stage_b_evals:
                    if ev.action.is_noop:
                        k_lbl = "no_op"
                    elif ev.action.direction_tag == "joint_flip":
                        continue
                    else:
                        rl = slot_to_short_role[ev.action.primary_slot]
                        k_lbl = f"{rl}:{ev.action.direction_tag}"
                    cur = diag_s.get(k_lbl)
                    if cur is None or ev.utility > cur["utility"]:
                        diag_s[k_lbl] = {
                            "eig": ev.eig_total,
                            "jsd": ev.jsd_total,
                            "utility": ev.utility,
                            "cost": ev.cost,
                        }
                action_diag_samples.append(diag_s)

            # Evaluate post-experiment outcomes
            _, bind_acc = _fit_slot_alignment(stage_a_r2s + stage_bc_r2s, stage_a_perms + stage_bc_perms)
            grp_c = agent.get_group_for_target(sC)
            grp_e = agent.get_group_for_target(sE)
            assert grp_c is not None and grp_e is not None

            probs_c = grp_c.posterior.probabilities()
            map_c, prob_c = grp_c.posterior.map_hypothesis()
            map_e, _ = grp_e.posterior.map_hypothesis()
            disc_c = 1.0 if map_c == mode else 0.0
            disc_e = 1.0 if map_e == "pairwise" else 0.0

            post_h_tot = sum(g.posterior.entropy() for g in agent.groups)
            realized_ig_tot = max(0.0, stage_a_h_tot - post_h_tot)
            tot_cost = agent.total_intervention_cost()
            n_int = agent.num_active_interventions()
            ig_per_cost = realized_ig_tot / tot_cost if tot_cost > 1e-8 else 0.0

            active_logs = [r for r in agent.intervention_log if not r.get("is_noop", False)]
            first_flip_neg = (
                1.0
                if (
                    active_logs
                    and active_logs[0].get("primary_slot") == sB
                    and active_logs[0].get("direction_tag") in ("flip_neg", "joint_flip")
                )
                else 0.0
            )
            obs_nmse_post = float(np.sum(obs_pred_sq)) / (float(np.sum(obs_true_sq)) + 1e-8)

            # Post-resolution counterfactual do(B = -mu_B) prediction error using committed V4 MechanismCapsule!
            do_cf_nmse_c = _run_post_commit_counterfactual_probe(world, agent)

            records.append(
                {
                    "suite": suite_tag,
                    "seed": seed,
                    "world_mode": mode,
                    "method": m_name,
                    "stage_a_norm_h": stage_a_norm_h_c,
                    "post_p_pairwise": probs_c.get("pairwise", 0.0),
                    "post_p_conditional_gate": probs_c.get("conditional_gate", 0.0),
                    "post_p_bilinear_synergy": probs_c.get("bilinear_synergy", 0.0),
                    "post_p_unknown": probs_c.get("unknown", 0.0),
                    "map_c": map_c,
                    "map_prob_c": prob_c,
                    "disc_c": disc_c,
                    "disc_e_bg": disc_e,
                    "realized_ig_tot": realized_ig_tot,
                    "num_active_int": float(n_int),
                    "total_cost": tot_cost,
                    "ig_per_cost": ig_per_cost,
                    "first_flip_neg": first_flip_neg,
                    "do_cf_nmse_c": do_cf_nmse_c,
                    "obs_nmse_post": obs_nmse_post,
                    "binding_acc": bind_acc,
                    "runtime_sec": time.perf_counter() - t0_m,
                }
            )

            if save_trajectory:
                trajectories[mode][m_name] = {
                    "posterior_history": grp_c.posterior.history,
                    "intervention_steps": int_steps_exec,
                }

    return {
        "records": records,
        "trajectories": trajectories if save_trajectory else None,
        "action_diag_samples": action_diag_samples,
    }


def aggregate_v46(records: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for m_name, _, _ in METHODS:
        rows = [r for r in records if r["method"] == m_name]
        exp3 = [r for r in rows if r["world_mode"] in ("pairwise", "conditional_gate", "bilinear_synergy")]
        unk = [r for r in rows if r["world_mode"] == "unknown"]

        probs_list = [
            {
                "pairwise": float(r["post_p_pairwise"]),
                "conditional_gate": float(r["post_p_conditional_gate"]),
                "bilinear_synergy": float(r["post_p_bilinear_synergy"]),
                "unknown": float(r["post_p_unknown"]),
            }
            for r in rows
        ]
        true_modes = [str(r["world_mode"]) for r in rows]
        brier, ece = _compute_brier_and_ece_4way(probs_list, true_modes)

        tot_ig = float(np.sum([float(r["realized_ig_tot"]) for r in rows]))
        tot_cost = float(np.sum([float(r["total_cost"]) for r in rows]))

        out[m_name] = {
            "stage_a_norm_h": float(np.mean([float(r["stage_a_norm_h"]) for r in rows])),
            "disc_acc_all": float(np.mean([float(r["disc_c"]) for r in rows])),
            "disc_acc_explicit3": float(np.mean([float(r["disc_c"]) for r in exp3])),
            "disc_acc_unknown": float(np.mean([float(r["disc_c"]) for r in unk])),
            "disc_bg_pairwise": float(np.mean([float(r["disc_e_bg"]) for r in rows])),
            "brier_post": brier,
            "ece_post": ece,
            "realized_ig_mean": float(np.mean([float(r["realized_ig_tot"]) for r in rows])),
            "num_active_int_mean": float(np.mean([float(r["num_active_int"]) for r in rows])),
            "total_cost_mean": float(np.mean([float(r["total_cost"]) for r in rows])),
            "ig_per_cost": tot_ig / tot_cost if tot_cost > 1e-8 else 0.0,
            "first_flip_neg_rate": float(np.mean([float(r["first_flip_neg"]) for r in rows])),
            "do_cf_nmse_explicit3": float(np.mean([float(r["do_cf_nmse_c"]) for r in exp3])),
            "obs_nmse_post": float(np.mean([float(r["obs_nmse_post"]) for r in rows])),
            "binding_acc": float(np.mean([float(r["binding_acc"]) for r in rows])),
        }
    return out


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
    parser = argparse.ArgumentParser(description="Run Unified NEXUS V4+V6 (World V46) benchmark.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default="/Users/zack/nexus/results_v46")
    parser.add_argument("--obs-steps", type=int, default=180)
    parser.add_argument("--exp-steps", type=int, default=72)
    parser.add_argument("--discovery-step", type=int, default=130)
    args = parser.parse_args()

    _set_single_thread()
    out_dir = Path(args.out_dir)
    csv_dir = out_dir / "csv"
    snap_dir = out_dir / "snapshots"
    fig_dir = out_dir / "figures"

    test_seeds = WORLD_V46_SEEDS["test"]
    t0 = time.perf_counter()

    # 1. Standard Held-Out Suite (6 seeds x 4 modes = 24 worlds x 5 methods = 120 runs)
    print(f"Running Unified NEXUS V4+V6 Standard Suite ({len(test_seeds)} seeds x 4 modes x 5 methods)...")
    std_records: List[Dict[str, object]] = []
    trajectories_seed0: Dict[str, Dict[str, object]] = {}
    all_action_diags: List[Dict[str, Dict[str, float]]] = []

    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs = {
            ex.submit(
                _run_seed_suite,
                seed=s,
                obs_stage_steps=args.obs_steps,
                exp_stage_steps=args.exp_steps,
                discovery_step=args.discovery_step,
                obs_noise_std=0.035,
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
            all_action_diags.extend(res["action_diag_samples"])  # type: ignore[arg-type]
            if res["trajectories"] is not None:
                trajectories_seed0 = res["trajectories"]  # type: ignore[assignment]
            print(f"  [Standard] Seed {s} completed.")

    # 2. High-Noise Calibration Stress Test (6 seeds x 4 modes = 24 noisy worlds)
    print(f"Running Unified NEXUS V4+V6 High-Noise Calibration Suite (dyn_std=0.35, obs_std=0.10)...")
    noisy_records: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 2))) as ex:
        futs_n = {
            ex.submit(
                _run_seed_suite,
                seed=s,
                obs_stage_steps=args.obs_steps,
                exp_stage_steps=args.exp_steps,
                discovery_step=args.discovery_step,
                obs_noise_std=0.10,
                dyn_noise_std=0.35,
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

    std_summary = aggregate_v46(std_records)
    noisy_summary = aggregate_v46(noisy_records)

    diag_keys = ["B:flip_neg", "B:zero", "B:boost_pos", "A:dyn_push", "C:dyn_push", "D:dyn_push", "E:dyn_push", "F:dyn_push", "no_op"]
    action_diag_mean: Dict[str, Dict[str, float]] = {}
    for k in diag_keys:
        action_diag_mean[k] = {
            "eig_mean": float(np.mean([d[k]["eig"] for d in all_action_diags if k in d])),
            "jsd_mean": float(np.mean([d[k]["jsd"] for d in all_action_diags if k in d])),
            "utility_mean": float(np.mean([d[k]["utility"] for d in all_action_diags if k in d])),
            "cost_mean": float(np.mean([d[k]["cost"] for d in all_action_diags if k in d])),
        }

    # Export CSVs & JSON
    std_records.sort(key=lambda r: (int(r["seed"]), str(r["world_mode"]), str(r["method"])))
    noisy_records.sort(key=lambda r: (int(r["seed"]), str(r["world_mode"]), str(r["method"])))
    _write_csv(csv_dir / "world_v46_per_world.csv", std_records + noisy_records)
    _write_csv(csv_dir / "world_v46_summary.csv", [{"method": m, **v} for m, v in std_summary.items()])
    _write_csv(csv_dir / "world_v46_noisy_summary.csv", [{"method": m, **v} for m, v in noisy_summary.items()])

    snap_dir.mkdir(parents=True, exist_ok=True)
    with (snap_dir / "world_v46_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_seeds": test_seeds,
                "standard_summary": std_summary,
                "high_noise_summary": noisy_summary,
                "stage_b_action_diagnostics": action_diag_mean,
            },
            f,
            indent=2,
        )

    # Render Figures
    if trajectories_seed0:
        plot_four_world_trajectories(trajectories_seed0, args.obs_steps, fig_dir / "v46_four_world_trajectories.png")
    plot_action_direction_eig(action_diag_mean, fig_dir / "v46_action_direction_eig.png")
    plot_v46_benchmark_summary(std_summary, noisy_summary, fig_dir / "v46_benchmark_summary.png")

    # Print Summary Tables
    print("\n" + "=" * 124)
    print("UNIFIED V4+V6 (WORLD V46) STANDARD HELD-OUT SUMMARY (24 Worlds: Seeds 1001-1006 x 4 Mechanism Classes)")
    print("=" * 124)
    hdr = (
        f"{'Method':<20} | {'ObsIgn':>6} | {'AccAll':>6} | {'Acc3M':>5} | {'AccUnk':>6} | {'BgPair':>6} | "
        f"{'Brier':>5} | {'ECE':>5} | {'IG':>5} | {'Cost':>5} | {'IG/C':>5} | {'doCF':>5} | {'nMSE':>5} | {'Bind':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for m, v in std_summary.items():
        print(
            f"{m:<20} | {v['stage_a_norm_h']:>6.3f} | {v['disc_acc_all']:>6.3f} | "
            f"{v['disc_acc_explicit3']:>5.3f} | {v['disc_acc_unknown']:>6.3f} | {v['disc_bg_pairwise']:>6.3f} | "
            f"{v['brier_post']:>5.3f} | {v['ece_post']:>5.3f} | {v['realized_ig_mean']:>5.2f} | "
            f"{v['total_cost_mean']:>5.2f} | {v['ig_per_cost']:>5.2f} | {v['do_cf_nmse_explicit3']:>5.3f} | "
            f"{v['obs_nmse_post']:>5.3f} | {v['binding_acc']:>5.3f}"
        )

    print("\n" + "=" * 108)
    print("UNIFIED V4+V6 HIGH-NOISE CALIBRATION STRESS TEST (24 Noisy Worlds: dyn_std=0.35, obs_std=0.10)")
    print("=" * 108)
    for m, v in noisy_summary.items():
        print(
            f"{m:<20} | ObsIgn={v['stage_a_norm_h']:.3f} | AccAll={v['disc_acc_all']:.3f} "
            f"(3M={v['disc_acc_explicit3']:.3f}, Unk={v['disc_acc_unknown']:.3f}, Bg={v['disc_bg_pairwise']:.3f}) | "
            f"Brier={v['brier_post']:.3f} | ECE={v['ece_post']:.3f} | Int={v['num_active_int_mean']:.2f} | "
            f"IG/C={v['ig_per_cost']:.2f} | doCF={v['do_cf_nmse_explicit3']:.3f}"
        )

    print("\nSTAGE B ACTION & DIRECTION DIAGNOSTICS (Held-Out Mean):")
    for k in diag_keys:
        v = action_diag_mean[k]
        print(f"  {k:<12}: EIG={v['eig_mean']:.4f} | PairwiseJSD={v['jsd_mean']:.4f} | Utility={v['utility_mean']:+.4f} | Cost={v['cost_mean']:.3f}")

    print(f"\nTotal benchmark elapsed: {time.perf_counter() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
