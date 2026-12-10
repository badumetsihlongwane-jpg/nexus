"""NEXUS V0.2 — Reproducible End-to-End Benchmark & Ablation Runner.

Executes:
  1. Direct V0.1 Prototype vs Repaired V0.2 comparison on the 3-entity regime-shift task.
  2. Phase 4 Main Benchmark (A. Fixed MLP, B. Standard Capsule, C. Hebbian-Only,
     D. Capsule + Hebbian, E. Full NEXUS V0.2) across held-out Test Worlds (5 seeds)
     and across Easy, Standard, and Hard difficulty regimes.
  3. Phase 4 Architectural Ablation Suite (disabling Routing, Hebbian Plasticity,
     Anti-Collapse, Adaptive Timescales, and Relationship Lifecycle) across Test Worlds.
  4. Exports CSV logs, JSON architecture snapshots, and PNG visualizations.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import concurrent.futures
import copy
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from nexus.baselines import (
    CapsuleHebbianBaseline,
    FixedMLPBaseline,
    HebbianOnlyBaseline,
    StandardCapsuleBaseline,
)
from nexus.metrics import OnlineRelationalLearner, RunEvaluationResult, StepTelemetry, evaluate_model_on_world
from nexus.organism import NEXUSConfig, NEXUSOrganismV2
from nexus.visualize import plot_benchmark_trajectories, plot_graph_evolution, plot_summary_bars
from nexus.world_v2 import DifficultyLevel, NEXUSWorldV2, WORLD_SPLITS, WorldConfig
import prototype_v01


MAIN_MODEL_NAMES = [
    "A_FixedMLP",
    "B_StdCapsule",
    "C_HebbianOnly",
    "D_CapHebbian",
    "E_NEXUS_v02",
]

ABLATION_ONLY_NAMES = [
    "NEXUS_NoRouting",
    "NEXUS_NoHebbian",
    "NEXUS_NoAntiCollapse",
    "NEXUS_NoAdaptiveTimescales",
    "NEXUS_NoLifecycle",
]


def instantiate_model(model_name: str, model_seed: int = 42) -> OnlineRelationalLearner:
    if model_name == "A_FixedMLP":
        return FixedMLPBaseline(seed=model_seed)
    if model_name == "B_StdCapsule":
        return StandardCapsuleBaseline(seed=model_seed)
    if model_name == "C_HebbianOnly":
        return HebbianOnlyBaseline(seed=model_seed)
    if model_name == "D_CapHebbian":
        return CapsuleHebbianBaseline(seed=model_seed)
    if model_name in ("E_NEXUS_v02", "NEXUS_Full"):
        return NEXUSOrganismV2(NEXUSConfig(), seed=model_seed)
    if model_name == "NEXUS_NoRouting":
        return NEXUSOrganismV2(NEXUSConfig(disable_routing=True), seed=model_seed)
    if model_name == "NEXUS_NoHebbian":
        return NEXUSOrganismV2(NEXUSConfig(disable_hebbian=True), seed=model_seed)
    if model_name == "NEXUS_NoAntiCollapse":
        return NEXUSOrganismV2(NEXUSConfig(disable_anticollapse=True), seed=model_seed)
    if model_name == "NEXUS_NoAdaptiveTimescales":
        return NEXUSOrganismV2(NEXUSConfig(disable_adaptive_timescales=True), seed=model_seed)
    if model_name == "NEXUS_NoLifecycle":
        return NEXUSOrganismV2(NEXUSConfig(disable_lifecycle=True), seed=model_seed)
    raise ValueError(f"Unknown model_name: {model_name}")


def _execute_single_job(args_tuple: Tuple[str, DifficultyLevel, int, int, int]) -> RunEvaluationResult:
    model_name, difficulty, world_seed, horizon, model_seed = args_tuple
    torch.set_num_threads(1)
    world = NEXUSWorldV2(seed=world_seed, config=WorldConfig.from_difficulty(difficulty, horizon=horizon))
    learner = instantiate_model(model_name, model_seed=model_seed)
    need_logs = difficulty == "standard" and (not model_name.startswith("NEXUS_"))
    return evaluate_model_on_world(
        model_name=model_name,
        model=learner,
        world=world,
        record_step_logs=need_logs,
    )


def aggregate_results(runs: List[RunEvaluationResult], group_keys: Tuple[str, ...] = ("model_name",)) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], List[RunEvaluationResult]] = {}
    for r in runs:
        key = tuple(getattr(r, k) for k in group_keys)
        grouped.setdefault(key, []).append(r)

    agg_rows: List[Dict[str, Any]] = []
    for key, r_list in grouped.items():
        row: Dict[str, Any] = {}
        for k_name, k_val in zip(group_keys, key):
            out_k = "model" if k_name == "model_name" else k_name
            row[out_k] = k_val
        row["num_seeds"] = len(r_list)

        metric_keys = list(r_list[0].summary.keys())
        for mk in metric_keys:
            vals = np.array([z.summary[mk] for z in r_list], dtype=np.float64)
            row[f"{mk}_mean"] = float(vals.mean())
            row[f"{mk}_std"] = float(vals.std(ddof=0))
        agg_rows.append(row)
    return agg_rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            formatted = {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in r.items()
            }
            writer.writerow(formatted)


def run_v01_vs_v02_sanity_audit(out_dir: Path) -> Dict[str, Any]:
    """Runs original 3-entity prototype_v01 vs repaired NEXUS V0.2 on 3-entity regime-switching task."""
    torch.manual_seed(42)
    world_1 = prototype_v01.RegimeSwitchingWorld(dim=4, shift_step=400)
    traj_prev_curr = [world_1.step() for _ in range(800)]

    torch.manual_seed(42)
    org_v01 = prototype_v01.RelationalCapsuleOrganism(obs_dim=4, latent_dim=6, ctx_dim=6, max_capsules=12)
    v01_latent_errs: List[float] = []
    for _, obs in traj_prev_curr:
        v01_latent_errs.append(float(org_v01.step(obs)))
    v01_true_est = sum(1 for c in org_v01.pool if c.status == "ESTABLISHED" and c.src == 0 and c.dst == 1)
    v01_spurious = sum(1 for c in org_v01.pool if not (c.src == 0 and c.dst == 1))

    torch.manual_seed(42)
    q1, _ = torch.linalg.qr(torch.randn(4, 4))
    q2, _ = torch.linalg.qr(torch.randn(4, 4))
    T1, T2 = 0.88 * q1, -0.92 * q2
    state = torch.randn(3, 4) * 0.4
    prev_da = torch.zeros(4)
    causal_obs_seq = [state.clone()]
    for t in range(800):
        T_act = T1 if t < 400 else T2
        imp = torch.randn(4) * (0.60 if t % 12 == 0 else 0.16)
        next_a = 0.86 * state[0] + imp
        next_b = 0.72 * state[1] + (T_act @ prev_da) + torch.randn(4) * 0.03
        next_c = 0.55 * state[2] + torch.randn(4) * 0.38
        prev_da = next_a - state[0]
        state = torch.stack([next_a, next_b, next_c], dim=0)
        causal_obs_seq.append(state.clone())

    cfg_3 = NEXUSConfig(
        num_entities=3,
        obs_dim=4,
        latent_dim=6,
        hidden_dim=12,
        ctx_dim=4,
        max_lag=2,
        max_capsules=6,
        enable_slot_binding=False,
    )
    org_v02 = NEXUSOrganismV2(cfg_3, seed=42)
    org_v02.observe_initial(causal_obs_seq[0])
    v02_b_nmse_window: List[float] = []
    for t in range(1, 801):
        pred = org_v02.predict_next()
        obs_now = causal_obs_seq[t]
        obs_prv = causal_obs_seq[t - 1]
        true_db = obs_now[1] - obs_prv[1]
        pred_db = pred[1] - obs_prv[1]
        v02_b_nmse_window.append(
            float(torch.sum((pred_db - true_db) ** 2).item()) / (float(torch.sum(true_db ** 2).item()) + 1e-5)
        )
        org_v02.update(obs_now)

    adj_v02, _ = org_v02.get_internal_adjacency()
    audit = {
        "prototype_v01": {
            "births": org_v01.births,
            "promotions": org_v01.promotions,
            "deaths": org_v01.deaths,
            "established_true_A_to_B": v01_true_est,
            "active_spurious_capsules_end": v01_spurious,
            "mean_sys_err_first_100": round(sum(v01_latent_errs[20:100]) / 80.0, 4),
            "mean_sys_err_last_100": round(sum(v01_latent_errs[700:800]) / 100.0, 4),
        },
        "repaired_v02_3entity": {
            "births": org_v02.births,
            "promotions": org_v02.promotions,
            "deaths": org_v02.deaths,
            "dormancies": org_v02.dormancies,
            "recoveries": org_v02.recoveries,
            "inferred_A_to_B_score": round(float(adj_v02[0, 1].item()), 4),
            "max_spurious_edge_score": round(
                max(float(adj_v02[u, v].item()) for u in range(3) for v in range(3) if (u, v) != (0, 1)),
                4,
            ),
            "target_B_nmse_early": round(sum(v02_b_nmse_window[10:60]) / 50.0, 4),
            "target_B_nmse_pre_shift": round(sum(v02_b_nmse_window[300:395]) / 95.0, 4),
            "target_B_nmse_post_adapt": round(sum(v02_b_nmse_window[500:795]) / 295.0, 4),
        },
    }

    out_json = out_dir / "snapshots" / "v01_vs_v02_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)
    k = 30
    v01_s = np.convolve(v01_latent_errs, np.ones(k) / k, mode="valid")
    v02_s = np.convolve(np.clip(v02_b_nmse_window, 0.0, 2.2), np.ones(k) / k, mode="valid")
    axes[0].plot(range(k, 801), v01_s, color="#d62728", lw=2.0, label="Prototype V0.1 SysErr (0 Promotions)")
    axes[0].axvline(400, color="#333333", ls="--", lw=1.0, label="Regime Shift t=400")
    axes[0].set_title("Prototype V0.1: Zero Promotions & Flat Error", fontweight="bold", fontsize=9.5)
    axes[0].set_xlabel("Step t")
    axes[0].set_ylabel("V0.1 Latent System Error")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(range(k, 801), v02_s, color="#2ca02c", lw=2.0, label="Repaired V0.2 Target B Δx nMSE")
    axes[1].axhline(1.0, color="#aa0000", ls=":", lw=1.0, label="No-Relationship Baseline (1.0)")
    axes[1].axvline(400, color="#333333", ls="--", lw=1.0, label="Regime Shift t=400")
    axes[1].set_title("Repaired NEXUS V0.2: Discovery & Regime Adaptation", fontweight="bold", fontsize=9.5)
    axes[1].set_xlabel("Step t")
    axes[1].set_ylabel("Observation Δx nMSE")
    axes[1].set_ylim(0.05, 1.65)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig_path = out_dir / "figures" / "v01_vs_v02_repair.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)
    return audit


def plot_difficulty_generalization(agg_all_diffs: List[Dict[str, Any]], out_path: Path) -> None:
    diffs = ["easy", "standard", "hard"]
    colors = {
        "A_FixedMLP": "#7f7f7f",
        "B_StdCapsule": "#ff7f0e",
        "C_HebbianOnly": "#8c564b",
        "D_CapHebbian": "#17becf",
        "E_NEXUS_v02": "#2ca02c",
    }

    lookup = {(r["model"], r["difficulty"]): r for r in agg_all_diffs}
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), dpi=160)
    metrics_cfg = [
        ("driven_target_nmse", "Driven Targets (R1,R2,R4) Δx nMSE (↓)", (0.25, 1.45)),
        ("edge_f1", "Causal Graph Edge F1 (↑)", (0.0, 1.0)),
        ("binding_accuracy", "Entity Binding Accuracy (↑)", (0.1, 1.05)),
    ]

    for ax, (m_key, title, ylim) in zip(axes, metrics_cfg):
        for mod in MAIN_MODEL_NAMES:
            ys = [lookup[(mod, d)][f"{m_key}_mean"] for d in diffs if (mod, d) in lookup]
            es = [lookup[(mod, d)][f"{m_key}_std"] for d in diffs if (mod, d) in lookup]
            if len(ys) == len(diffs):
                ax.errorbar(
                    diffs,
                    ys,
                    yerr=es,
                    marker="o",
                    lw=2.2 if "NEXUS" in mod else 1.5,
                    capsize=3,
                    color=colors[mod],
                    label=mod,
                )
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("World V2 Difficulty Tier")
    axes[0].axhline(1.0, color="#aa0000", ls=":", lw=1.0)
    axes[0].legend(fontsize=7.8, loc="upper left")
    fig.suptitle("NEXUS V0.2 — Generalization Across Difficulty & Observation-Shuffling Tiers (Test Split)", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEXUS V0.2 Benchmark and Ablation Suite.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--horizon", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument(
        "--reuse-baselines",
        action="store_true",
        help="Reuse deterministic cached baseline (A..D) metrics from out-dir while re-evaluating all NEXUS & ablation runs.",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = WORLD_SPLITS[args.split]  # type: ignore[index]

    t_global = time.perf_counter()
    print("=" * 96, flush=True)
    print(
        f"NEXUS V0.2 — SCIENTIFIC BENCHMARK SUITE (Split={args.split.upper()}, Seeds={seeds}, T={args.horizon}, Workers={args.workers})",
        flush=True,
    )
    print("=" * 96, flush=True)

    # 1. V0.1 vs V0.2 Audit
    audit = run_v01_vs_v02_sanity_audit(out_dir)
    print(
        f"[Phase 1 Audit] Prototype V0.1 Promotions={audit['prototype_v01']['promotions']}/{audit['prototype_v01']['births']} "
        f"vs Repaired V0.2 Target-B Post-Adapt nMSE={audit['repaired_v02_3entity']['target_B_nmse_post_adapt']:.4f} "
        f"(A->B score={audit['repaired_v02_3entity']['inferred_A_to_B_score']:.2f}, max spurious={audit['repaired_v02_3entity']['max_spurious_edge_score']:.2f})",
        flush=True,
    )

    results_map: Dict[Tuple[str, str, int], RunEvaluationResult] = {}
    cached_baselines = {"A_FixedMLP", "B_StdCapsule", "C_HebbianOnly", "D_CapHebbian"}
    per_seed_csv_path = out_dir / "csv" / "benchmark_per_seed.csv"
    first_seed = seeds[0]
    step_csv_path = out_dir / "csv" / f"step_telemetry_seed{first_seed}.csv"

    if args.reuse_baselines and per_seed_csv_path.exists() and step_csv_path.exists():
        cached_logs_by_model: Dict[str, List[StepTelemetry]] = {}
        with step_csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                m_n = row["model"]
                if m_n in cached_baselines:
                    cached_logs_by_model.setdefault(m_n, []).append(
                        StepTelemetry(
                            step=int(row["step"]),
                            regime_id=int(row["regime_id"]),
                            step_nmse=float(row["step_nmse"]),
                            step_rmse=float(row["step_rmse"]),
                            r1_nmse=float(row["r1_nmse"]),
                            r4_nmse=float(row["r4_nmse"]),
                            active_edge_count=int(row["active_edge_count"]),
                            oracle_edge_count=int(row["oracle_edge_count"]),
                            edge_precision=float(row["edge_precision"]),
                            edge_recall=float(row["edge_recall"]),
                            edge_f1=float(row["edge_f1"]),
                            confounded_fp=float(row["confounded_fp"]),
                            distractor_fp_count=int(row["distractor_fp_count"]),
                        )
                    )
        meta_cols = {"suite", "model", "difficulty", "world_seed"}
        with per_seed_csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                m_n = row["model"]
                diff_n = row["difficulty"]
                w_s = int(row["world_seed"])
                if m_n in cached_baselines and w_s in seeds:
                    summ = {k: float(v) for k, v in row.items() if k not in meta_cols}
                    s_logs = (
                        cached_logs_by_model.get(m_n, [])
                        if (diff_n == "standard" and w_s == first_seed)
                        else []
                    )
                    results_map[(m_n, diff_n, w_s)] = RunEvaluationResult(
                        model_name=m_n,
                        world_seed=w_s,
                        difficulty=diff_n,
                        summary=summ,
                        step_logs=s_logs,
                    )
        print(f"  Loaded {len(results_map)} cached deterministic baseline trajectories.", flush=True)

    # Build job list (skipping cached deterministic baseline trajectories when --reuse-baselines is active)
    jobs: List[Tuple[str, DifficultyLevel, int, int, int]] = []
    for diff in ("easy", "standard", "hard"):
        diff_typed: DifficultyLevel = diff  # type: ignore[assignment]
        for m_name in MAIN_MODEL_NAMES:
            for w_seed in seeds:
                if (m_name, diff, w_seed) not in results_map:
                    jobs.append((m_name, diff_typed, w_seed, args.horizon, 42))

    for ab_name in ABLATION_ONLY_NAMES:
        for w_seed in seeds:
            jobs.append((ab_name, "standard", w_seed, args.horizon, 42))

    done_cnt = 0
    total_jobs = len(jobs)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_to_job = {pool.submit(_execute_single_job, jb): jb for jb in jobs}
        for fut in concurrent.futures.as_completed(future_to_job):
            jb = future_to_job[fut]
            res = fut.result()
            results_map[(res.model_name, res.difficulty, res.world_seed)] = res
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == total_jobs:
                print(f"  Progress: {done_cnt}/{total_jobs} world trajectories evaluated...", flush=True)

    # Organize Main Benchmark Results
    all_main_runs: List[RunEvaluationResult] = []
    standard_runs_by_model: Dict[str, List[RunEvaluationResult]] = {}

    for diff in ("easy", "standard", "hard"):
        print(f"\n--- Main Benchmark | Difficulty: {diff.upper()} ---", flush=True)
        for m_name in MAIN_MODEL_NAMES:
            m_runs = [results_map[(m_name, diff, s)] for s in seeds]
            all_main_runs.extend(m_runs)
            if diff == "standard":
                standard_runs_by_model[m_name] = m_runs
            agg_one = aggregate_results(m_runs)[0]
            print(
                f"  {m_name:14s} | nMSE={agg_one['nmse_overall_mean']:.4f}±{agg_one['nmse_overall_std']:.4f} "
                f"| Drv_nMSE={agg_one['driven_target_nmse_mean']:.4f} "
                f"| Int_nMSE={agg_one['interventional_nmse_mean']:.4f} "
                f"| Bind={agg_one['binding_accuracy_mean']:.3f} "
                f"| F1={agg_one['edge_f1_mean']:.3f} (P={agg_one['edge_precision_mean']:.3f}, R={agg_one['edge_recall_mean']:.3f}) "
                f"| Lag={agg_one['lag_accuracy_mean']:.2f} "
                f"| Forget={agg_one['forgetting_index_mean']:+.3f} "
                f"| {agg_one['ms_per_step_mean']:.2f}ms/st ({int(agg_one['param_count_mean'])} prm)",
                flush=True,
            )

    # Organize Ablation Results (reusing E_NEXUS_v02 standard runs as NEXUS_Full)
    print(f"\n--- Phase 4 Architectural Ablations | Difficulty: STANDARD ---", flush=True)
    ablation_runs: List[RunEvaluationResult] = []
    full_clones: List[RunEvaluationResult] = []
    for s in seeds:
        cloned = copy.copy(results_map[("E_NEXUS_v02", "standard", s)])
        cloned.model_name = "NEXUS_Full"
        full_clones.append(cloned)
    ablation_runs.extend(full_clones)

    for ab_name in ["NEXUS_Full"] + ABLATION_ONLY_NAMES:
        if ab_name == "NEXUS_Full":
            ab_m_runs = full_clones
        else:
            ab_m_runs = [results_map[(ab_name, "standard", s)] for s in seeds]
            ablation_runs.extend(ab_m_runs)
        agg_ab = aggregate_results(ab_m_runs)[0]
        print(
            f"  {ab_name:26s} | nMSE={agg_ab['nmse_overall_mean']:.4f} "
            f"| Drv_nMSE={agg_ab['driven_target_nmse_mean']:.4f} "
            f"| F1={agg_ab['edge_f1_mean']:.3f} (P={agg_ab['edge_precision_mean']:.3f}, R={agg_ab['edge_recall_mean']:.3f}) "
            f"| Bind={agg_ab['binding_accuracy_mean']:.3f} "
            f"| Forget={agg_ab['forgetting_index_mean']:+.3f} "
            f"| eRank={agg_ab['repr_erank_ratio_mean']:.3f}",
            flush=True,
        )

    # Save CSV Logs & JSON Snapshots
    per_seed_rows: List[Dict[str, Any]] = []
    for r in all_main_runs + [z for z in ablation_runs if z.model_name != "NEXUS_Full"]:
        row: Dict[str, Any] = {
            "suite": "ablation" if r.model_name.startswith("NEXUS_") else "main",
            "model": r.model_name,
            "difficulty": r.difficulty,
            "world_seed": r.world_seed,
        }
        row.update(r.summary)
        per_seed_rows.append(row)
    write_csv(out_dir / "csv" / "benchmark_per_seed.csv", per_seed_rows)

    agg_main_all_diffs = aggregate_results(all_main_runs, group_keys=("model_name", "difficulty"))
    write_csv(out_dir / "csv" / "benchmark_aggregated.csv", agg_main_all_diffs)

    agg_main_standard = aggregate_results(
        [r for r in all_main_runs if r.difficulty == "standard"],
        group_keys=("model_name",),
    )
    agg_ablations = aggregate_results(ablation_runs, group_keys=("model_name",))
    write_csv(out_dir / "csv" / "ablations_aggregated.csv", agg_ablations)

    first_seed = seeds[0]
    step_rows: List[Dict[str, Any]] = []
    for m_name, r_list in standard_runs_by_model.items():
        r0 = [z for z in r_list if z.world_seed == first_seed][0]
        for st in r0.step_logs:
            d_row: Dict[str, Any] = {"model": m_name, "world_seed": first_seed}
            d_row.update(asdict(st))
            step_rows.append(d_row)
    write_csv(out_dir / "csv" / f"step_telemetry_seed{first_seed}.csv", step_rows)

    nexus_rep_run = [z for z in standard_runs_by_model["E_NEXUS_v02"] if z.world_seed == first_seed][0]
    snap_payload = {
        "world_seed": first_seed,
        "difficulty": "standard",
        "summary": nexus_rep_run.summary,
        "architecture_snapshots": nexus_rep_run.arch_snapshots,
        "graph_snapshots": nexus_rep_run.graph_snapshots,
    }
    snap_path = out_dir / "snapshots" / f"nexus_arch_snapshots_seed{first_seed}.json"
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text(json.dumps(snap_payload, indent=2), encoding="utf-8")

    summary_json_path = out_dir / "snapshots" / "all_models_summary.json"
    summary_json_path.write_text(
        json.dumps(
            {
                "split": args.split,
                "seeds": seeds,
                "v01_vs_v02_audit": audit,
                "main_benchmark_aggregated": agg_main_all_diffs,
                "ablations_aggregated": agg_ablations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_graph_evolution(nexus_rep_run, out_dir / "figures" / "graph_evolution_nexus.png")
    plot_benchmark_trajectories(standard_runs_by_model, out_dir / "figures" / "benchmark_trajectories.png")
    plot_summary_bars(agg_main_standard, agg_ablations, out_dir / "figures" / "benchmark_comparison.png")
    plot_difficulty_generalization(agg_main_all_diffs, out_dir / "figures" / "difficulty_generalization.png")

    total_dt = time.perf_counter() - t_global
    print("=" * 96, flush=True)
    print(f"BENCHMARK COMPLETE in {total_dt:.1f}s. Artifacts saved under: {out_dir.resolve()}", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
