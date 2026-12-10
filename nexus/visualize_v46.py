"""Visualization utilities for Unified V4 + V6 (NEXUS World V46)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_COLORS: Dict[str, str] = {
    "Unified_NEXUS_V46": "#1b9e77",
    "Passive_V4_Only": "#7570b3",
    "Random_Intervention": "#d95f02",
    "WrongDir_BoostPos": "#e7298a",
    "NoUnknown_Ablation": "#e6ab02",
}

HYP_COLORS: Dict[str, str] = {
    "pairwise": "#1f77b4",
    "conditional_gate": "#ff7f0e",
    "bilinear_synergy": "#2ca02c",
    "unknown": "#d62728",
}


def plot_four_world_trajectories(
    trajectories: Dict[str, Dict[str, object]],
    obs_stage_steps: int,
    out_path: Path,
) -> None:
    """4-column Stage A -> B -> C posterior & entropy trajectories across all 4 mechanism classes."""
    modes = ["pairwise", "conditional_gate", "bilinear_synergy", "unknown"]
    titles = {
        "pairwise": "World A: Pairwise\n(A -> C)",
        "conditional_gate": "World B: Conditional Gate\n(A --[B]--> C)",
        "bilinear_synergy": "World C: Bilinear Synergy\n({A, B} => C)",
        "unknown": "World U: Unknown\n(Orthogonal Off-Manifold)",
    }

    fig, axes = plt.subplots(2, 4, figsize=(17.2, 7.6), sharex="col")
    plt.subplots_adjust(hspace=0.28, wspace=0.22)

    for col, mode in enumerate(modes):
        data = trajectories[mode]
        full_hist = data["Unified_NEXUS_V46"]["posterior_history"]
        rand_hist = data["Random_Intervention"]["posterior_history"]
        pos_hist = data["WrongDir_BoostPos"]["posterior_history"]
        pass_hist = data["Passive_V4_Only"]["posterior_history"]
        int_steps = data["Unified_NEXUS_V46"]["intervention_steps"]

        steps = [item[0] for item in full_hist]

        # Top row: Posterior probabilities over the 4 MechanismCapsule hypotheses
        ax_top = axes[0, col]
        ax_top.axvspan(steps[0], obs_stage_steps, color="#f0f4f8", alpha=0.85, label="Stage A (Obs)" if col == 0 else None)
        ax_top.axvline(obs_stage_steps, color="#333333", linestyle="--", linewidth=1.0)

        for hname, lbl in [
            ("pairwise", "P(Pairwise)"),
            ("conditional_gate", "P(CondGate)"),
            ("bilinear_synergy", "P(Synergy)"),
            ("unknown", "P(Unknown)"),
        ]:
            vals = [item[1].get(hname, 0.0) for item in full_hist]
            ax_top.plot(
                steps,
                vals,
                color=HYP_COLORS[hname],
                linewidth=2.1,
                label=lbl if col == 0 else None,
            )

        for idx_i, istep in enumerate(int_steps):
            ax_top.axvline(
                istep,
                color="#1b9e77",
                linestyle="-.",
                alpha=0.75,
                linewidth=1.1,
                label="do(B: flip_neg)" if (col == 0 and idx_i == 0) else None,
            )

        ax_top.set_title(titles[mode], fontsize=10.0, fontweight="bold")
        ax_top.set_ylim(-0.04, 1.07)
        ax_top.grid(True, alpha=0.25)
        if col == 0:
            ax_top.set_ylabel("Target C Posterior P(W | D)", fontsize=9.5)
            ax_top.legend(loc="center left", fontsize=7.6, framealpha=0.93)

        # Bottom row: Normalized Entropy H(W | D) / log(4)
        ax_bot = axes[1, col]
        ax_bot.axvspan(steps[0], obs_stage_steps, color="#f0f4f8", alpha=0.85)
        ax_bot.axvline(obs_stage_steps, color="#333333", linestyle="--", linewidth=1.0)

        for mname, hist_m, ls in [
            ("Unified_NEXUS_V46", full_hist, "-"),
            ("WrongDir_BoostPos", pos_hist, "-."),
            ("Random_Intervention", rand_hist, "--"),
            ("Passive_V4_Only", pass_hist, ":"),
        ]:
            s_m = [item[0] for item in hist_m]
            h_m = [item[2] / np.log(4.0) for item in hist_m]
            ax_bot.plot(
                s_m,
                h_m,
                color=METHOD_COLORS[mname],
                linestyle=ls,
                linewidth=2.0,
                label=mname if col == 0 else None,
            )

        ax_bot.set_ylim(-0.04, 1.08)
        ax_bot.set_xlabel("Time Step t", fontsize=9.2)
        ax_bot.grid(True, alpha=0.25)
        if col == 0:
            ax_bot.set_ylabel("Normalized Entropy H / log(4)", fontsize=9.5)
            ax_bot.legend(loc="lower left", fontsize=7.6, framealpha=0.93)

    fig.suptitle(
        "Unified NEXUS V4+V6: 4-Way Mechanism Ignorance (Stage A) -> Active do(B: flip_neg) (Stage B) -> V4 Mechanism Commit (Stage C)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_action_direction_eig(
    action_diag: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """Bar chart of Stage B EIG, Pairwise JSD, and Penalized Utility across all 6 entities
    AND all 3 modulator intervention directions (flip_neg, zero, boost_pos) + no_op.
    """
    keys = [
        "B:flip_neg",
        "B:zero",
        "B:boost_pos",
        "A:dyn_push",
        "C:dyn_push",
        "D:dyn_push",
        "E:dyn_push",
        "F:dyn_push",
        "no_op",
    ]
    labels = [
        "do(B)\nflip_neg\n(-mu_B)",
        "do(B)\nzero\n(0)",
        "do(B)\nboost_pos\n(+2mu_B)",
        "do(A)\nDriver",
        "do(C)\nTarget",
        "do(D)\nBgDrv",
        "do(E)\nBgChd",
        "do(F)\nNoise",
        "no_op\nPassive",
    ]

    x = np.arange(len(keys))
    w = 0.26
    eigs = [action_diag[k]["eig_mean"] for k in keys]
    jsds = [action_diag[k]["jsd_mean"] for k in keys]
    utils = [action_diag[k]["utility_mean"] for k in keys]

    fig, ax = plt.subplots(figsize=(13.6, 5.2))
    b1 = ax.bar(x - w, eigs, width=w, color="#1b9e77", label="Summed EIG(a) across edges [nats]")
    ax.bar(x, jsds, width=w, color="#386cb0", label="Pairwise JSD Diagnostic [nats]")
    ax.bar(x + w, utils, width=w, color="#d95f02", label="Utility: EIG(a) - C(a) - R(a)")

    for b in b1:
        h = b.get_height()
        if h > 0.05:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(-0.28, max(eigs) * 1.24 + 0.2)
    ax.set_ylabel("Information Gain / Utility (nats)", fontsize=9.8)
    ax.set_title(
        "Stage B Action & Direction Selection: EIG Separates Not Just Entity B, But Exact Negative-Flip Direction (Seeds 1001-1006)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v46_benchmark_summary(
    std_summary: Dict[str, Dict[str, float]],
    noisy_summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """4-panel benchmark summary across 24 standard + 24 high-noise held-out worlds."""
    methods = [
        "Unified_NEXUS_V46",
        "Passive_V4_Only",
        "Random_Intervention",
        "WrongDir_BoostPos",
        "NoUnknown_Ablation",
    ]
    short = ["Unified\nV4+V6", "Passive\nV4 Only", "Random\nInterv.", "Wrong Dir\n(+2mu_B)", "No-Unknown\nAblation"]
    colors = [METHOD_COLORS[m] for m in methods]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.4))
    plt.subplots_adjust(hspace=0.36, wspace=0.26)
    x = np.arange(len(methods))

    # Panel A: 4-Way Mechanism Discrimination Accuracy
    ax = axes[0, 0]
    w = 0.25
    acc_all = [std_summary[m]["disc_acc_all"] for m in methods]
    acc_exp = [std_summary[m]["disc_acc_explicit3"] for m in methods]
    acc_unk = [std_summary[m]["disc_acc_unknown"] for m in methods]

    ax.bar(x - w, acc_all, width=w, color="#1b9e77", label="All 24 Worlds (4 Modes)")
    ax.bar(x, acc_exp, width=w, color="#386cb0", label="Explicit V4 Mechanisms (18)")
    ax.bar(x + w, acc_unk, width=w, color="#d62728", label="Unknown World (6)")
    for xi, v in zip(x - w, acc_all):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Accuracy", fontsize=9.5)
    ax.set_title("A. 4-Way Mechanism Discrimination (Seeds 1001-1006)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Posterior Calibration (4-Class Brier — Standard vs High-Noise + Standard ECE)
    ax = axes[0, 1]
    b_std = [std_summary[m]["brier_post"] for m in methods]
    b_nsy = [noisy_summary[m]["brier_post"] for m in methods]
    ece_s = [std_summary[m]["ece_post"] for m in methods]
    ax.bar(x - w, b_std, width=w, color="#1b9e77", label="Brier (Standard, lower=better)")
    ax.bar(x, b_nsy, width=w, color="#d95f02", label="Brier (High-Noise, 24 Worlds)")
    ax.bar(x + w, ece_s, width=w, color="#7570b3", label="ECE (Standard, lower=better)")
    for xi, v in zip(x - w, b_std):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    for xi, v in zip(x, b_nsy):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, max(max(b_std), max(b_nsy), max(ece_s)) * 1.35 + 0.08)
    ax.set_ylabel("Calibration Error (Lower is Better)", fontsize=9.5)
    ax.set_title("B. Posterior Calibration (Brier & ECE — Standard vs Noisy)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Intervention Efficiency (Realized IG per Unit Cost)
    ax = axes[1, 0]
    effs = [std_summary[m]["ig_per_cost"] for m in methods]
    bars = ax.bar(x, effs, width=0.52, color=colors)
    for b, m in zip(bars, methods):
        h = b.get_height()
        c_m = std_summary[m]["total_cost_mean"]
        n_i = std_summary[m]["num_active_int_mean"]
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + max(effs) * 0.03 + 0.15,
            f"{h:.2f} nats/cost\n({n_i:.1f} int, C={c_m:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, max(effs) * 1.30 + 0.5)
    ax.set_ylabel("Intervention Efficiency (nats / unit cost)", fontsize=9.5)
    ax.set_title("C. Intervention Efficiency (Summed IG / Total Cost)", fontsize=10.3, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Post-Resolution Counterfactual do(B=-mu_B) nMSE on Explicit 3 Mechanism Worlds!
    ax = axes[1, 1]
    do_c = [std_summary[m]["do_cf_nmse_explicit3"] for m in methods]
    obs_m = [std_summary[m]["obs_nmse_post"] for m in methods]
    w2 = 0.34
    b_do = ax.bar(x - w2 / 2, do_c, width=w2, color="#d62728", label="Post-Commit Counterfactual do(B=-mu) nMSE")
    ax.bar(x + w2 / 2, obs_m, width=w2, color="#1f77b4", label="Observational Forecast nMSE (Preservation)")
    for b in b_do:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, min(h, 1.55) + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, min(1.80, max(max(do_c), 1.0) * 1.25))
    ax.set_ylabel("Prediction Error nMSE (Lower is Better)", fontsize=9.5)
    ax.set_title("D. Counterfactual Generalization (V4 Commit) & Forecast Preservation", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Unified NEXUS V4+V6 Comprehensive Benchmark — 24 Standard + 24 High-Noise Held-Out Worlds",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
