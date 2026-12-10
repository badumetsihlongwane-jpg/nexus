"""Visualization utilities for NEXUS World V6 Active Causal Experimentation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_COLORS: Dict[str, str] = {
    "Full_NEXUS_V6": "#1b9e77",
    "Passive_NEXUS": "#7570b3",
    "Random_Intervention": "#d95f02",
    "MeanOnly_Selector": "#e7298a",
    "NoUnknown_Ablation": "#e6ab02",
}

HYP_COLORS: Dict[str, str] = {
    "chain": "#1f77b4",
    "fork": "#ff7f0e",
    "unknown": "#d62728",
}


def plot_stage_trajectories(
    trajectories: Dict[str, Dict[str, object]],
    obs_stage_steps: int,
    out_path: Path,
) -> None:
    """Plots Stage A -> B -> C posterior beliefs and entropy across Chain, Fork, and Unknown worlds."""
    modes = ["chain", "fork", "unknown"]
    titles = {
        "chain": "True World A: Chain (A -> B -> C)",
        "fork": "True World B: Fork (A -> B, A -> C)",
        "unknown": "True World U: Unknown (Antagonistic Triangle)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6), sharex="col")
    plt.subplots_adjust(hspace=0.28, wspace=0.24)

    for col, mode in enumerate(modes):
        data = trajectories[mode]
        full_hist = data["Full_NEXUS_V6"]["posterior_history"]
        rand_hist = data["Random_Intervention"]["posterior_history"]
        pass_hist = data["Passive_NEXUS"]["posterior_history"]
        nounk_hist = data["NoUnknown_Ablation"]["posterior_history"]
        int_steps_full = data["Full_NEXUS_V6"]["intervention_steps"]

        steps = [item[0] for item in full_hist]

        # Top panel: Posterior probabilities P(W | D)
        ax_top = axes[0, col]
        ax_top.axvspan(steps[0], obs_stage_steps, color="#f0f4f8", alpha=0.85, label="Stage A (Obs)" if col == 0 else None)
        ax_top.axvline(obs_stage_steps, color="#333333", linestyle="--", linewidth=1.1)

        for hname in ("chain", "fork", "unknown"):
            vals = [item[1].get(hname, 0.0) for item in full_hist]
            ax_top.plot(
                steps,
                vals,
                color=HYP_COLORS[hname],
                linewidth=2.2,
                label=f"P({hname})" if col == 0 else None,
            )

        if mode == "unknown":
            # Overlay NoUnknown_Ablation's overconfident false belief on the unknown world!
            nu_steps = [item[0] for item in nounk_hist]
            nu_max = [max(item[1].values()) for item in nounk_hist]
            ax_top.plot(
                nu_steps,
                nu_max,
                color="#e6ab02",
                linestyle=":",
                linewidth=2.0,
                label="NoUnknown max P (WRONG!)",
            )
            ax_top.legend(loc="center right", fontsize=8.0, framealpha=0.92)

        for idx_i, istep in enumerate(int_steps_full):
            ax_top.axvline(
                istep,
                color="#1b9e77",
                linestyle="-.",
                alpha=0.75,
                linewidth=1.1,
                label="do(B) executed" if (col == 0 and idx_i == 0) else None,
            )

        ax_top.set_title(titles[mode], fontsize=10.5, fontweight="bold")
        ax_top.set_ylim(-0.04, 1.06)
        ax_top.grid(True, alpha=0.25)
        if col == 0:
            ax_top.set_ylabel("Posterior Probability P(W | D)", fontsize=9.5)
            ax_top.legend(loc="center left", fontsize=8.0, framealpha=0.92)

        # Bottom panel: Normalized Shannon Entropy H(W | D) / log(K)
        ax_bot = axes[1, col]
        ax_bot.axvspan(steps[0], obs_stage_steps, color="#f0f4f8", alpha=0.85)
        ax_bot.axvline(obs_stage_steps, color="#333333", linestyle="--", linewidth=1.1)

        for mname, hist_m, ls in [
            ("Full_NEXUS_V6", full_hist, "-"),
            ("Random_Intervention", rand_hist, "--"),
            ("Passive_NEXUS", pass_hist, ":"),
        ]:
            s_m = [item[0] for item in hist_m]
            h_m = [item[2] / np.log(3.0) for item in hist_m]
            ax_bot.plot(
                s_m,
                h_m,
                color=METHOD_COLORS[mname],
                linestyle=ls,
                linewidth=2.1,
                label=mname if col == 0 else None,
            )

        ax_bot.set_ylim(-0.04, 1.08)
        ax_bot.set_xlabel("Time Step t", fontsize=9.5)
        ax_bot.grid(True, alpha=0.25)
        if col == 0:
            ax_bot.set_ylabel("Normalized Entropy H / log(3)", fontsize=9.5)
            ax_bot.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    fig.suptitle(
        "NEXUS World V6: Stage A Calibrated Ignorance -> Stage B Active do(B) -> Stage C Posterior Revision (Held-Out Seed 601)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_action_eig_and_heteroscedastic(
    role_diagnostics: Dict[str, Dict[str, float]],
    hetero_summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """Plots Stage B EIG/JSD/Utility across all 6 entity roles + Heteroscedastic Variance-Only benchmark."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.3))
    plt.subplots_adjust(wspace=0.30)

    # Left panel: Stage B action EIG, Pairwise JSD, and Penalized Utility across semantic entity roles
    roles = ["A_Driver", "B_Mediator", "C_Target", "D_BgDriver", "E_BgChild", "F_Distractor", "no_op"]
    short_labels = ["do(A)\nDriver", "do(B)\nMediator", "do(C)\nTarget", "do(D)\nBgDrv", "do(E)\nBgChd", "do(F)\nNoise", "no_op\nPassive"]
    x = np.arange(len(roles))
    w = 0.26

    eigs = [role_diagnostics[r]["eig_mean"] for r in roles]
    jsds = [role_diagnostics[r]["jsd_mean"] for r in roles]
    utils = [role_diagnostics[r]["utility_mean"] for r in roles]

    ax1.bar(x - w, eigs, width=w, color="#1b9e77", label="EIG(a) [nats]")
    ax1.bar(x, jsds, width=w, color="#386cb0", label="Pairwise JSD Diagnostic [nats]")
    ax1.bar(x + w, utils, width=w, color="#d95f02", label="Utility: EIG(a) - C(a) - R(a)")
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.8)
    ax1.set_ylabel("Information Gain / Utility (nats)", fontsize=9.5)
    ax1.set_title("Stage B Action Diagnostics Across 6 Entities (Seeds 601-606)", fontsize=10.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax1.grid(True, axis="y", alpha=0.25)

    # Right panel: Heteroscedastic Equal-Mean & Unreliable-Prediction Benchmark
    methods = ["Full_EIG", "MeanOnly_Selector", "Random_Intervention", "Passive"]
    m_labels = ["Full-Dist\nEIG + JSD", "Mean-Only\nDisagreement", "Random\nIntervention", "Passive\n(no_op)"]
    m_colors = ["#1b9e77", "#e7298a", "#d95f02", "#7570b3"]

    x2 = np.arange(len(methods))
    w2 = 0.34
    accs = [hetero_summary[m]["discrimination_acc"] for m in methods]
    probe_rates = [hetero_summary[m]["var_probe_rate"] for m in methods]

    bars1 = ax2.bar(x2 - w2 / 2, accs, width=w2, color=m_colors, alpha=0.92, label="Discrimination Accuracy (30 trials)")
    bars2 = ax2.bar(x2 + w2 / 2, probe_rates, width=w2, color=m_colors, alpha=0.45, hatch="//", edgecolor="#222222", label="Selected Variance-Only Probe Rate")

    for b in bars1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, fontsize=9.0)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Fraction / Accuracy", fontsize=9.5)
    ax2.set_title("Equal-Mean Heteroscedastic & High-Variance Trap (30 Trials)", fontsize=10.0, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    ax2.grid(True, axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_summary(
    std_summary: Dict[str, Dict[str, float]],
    noisy_summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """4-panel World V6 benchmark comparison across all 7 required metrics."""
    methods = [
        "Full_NEXUS_V6",
        "Passive_NEXUS",
        "Random_Intervention",
        "MeanOnly_Selector",
        "NoUnknown_Ablation",
    ]
    short = ["Full\nNEXUS V6", "Passive\nNEXUS", "Random\nInterv.", "Mean-Only\nSelector", "No-Unknown\nAblation"]
    colors = [METHOD_COLORS[m] for m in methods]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    plt.subplots_adjust(hspace=0.34, wspace=0.26)

    # Panel A: Intervention Discrimination Accuracy (Overall + Chain/Fork vs Unknown)
    ax = axes[0, 0]
    x = np.arange(len(methods))
    w = 0.25
    acc_all = [std_summary[m]["disc_acc_all"] for m in methods]
    acc_cf = [std_summary[m]["disc_acc_chain_fork"] for m in methods]
    acc_un = [std_summary[m]["disc_acc_unknown"] for m in methods]

    ax.bar(x - w, acc_all, width=w, color="#1b9e77", label="All 18 Worlds")
    ax.bar(x, acc_cf, width=w, color="#386cb0", label="Chain & Fork (12)")
    ax.bar(x + w, acc_un, width=w, color="#d62728", label="Unknown World (6)")
    for xi, v in zip(x - w, acc_all):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Accuracy", fontsize=9.5)
    ax.set_title("A. World Discrimination Accuracy (Held-Out Seeds 601-606)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Posterior Calibration (Brier Score — Standard & High-Noise Stress Test, lower is better!)
    ax = axes[0, 1]
    brier_std = [std_summary[m]["brier_post"] for m in methods]
    brier_noisy = [noisy_summary[m]["brier_post"] for m in methods]
    ece_std = [std_summary[m]["ece_post"] for m in methods]
    w2 = 0.26
    ax.bar(x - w2, brier_std, width=w2, color="#1b9e77", label="Brier (Standard, lower=better)")
    ax.bar(x, brier_noisy, width=w2, color="#d95f02", label="Brier (High-Noise Stress Test)")
    ax.bar(x + w2, ece_std, width=w2, color="#7570b3", label="ECE (Standard, lower=better)")
    for xi, v in zip(x - w2, brier_std):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    for xi, v in zip(x, brier_noisy):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, max(max(brier_std), max(brier_noisy), max(ece_std)) * 1.32 + 0.08)
    ax.set_ylabel("Calibration Error (Lower is Better)", fontsize=9.5)
    ax.set_title("B. Posterior Calibration (Brier Score & ECE — Standard vs Noisy)", fontsize=10.3, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.94)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Intervention Efficiency (Realized IG per Unit Cost) & Mediator Targeting Rate
    ax = axes[1, 0]
    effs = [std_summary[m]["ig_per_cost"] for m in methods]
    bars = ax.bar(x, effs, width=0.52, color=colors)
    for b, m in zip(bars, methods):
        h = b.get_height()
        cost_m = std_summary[m]["total_cost_mean"]
        n_int = std_summary[m]["num_active_int_mean"]
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 0.18,
            f"{h:.2f} nats/cost\n({n_int:.1f} int, C={cost_m:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, max(effs) * 1.28 + 0.5)
    ax.set_ylabel("Intervention Efficiency (nats / unit cost)", fontsize=9.5)
    ax.set_title("C. Intervention Efficiency (Realized IG / Total Cost)", fontsize=10.3, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Structural Recovery F1 (Pre vs Post) + Predictive Preservation (Obs nMSE)
    ax = axes[1, 1]
    f1_pre = [std_summary[m]["struct_f1_pre"] for m in methods]
    f1_post = [std_summary[m]["struct_f1_post"] for m in methods]
    nmse_post = [std_summary[m]["obs_nmse_post"] for m in methods]
    w3 = 0.26
    ax.bar(x - w3, f1_pre, width=w3, color="#9ecae1", label="Structural F1 (Stage A Pre)")
    ax.bar(x, f1_post, width=w3, color="#08519c", label="Structural F1 (Stage C Post)")
    ax.bar(x + w3, nmse_post, width=w3, color="#a1d99b", label="Obs Forecast nMSE (lower=better)")
    for xi, v in zip(x, f1_post):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("F1 Score / Forecast nMSE", fontsize=9.5)
    ax.set_title("D. Structural Recovery (Pre -> Post) & Predictive Preservation", fontsize=10.3, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "NEXUS World V6 Comprehensive Benchmark — 18 Held-Out Worlds + 18 High-Noise Calibration Worlds",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
