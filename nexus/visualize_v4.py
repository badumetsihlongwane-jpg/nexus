"""Visualization utilities for NEXUS World V4 Higher-Order Mechanism Discovery & Template Reuse."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_COLORS: Dict[str, str] = {
    "NEXUS_V4_Full": "#1b9e77",
    "NEXUS_V03_Pairwise": "#386cb0",
    "NoCondGate_Ablation": "#e7298a",
    "DenseBilinear_NoLifecycle": "#d95f02",
    "Bound_MLP_Baseline": "#7570b3",
}


def plot_mechanism_breakdown(
    summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """2-panel plot: Per-mechanism observational delta-x nMSE & structured counterfactual do-probe nMSE."""
    methods = [
        "NEXUS_V4_Full",
        "NEXUS_V03_Pairwise",
        "NoCondGate_Ablation",
        "DenseBilinear_NoLifecycle",
        "Bound_MLP_Baseline",
    ]
    short = ["NEXUS V4\nFull", "NEXUS V0.3\nPairwise", "No-CondGate\nAblation", "Dense Bilin.\nNoLifecycle", "Bound MLP\n(13.6k)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.4))
    plt.subplots_adjust(wspace=0.26)

    # Panel A: Per-target observational delta-x nMSE
    x = np.arange(len(methods))
    w = 0.20
    nmse_syn = [summary[m]["nmse_synergy"] for m in methods]
    nmse_cg = [summary[m]["nmse_condgate"] for m in methods]
    nmse_add = [summary[m]["nmse_additive"] for m in methods]
    nmse_ovr = [summary[m]["nmse_overall"] for m in methods]

    ax1.bar(x - 1.5 * w, nmse_syn, width=w, color="#d62728", label="R2 Pure Synergy ({A,B}=>C)")
    ax1.bar(x - 0.5 * w, nmse_cg, width=w, color="#ff7f0e", label="R3 Cond. Gate (A--[B]-->D)")
    ax1.bar(x + 0.5 * w, nmse_add, width=w, color="#2ca02c", label="R4 Additive Control (A+B->E)")
    ax1.bar(x + 1.5 * w, nmse_ovr, width=w, color="#1f77b4", label="Overall 6-Entity nMSE")

    for xi, v in zip(x - 1.5 * w, nmse_syn):
        ax1.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for xi, v in zip(x - 0.5 * w, nmse_cg):
        ax1.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax1.axhline(1.0, color="#555555", linestyle=":", linewidth=0.9, label="Persistence Null (1.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.6)
    ax1.set_ylim(0.0, max(max(nmse_syn), max(nmse_cg), max(nmse_add), 1.05) * 1.25)
    ax1.set_ylabel("Pre-Step Forecast Delta-x nMSE (Lower is Better)", fontsize=9.3)
    ax1.set_title("A. Observational Forecast Error by Mechanism Class (Seeds 801-806)", fontsize=10.1, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.94, ncol=2)
    ax1.grid(True, axis="y", alpha=0.25)

    # Panel B: Structured Counterfactual do-Intervention nMSE
    do_syn = [summary[m]["do_nmse_synergy"] for m in methods]
    do_cg = [summary[m]["do_nmse_condgate"] for m in methods]
    do_add = [summary[m]["do_nmse_additive"] for m in methods]
    w2 = 0.25

    ax2.bar(x - w2, do_syn, width=w2, color="#d62728", label="Synergy Joint do(A, +/-B) Probe")
    ax2.bar(x, do_cg, width=w2, color="#ff7f0e", label="CondGate do(B=ON/OFF) Suppress Probe")
    ax2.bar(x + w2, do_add, width=w2, color="#2ca02c", label="Additive Independence Probe")

    for xi, v in zip(x - w2, do_syn):
        ax2.text(xi, min(v, 1.45) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for xi, v in zip(x, do_cg):
        ax2.text(xi, min(v, 1.45) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3)

    ax2.axhline(1.0, color="#555555", linestyle=":", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8.6)
    ax2.set_ylim(0.0, min(1.65, max(max(do_syn), max(do_cg), max(do_add), 1.05) * 1.28))
    ax2.set_ylabel("Counterfactual do-Intervention nMSE (Lower is Better)", fontsize=9.3)
    ax2.set_title("B. Structured Counterfactual do-Intervention Accuracy (Seeds 801-806)", fontsize=10.1, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.94)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "NEXUS World V4: Higher-Order Synergy, Conditional Gating & Counterfactual Generalization",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_structure_and_efficiency(
    summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """2-panel plot: Mechanism Discovery Structural Metrics & Architecture Efficiency (Gain per 1k Params)."""
    methods = [
        "NEXUS_V4_Full",
        "NEXUS_V03_Pairwise",
        "NoCondGate_Ablation",
        "DenseBilinear_NoLifecycle",
        "Bound_MLP_Baseline",
    ]
    short = ["NEXUS V4\nFull", "NEXUS V0.3\nPairwise", "No-CondGate\nAblation", "Dense Bilin.\nNoLifecycle", "Bound MLP\n(13.6k)"]
    colors = [METHOD_COLORS[m] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.2))
    plt.subplots_adjust(wspace=0.26)

    # Panel A: Mechanism Type Acc, Higher-Order F1, Driver-vs-Gate Role Acc, Additive False-Synergy Rejection
    x = np.arange(len(methods))
    w = 0.20
    m_type = [summary[m]["mech_type_acc"] for m in methods]
    ho_f1 = [summary[m]["higher_order_f1"] for m in methods]
    role_acc = [summary[m]["gate_role_acc"] for m in methods]
    rej_acc = [summary[m]["additive_false_syn_reject"] for m in methods]

    ax1.bar(x - 1.5 * w, m_type, width=w, color="#1b9e77", label="4-Way Mechanism Type Acc")
    ax1.bar(x - 0.5 * w, ho_f1, width=w, color="#386cb0", label="Higher-Order Discovery F1")
    ax1.bar(x + 0.5 * w, role_acc, width=w, color="#e7298a", label="Driver-vs-Gate Role Acc")
    ax1.bar(x + 1.5 * w, rej_acc, width=w, color="#e6ab02", label="Additive False-Synergy Reject")

    for xi, v in zip(x - 1.5 * w, m_type):
        ax1.text(xi - 0.03, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    for xi, v in zip(x - 0.5 * w, ho_f1):
        ax1.text(xi + 0.03, v + 0.055 if abs(v - m_type[int(round(xi + 0.5 * w))]) < 0.05 else v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.6)
    ax1.set_ylim(0.0, 1.24)
    ax1.set_ylabel("Score (Higher is Better)", fontsize=9.3)
    ax1.set_title("A. Mechanism Classification, Role Attribution & False-Synergy Rejection", fontsize=10.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.94, ncol=2)
    ax1.grid(True, axis="y", alpha=0.25)

    # Panel B: Architecture Efficiency (Driven-Target Predictive Gain per 1k Active Inference Params)
    eff = [summary[m]["gain_per_1k_params"] for m in methods]
    params = [summary[m]["active_params"] for m in methods]
    bars = ax2.bar(x, eff, width=0.52, color=colors)

    for b, p_cnt in zip(bars, params):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + max(eff) * 0.03,
            f"{h:.2f}\n({int(round(p_cnt)):,} params)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8.6)
    ax2.set_ylim(0.0, max(eff) * 1.28 + 0.1)
    ax2.set_ylabel("Driven-Target Gain (1 - nMSE) per 1k Active Params", fontsize=9.2)
    ax2.set_title("B. Architecture Efficiency (Predictive Capability / Active Parameters)", fontsize=10.0, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "NEXUS World V4: Structural Mechanism Recovery & Parameter Efficiency (Held-Out Seeds 801-806)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_template_reuse_curves(
    reuse_curves: Dict[str, Dict[str, List[float]]],
    onset_step: int,
    out_path: Path,
) -> None:
    """2-panel rolling post-emergence R5 nMSE curves: Positive Transfer ('reuse_match') vs
    Negative Transfer Control ('reuse_mismatch').
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.0), sharey=True)
    plt.subplots_adjust(wspace=0.18)

    styles = {
        "V4_TemplateReuse": ("#1b9e77", "-", 2.5, "V4 Template Reuse (1-param gain)"),
        "V4_ColdStart_NoReuse": ("#d95f02", "--", 2.2, "V4 Cold-Start (No Reuse, 64 params)"),
        "NEXUS_V03_Pairwise": ("#386cb0", ":", 2.1, "NEXUS V0.3 (Pairwise-Only)"),
    }

    for ax, mode_key, title in [
        (ax1, "reuse_match", "A. Positive Transfer: Same Synergy Core on New Entities (R2,R4)->R5"),
        (ax2, "reuse_mismatch", "B. Negative Transfer Control: New Orthogonal Operator on (R2,R4)->R5"),
    ]:
        data = reuse_curves[mode_key]
        steps = data["steps"]
        ax.axvline(onset_step, color="#222222", linestyle="--", linewidth=1.1, label="New mechanism emerges (t=240)")
        ax.axvspan(onset_step + 18, onset_step + 55, color="#e8f5e9" if mode_key == "reuse_match" else "#fff3e0", alpha=0.65, label="Few-shot window (+18..+55)")

        for m_name, (col, ls, lw, lbl) in styles.items():
            vals = data[m_name]
            ax.plot(steps, vals, color=col, linestyle=ls, linewidth=lw, label=lbl)

        ax.axhline(1.0, color="#666666", linestyle=":", linewidth=0.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Time Step t", fontsize=9.5)
        ax.set_ylim(0.0, 1.35)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)

    ax1.set_ylabel("Rolling 10-Step Target R5 Delta-x nMSE (Lower is Better)", fontsize=9.3)
    fig.suptitle(
        "NEXUS World V4: Few-Shot Mechanism Template Reuse vs Negative-Transfer Resistance (Mean over Seeds 801-806)",
        fontsize=11.6,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
