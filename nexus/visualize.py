"""NEXUS V0.2 — Graph Evolution and Benchmark Visualization Suite."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from nexus.metrics import RunEvaluationResult


LAG_COLORS = {
    1: "#1f77b4",  # Blue: fast lag-1 causal link
    2: "#ff7f0e",  # Orange: delayed lag-2 link
    3: "#9467bd",  # Purple: delayed lag-3 link
}

MODEL_COLORS = {
    "A_FixedMLP": "#7f7f7f",
    "B_StdCapsule": "#ff7f0e",
    "C_HebbianOnly": "#8c564b",
    "D_CapHebbian": "#17becf",
    "E_NEXUS_v02": "#2ca02c",
}


def _short_role(role_label: str) -> str:
    # e.g. "R0_DriverConfounder" -> "R0\nDriver"
    parts = role_label.split("_", 1)
    code = parts[0]
    desc = parts[1] if len(parts) > 1 else ""
    short_map = {
        "DriverConfounder": "Confounder",
        "RegimeMediator": "RegimeMed",
        "DelayedConfounded": "DelayConf",
        "ContextDriver": "CtxDriver",
        "ContextCollider": "Collider",
        "Distractor": "Distractor",
    }
    return f"{code}\n{short_map.get(desc, desc[:9])}"


def _draw_directed_graph(
    ax: plt.Axes,
    adj: List[List[float]],
    lags: List[List[int]],
    roles: Dict[int, str],
    title: str,
    compare_oracle: List[List[float]] | None = None,
) -> None:
    """Draws a clean 6-node circular directed causal graph colored by lag and TP/FP status."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.48, 1.48)
    ax.set_ylim(-1.48, 1.48)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)

    # Order nodes consistently around circle by semantic role R0..R5 for visual clarity
    role_order = sorted(range(6), key=lambda e_idx: roles.get(e_idx, str(e_idx)))
    coords: Dict[int, tuple[float, float]] = {}
    for pos_idx, ent_id in enumerate(role_order):
        angle = math.pi / 2.0 - (2.0 * math.pi * pos_idx / 6.0)
        coords[ent_id] = (math.cos(angle), math.sin(angle))

    node_radius = 0.24
    # Draw edges first
    for u in range(6):
        for v in range(6):
            if u == v:
                continue
            is_active = adj[u][v] > 0.5
            is_missed = compare_oracle is not None and (not is_active) and (compare_oracle[u][v] > 0.5)
            if not is_active and not is_missed:
                continue

            x1, y1 = coords[u]
            x2, y2 = coords[v]
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy) + 1e-8
            ux, uy = dx / dist, dy / dist

            sx = x1 + ux * (node_radius + 0.03)
            sy = y1 + uy * (node_radius + 0.03)
            ex = x2 - ux * (node_radius + 0.05)
            ey = y2 - uy * (node_radius + 0.05)

            if is_missed:
                # Dashed light red for false negative
                arrow = mpatches.FancyArrowPatch(
                    (sx, sy),
                    (ex, ey),
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>,head_length=5,head_width=3",
                    linestyle="--",
                    linewidth=1.2,
                    color="#d62728",
                    alpha=0.45,
                )
                ax.add_patch(arrow)
                continue

            lag_val = int(lags[u][v]) if int(lags[u][v]) in LAG_COLORS else 1
            is_fp = compare_oracle is not None and compare_oracle[u][v] < 0.5
            color = "#d62728" if is_fp else LAG_COLORS[lag_val]
            style = ":" if is_fp else "-"
            lw = 1.6 if is_fp else 2.2

            arrow = mpatches.FancyArrowPatch(
                (sx, sy),
                (ex, ey),
                connectionstyle="arc3,rad=0.14",
                arrowstyle="-|>,head_length=6,head_width=3.6",
                linestyle=style,
                linewidth=lw,
                color=color,
                alpha=0.92,
            )
            ax.add_patch(arrow)

            # Midpoint lag badge
            mx = 0.5 * (sx + ex) - 0.12 * uy
            my = 0.5 * (sy + ey) + 0.12 * ux
            ax.text(
                mx,
                my,
                f"τ={lag_val}",
                fontsize=7,
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            )

    # Draw nodes
    for ent_id, (nx_c, ny_c) in coords.items():
        r_name = roles.get(ent_id, f"E{ent_id}")
        is_dist = "R5_" in r_name
        fc = "#f5e6e8" if is_dist else "#eef4fa"
        ec = "#999999" if is_dist else "#2b4c7e"
        circ = plt.Circle((nx_c, ny_c), node_radius, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=4)
        ax.add_patch(circ)
        ax.text(
            nx_c,
            ny_c,
            _short_role(r_name),
            fontsize=7.2,
            ha="center",
            va="center",
            fontweight="bold",
            color="#222222",
            zorder=5,
        )


def plot_graph_evolution(nexus_run: RunEvaluationResult, out_path: Path) -> None:
    """Renders 2xN grid of Oracle (top row) vs NEXUS Inferred Graph (bottom row) across regimes."""
    steps = sorted(nexus_run.graph_snapshots.keys())
    if not steps:
        return

    ncols = len(steps)
    fig, axes = plt.subplots(2, ncols, figsize=(3.1 * ncols, 6.4), dpi=160)
    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    phase_notes = {
        200: "Regime 1",
        380: "Pre-Shift Steady",
        500: "Regime 2 + R1→R4 Off",
        700: "Disappearance Holds",
        850: "Return & Regime 1 Back",
        1180: "Final Steady State",
    }

    for col, st in enumerate(steps):
        snap = nexus_run.graph_snapshots[st]
        roles = {int(k): str(v) for k, v in snap["entity_roles"].items()}
        note = phase_notes.get(st, f"Regime {snap['regime_id']}")

        _draw_directed_graph(
            axes[0, col],
            adj=snap["oracle_adj"],
            lags=snap["oracle_lags"],
            roles=roles,
            title=f"Oracle t={st}\n({note})",
        )
        _draw_directed_graph(
            axes[1, col],
            adj=snap["inferred_adj"],
            lags=snap["inferred_lags"],
            roles=roles,
            title=f"NEXUS Inferred t={st}",
            compare_oracle=snap["oracle_adj"],
        )

    legend_handles = [
        mpatches.Patch(color=LAG_COLORS[1], label="True Positive (τ=1)"),
        mpatches.Patch(color=LAG_COLORS[2], label="True Positive Delayed (τ=2)"),
        mpatches.Patch(color=LAG_COLORS[3], label="True Positive Delayed (τ=3)"),
        mpatches.Patch(color="#d62728", label="Spurious FP (dotted) / Missed FN (dashed)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle(
        f"NEXUS V0.2 — Causal Graph Discovery, Disappearance, Adaptation & Recovery (World Seed {nexus_run.world_seed}, {nexus_run.difficulty})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _rolling_mean(vals: List[float], window: int = 35) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(arr, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_benchmark_trajectories(
    runs_by_model: Dict[str, List[RunEvaluationResult]],
    out_path: Path,
) -> None:
    """Plots rolling system nMSE, R1 regime shift/return nMSE, and Edge F1 evolution over time."""
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.2), dpi=160, sharex=True)

    for m_name, run_list in runs_by_model.items():
        valid_runs = [r for r in run_list if len(r.step_logs) > 0]
        if not valid_runs:
            continue
        color = MODEL_COLORS.get(m_name, "#333333")
        lw = 2.3 if "NEXUS" in m_name else 1.5
        alpha = 0.95 if "NEXUS" in m_name else 0.80

        steps = [t.step for t in valid_runs[0].step_logs]
        nmse_mat = np.array([[min(2.5, t.step_nmse) for t in r.step_logs] for r in valid_runs])
        r1_mat = np.array([[min(3.0, t.r1_nmse) for t in r.step_logs] for r in valid_runs])
        f1_mat = np.array([[t.edge_f1 for t in r.step_logs] for r in valid_runs])

        axes[0].plot(steps, _rolling_mean(nmse_mat.mean(axis=0).tolist(), 35), label=m_name, color=color, lw=lw, alpha=alpha)
        axes[1].plot(steps, _rolling_mean(r1_mat.mean(axis=0).tolist(), 30), label=m_name, color=color, lw=lw, alpha=alpha)
        axes[2].plot(steps, _rolling_mean(f1_mat.mean(axis=0).tolist(), 25), label=m_name, color=color, lw=lw, alpha=alpha)

    events = [
        (400, "t=400: Regime 1→2", 1.39, "right"),
        (450, "t=450: R1→R4 Off", 1.39, "left"),
        (750, "t=750: R1→R4 Returns", 0.43, "right"),
        (800, "t=800: Regime 1 Back", 0.43, "left"),
    ]
    for ax in axes:
        for ev_t, _, _, _ in events:
            ax.axvline(ev_t, color="#444444", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.grid(True, alpha=0.25)

    for ev_t, label, y_pos, h_align in events:
        dx_off = -8 if h_align == "right" else 8
        axes[0].text(
            ev_t + dx_off,
            y_pos,
            label,
            fontsize=7.8,
            color="#222222",
            va="top",
            ha=h_align,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.88),
        )

    axes[0].axhline(1.0, color="#aa0000", linestyle=":", linewidth=1.0, alpha=0.7, label="No-Change Baseline (1.0)")
    axes[0].set_ylabel("Overall Δx nMSE\n(lower is better)", fontsize=9.5)
    axes[0].set_ylim(0.25, 1.45)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].set_title("Online Forward Prediction Error, Regime Adaptation/Forgetting, and Causal Graph F1 Over Time", fontsize=11, fontweight="bold")

    axes[1].axhline(1.0, color="#aa0000", linestyle=":", linewidth=1.0, alpha=0.6)
    axes[1].set_ylabel("Target R1 Δx nMSE\n(Shift & Forgetting)", fontsize=9.5)
    axes[1].set_ylim(0.15, 1.75)

    axes[2].set_ylabel("Causal Edge F1\n(higher is better)", fontsize=9.5)
    axes[2].set_xlabel("Environment Step t", fontsize=10)
    axes[2].set_ylim(-0.03, 1.05)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_summary_bars(
    agg_main: List[Dict[str, Any]],
    agg_ablations: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Renders 2x2 summary dashboard comparing main baselines (top) and NEXUS ablations (bottom)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)

    # Top-left: Main models Prediction nMSE vs Interventional nMSE
    names_m = [r["model"] for r in agg_main]
    x_m = np.arange(len(names_m))
    w = 0.36
    axes[0, 0].bar(
        x_m - w / 2,
        [r["nmse_overall_mean"] for r in agg_main],
        w,
        yerr=[r["nmse_overall_std"] for r in agg_main],
        label="Observational Δx nMSE",
        color="#2b5c8f",
        capsize=3,
    )
    axes[0, 0].bar(
        x_m + w / 2,
        [r["interventional_nmse_mean"] for r in agg_main],
        w,
        yerr=[r["interventional_nmse_std"] for r in agg_main],
        label="Interventional do(·) nMSE",
        color="#e07b39",
        capsize=3,
    )
    axes[0, 0].axhline(1.0, color="#aa0000", linestyle=":", lw=1.0)
    axes[0, 0].set_xticks(x_m)
    axes[0, 0].set_xticklabels(names_m, rotation=18, ha="right", fontsize=8.5)
    axes[0, 0].set_ylabel("nMSE (lower is better)")
    axes[0, 0].set_title("A. Benchmark Forecasting & Interventional Error", fontweight="bold", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.25)

    # Top-right: Main models Edge Precision, Recall, F1 & Binding Accuracy
    w3 = 0.24
    axes[0, 1].bar(x_m - w3, [r["edge_precision_mean"] for r in agg_main], w3, label="Edge Precision", color="#4e79a7")
    axes[0, 1].bar(x_m, [r["edge_recall_mean"] for r in agg_main], w3, label="Edge Recall", color="#59a14f")
    axes[0, 1].bar(x_m + w3, [r["binding_accuracy_mean"] for r in agg_main], w3, label="Binding Accuracy", color="#b07aa1")
    axes[0, 1].set_xticks(x_m)
    axes[0, 1].set_xticklabels(names_m, rotation=18, ha="right", fontsize=8.5)
    axes[0, 1].set_ylim(0.0, 1.12)
    axes[0, 1].set_ylabel("Score in [0, 1] (higher is better)")
    axes[0, 1].set_title("B. Causal Structure Discovery & Entity Binding", fontweight="bold", fontsize=10)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.25)

    # Bottom-left: Ablations nMSE & Edge F1
    names_a = [r["model"].replace("NEXUS_", "") for r in agg_ablations]
    x_a = np.arange(len(names_a))
    axes[1, 0].bar(
        x_a - w / 2,
        [r["nmse_overall_mean"] for r in agg_ablations],
        w,
        yerr=[r["nmse_overall_std"] for r in agg_ablations],
        label="Overall Δx nMSE (↓)",
        color="#3b7c70",
        capsize=3,
    )
    axes[1, 0].bar(
        x_a + w / 2,
        [r["edge_f1_mean"] for r in agg_ablations],
        w,
        yerr=[r["edge_f1_std"] for r in agg_ablations],
        label="Causal Edge F1 (↑)",
        color="#ce9642",
        capsize=3,
    )
    axes[1, 0].set_xticks(x_a)
    axes[1, 0].set_xticklabels(names_a, rotation=20, ha="right", fontsize=8.5)
    axes[1, 0].set_title("C. NEXUS Ablation Study: Forecasting & Graph F1", fontweight="bold", fontsize=10)
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.25)

    # Bottom-right: Ablations Forgetting Index & Effective Rank Ratio
    axes[1, 1].bar(
        x_a - w / 2,
        [r["forgetting_index_mean"] for r in agg_ablations],
        w,
        label="Forgetting Index at t=800 (↓)",
        color="#d45087",
    )
    axes[1, 1].bar(
        x_a + w / 2,
        [r["repr_erank_ratio_mean"] for r in agg_ablations],
        w,
        label="Latent Effective Rank Ratio (↑)",
        color="#665191",
    )
    axes[1, 1].axhline(0.0, color="#333333", lw=0.8)
    axes[1, 1].set_xticks(x_a)
    axes[1, 1].set_xticklabels(names_a, rotation=20, ha="right", fontsize=8.5)
    axes[1, 1].set_title("D. NEXUS Ablation Study: Forgetting & Representation Rank", fontweight="bold", fontsize=10)
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle("NEXUS V0.2 — Phase 4 Benchmark & Architectural Ablation Summary (Test Split)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
