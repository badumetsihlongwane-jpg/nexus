"""NEXUS V0.2 — Comprehensive Scientific Evaluation & Metrics Suite (Vectorized Post-Processing).

Evaluates any model conforming to the online learner protocol (`observe_initial`,
`predict_next` strictly BEFORE `world.step()`, `update(obs_t)`, `get_internal_adjacency`,
`get_last_row_to_slot`, `get_latent_states`, `parameter_count`, `snapshot_dict`)
without ever exposing oracle state to the learner.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, Tuple

import torch

from nexus.organism import solve_linear_assignment
from nexus.world_v2 import NEXUSWorldV2, OracleSnapshot


class OnlineRelationalLearner(Protocol):
    def observe_initial(self, obs_0: torch.Tensor) -> None: ...
    def predict_next(self) -> torch.Tensor: ...
    def update(self, obs_t: torch.Tensor) -> Dict[str, float]: ...
    def get_internal_adjacency(self) -> Tuple[torch.Tensor, torch.Tensor]: ...
    def get_last_row_to_slot(self) -> torch.Tensor: ...
    def get_latent_states(self) -> torch.Tensor: ...
    def parameter_count(self) -> int: ...
    def snapshot_dict(self) -> Dict[str, object]: ...


@dataclass
class StepTelemetry:
    step: int
    regime_id: int
    step_nmse: float
    step_rmse: float
    r1_nmse: float
    r4_nmse: float
    active_edge_count: int
    oracle_edge_count: int
    edge_precision: float
    edge_recall: float
    edge_f1: float
    confounded_fp: float
    distractor_fp_count: int


@dataclass
class RunEvaluationResult:
    model_name: str
    world_seed: int
    difficulty: str
    summary: Dict[str, float]
    step_logs: List[StepTelemetry] = field(default_factory=list)
    graph_snapshots: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    arch_snapshots: Dict[int, Dict[str, object]] = field(default_factory=dict)


def compute_effective_rank(latent_traj: torch.Tensor) -> Tuple[float, float]:
    """Computes mean per-dimension temporal std and normalized effective rank (Roy & Vetterli, 2007)."""
    t_steps, n_ent, d_dim = latent_traj.shape
    if t_steps < 10:
        return 0.0, 0.0

    stds: List[float] = []
    eranks: List[float] = []
    for k in range(n_ent):
        z = latent_traj[:, k, :]
        zc = z - z.mean(dim=0, keepdim=True)
        std_vec = torch.sqrt((zc * zc).mean(dim=0) + 1e-8)
        stds.append(float(std_vec.mean().item()))
        try:
            svals = torch.linalg.svdvals(zc)
            s_sum = float(svals.sum().item())
            if s_sum > 1e-7:
                p = (svals / s_sum).clamp(min=1e-10)
                entropy = -float(torch.sum(p * torch.log(p)).item())
                eranks.append(math.exp(entropy) / float(d_dim))
            else:
                eranks.append(0.0)
        except RuntimeError:
            eranks.append(0.0)
    return sum(stds) / len(stds), sum(eranks) / len(eranks)


def _run_interventional_probe(
    world: NEXUSWorldV2,
    model: OnlineRelationalLearner,
    oracle_now: OracleSnapshot,
) -> float:
    """Clones world & model exclusively for evaluation and measures forward nMSE under do-interventions."""
    e0 = [k for k, role in oracle_now.entity_roles.items() if "R0_" in role][0]
    e1 = [k for k, role in oracle_now.entity_roles.items() if "R1_" in role][0]

    errs_sq = 0.0
    base_sq = 0.0
    d_dyn = world.config.dyn_dim

    for target_ent, val_scalar in ((e0, 2.1), (e1, -2.1)):
        w_clone = world.clone_world()
        m_clone = copy.deepcopy(model)

        w_clone.set_intervention(target_ent, torch.full((d_dyn,), val_scalar), duration=1)
        _ = m_clone.predict_next()
        obs_int = w_clone.step()
        m_clone.update(obs_int)

        pred_t2 = m_clone.predict_next()
        _ = w_clone.step()
        snap_t2 = w_clone.get_oracle_snapshot()

        prev_aligned = snap_t2.prev_entity_obs[snap_t2.prev_obs_perm]
        true_dx = snap_t2.aligned_target_obs - prev_aligned
        pred_dx = pred_t2 - prev_aligned

        errs_sq += float(torch.sum((pred_dx - true_dx) ** 2).item())
        base_sq += float(torch.sum(true_dx * true_dx).item())

    return errs_sq / (base_sq + 1e-6)


def evaluate_model_on_world(
    model_name: str,
    model: OnlineRelationalLearner,
    world: NEXUSWorldV2,
    edge_threshold: float = 0.24,
    snapshot_steps: Tuple[int, ...] = (200, 380, 500, 700, 850, 1180),
    probe_steps: Tuple[int, ...] = (260, 560, 960),
    record_step_logs: bool = True,
) -> RunEvaluationResult:
    """Runs a full causal trajectory and computes all Phase 4 benchmark metrics using vectorized tensors."""
    obs_0 = world.reset()
    t_start = time.process_time()
    model.observe_initial(obs_0)
    elapsed_model = time.process_time() - t_start

    horizon = world.config.horizon
    n_ent = world.config.num_entities
    obs_dim = world.config.obs_dim

    slot_entity_counts = torch.zeros(n_ent, n_ent, dtype=torch.float64)
    preds_buf = torch.zeros(horizon, n_ent, obs_dim)
    prev_al_buf = torch.zeros(horizon, n_ent, obs_dim)
    targ_al_buf = torch.zeros(horizon, n_ent, obs_dim)
    inv_prev_perms_buf = torch.zeros(horizon, n_ent, dtype=torch.long)
    slot_adjs_buf = torch.zeros(horizon, n_ent, n_ent)
    slot_lags_buf = torch.zeros(horizon, n_ent, n_ent, dtype=torch.long)
    true_adjs_buf = torch.zeros(horizon, n_ent, n_ent)
    true_lags_buf = torch.zeros(horizon, n_ent, n_ent, dtype=torch.long)
    regimes_buf: List[int] = []

    latent_history: List[torch.Tensor] = []
    probe_nmses: List[float] = []
    arch_snapshots: Dict[int, Dict[str, object]] = {}
    snap_set = set(snapshot_steps)
    probe_set = set(probe_steps)
    final_roles: Dict[int, str] = {}

    for idx in range(horizon):
        step = idx + 1
        # 1. STRICT PRE-STEP FORECAST
        t0 = time.process_time()
        pred_obs = model.predict_next()
        t1 = time.process_time()

        # 2. ADVANCE ENVIRONMENT
        obs_t = world.step()
        oracle = world.get_oracle_snapshot()

        # 3. ONLINE MODEL UPDATE (receives ONLY obs_t!)
        t2 = time.process_time()
        model.update(obs_t)
        t3 = time.process_time()
        elapsed_model += (t1 - t0) + (t3 - t2)

        row_to_slot = model.get_last_row_to_slot()
        slot_entity_counts[row_to_slot, oracle.obs_perm] += 1.0

        adj_slot, lags_slot = model.get_internal_adjacency()
        preds_buf[idx] = pred_obs.detach()
        prev_al_buf[idx] = oracle.prev_entity_obs[oracle.prev_obs_perm]
        targ_al_buf[idx] = oracle.aligned_target_obs
        inv_prev_perms_buf[idx] = torch.argsort(oracle.prev_obs_perm)
        slot_adjs_buf[idx] = adj_slot.detach()
        slot_lags_buf[idx] = lags_slot.detach()
        true_adjs_buf[idx] = oracle.active_adj
        true_lags_buf[idx] = oracle.active_lags
        regimes_buf.append(oracle.regime_id)
        latent_history.append(model.get_latent_states().detach())

        if step == horizon:
            final_roles = oracle.entity_roles
        if step in snap_set:
            arch_snapshots[step] = model.snapshot_dict()
        if step in probe_set:
            probe_nmses.append(_run_interventional_probe(world, model, oracle))

    # Global optimal bijection mapping internal slot k -> canonical entity e
    slot_to_entity = solve_linear_assignment((-slot_entity_counts).float())
    binding_accuracy = float(
        slot_entity_counts[torch.arange(n_ent), slot_to_entity].sum().item()
        / max(1.0, slot_entity_counts.sum().item())
    )

    e_r1 = [e for e, r in final_roles.items() if "R1_" in r][0]
    e_r2 = [e for e, r in final_roles.items() if "R2_" in r][0]
    e_r4 = [e for e, r in final_roles.items() if "R4_" in r][0]
    e_r5 = [e for e, r in final_roles.items() if "R5_" in r][0]

    # Vectorized error calculation across all T steps
    true_dx = targ_al_buf - prev_al_buf
    pred_dx = preds_buf - prev_al_buf
    diff_dx = pred_dx - true_dx

    step_err_sq = (diff_dx * diff_dx).sum(dim=(1, 2))   # [T]
    step_base_sq = (true_dx * true_dx).sum(dim=(1, 2))  # [T]
    step_nmse_vec = step_err_sq / (step_base_sq + 1e-6)
    step_rmse_vec = torch.sqrt(step_err_sq / float(n_ent * obs_dim))

    # Gather canonical-entity errors via inv_prev_perms_buf [T, N]
    idx_exp = inv_prev_perms_buf.unsqueeze(-1).expand(-1, -1, obs_dim)
    diff_canon = torch.gather(diff_dx, dim=1, index=idx_exp)
    true_dx_canon = torch.gather(true_dx, dim=1, index=idx_exp)

    ent_err_sq = (diff_canon * diff_canon).sum(dim=-1)        # [T, N]
    ent_base_sq = (true_dx_canon * true_dx_canon).sum(dim=-1)  # [T, N]

    warmup = 40
    nmse_overall = float(step_err_sq[warmup:].sum().item() / (step_base_sq[warmup:].sum().item() + 1e-6))
    obs_rmse = math.sqrt(
        float(step_err_sq[warmup:].sum().item()) / float(max(1, (horizon - warmup) * n_ent * obs_dim))
    )
    driven_cols = torch.tensor([e_r1, e_r2, e_r4], dtype=torch.long)
    driven_target_nmse = float(
        ent_err_sq[warmup:, driven_cols].sum().item()
        / (ent_base_sq[warmup:, driven_cols].sum().item() + 1e-6)
    )

    # Vectorized graph mapping from slot coords -> canonical entity coords: inv_slot[canon_e] = slot_k
    inv_slot = torch.argsort(slot_to_entity)
    canon_scores_all = slot_adjs_buf[:, inv_slot][:, :, inv_slot]  # [T, N, N]
    canon_lags_all = slot_lags_buf[:, inv_slot][:, :, inv_slot]    # [T, N, N]
    diag_eye = torch.eye(n_ent, dtype=torch.bool).unsqueeze(0)
    canon_scores_all = canon_scores_all.masked_fill(diag_eye, 0.0)
    canon_lags_all = canon_lags_all.masked_fill(diag_eye, 0)

    pred_bin_all = (canon_scores_all >= edge_threshold).float()
    tp_vec = ((pred_bin_all == 1.0) & (true_adjs_buf == 1.0)).sum(dim=(1, 2)).float()
    fp_vec = ((pred_bin_all == 1.0) & (true_adjs_buf == 0.0)).sum(dim=(1, 2)).float()
    fn_vec = ((pred_bin_all == 0.0) & (true_adjs_buf == 1.0)).sum(dim=(1, 2)).float()

    prec_vec = torch.where((tp_vec + fp_vec) > 0, tp_vec / (tp_vec + fp_vec).clamp(min=1.0), torch.ones_like(tp_vec))
    rec_vec = torch.where((tp_vec + fn_vec) > 0, tp_vec / (tp_vec + fn_vec).clamp(min=1.0), torch.ones_like(tp_vec))
    f1_vec = torch.where(
        (prec_vec + rec_vec) > 0,
        2.0 * prec_vec * rec_vec / (prec_vec + rec_vec).clamp(min=1e-8),
        torch.zeros_like(prec_vec),
    )

    conf_fp_vec = pred_bin_all[:, e_r1, e_r2]
    dist_fp_vec = pred_bin_all[:, e_r5, :].sum(dim=-1) + pred_bin_all[:, :, e_r5].sum(dim=-1)
    act_cnt_vec = pred_bin_all.sum(dim=(1, 2))
    oracle_cnt_vec = true_adjs_buf.sum(dim=(1, 2))

    # Post-burn-in structural discovery window [79:] (steps 80..T)
    g_s = 79
    tp_mask_eval = (pred_bin_all[g_s:] == 1.0) & (true_adjs_buf[g_s:] == 1.0)
    lag_tp_total = int(tp_mask_eval.sum().item())
    lag_tp_corr = int((tp_mask_eval & (canon_lags_all[g_s:] == true_lags_buf[g_s:])).sum().item())

    r1_err = ent_err_sq[:, e_r1]
    r1_base = ent_base_sq[:, e_r1]
    r4_err = ent_err_sq[:, e_r4]
    r4_base = ent_base_sq[:, e_r4]

    def _win_nmse(e_t: torch.Tensor, b_t: torch.Tensor, s: int, e: int) -> float:
        s0, e0 = max(0, s), min(horizon, e)
        if e0 <= s0:
            return 1.0
        return float(e_t[s0:e0].sum().item() / (b_t[s0:e0].sum().item() + 1e-6))

    sh1 = world.config.regime_shift_1
    r1_pre_shift = _win_nmse(r1_err, r1_base, sh1 - 100, sh1)
    r1_shock = _win_nmse(r1_err, r1_base, sh1, sh1 + 25)
    r1_adapted = _win_nmse(r1_err, r1_base, sh1 + 60, sh1 + 200)

    adapt_target = max(0.72, min(0.92, r1_pre_shift * 1.20))
    adapt_latency = 200.0
    for offset in range(10, min(200, horizon - sh1 - 25)):
        if _win_nmse(r1_err, r1_base, sh1 + offset, sh1 + offset + 25) <= adapt_target:
            adapt_latency = float(offset)
            break

    ret_step = world.config.disappear_end
    r4_return_nmse = _win_nmse(r4_err, r4_base, ret_step, ret_step + 80)
    r1_to_r4_seq = pred_bin_all[:, e_r1, e_r4]
    rec_latency = 150.0
    for offset in range(0, min(150, horizon - ret_step - 3)):
        if float(r1_to_r4_seq[ret_step + offset : ret_step + offset + 3].sum().item()) >= 2.0:
            rec_latency = float(offset)
            break

    dis_s = min(horizon, world.config.disappear_start + 35)
    dis_e = min(horizon, world.config.disappear_end - 5)
    disappear_silence_acc = (
        1.0 - float(r1_to_r4_seq[dis_s:dis_e].mean().item()) if dis_e > dis_s else 0.0
    )

    sh2 = world.config.regime_shift_2
    r1_cold_start = _win_nmse(r1_err, r1_base, 5, 55)
    r1_return_early = _win_nmse(r1_err, r1_base, sh2 + 2, sh2 + 52)
    forgetting_index = r1_return_early - r1_pre_shift
    retention_gain_vs_cold = r1_cold_start - r1_return_early

    latent_stack = torch.stack(latent_history[warmup:], dim=0)
    repr_std, repr_erank = compute_effective_rank(latent_stack)

    graph_snapshots: Dict[int, Dict[str, Any]] = {}
    for st in snapshot_steps:
        if 1 <= st <= horizon:
            i0 = st - 1
            graph_snapshots[st] = {
                "step": st,
                "regime_id": regimes_buf[i0],
                "inferred_scores": canon_scores_all[i0].tolist(),
                "inferred_adj": pred_bin_all[i0].tolist(),
                "inferred_lags": canon_lags_all[i0].tolist(),
                "oracle_adj": true_adjs_buf[i0].tolist(),
                "oracle_lags": true_lags_buf[i0].tolist(),
                "entity_roles": final_roles,
            }

    step_logs: List[StepTelemetry] = []
    if record_step_logs:
        r1_nmse_vec = (r1_err / (r1_base + 1e-6)).tolist()
        r4_nmse_vec = (r4_err / (r4_base + 1e-6)).tolist()
        s_nmse_l = step_nmse_vec.tolist()
        s_rmse_l = step_rmse_vec.tolist()
        act_l = act_cnt_vec.int().tolist()
        ora_l = oracle_cnt_vec.int().tolist()
        pr_l = prec_vec.tolist()
        rc_l = rec_vec.tolist()
        f1_l = f1_vec.tolist()
        cf_l = conf_fp_vec.tolist()
        df_l = dist_fp_vec.int().tolist()
        for i0 in range(horizon):
            step_logs.append(
                StepTelemetry(
                    step=i0 + 1,
                    regime_id=regimes_buf[i0],
                    step_nmse=s_nmse_l[i0],
                    step_rmse=s_rmse_l[i0],
                    r1_nmse=r1_nmse_vec[i0],
                    r4_nmse=r4_nmse_vec[i0],
                    active_edge_count=act_l[i0],
                    oracle_edge_count=ora_l[i0],
                    edge_precision=pr_l[i0],
                    edge_recall=rc_l[i0],
                    edge_f1=f1_l[i0],
                    confounded_fp=cf_l[i0],
                    distractor_fp_count=df_l[i0],
                )
            )

    summary = {
        "nmse_overall": nmse_overall,
        "driven_target_nmse": driven_target_nmse,
        "obs_rmse": obs_rmse,
        "interventional_nmse": sum(probe_nmses) / float(max(1, len(probe_nmses))),
        "edge_precision": float(prec_vec[g_s:].mean().item()),
        "edge_recall": float(rec_vec[g_s:].mean().item()),
        "edge_f1": float(f1_vec[g_s:].mean().item()),
        "lag_accuracy": float(lag_tp_corr) / float(max(1, lag_tp_total)),
        "confounding_rejection": 1.0 - float(conf_fp_vec[g_s:].mean().item()),
        "distractor_fp_rate": float(dist_fp_vec[g_s:].mean().item()) / 10.0,
        "binding_accuracy": binding_accuracy,
        "r1_pre_shift_nmse": r1_pre_shift,
        "r1_shock_nmse": r1_shock,
        "r1_adapted_nmse": r1_adapted,
        "adaptation_latency": adapt_latency,
        "r4_recovery_nmse": r4_return_nmse,
        "recovery_latency": rec_latency,
        "disappearance_accuracy": disappear_silence_acc,
        "r1_return_nmse": r1_return_early,
        "forgetting_index": forgetting_index,
        "retention_gain_vs_cold": retention_gain_vs_cold,
        "repr_std": repr_std,
        "repr_erank_ratio": repr_erank,
        "ms_per_step": (elapsed_model * 1000.0) / float(horizon),
        "param_count": float(model.parameter_count()),
        "active_edges_mean": float(act_cnt_vec[g_s:].mean().item()),
    }

    return RunEvaluationResult(
        model_name=model_name,
        world_seed=world.seed,
        difficulty=world.config.difficulty,
        summary=summary,
        step_logs=step_logs,
        graph_snapshots=graph_snapshots,
        arch_snapshots=arch_snapshots,
    )
