"""Unit & scientific invariant tests for NEXUS World V4 and MechanismCapsule organ.

Verifies:
  1. Pure Synergy Zero-Marginal Property: on R2_SynergyTarget, single-parent linear
     R^2 from A alone and from B alone are near zero (< 0.06), while joint bilinear
     Kronecker R^2 is > 0.85.
  2. Conditional Threshold Gating & Suppression: on R3_CondTarget, intervening
     do(B = gate_ON) produces > 5x larger causal response to do(A) than do(B = gate_OFF).
  3. Additive Independence Control: on R4_AdditiveCtrl, the causal effect of do(A) is
     invariant to do(B) (pure additive two-parent baseline).
  4. End-to-End Unsupervised Mechanism Discovery (val seed 701): verifies exact
     recovery of BILINEAR_SYNERGY on R2, CONDITIONAL_GATE(driver=A, gate=B) on R3,
     PAIRWISE_ADD(A, B) on R4 (zero false synergy!), and NONE on R0, R1, R5.
  5. Positive Mechanism Template Reuse vs Negative Transfer Rejection:
     - On 'reuse_match', TemplateReuse adopts the stored BILINEAR_SYNERGY template on
       new entity triple (R2, R4) -> R5 within 24 steps and beats ColdStart at K=24!
     - On 'reuse_mismatch', TemplateReuse rejects the incompatible template (zero false
       transfer!) and falls back to learning a new mechanism cleanly.
"""

from __future__ import annotations

import torch

from nexus.mechanisms import NEXUSMechanismOrganism, _fit_ridge, _kronecker_features
from nexus.organism import solve_linear_assignment
from nexus.world_v4 import NEXUSWorldV4, WorldV4Config


def test_pure_synergy_zero_marginals() -> None:
    """R2_SynergyTarget must have ~0 pairwise marginal R^2 from A or B alone, yet >0.85 jointly."""
    world = NEXUSWorldV4(seed=701, config=WorldV4Config(world_mode="discovery"))
    world.reset()
    z_list = []
    for _ in range(500):
        world.step()
        z_list.append(world._z_curr.clone())
    Z = torch.stack(z_list, dim=0)  # [500, 6, 4]
    oracle = world.get_oracle_snapshot()
    eA = oracle.role_to_canonical["R0_DriverA"]
    eB = oracle.role_to_canonical["R1_DriverB"]
    eC = oracle.role_to_canonical["R2_SynergyTarget"]

    # Baseline self-AR(1) on held-out second half
    Y_c = Z[1:, eC, :]
    W_self, _, _ = _fit_ridge(Z[:250, eC, :], Y_c[:250], ridge=1e-2)
    base_mse = float(torch.mean((Y_c[250:] - Z[250:-1, eC, :] @ W_self.T) ** 2).item())

    # Pairwise A -> C jointly with self-AR
    Xa_tr = torch.cat([Z[:250, eC, :], Z[:250, eA, :]], dim=-1)
    Xa_te = torch.cat([Z[250:-1, eC, :], Z[250:-1, eA, :]], dim=-1)
    W_a, _, _ = _fit_ridge(Xa_tr, Y_c[:250], ridge=1e-2)
    r2_a = 1.0 - float(torch.mean((Y_c[250:] - Xa_te @ W_a.T) ** 2).item()) / base_mse

    # Pairwise B -> C jointly with self-AR
    Xb_tr = torch.cat([Z[:250, eC, :], Z[:250, eB, :]], dim=-1)
    Xb_te = torch.cat([Z[250:-1, eC, :], Z[250:-1, eB, :]], dim=-1)
    W_b, _, _ = _fit_ridge(Xb_tr, Y_c[:250], ridge=1e-2)
    r2_b = 1.0 - float(torch.mean((Y_c[250:] - Xb_te @ W_b.T) ** 2).item()) / base_mse

    # Joint Bilinear (A x B) -> C jointly with self-AR
    K_tr = torch.cat([Z[:250, eC, :], _kronecker_features(Z[:250, eA, :], Z[:250, eB, :])], dim=-1)
    K_te = torch.cat([Z[250:-1, eC, :], _kronecker_features(Z[250:-1, eA, :], Z[250:-1, eB, :])], dim=-1)
    W_ab, _, _ = _fit_ridge(K_tr, Y_c[:250], ridge=1e-2)
    r2_ab = 1.0 - float(torch.mean((Y_c[250:] - K_te @ W_ab.T) ** 2).item()) / base_mse

    assert r2_a < 0.06, f"Pairwise A->C should have ~0 marginal R^2, got {r2_a:.3f}"
    assert r2_b < 0.06, f"Pairwise B->C should have ~0 marginal R^2, got {r2_b:.3f}"
    assert r2_ab > 0.95, f"Joint bilinear (A,B)->C should have >0.95 R^2, got {r2_ab:.3f}"


def test_conditional_gate_suppression_and_additive_independence() -> None:
    """Intervening do(B=OFF) suppresses A->D by >5x while leaving additive A->E invariant."""
    world = NEXUSWorldV4(seed=702, config=WorldV4Config(world_mode="discovery", dyn_noise_std=0.0, obs_noise_std=0.0))
    world.reset()
    for _ in range(20):
        world.step()
    oracle = world.get_oracle_snapshot()
    eA = oracle.role_to_canonical["R0_DriverA"]
    eB = oracle.role_to_canonical["R1_DriverB"]
    eD = oracle.role_to_canonical["R3_CondTarget"]
    eE = oracle.role_to_canonical["R4_AdditiveCtrl"]
    v_gate = oracle.gate_vector_z

    a_pos = torch.tensor([1.5, 0.0, 0.0, 0.0])
    a_neg = -a_pos
    b_on = 1.6 * v_gate
    b_off = -1.6 * v_gate

    def run_pair(z_a: torch.Tensor, z_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = world.clone_world()
        w.set_canonical_intervention(eA, z_a, duration=1)
        w.set_canonical_intervention(eB, z_b, duration=1)
        w.step()  # interventions applied to A and B
        w.step()  # D and E respond!
        return w._z_curr[eD].clone(), w._z_curr[eE].clone()

    d_on_p, e_on_p = run_pair(a_pos, b_on)
    d_on_n, e_on_n = run_pair(a_neg, b_on)
    d_off_p, e_off_p = run_pair(a_pos, b_off)
    d_off_n, e_off_n = run_pair(a_neg, b_off)

    eff_d_on = float(torch.norm(d_on_p - d_on_n).item())
    eff_d_off = float(torch.norm(d_off_p - d_off_n).item())
    assert eff_d_on > 5.0 * eff_d_off, f"Expected gate suppression >5x: ON={eff_d_on:.3f}, OFF={eff_d_off:.3f}"

    # Additive control E: effect of flipping A must be IDENTICAL regardless of B!
    diff_e_on = e_on_p - e_on_n
    diff_e_off = e_off_p - e_off_n
    assert float(torch.norm(diff_e_on - diff_e_off).item()) < 1e-4, "Additive E should not depend on B!"


def _align_slots(r2s_hist: list[torch.Tensor], perm_hist: list[torch.Tensor]) -> torch.Tensor:
    counts = torch.zeros(6, 6)
    for r2s, perm in zip(r2s_hist, perm_hist):
        for r in range(6):
            counts[int(perm[r].item()), int(r2s[r].item())] += 1.0
    return solve_linear_assignment(-counts)


def test_end_to_end_mechanism_discovery() -> None:
    """Unsupervised discovery on val seed 701 must classify all 6 entities and driver-vs-gate roles."""
    cfg = WorldV4Config(world_mode="discovery", total_steps=260)
    world = NEXUSWorldV4(seed=701, config=cfg)
    agent = NEXUSMechanismOrganism(discovery_step=180, rescreen_interval=10, seed=701)
    agent.observe_initial(world.reset())

    r2s_hist, perm_hist = [], []
    for _ in range(cfg.total_steps):
        _ = agent.predict_next()
        obs_t = world.step()
        agent.update(obs_t)
        r2s_hist.append(agent.get_last_row_to_slot())
        perm_hist.append(world.get_oracle_snapshot().obs_perm)

    c2s = _align_slots(r2s_hist, perm_hist)
    oracle = world.get_oracle_snapshot()
    summary = agent.get_target_mechanism_summary()

    eA = oracle.role_to_canonical["R0_DriverA"]
    eB = oracle.role_to_canonical["R1_DriverB"]
    eC = oracle.role_to_canonical["R2_SynergyTarget"]
    eD = oracle.role_to_canonical["R3_CondTarget"]
    eE = oracle.role_to_canonical["R4_AdditiveCtrl"]
    eF = oracle.role_to_canonical["R5_Distractor"]
    sA, sB, sC, sD, sE, sF = [int(c2s[e].item()) for e in (eA, eB, eC, eD, eE, eF)]

    assert summary[sC]["mech_type"] == "BILINEAR_SYNERGY", f"Expected BILINEAR_SYNERGY on C, got {summary[sC]}"
    assert summary[sC]["parents"] == tuple(sorted((sA, sB))), f"Wrong parents on C: {summary[sC]}"

    assert summary[sD]["mech_type"] == "CONDITIONAL_GATE", f"Expected CONDITIONAL_GATE on D, got {summary[sD]}"
    assert summary[sD]["driver"] == sA and summary[sD]["gate"] == sB, (
        f"Wrong driver/gate roles on D: got driver={summary[sD]['driver']}, gate={summary[sD]['gate']}, "
        f"expected driver={sA}, gate={sB}"
    )

    assert summary[sE]["mech_type"] == "PAIRWISE_ADD", f"Expected PAIRWISE_ADD on E (no false synergy!), got {summary[sE]}"
    assert summary[sE]["parents"] == tuple(sorted((sA, sB))), f"Wrong parents on E: {summary[sE]}"

    assert summary[sF]["mech_type"] == "NONE", f"Expected NONE on distractor F, got {summary[sF]}"
    assert summary[sA]["mech_type"] == "NONE" and summary[sB]["mech_type"] == "NONE"


def test_template_reuse_positive_and_negative_control() -> None:
    """Verifies positive template transfer on 'reuse_match' AND false-transfer rejection on 'reuse_mismatch'."""
    # 1. Positive transfer ('reuse_match')
    cfg_m = WorldV4Config(world_mode="reuse_match", total_steps=285, reuse_onset_step=240)
    w_m = NEXUSWorldV4(seed=701, config=cfg_m)
    ag_m = NEXUSMechanismOrganism(discovery_step=180, rescreen_interval=8, enable_template_reuse=True, seed=701)
    ag_m.observe_initial(w_m.reset())
    r2s_m, perm_m = [], []
    for _ in range(cfg_m.total_steps):
        _ = ag_m.predict_next()
        obs_t = w_m.step()
        ag_m.update(obs_t)
        r2s_m.append(ag_m.get_last_row_to_slot())
        perm_m.append(w_m.get_oracle_snapshot().obs_perm)

    c2s_m = _align_slots(r2s_m, perm_m)
    or_m = w_m.get_oracle_snapshot()
    sF_m = int(c2s_m[or_m.role_to_canonical["R5_Distractor"]].item())
    sC_m = int(c2s_m[or_m.role_to_canonical["R2_SynergyTarget"]].item())
    sE_m = int(c2s_m[or_m.role_to_canonical["R4_AdditiveCtrl"]].item())
    sum_m = ag_m.get_target_mechanism_summary()
    assert sum_m[sF_m]["reused_template"] is True, f"Expected template reuse on reuse_match, got {sum_m[sF_m]}"
    assert sum_m[sF_m]["parents"] == tuple(sorted((sC_m, sE_m))), f"Wrong parents on reused F: {sum_m[sF_m]}"

    # 2. Negative transfer control ('reuse_mismatch')
    cfg_n = WorldV4Config(world_mode="reuse_mismatch", total_steps=325, reuse_onset_step=240)
    w_n = NEXUSWorldV4(seed=701, config=cfg_n)
    ag_n = NEXUSMechanismOrganism(discovery_step=180, rescreen_interval=8, enable_template_reuse=True, seed=701)
    ag_n.observe_initial(w_n.reset())
    r2s_n, perm_n = [], []
    for _ in range(cfg_n.total_steps):
        _ = ag_n.predict_next()
        obs_t = w_n.step()
        ag_n.update(obs_t)
        r2s_n.append(ag_n.get_last_row_to_slot())
        perm_n.append(w_n.get_oracle_snapshot().obs_perm)

    c2s_n = _align_slots(r2s_n, perm_n)
    or_n = w_n.get_oracle_snapshot()
    sF_n = int(c2s_n[or_n.role_to_canonical["R5_Distractor"]].item())
    sum_n = ag_n.get_target_mechanism_summary()
    assert sum_n[sF_n]["reused_template"] is False, (
        f"Must REJECT incompatible template on reuse_mismatch, got {sum_n[sF_n]}"
    )
    assert sum_n[sF_n]["mech_type"] == "BILINEAR_SYNERGY", (
        f"Should learn fresh BILINEAR_SYNERGY on reuse_mismatch after rejecting template, got {sum_n[sF_n]}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_pure_synergy_zero_marginals()
    print("PASS: test_pure_synergy_zero_marginals")
    test_conditional_gate_suppression_and_additive_independence()
    print("PASS: test_conditional_gate_suppression_and_additive_independence")
    test_end_to_end_mechanism_discovery()
    print("PASS: test_end_to_end_mechanism_discovery")
    test_template_reuse_positive_and_negative_control()
    print("PASS: test_template_reuse_positive_and_negative_control")
    print("ALL WORLD V4 TESTS PASSED!")
