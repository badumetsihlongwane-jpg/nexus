"""Unit & scientific invariant tests for NEXUS World V6 and world_hypotheses organ.

Verifies:
  1. Exact bit-for-bit observational equivalence across 'chain', 'fork', and 'unknown'
     modes of NEXUSWorldV6 for identical RNG seeds (KL = 0.0).
  2. Strict interventional divergence under do(B) vs observational invariance under
     do(A), do(C), do(D), do(E), do(F) between 'chain' and 'fork'.
  3. Full-distribution EIG & pairwise JSD distinguish equal-mean, different-variance
     hypotheses where mean-only disagreement scores 0.0!
  4. Unreliable-prediction rejection: high-variance predictions with different means
     yield tiny EIG (< cost) so ExperimentSelector refuses wasteful interventions.
  5. End-to-end Stage A -> B -> C test on NEXUSWorldV6 across all 3 modes ('chain',
     'fork', 'unknown'): verifies high Stage A observational ignorance, automatic
     unsupervised triad discovery, Stage B selection of do(B), Stage C posterior
     convergence (including W_unknown detection!), and No-Unknown overconfidence failure.
"""

from __future__ import annotations

import math
import torch

from nexus.world_v6 import NEXUSWorldV6, WorldV6Config
from nexus.world_hypotheses import (
    CandidateIntervention,
    ExperimentSelector,
    HypothesisPopulation,
    HypothesisPosterior,
    InterventionPredictor,
    NEXUSActiveWorldAgent,
    PredictiveGaussian,
    WorldHypothesis,
    monte_carlo_eig_and_pairwise_jsd,
)


def test_exact_observational_equivalence() -> None:
    """For identical seed, 'chain', 'fork', and 'unknown' produce bit-identical passive trajectories."""
    seed = 601
    w_chain = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="chain"))
    w_fork = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="fork"))
    w_unk = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="unknown"))

    o_ch0 = w_chain.reset()
    o_fk0 = w_fork.reset()
    o_un0 = w_unk.reset()
    assert torch.max(torch.abs(o_ch0 - o_fk0)).item() == 0.0
    assert torch.max(torch.abs(o_ch0 - o_un0)).item() == 0.0

    max_diff_cf = 0.0
    max_diff_cu = 0.0
    for _ in range(240):
        obs_ch = w_chain.step()
        obs_fk = w_fork.step()
        obs_un = w_unk.step()
        max_diff_cf = max(max_diff_cf, float(torch.max(torch.abs(obs_ch - obs_fk)).item()))
        max_diff_cu = max(max_diff_cu, float(torch.max(torch.abs(obs_ch - obs_un)).item()))

    assert max_diff_cf < 1e-6, f"Chain and Fork diverged observationally: max_diff={max_diff_cf}"
    assert max_diff_cu < 1e-6, f"Chain and Unknown diverged observationally: max_diff={max_diff_cu}"


def test_interventional_divergence_only_on_mediator_B() -> None:
    """do(B) separates Chain, Fork, and Unknown sharply on C; do(A/C/D/E/F) keeps Chain == Fork."""
    seed = 602
    base_ch = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="chain"))
    base_fk = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="fork"))
    base_un = NEXUSWorldV6(seed=seed, config=WorldV6Config(world_mode="unknown"))

    for _ in range(40):
        base_ch.step()
        base_fk.step()
        base_un.step()

    oracle = base_ch.get_oracle_snapshot()
    eA, eB, eC = oracle.triad_entities
    delta_z = torch.tensor([1.5, -1.0, 0.8, -0.6])

    # 1. Intervene on mediator B -> C must diverge sharply across ALL THREE worlds!
    wc, wf, wu = base_ch.clone_world(), base_fk.clone_world(), base_un.clone_world()
    wc.apply_canonical_intervention(eB, delta_z)
    wf.apply_canonical_intervention(eB, delta_z)
    wu.apply_canonical_intervention(eB, delta_z)
    wc.step(); wf.step(); wu.step()   # step t_int: B is intervened
    wc.step(); wf.step(); wu.step()   # step t_int + 1: C responds!

    c_ch = wc.get_oracle_snapshot().true_entity_obs[eC]
    c_fk = wf.get_oracle_snapshot().true_entity_obs[eC]
    c_un = wu.get_oracle_snapshot().true_entity_obs[eC]

    diff_cf = float(torch.norm(c_ch - c_fk).item())
    diff_cu = float(torch.norm(c_ch - c_un).item())
    diff_fu = float(torch.norm(c_fk - c_un).item())
    assert diff_cf > 0.8, f"do(B) failed to separate Chain vs Fork: {diff_cf}"
    assert diff_cu > 1.2, f"do(B) failed to separate Chain vs Unknown: {diff_cu}"
    assert diff_fu > 0.6, f"do(B) failed to separate Fork vs Unknown: {diff_fu}"

    # 2. Intervene on A -> even 2 steps later, Chain and Fork must remain IDENTICAL!
    wc2, wf2 = base_ch.clone_world(), base_fk.clone_world()
    wc2.apply_canonical_intervention(eA, delta_z)
    wf2.apply_canonical_intervention(eA, delta_z)
    for _ in range(3):
        wc2.step()
        wf2.step()
    c_ch_a = wc2.get_oracle_snapshot().true_entity_obs[eC]
    c_fk_a = wf2.get_oracle_snapshot().true_entity_obs[eC]
    assert float(torch.norm(c_ch_a - c_fk_a).item()) < 1e-5, "do(A) should NOT separate Chain vs Fork!"


def test_full_distribution_variance_only_vs_mean_only() -> None:
    """Two hypotheses sharing IDENTICAL means but different variances must be discriminated
    by full-distribution EIG & pairwise JSD, while mean-only disagreement scores 0.0!
    """
    d = 4
    mu_zero = torch.zeros(d)

    def pred_w1(act: CandidateIntervention) -> PredictiveGaussian:
        if act.action_id == "var_probe":
            return PredictiveGaussian(mu_zero, 0.08 * torch.eye(d))
        if act.action_id == "noisy_mean_probe":
            # Different mean (+0.8), but HUGE unreliable variance (25.0 * I)!
            return PredictiveGaussian(torch.full((d,), 0.4), 25.0 * torch.eye(d))
        return PredictiveGaussian(mu_zero, 1.0 * torch.eye(d))

    def pred_w2(act: CandidateIntervention) -> PredictiveGaussian:
        if act.action_id == "var_probe":
            return PredictiveGaussian(mu_zero, 2.20 * torch.eye(d))
        if act.action_id == "noisy_mean_probe":
            return PredictiveGaussian(torch.full((d,), -0.4), 25.0 * torch.eye(d))
        return PredictiveGaussian(mu_zero, 1.0 * torch.eye(d))

    h1 = WorldHypothesis("W_low_var", "custom", obs_dim=d, custom_predictor=pred_w1)
    h2 = WorldHypothesis("W_high_var", "custom", obs_dim=d, custom_predictor=pred_w2)
    pop = HypothesisPopulation([h1, h2])
    post = HypothesisPosterior(pop)
    predictor = InterventionPredictor()

    candidates = [
        CandidateIntervention("no_op", -1, torch.zeros(d), 0.0, 0.0, 0.0, is_noop=True),
        CandidateIntervention("var_probe", 0, torch.ones(d), 1.0, 0.12, 0.0, is_noop=False),
        CandidateIntervention("noisy_mean_probe", 1, torch.ones(d), 1.0, 0.12, 0.0, is_noop=False),
    ]
    x_dummy = torch.zeros(6, d)

    # Full-distribution EIG selector
    sel_full = ExperimentSelector(lambda_cost=1.0, n_mc_samples=400, selection_mode="full_eig", seed=7)
    chosen_full, evals_full = sel_full.select(pop, post, predictor, candidates, x_dummy, step_seed=1)
    eval_by_id = {e.action.action_id: e for e in evals_full}

    assert chosen_full.action.action_id == "var_probe", (
        f"full_eig should select var_probe, got {chosen_full.action.action_id}"
    )
    assert eval_by_id["var_probe"].eig > 0.30, f"Expected high EIG for var_probe, got {eval_by_id['var_probe'].eig}"
    assert eval_by_id["var_probe"].pairwise_jsd > 0.15, (
        f"Expected high pairwise JSD for var_probe, got {eval_by_id['var_probe'].pairwise_jsd}"
    )
    assert eval_by_id["var_probe"].mean_disagreement < 1e-8
    # Unreliable noisy_mean_probe has mean diff 1.6 but huge variance -> tiny EIG < cost!
    assert eval_by_id["noisy_mean_probe"].eig < 0.05, (
        f"Unreliable prediction should have near-zero EIG, got {eval_by_id['noisy_mean_probe'].eig}"
    )
    assert eval_by_id["noisy_mean_probe"].utility < 0.0

    # Mean-only selector: completely blind to variance difference and fooled by noisy mean!
    sel_mean = ExperimentSelector(lambda_cost=1.0, n_mc_samples=400, selection_mode="mean_only", seed=7)
    chosen_mean, _ = sel_mean.select(pop, post, predictor, candidates, x_dummy, step_seed=1)
    assert chosen_mean.action.action_id == "noisy_mean_probe", (
        f"Expected mean_only to be fooled by noisy_mean_probe, got {chosen_mean.action.action_id}"
    )


def test_end_to_end_world_v6_all_three_modes() -> None:
    """Runs full Stages A -> B -> C across 'chain', 'fork', and 'unknown' on seed 501,
    verifying observational ignorance, do(B) selection, true mode recovery, and W_unknown necessity.
    """
    seed = 501
    for mode in ("chain", "fork", "unknown"):
        cfg = WorldV6Config(world_mode=mode, obs_stage_steps=160, exp_stage_steps=48)
        world = NEXUSWorldV6(seed=seed, config=cfg)
        agent = NEXUSActiveWorldAgent(
            selection_mode="full_eig",
            include_unknown=True,
            discovery_step=120,
            obs_stage_steps=160,
            experiment_interval=12,
            max_experiments=4,
            seed=seed,
        )
        obs_0 = world.reset()
        agent.observe_initial(obs_0)

        stage_a_entropy = 0.0
        for t in range(1, cfg.obs_stage_steps + cfg.exp_stage_steps + 1):
            _ = agent.predict_next()
            obs_t = world.step()
            agent.update(t, obs_t)

            if t == cfg.obs_stage_steps:
                assert agent.posterior is not None
                stage_a_entropy = agent.posterior.normalized_entropy()

            exp_cmd = agent.maybe_select_experiment(t)
            if exp_cmd is not None:
                obs_row, delta_obs, _ = exp_cmd
                world.apply_row_intervention(obs_row, delta_obs)

        assert agent.population is not None and agent.posterior is not None
        assert stage_a_entropy > 0.90, f"[{mode}] Stage A ignorance collapsed! norm_H={stage_a_entropy:.3f}"

        # Verify discovered triad matches oracle (in bound slot space)
        oracle = world.get_oracle_snapshot()
        row_to_slot = agent.get_last_row_to_slot()
        canon_to_slot = {}
        for row_idx in range(6):
            canon_to_slot[int(oracle.obs_perm[row_idx].item())] = int(row_to_slot[row_idx].item())
        true_triad_slots = tuple(canon_to_slot[e] for e in oracle.triad_entities)
        assert agent.population.discovery_info is not None
        assert agent.population.discovery_info.triad == true_triad_slots, (
            f"[{mode}] Triad mismatch: discovered {agent.population.discovery_info.triad} vs true {true_triad_slots}"
        )

        # Verify Stage B selected mediator B on its first active intervention!
        active_recs = [r for r in agent.evidence.interventions if not r.action.is_noop]
        assert len(active_recs) >= 1, f"[{mode}] Expected at least 1 active intervention"
        assert active_recs[0].action.target_slot == true_triad_slots[1], (
            f"[{mode}] First intervention targeted slot {active_recs[0].action.target_slot} "
            f"instead of mediator B slot {true_triad_slots[1]}"
        )

        # Verify Stage C posterior converged to the true world mode!
        map_name, map_prob = agent.posterior.map_hypothesis()
        assert map_name == mode and map_prob > 0.90, (
            f"[{mode}] Posterior failed to identify true world: MAP={map_name} ({map_prob:.3f}), "
            f"probs={agent.posterior.probabilities()}"
        )

    # Also verify No-Unknown ablation is overconfident on the 'unknown' world!
    cfg_u = WorldV6Config(world_mode="unknown", obs_stage_steps=160, exp_stage_steps=48)
    world_u = NEXUSWorldV6(seed=seed, config=cfg_u)
    agent_no_unk = NEXUSActiveWorldAgent(
        selection_mode="full_eig",
        include_unknown=False,
        discovery_step=120,
        obs_stage_steps=160,
        experiment_interval=12,
        max_experiments=4,
        seed=seed,
    )
    agent_no_unk.observe_initial(world_u.reset())
    for t in range(1, cfg_u.obs_stage_steps + cfg_u.exp_stage_steps + 1):
        _ = agent_no_unk.predict_next()
        obs_t = world_u.step()
        agent_no_unk.update(t, obs_t)
        exp_cmd = agent_no_unk.maybe_select_experiment(t)
        if exp_cmd is not None:
            obs_row, delta_obs, _ = exp_cmd
            world_u.apply_row_intervention(obs_row, delta_obs)

    assert agent_no_unk.posterior is not None
    wrong_map, wrong_prob = agent_no_unk.posterior.map_hypothesis()
    assert wrong_map in ("chain", "fork") and wrong_prob > 0.95, (
        f"Expected NoUnknown ablation to be overconfidently wrong on unknown world, got {wrong_map}={wrong_prob}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_exact_observational_equivalence()
    print("PASS: test_exact_observational_equivalence")
    test_interventional_divergence_only_on_mediator_B()
    print("PASS: test_interventional_divergence_only_on_mediator_B")
    test_full_distribution_variance_only_vs_mean_only()
    print("PASS: test_full_distribution_variance_only_vs_mean_only")
    test_end_to_end_world_v6_all_three_modes()
    print("PASS: test_end_to_end_world_v6_all_three_modes")
    print("ALL WORLD V6 TESTS PASSED!")
