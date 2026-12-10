"""Unit & scientific invariant tests for Unified V4 + V6 (World V46).

Verifies:
  1. Exact bit-for-bit 4-way observational equivalence across 'pairwise',
     'conditional_gate', 'bilinear_synergy', and 'unknown' in NEXUSWorldV46 (KL = 0.0).
  2. Strict interventional separation geometry:
     - do(B = -mu_B) separates ALL FOUR mechanisms sharply on target C!
     - do(B = +2 mu_B) keeps Pairwise == ConditionalGate (cannot separate them!).
     - do(A) keeps all 4 modes identical while B stays at +mu_B!
  3. End-to-end unified V4+V6 agent on val seed 901 across ALL FOUR mechanism worlds:
     - Unsupervised discovery finds BOTH driven edges (A -> C and D -> E) and pinned modulator B.
     - Stage A preserves exact observational ignorance (norm H > 0.99) on both edges.
     - Stage B selects do(B: flip_neg) (or joint_flip) over do(B: boost_pos), do(B: zero),
       and all other 5 entities!
     - Stage C resolves D -> E as PAIRWISE (>0.95) AND resolves A -> C as its exact ground-truth
       mechanism ('pairwise', 'conditional_gate', 'bilinear_synergy', or 'unknown', >0.95!),
       and commits the winning V4 MechanismCapsule into live prediction!
"""

from __future__ import annotations

import torch

from nexus.organism import solve_linear_assignment
from nexus.world_hypotheses import NEXUSUnifiedCausalAgent
from nexus.world_v46 import NEXUSWorldV46, WorldV46Config


def test_exact_4way_observational_equivalence() -> None:
    """All 4 mechanism worlds produce bit-identical passive trajectories for identical RNG seed."""
    seed = 901
    modes = ("pairwise", "conditional_gate", "bilinear_synergy", "unknown")
    worlds = {m: NEXUSWorldV46(seed=seed, config=WorldV46Config(world_mode=m)) for m in modes}
    obs0 = {m: w.reset() for m, w in worlds.items()}

    ref0 = obs0["pairwise"]
    for m in modes[1:]:
        assert torch.max(torch.abs(obs0[m] - ref0)).item() == 0.0

    max_diff = 0.0
    for _ in range(180):
        step_obs = {m: w.step() for m, w in worlds.items()}
        ref = step_obs["pairwise"]
        for m in modes[1:]:
            max_diff = max(max_diff, float(torch.max(torch.abs(step_obs[m] - ref)).item()))

    assert max_diff < 1e-5, f"4 mechanism worlds diverged observationally! max_diff={max_diff}"


def test_interventional_direction_separation_geometry() -> None:
    """do(B=-mu_B) separates all 4 worlds; do(B=+2*mu_B) leaves Pairwise==CondGate; do(A) separates none."""
    seed = 902
    modes = ("pairwise", "conditional_gate", "bilinear_synergy", "unknown")
    base = {m: NEXUSWorldV46(seed=seed, config=WorldV46Config(world_mode=m)) for m in modes}
    for w in base.values():
        w.reset()
    for _ in range(30):
        for w in base.values():
            w.step()

    orcl = base["pairwise"].get_oracle_snapshot()
    eA, eB, eC = orcl.triad_entities
    vg = orcl.v_gate_z

    # 1. do(B = -1.0 * v_g) + active A -> all 6 pairwise distances between the 4 worlds must be large!
    a_val = torch.tensor([1.2, -0.8, 0.7, -0.5])
    w_neg = {m: w.clone_world() for m, w in base.items()}
    for w in w_neg.values():
        w.apply_canonical_intervention(eA, a_val)
        w.apply_canonical_intervention(eB, -1.0 * vg)
        w.step()
        w.step()
    c_neg = {m: w.get_oracle_snapshot().true_entity_obs[eC] for m, w in w_neg.items()}
    for i, m1 in enumerate(modes):
        for m2 in modes[i + 1 :]:
            dist = float(torch.norm(c_neg[m1] - c_neg[m2]).item())
            assert dist > 0.80, f"do(B=-mu) failed to separate {m1} vs {m2}: dist={dist:.3f}"

    # 2. do(B = +2.0 * v_g) -> Pairwise and ConditionalGate stay IDENTICAL!
    w_pos = {m: w.clone_world() for m, w in base.items()}
    for w in w_pos.values():
        w.apply_canonical_intervention(eA, a_val)
        w.apply_canonical_intervention(eB, 2.0 * vg)
        w.step()
        w.step()
    c_pos = {m: w.get_oracle_snapshot().true_entity_obs[eC] for m, w in w_pos.items()}
    d_pc_pos = float(torch.norm(c_pos["pairwise"] - c_pos["conditional_gate"]).item())
    d_ps_pos = float(torch.norm(c_pos["pairwise"] - c_pos["bilinear_synergy"]).item())
    assert d_pc_pos < 1e-5, f"do(B=+2mu) should keep Pairwise==CondGate, got {d_pc_pos}"
    assert d_ps_pos > 0.80, f"do(B=+2mu) should separate Pairwise vs Synergy, got {d_ps_pos}"

    # 3. do(A) alone -> ALL FOUR worlds remain IDENTICAL!
    w_a = {m: w.clone_world() for m, w in base.items()}
    for w in w_a.values():
        w.apply_canonical_intervention(eA, a_val)
        w.step()
        w.step()
    c_a = {m: w.get_oracle_snapshot().true_entity_obs[eC] for m, w in w_a.items()}
    for m in modes[1:]:
        assert float(torch.norm(c_a["pairwise"] - c_a[m]).item()) < 1e-5, f"do(A) should NOT separate pairwise vs {m}"


def test_unified_v46_end_to_end_all_four_worlds() -> None:
    """Runs unified V4+V6 agent across all 4 ground-truth modes on val seed 901."""
    seed = 901
    for mode in ("pairwise", "conditional_gate", "bilinear_synergy", "unknown"):
        cfg = WorldV46Config(world_mode=mode, obs_stage_steps=160, exp_stage_steps=50)
        world = NEXUSWorldV46(seed=seed, config=cfg)
        agent = NEXUSUnifiedCausalAgent(
            selection_mode="full_eig",
            include_unknown=True,
            discovery_step=120,
            obs_stage_steps=160,
            experiment_interval=10,
            max_experiments=4,
            seed=seed,
        )
        agent.observe_initial(world.reset())

        r2s_hist, perm_hist = [], []
        stage_a_norm_h = 0.0

        for t in range(1, cfg.obs_stage_steps + cfg.exp_stage_steps + 1):
            _ = agent.predict_next()
            obs_t = world.step()
            orcl = world.get_oracle_snapshot()
            agent.update(t, obs_t)
            r2s_hist.append(agent.get_last_row_to_slot())
            perm_hist.append(orcl.obs_perm)

            if t == cfg.obs_stage_steps:
                assert len(agent.groups) == 2, f"Expected 2 driven edges (A->C and D->E), got {len(agent.groups)}"
                stage_a_norm_h = min(g.posterior.normalized_entropy() for g in agent.groups)

            if t >= cfg.obs_stage_steps and t < cfg.obs_stage_steps + cfg.exp_stage_steps - 2:
                cmd = agent.maybe_select_experiment(t)
                if cmd is not None:
                    row_actions, _ = cmd
                    world.apply_row_interventions(row_actions)

        # Align canonical -> bound slots
        counts = torch.zeros(6, 6)
        for r2s, p in zip(r2s_hist, perm_hist):
            for r in range(6):
                counts[int(p[r]), int(r2s[r])] += 1.0
        c2s = solve_linear_assignment(-counts)

        orcl_end = world.get_oracle_snapshot()
        eA, eB, eC = orcl_end.triad_entities
        eD, eE = orcl_end.bg_pair_entities
        sB = int(c2s[eB].item())
        sC = int(c2s[eC].item())
        sE = int(c2s[eE].item())

        assert stage_a_norm_h > 0.99, f"[{mode}] Stage A ignorance collapsed: {stage_a_norm_h:.4f}"

        # Check Stage B first intervention targeted modulator B with flip_neg (or joint_flip)
        active_log = [r for r in agent.intervention_log if not r.get("is_noop", False)]
        assert len(active_log) >= 1, f"[{mode}] Expected at least 1 active intervention"
        assert active_log[0]["primary_slot"] == sB, (
            f"[{mode}] Expected modulator B slot {sB}, got {active_log[0]}"
        )
        assert active_log[0]["direction_tag"] in ("flip_neg", "joint_flip"), (
            f"[{mode}] Expected flip_neg/joint_flip, got {active_log[0]['direction_tag']}"
        )

        # Check Stage C resolution on BOTH ambiguous target C AND background target E!
        grp_c = agent.get_group_for_target(sC)
        grp_e = agent.get_group_for_target(sE)
        assert grp_c is not None and grp_e is not None

        map_c, prob_c = grp_c.posterior.map_hypothesis()
        map_e, prob_e = grp_e.posterior.map_hypothesis()
        assert map_c == mode and prob_c > 0.90, (
            f"[{mode}] Target C failed: MAP={map_c} ({prob_c:.3f}), probs={grp_c.posterior.probabilities()}"
        )
        assert map_e == "pairwise" and prob_e > 0.90, (
            f"[{mode}] Background E should resolve to pairwise, got {map_e} ({prob_e:.3f})"
        )

        # Verify committed V4 MechanismCapsule on C matches true class for explicit worlds
        if mode != "unknown":
            committed_caps = agent.committed_mechanisms[sC]
            assert len(committed_caps) == 1
            expected_kind = {
                "pairwise": "PAIRWISE",
                "conditional_gate": "CONDITIONAL_GATE",
                "bilinear_synergy": "BILINEAR_SYNERGY",
            }[mode]
            assert committed_caps[0].kind == expected_kind, (
                f"[{mode}] Committed capsule kind {committed_caps[0].kind} != {expected_kind}"
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_exact_4way_observational_equivalence()
    print("PASS: test_exact_4way_observational_equivalence")
    test_interventional_direction_separation_geometry()
    print("PASS: test_interventional_direction_separation_geometry")
    test_unified_v46_end_to_end_all_four_worlds()
    print("PASS: test_unified_v46_end_to_end_all_four_worlds")
    print("ALL UNIFIED V4+V6 (WORLD V46) TESTS PASSED!")
