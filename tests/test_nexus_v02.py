"""Automated Verification Tests for NEXUS Phase 1 Repairs, World V2, and V0.3 Causal Upgrades."""

from __future__ import annotations

import torch

from nexus.organism import (
    ContextAwareBaseline,
    NEXUSConfig,
    NEXUSOrganismV2,
    RelationalCapsuleV2,
    vicreg_batched_entities_loss,
)
from nexus.world_v2 import NEXUSWorldV2, WORLD_SPLITS, WorldConfig


def test_phase1_and_v03_repairs() -> None:
    cfg = NEXUSConfig()
    org = NEXUSOrganismV2(cfg, seed=123)
    w = NEXUSWorldV2(seed=101, config=WorldConfig.from_difficulty("easy", horizon=50))
    obs0 = w.reset()
    org.observe_initial(obs0)

    for _ in range(16):
        _ = org.predict_next()
        obs_t = w.step()
        org.update(obs_t)

    # Fix #1: Entity encoders and decoders receive non-zero predictive gradients
    enc_grads = [p.grad for p in org.entities.parameters() if p.grad is not None]
    assert len(enc_grads) > 0 and any(torch.norm(g).item() > 1e-6 for g in enc_grads), (
        "Entity capsules failed to receive predictive gradients!"
    )

    # Fix #2 & #3: StateCapsule receives gradients AND detaches persistent ctx_state
    assert not org.state_cap.ctx_state.requires_grad, "Persistent ctx_state accumulated autograd graph!"
    sc_grads = [p.grad for p in org.state_cap.parameters() if p.grad is not None]
    assert len(sc_grads) > 0 and any(torch.norm(g).item() > 1e-6 for g in sc_grads), (
        "StateCapsule failed to receive meaningful learning gradients!"
    )

    # Fix #4 & #5: Decaying eligibility trace & separated predictive vs associative weights
    cap = RelationalCapsuleV2(1, src=0, dst=1, lag=1, latent_dim=8, ctx_modes=2)
    phi = torch.randn(cap.in_features)
    target = torch.randn(8)
    pred, _ = cap.predict(torch.randn(8), torch.randn(8), torch.zeros(2))
    cap.update_plasticity(phi, target, target, pred, 0.8, 0.0, cfg=cfg)
    assert torch.norm(cap.elig_trace).item() > 0.0, "Eligibility trace was not updated!"

    w_before = cap.W_pred.clone()
    exact_pred = cap.W_pred @ phi
    cap_no_heb = NEXUSConfig(disable_hebbian=True)
    cap.W_assoc.zero_()
    cap.update_plasticity(phi, exact_pred, exact_pred, exact_pred, 0.8, 0.0, cfg=cap_no_heb)
    assert torch.allclose(cap.W_pred, 0.9999 * w_before, atol=1e-6), (
        "Predictive weights drifted when prediction error was zero!"
    )

    # Fix 4 (Sleeping Archive Immutability): SLEEPING capsule incurs zero weight overwrite
    cap.status = "SLEEPING"
    cap.frozen_archive = True
    w_frozen = cap.W_pred.clone()
    cap.update_plasticity(phi, torch.randn(8) * 5.0, torch.randn(8) * 5.0, pred, 1.0, 0.0, cfg=cfg)
    assert torch.equal(cap.W_pred, w_frozen), "SLEEPING archive weights were overwritten during surprise!"

    # Fix B (Context-Aware Residual Comparator): fits slow context drift accurately in res_v space
    ctx_b = ContextAwareBaseline(num_entities=2, latent_dim=4, ctx_dim=2, eta=0.25, weight_decay=0.0)
    true_w = torch.randn(2, 4, ctx_b.feat_dim) * 0.3
    for _ in range(200):
        c_p, dc_p = torch.randn(2), torch.randn(2) * 0.2
        _, beta = ctx_b.predict(c_p, dc_p)
        targ = torch.einsum("ndf,nf->nd", true_w, beta)
        ctx_b.update(beta, targ)
    c_t, dc_t = torch.randn(2), torch.randn(2) * 0.2
    pred_f, beta_f = ctx_b.predict(c_t, dc_t)
    targ_f = torch.einsum("ndf,nf->nd", true_w, beta_f)
    assert torch.norm(pred_f - targ_f).item() < 0.05, "Context-Aware baseline failed to fit context mapping!"

    # Fix #10: Anti-collapse numerical stability on degenerate constant batch
    z_const = torch.ones(8, 6, 8, requires_grad=True)
    ac_loss = vicreg_batched_entities_loss(z_const, target_std=0.3)
    ac_loss.backward()
    assert torch.isfinite(ac_loss).item() and torch.isfinite(z_const.grad).all().item()


def test_world_v2_invariants() -> None:
    all_seeds = WORLD_SPLITS["train"] + WORLD_SPLITS["val"] + WORLD_SPLITS["test"]
    assert len(all_seeds) == len(set(all_seeds)), "World splits share overlapping seeds!"

    w = NEXUSWorldV2(seed=301)
    o0 = w.reset()
    o1 = w.step()
    assert isinstance(o0, torch.Tensor) and o0.shape == (6, 8)
    assert isinstance(o1, torch.Tensor) and o1.shape == (6, 8)


if __name__ == "__main__":
    test_phase1_and_v03_repairs()
    test_world_v2_invariants()
    print("ALL PHASE 1, PHASE 2, AND V0.3 INVARIANT TESTS PASSED!")
