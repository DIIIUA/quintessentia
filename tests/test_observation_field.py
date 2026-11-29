"""Facts, alternatives and resource boundaries must survive policy decisions."""
from dataclasses import FrozenInstanceError
import math

import pytest
import torch

from src.observation_field import ObservationField


def test_only_passive_anchor_may_coexist_with_static_decode():
    from quintessentia_cli.thought_buffer import InitialProbabilityAnchor

    passive = InitialProbabilityAnchor(mirror_mode=True)
    assert passive.observer_only
    recurrent = InitialProbabilityAnchor(mirror_mode=True, rec_anchor_lambda=0.1)
    assert not recurrent.observer_only
    legacy = InitialProbabilityAnchor(mirror_mode=False)
    assert not legacy.observer_only


def test_observer_prefill_uses_task_probabilities_without_probe_forwards():
    from types import SimpleNamespace
    from quintessentia_cli.thought_buffer import InitialProbabilityAnchor

    def forbidden(*args,**kwargs):
        raise AssertionError("Passive observation must not execute another prompt")
    engine = SimpleNamespace(_forward_step=forbidden)
    updates = []
    tracker = SimpleNamespace(apply_to_anchor=lambda anchor: updates.append(anchor))
    u = SimpleNamespace(engine=engine,survivor_tracker=tracker)
    anchor = InitialProbabilityAnchor(mirror_mode=True)
    first = torch.tensor([[[1.,2.,-3.,.5]]])
    assert anchor.on_prefill_end(u,None,first) is first
    original = anchor.initial_log_probs.clone()
    phi0 = anchor.phi0.clone()
    assert torch.equal(original,torch.log_softmax(first[0,-1],dim=-1))
    assert torch.equal(phi0,original.exp())
    second = torch.tensor([[[2.,-1.,.5,3.]]])
    assert anchor.on_prefill_end(u,None,second) is second
    assert torch.equal(anchor.phi0,phi0)
    assert torch.equal(anchor.initial_log_probs,original)
    assert torch.allclose(anchor.phi_buf,torch.softmax(second[0,-1],dim=-1),atol=1e-7,rtol=1e-6)
    assert updates == [anchor,anchor]


def test_m4_proposals_are_not_reported_as_actual_prefetch_submissions():
    m = MirrorPostPrefillRegionWarmupScale(num_layers=2, initial_width=2, max_width=3)
    m.record_prefill_layer(1, {10: 2.0, 11: 1.0}, {})
    plan = m.observe_and_plan_next(0, [4], [1.0], lambda layer, eid: False)
    assert set(plan.eids_to_warm) == {10, 11}
    assert m.stats()["proposed_experts"] == 2
    assert m.stats()["warmed_experts_submitted"] == 0
    m.record_submission(plan.eids_to_warm)
    m.record_warmup_outcome(1, plan.eids_to_warm, [11, 12])
    assert m.stats()["warmed_experts_submitted"] == 2
    assert m.stats()["warmed_experts_checked"] == 2
    assert m.stats()["warmed_experts_hit"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator surface")
@pytest.mark.parametrize("actual_after,expected", [(170, True), (120, False)])
def test_m1_rechecks_physical_free_after_allocator_reclaim(monkeypatch, actual_after, expected):
    m = MirrorLoadDispatcher("cpu", enabled=True, safety_reserve_bytes=100, sensor_fn=lambda: None)
    m.device = torch.device("cuda:0")
    m._sensor_fn = None
    readings = iter([(90,1000,0,0,80,"mock"), (actual_after,1000,0,0,0,"mock")])
    monkeypatch.setattr(m,"_read_hardware",lambda **kwargs: next(readings))
    reclaimed = []
    monkeypatch.setattr(torch.cuda,"empty_cache",lambda: reclaimed.append(True))
    assert m.can_admit_bytes(50) is expected
    assert reclaimed == [True]
    assert m.allocator_reclaims == 1
from src.mirror_scales_v4 import (
    MirrorColdWarmupScale, MirrorLoadDispatcher, MirrorPostPrefillRegionWarmupScale,
    MirrorRegionBreathingPool,
)
from src.general_speculation import MirrorSpeculationScale


def test_facts_are_immutable_and_predictions_are_not_observations():
    f = ObservationField()
    actual = {"free_bytes": 100.0}
    first = f.observe(actual, {"delivered": 0}, Prediction={"free_bytes": 80})
    actual["free_bytes"] = -999
    second = f.observe({"free_bytes": 95}, {"delivered": 2})
    assert dict(first.ObservedBehavior) == {"free_bytes": 100}
    assert dict(first.Prediction) == {"free_bytes": 80}
    assert dict(second.prediction_error) == {"free_bytes": 15}
    assert first.relation_state == "UNKNOWN"
    with pytest.raises(FrozenInstanceError):
        first.action = "pretend_equal"


def test_known_zero_is_not_missing_evidence_and_scar_reconstructs():
    f = ObservationField()
    f.observe({"x": 0}, {"result": 0})
    equal = f.observe({"x": 0}, {"result": 0})
    assert equal.relation_state == "EQUAL"
    f.observe({"x": 1, "y": 2}, {"result": 1})
    step = f.observe({"x": 2, "y": -1}, {"result": 2})
    reconstructed = {k: v + dict(step.fresh_difference)[k] for k, v in step.preserved_component}
    assert reconstructed == pytest.approx({"x": 2, "y": -1})
    with pytest.raises(ValueError):
        f.observe({"x": float("nan")}, {"result": 1})


def test_sparse_disjoint_paths_split_without_manufactured_negative_signs():
    f = ObservationField()
    f.observe({"expert.1": 1.0}, {"ready": 1}, sparse=True)
    step = f.observe({"expert.2": 1.0}, {"ready": 0}, sparse=True)
    assert step.relation_state == "SPLIT"
    assert all(value >= 0 for _, value in step.ObservedBehavior)


def test_m4_keeps_low_weight_novel_paths_and_prefill_unchanged():
    m = MirrorPostPrefillRegionWarmupScale(3, max_width=3)
    m.record_prefill_layer(0, {1: 1.0}, {1: 1.0})
    m.record_prefill_layer(1, {2: 1.0}, {2: 1.0})
    original = m._prefill_hypotheses[0]
    m.observe_and_plan_next(0, [1, 5], [0.999, 0.001], lambda *_: False)
    assert m._scar_weights[0][5] == pytest.approx(0.001)
    assert m._prefill_hypotheses[0] == original
    archived = m._observations[0].latest
    m.observe_and_plan_next(0, [1, 6], [0.999, 0.001], lambda *_: False)
    assert dict(archived.ObservedBehavior)["expert.5"] == pytest.approx(0.001)
    assert 5 in m._scar_weights[0] and 6 in m._scar_weights[0]


def test_m4_coverage_half_does_not_assign_a_phase_or_erase_expert_identity():
    m = MirrorPostPrefillRegionWarmupScale(2)
    m.record_prefill_layer(0, {1: 1}, {})
    m.record_prefill_layer(1, {2: 1}, {})
    a = m.observe_and_plan_next(0, [1, 7], [.49, .51], lambda *_: False)
    b = m.observe_and_plan_next(0, [1, 7], [.51, .49], lambda *_: False)
    assert a.mirror_state == "UNKNOWN"
    assert b.mirror_state == "TENSION"
    assert dict(m._observations[0].latest.ObservedBehavior) == {"expert.1": .51, "expert.7": .49}
    saturated = m.observe_and_plan_next(0, [1, 7], [.51, .49], lambda *_: True)
    assert saturated.delivery_state == "SATURATED"


def test_m1_physical_wall_remains_independent_of_observation_state():
    memory = [80]
    m = MirrorLoadDispatcher("cpu", safety_reserve_bytes=20,
        sensor_fn=lambda: (memory[0], 100, 0, 0, 0, "test"), deadband_bytes=1)
    assert m.evaluate_load(cached_bytes=10, current_budget_bytes=30).mirror_state == "UNKNOWN"
    memory[0] = 35
    preventive = m.evaluate_load(cached_bytes=10, current_budget_bytes=30)
    assert preventive.dispatch_mode == "THROTTLE_DAMP"
    assert dict(m._observations.latest.ObservedBehavior)["free_fraction"] == .35
    memory[0] = 10
    protect = m.evaluate_load(cached_bytes=10, current_budget_bytes=30)
    assert protect.dispatch_mode == "SHED_PROTECT"
    assert protect.shed_bytes_needed == 10
    assert not m.can_admit_bytes(1)


def test_m2_does_not_overcommit_when_all_registered_regions_are_active():
    m = MirrorRegionBreathingPool(torch.device("cpu"), max_pool_bytes=64, max_warm_regions=2)
    first, second = torch.ones(16), torch.zeros(16)
    m.admit_region(("one",), first, gpu_bytes=64)
    assert m.admit_region(("two",), second, gpu_bytes=64) is second
    assert m._live_bytes <= m.max_pool_bytes
    assert m.capacity_bypasses == 1
    assert m.lookup_reuse(("one",)) is first
    assert m.lookup_reuse(("two",)) is None
    m.close()


def test_m2_keeps_unproven_alternatives_within_budget_and_hints_do_not_forge_facts():
    m = MirrorRegionBreathingPool(torch.device("cpu"), max_pool_bytes=256, max_warm_regions=2)
    m.admit_region(("candidate",), torch.ones(16), gpu_bytes=64)
    assert m.finish_region(("candidate",), keep_if_reusable=True) == "HOLD_WARM_REGION"
    step = m._observations.latest
    assert dict(step.ObservedBehavior)["observed_reuse_rate"] == 0
    assert dict(step.Prediction)["reuse_hint"] == 1
    assert step.relation_state == "UNKNOWN"
    m.close()


def test_m3_stops_on_observed_equal_latency_not_a_signed_ratio_boundary():
    m = MirrorColdWarmupScale(plateau_confirm=2, max_warmup_seconds=20)
    decisions = [m.evaluate_step(v, warmed_so_far=i+1, total_targets=10, elapsed_seconds=i)
                 for i, v in enumerate([60.0, 12.0, 12.0, 12.0])]
    assert decisions[0].mirror_state == "UNKNOWN"
    assert all(d.continue_warmup for d in decisions[:-1])
    assert not decisions[-1].continue_warmup
    assert decisions[-1].reason == "observed_latency_equal"
    assert dict(m._observations.archive[1].ObservedBehavior) == {"latency_ms": 12.0}


def test_m7_probability_is_a_hypothesis_and_actual_rejection_is_preserved():
    m = MirrorSpeculationScale(max_drafts=3)
    assert m._last_state == "UNKNOWN"
    assert m.pick_depth([.49, .49, .49], 3) == 3
    assert m.record_verification(proposed=3, accepted=0, position=5, drafts=[1, 2, 3], verified_token=4) == "SPLIT"
    past = m._observations.latest
    assert m.pick_depth([.99, .99, .99], 3) == 1
    m.record_verification(proposed=1, accepted=1, position=6, drafts=[4], verified_token=4)
    assert dict(past.Outcome)["accepted_count"] == 0
    assert m.pick_depth([.01, .01], 3) == 2
    assert dict(past.Prediction)["draft_probability.0"] == .49
    assert math.isfinite(m.stats()["acceptance_ratio"])


def test_m8_preserves_original_and_new_field_without_steering_logits():
    from quintessentia_cli.thought_buffer import InitialProbabilityAnchor
    anchor = InitialProbabilityAnchor(mirror_mode=True)
    anchor.phi0 = torch.tensor([1.0, -1.0, .5, -.5])
    anchor.phi_buf = anchor.phi0.clone()
    anchor.initial_log_probs = torch.log_softmax(torch.tensor([1., .5, -.5, 0.]), dim=-1)
    fingerprint = anchor.initial_fingerprint()
    initial_probability = anchor.initial_probability_fingerprint()
    new = torch.tensor([1.0, -.9, .5, -.5])
    anchor.revise_input(new)
    assert torch.equal(anchor.phi_buf, new)
    assert anchor._mirror_last_state == "TENSION"
    logits = torch.tensor([[[.1, .2, -.3, .4]]], dtype=torch.bfloat16)
    assert anchor.transform_logits(logits, None, 0) is logits
    assert anchor.initial_fingerprint() == fingerprint
    assert anchor.initial_probability_fingerprint() == initial_probability
    evidence = anchor.mirror_probability_evidence
    reconstructed = evidence["preserved_probability"] + evidence["fresh_probability"]
    assert torch.allclose(reconstructed, evidence["working_log_probs"].exp(), atol=1e-7, rtol=1e-6)


def test_m6_defers_budget_candidates_without_calling_them_dead_or_biasing_anchor():
    from types import SimpleNamespace
    from src.survivor_probability_path import SurvivorProbabilityTracker
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 4, bias=False)
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.tensor([[10., 0.], [-10., 0.], [0., 10.], [0., -10.]]))
    tracker = SurvivorProbabilityTracker(SimpleNamespace(model=model), top_survivors=1, candidate_cap=4, mirror_mode=True)
    tracker._checkpoint_hidden = {0: torch.tensor([1., 0.]), 1: torch.tensor([0., 1.])}
    tracker._recompute_survivors()
    assert tracker.survivor_ids.tolist() == [2]
    assert tracker.early_pruned_ids.numel() == 0
    assert tracker.deferred_candidate_ids.numel() == 3
    assert tracker.probability_path_evidence["checkpoint_log_probs"].shape == (2, 4)
    anchor = SimpleNamespace(phi_buf=torch.zeros(4))
    tracker.apply_to_anchor(anchor)
    assert torch.equal(anchor.phi_buf, torch.zeros(4))
    assert anchor.probability_path_evidence["candidate_ids"].numel() == 4
    assert tracker.anchor_evidence_updates == 1
    original_path = anchor.initial_probability_path_evidence["checkpoint_log_probs"].clone()
    tracker._checkpoint_hidden = {0: torch.tensor([0., 1.]), 1: torch.tensor([1., 0.])}
    tracker._recompute_survivors()
    tracker.apply_to_anchor(anchor)
    assert torch.equal(anchor.initial_probability_path_evidence["checkpoint_log_probs"], original_path)
    assert not torch.equal(anchor.probability_path_evidence["checkpoint_log_probs"], original_path)
    assert torch.equal(anchor.phi_buf, torch.zeros(4))
    tracker.close()


def test_m5_cold_expert_is_not_eliminated_by_another_experts_norm():
    from test_mirror_scales_v4 import _make_synthetic_experts, _exact_moe_bf16
    from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
    import torch.nn.functional as F
    weights = _make_synthetic_experts(5, 4, 64, 64, seed=291)
    for key, (gu, dn) in weights.items():
        scale = 20.0 if key[1] == 3 else .01
        weights[key] = (gu * scale, dn * scale)
    cache = LazyMoEBinaryHalvingCache(
        lambda layer, expert: weights[(layer, expert)], num_layers=5, num_experts=4,
        device=torch.device("cpu"), store_cubes=5, root_bits=8,
        expert_rest_tol=1e6, expert_rest_min=1, imprint_puzzle=True,
        imprint_auto_vram=False, graphify_feedback="v4")
    try:
        x = torch.linspace(-1, 1, 64, dtype=torch.bfloat16).reshape(1, -1)
        ids = torch.tensor([[0, 1, 2, 3]])
        probabilities = torch.tensor([[.7, .2, .09999, .00001]])
        actual = cache.forward_layer_moe(4, x, ids, probabilities, F.silu)
        expected = _exact_moe_bf16(weights, 4, x, ids, probabilities)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
        assert cache.cold_experts_rested == 0
    finally:
        cache.close()


def test_m5_keeps_independently_calibrated_projection_depths():
    from src.binary_halving_q1 import LazyMoEBinaryHalvingCache, carve_q1_cubes_incremental
    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(654)
    gu = torch.randn(128, 64, generator=gen) * .1
    dn = torch.randn(64, 64, generator=gen) * .1
    gu_t, _ = carve_q1_cubes_incremental(gu, 5, root_bits=8, use_fwht=False)
    dn_t, _ = carve_q1_cubes_incremental(dn, 2, root_bits=8, use_fwht=False)
    cache = LazyMoEBinaryHalvingCache(
        lambda layer, expert: (gu, dn), num_layers=1, num_experts=1,
        device=torch.device("cpu"), store_cubes=5, root_bits=8, use_fwht=False,
        imprint_puzzle=True, imprint_auto_vram=False, graphify_feedback="v4")
    try:
        entry_bytes = sum(t.numel()*t.element_size() for d in (gu_t,dn_t) for t in d.values())
        cache._lru[(0,0)] = (gu_t,dn_t,entry_bytes)
        cache._cached_bytes = entry_bytes
        x = torch.randn(1,64,generator=gen).to(torch.bfloat16)
        gu_ref = cache._run_proj(x,gu_t,5)
        gate,up = gu_ref.chunk(2,dim=-1)
        expected = cache._run_proj(F.silu(gate)*up,dn_t,2)
        actual = cache.forward_layer_moe(0,x,torch.tensor([[0]]),torch.ones(1,1),F.silu)
        assert torch.allclose(actual,expected,atol=1e-4,rtol=1e-3)
    finally:
        cache.close()
