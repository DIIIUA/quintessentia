"""Causal tests of the execution boundary. No real model or CUDA required."""
import pytest
from src.execution_feedback import ExecutionFeedback
from src.mirror_scales_v4 import MirrorPostPrefillRegionWarmupScale
from test_prefill_expert_relay import make_cache
from src.observation_field import ObservationField


def test_cached_contact_requires_the_same_roles_ids_order_and_expectations():
    turn = ExecutionFeedback("active")
    policy = turn.region(0)
    for i in range(5):
        turn.routes.plan(0, (1,2), {1:1.}, 1)
        turn.routes.observe(0, {1:1.}, {1:1.})
        policy.issued((1,2), {"map":(1,2)}, i, early=False)
        policy.feedback([1], [1], ready=True, available=(1,2), demand_time=i, wait_ms=0.)
    assert turn.routes.counts["compared"] == 5
    assert turn.routes.counts["reused_contacts"] == 4
    assert policy.contact.reused == 2
    assert sum(policy.contact.states.values()) == 5
    policy.contact.close((2,1), frozenset({1}), (1,2), {1}, False)
    assert policy.contact.reused == 2
    policy.contact.close((2,1), frozenset({2}), (1,2), {2}, False)
    assert policy.contact.unused == {1}
    assert policy.contact.reused == 2
    policy.contact.close((), None, None, (), False)
    assert not policy.contact.unused and policy.contact.last is None
    turn.routes.observe(0, {}, {})
    assert 0 not in turn.routes._contact_inputs


def test_growth_rotation_reversal_missing_and_zero_are_distinct_observations():
    observed = []
    for x, y in ((2., 0.), (0., 1.), (-1., 0.), (0., 0.)):
        field = ObservationField()
        field.observe({"a": 1., "b": 0.}, {})
        assert field.stats()["direction"] == "UNKNOWN"
        step = field.observe({"a": x, "b": y}, {})
        observed.append((step.direction, step.norm_ratio, step.cosine, step.alpha))
    assert observed == [("FORWARD", 2., 1., 2.), ("ORTHOGONAL", 1., 0., 0.),
                        ("REVERSE", 1., -1., -1.), ("TO_ZERO", 0., None, 0.)]


def test_reverse_reading_must_earn_its_right_to_reorder():
    region = ExecutionFeedback("active").region(0)
    for tick in range(2):
        region.issued((1, 2), {"map":(1, 2)}, tick, early=False)
        region.feedback([2], [2], available=(1,2), ready=True, demand_time=tick+.1, wait_ms=0.)
    frame = region.contact.last
    views = frame.horizontal()
    assert views["outcome"]["forward"][0].source == (0.,1.)
    assert views["behavior"]["reverse"][0].source == (1.,1.)
    assert views["outcome"]["reverse"][0].residual == (1.,0.)
    assert all(c.target == frame.center for c in frame.toward_center())
    assert region.contact.unused == {1}
    ids, choices = region.propose([1,3,2],1)
    assert choices["defer_unused"] == (3,) and ids == (1,)
    region.issued(ids, choices, 3., early=False)
    region.feedback([3], (), available=ids, ready=True, demand_time=4., wait_ms=0.)
    assert region.rules.choice == "defer_unused"
    assert region.propose([1,3,2], 1)[0] == (3,)
    assert region.propose([1], 1)[0] == (1,)


def test_delivery_frame_follows_expectation_fact_then_changes_a_real_future_list():
    region = ExecutionFeedback("active").region(3)
    def deliver(wanted):
        ids, plans = region.propose([10, 11, 12], 2)
        region.issued(ids, plans, 0., early=False)
        region.feedback(wanted, set(ids).intersection(wanted), available=ids,
                        ready=True, demand_time=1., wait_ms=0.)
    deliver([10])
    history = region.contact
    assert history.last.state == "UNKNOWN"
    assert history.last.role_contacts.matrix[3][3] is None
    region.width = 2
    deliver([10])
    assert not history.next_priority
    region.width = 2
    deliver([10, 11])
    assert history.stats()["contacts"] == 16
    assert history.stats()["readings"] == 4
    assert history.last.state == "TENSION"
    assert history.next_priority == (11,)
    # Only demand observed AFTER the proposal can validate the new rule.
    ids, plans = region.propose([10,11,12], 1)
    assert plans["new_use"] == (11,) and ids == (10,)
    region.issued(ids, plans, 2., early=False)
    region.feedback([11], (), ready=True, available=ids, demand_time=3., wait_ms=0.)
    assert region.rules.choice == "new_use"
    assert region.propose([10,11], 1)[0] == (10,)  # no stale priority
    assert region.propose([10], 1)[0] == (10,)
    region.issued((10,), {"map": (10,)}, 4., early=False)
    region.feedback([11], (), ready=None, demand_time=5., failed=True, wait_ms=0.)
    assert history.history is None and history.states["SPLIT"] == 1


def cold(*args):
    return False


@pytest.mark.parametrize("mode", ("active", "shadow", "off"))
def test_one_observation_changes_the_next_request_without_crossing_expert_spaces(mode):
    turn = ExecutionFeedback(mode)
    scale = MirrorPostPrefillRegionWarmupScale(4)
    scale.route_forecast = turn.routes if mode != "off" else None
    for li in range(4):
        a = 10 * li
        scale.record_prefill_layer(li, {a: 99, a+1: 1}, {a: 1, a+1: 9})

    def plan(li):
        return scale.plan_wide_layer_candidates(li, cold, width=1)

    assert plan(0) == [0]
    assert plan(1) == [10]  # sealed before another layer reports
    scale.observe_and_plan_next(0, [1], [1.], cold, wide=True)
    assert plan(1) == [10]
    assert plan(2) == ([21] if mode == "active" else [20])
    # The third layer contradicts the transferred rule. Learn that the
    # transfer itself failed, not just that ID 21 wasn't used.
    scale.observe_and_plan_next(2, [20], [1.], cold, wide=True)
    if mode != "off":
        assert turn.routes.selector.choice == "local"
        assert turn.routes.counts["transfer_comparisons"] == 1
        assert turn.routes.counts["compared"] == 2
    scale.observe_and_plan_next(1, [11], [1.], cold, wide=True)
    assert plan(3) == [30]  # collective gain still positive, transfer declined
    assert plan(0) == [1]
    assert scale._prefill_hypotheses[0][0] == ((0,99.),(1,1.))
    assert turn.routes.counts["applied_rankings"] == int(mode == "active")


def test_contact_is_an_alternative_and_is_scored_only_at_a_later_encounter():
    r = ExecutionFeedback("active").routes
    r.observe(1, {1: .55, 2: .45}, {1: 1.})
    assert r.seams[1]["alpha"] == pytest.approx(.55)
    assert r.seams[1]["residual_norm"] == pytest.approx(.45)
    assert r.continuation[1][2] > r.continuation[1][1]
    assert r.plan(1, (1, 2), {}, 1) == (1, 2)
    assert r.counts["compared"] == 0
    assert r.pending[1][1]["continue"] == (2,)
    r.observe(1, {2: 1.}, {})
    assert r.local[1].choice == "continue"
    assert r.plan(1, (1, 2), {}, 1) == (2, 1)
    r.observe(1, {}, {})
    assert r.counts["compared"] == 1
    assert 1 not in r.seams and 1 not in r.pending


def test_real_raw_and_narrow_queues_only_share_rule_evidence():
    cache = make_cache()
    try:
        ov = cache._imprint_overlay
        ov._raw_width = 1
        turn = ExecutionFeedback("active")
        ov.set_execution_feedback(turn)
        for li in (0, 1, 2):
            ov._observe_prompt(li, {0: 99.}, {0: 1.})
            ov._observe_prompt(li, {1: 1.}, {0: 1., 1: 9.})
        turn.finish_prefill()
        scale = ov.post_prefill_warmup_scale
        assert ov._raw_candidates(0, cold)[0] == [0]
        plan = scale.observe_and_plan_next(0, [1], [1.], cold)
        assert plan.target_layer == 1 and plan.eids_to_warm == (1,)
        assert ov._raw_candidates(2, cold)[0] == [1]
        assert ov._raw_candidates(2, lambda li,e: e == 1)[0] == [0]
        saved = turn.prompt.snapshot([5,6])
        fresh = ExecutionFeedback("active")
        fresh.prompt.restore(saved, [5,6,7], 2)
        ov.set_execution_feedback(fresh)
        assert fresh.prompt.body[0] == {0:99., 1:1.}
        assert not fresh.routes.pending and not fresh.routes.previous
        assert ov._raw_candidates(0, cold)[0] == [0]
        assert fresh.routes.grid.reports == 0
        assert not fresh.routes.selector.losses
    finally:
        cache.close()
