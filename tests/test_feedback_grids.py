"""Selective continuity: carry verified observations, never a prior decision."""
from types import SimpleNamespace
from concurrent.futures import Future, ThreadPoolExecutor
import pytest
import torch

from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
from src.execution_feedback import ExecutionFeedback
from test_pause_resume import engine, MESSAGES, OPTIONS, GenerationCancelled
from test_prefill_expert_relay import make_cache


@pytest.mark.parametrize("mode", ["off", "spiral_sphere", "pure_mirror"])
def test_next_turn_cannot_inherit_legacy_route(mode):
    cache = LazyMoEBinaryHalvingCache(
        lambda l,e: (torch.zeros(128,64), torch.zeros(64,64)),
        num_layers=3, num_experts=8, device=torch.device("cpu"),
        store_cubes=5, root_bits=8, group_size=64, imprint_puzzle=True,
        graphify_feedback=mode)
    eng = SimpleNamespace(_q1_cubes_runner=SimpleNamespace(moe_cache=cache))
    bind = QuintessentiaUnifiedEngine._attach_feedback
    try:
        ov = cache._imprint_overlay
        bind(eng, ExecutionFeedback("active"))
        ov.graph.observe_routing(0, [[(1, 1.)]], is_prefill=True)
        ov.graph.observe_routing(1, [[(7, 1.)]], is_prefill=True)
        old = ov.graph.predict_next_layer_eids(0, [1])
        assert old == [7]
        ov.on_topic_shift(1)
        mirror = ov.graph.pure_mirror_feedback
        if mirror is not None:
            roles = mirror.roles
            roles.fill_(2.)
            mirror.layer_scar_eids.fill_(7)
            mirror.role_of[(1, 7)] = "core"
            mirror._layer_step[1] = 12
        ov._crystal_scars[(1,7)] = {"trial": 1}
        ov._interlayer_future = Future()
        ov._interlayer_future.set_result(None)
        ov._interlayer_key = (1,7)
        cache._lru[(1,7)] = ({},{},10)
        cache._cached_bytes = 10
        bind(eng, None)
        bind(eng, ExecutionFeedback("active"))
        print(mode, "observed", old, "next", ov.graph.predict_next_layer_eids(0, [1]))
        assert ov.graph.predict_next_layer_eids(0, [1]) == []
        assert not ov.graph.mass and not ov._crystal_scars
        assert not ov._bridge_open_layers and not ov._topic_shift_equilibrate_layers
        assert ov._interlayer_future is None and ov._interlayer_key is None
        assert not cache._lru and cache._cached_bytes == 0
        assert ov.graph.feedback_mode == mode
        if mirror is not None:
            assert ov.graph.pure_mirror_feedback is mirror
            assert mirror.roles is roles and not roles.any()
            assert mirror.layer_scar_eids.eq(-1).all()
            assert not mirror.role_of and not any(mirror._layer_step)
    finally:
        cache.close()


def test_prompt_cannot_receive_a_draft_before_first_client_event(monkeypatch):
    cache = make_cache()
    try:
        ov = cache._imprint_overlay
        monkeypatch.setattr(ov, "_has_raw_injector", lambda: True)
        turn = ExecutionFeedback("active")
        ov.set_execution_feedback(turn)
        ov._observe_prompt(0, {2: 1.}, {2: 1.})
        turn.finish_prefill()
        assert not turn.decode.groups
        ov._observe_prompt(0, {7: 1.}, {7: 1.})
        assert turn.prompt.body[0] == {2: 1.}
        assert ov.post_prefill_warmup_scale._prefill_sets[0] == {2}
    finally:
        cache.close()


def compare_rules(policy, first, second, demand, tick):
    choices = {"map": (first,), "repeat_demand": (second,)}
    policy.issued([first], choices, tick, early=False)
    policy.feedback([demand], [first] if demand == first else [], ready=True,
                    demand_time=tick + .01, wait_ms=0.)


@pytest.mark.parametrize("mode", ["active", "off", "shadow"])
def test_grid_shares_rule_evidence_but_never_ids_or_a_previous_turn(mode):
    turn = ExecutionFeedback(mode)
    a, b = turn.region(0), turn.region(1)
    # Layer 0 rewards repeating demand. Layer 1 has its own distinct IDs.
    compare_rules(a, 71, 72, 72, 0.)
    b.last_demand = (9,)
    picked, candidates = b.propose([8,9], 1)
    assert picked == ((9,) if mode == "active" else (8,))
    assert set(candidates) == {"map","repeat_demand"}
    assert set(picked) <= {8,9}
    assert b.propose([8], 1)[0] == (8,)
    # The consumer's own evidence overrides a contrary grid suggestion.
    compare_rules(b, 8, 9, 8, 1.)
    b.last_demand = (9,)
    compare_rules(turn.region(2), 20, 21, 21, 2.)
    assert b.propose([8,9], 1)[0] == (8,)
    assert turn.stats()["forecast_grid"]["paired_reports"] == 3
    assert turn.grid.gain["repeat_demand"] == 1
    assert turn.grid.hints == int(mode == "active")
    # Full turnover of observed pressure, no cumulative vote for an old path.
    compare_rules(a, 71, 72, 71, 3.)
    assert turn.grid.gain["repeat_demand"] == -1
    fresh = ExecutionFeedback(mode)
    clean = fresh.region(1)
    clean.last_demand = (9,)
    assert clean.propose([8,9],1)[0] == (8,)
    assert not fresh.grid.by_layer and not fresh.grid.gain


def test_grid_uses_the_existing_prefill_candidates_and_yields_to_local_feedback():
    cache = make_cache()
    try:
        ov = cache._imprint_overlay
        turn = ExecutionFeedback("active")
        ov.set_execution_feedback(turn)
        ov._raw_width = 1
        scale = ov.post_prefill_warmup_scale
        scale.record_prefill_layer(1, {2:9., 5:1.}, {2:1.})
        turn.finish_prefill()
        local = turn.region(1)
        local.last_demand = (5,)
        def pick():
            return ov._raw_candidates(1, lambda *_: False)[0]
        assert pick() == [2]
        compare_rules(turn.region(0), 71, 72, 72, 0.)
        assert pick() == [5]
        compare_rules(local, 2, 5, 2, 1.)
        local.last_demand = (5,)
        assert pick() == [2]
        assert scale._prefill_sets[1] == {2,5}
    finally:
        cache.close()


@pytest.mark.parametrize("mode,expected", [("active", 5), ("shadow", 2), ("off", 2)])
def test_same_prefetch_queue_one_read_and_miss_never_becomes_fact(mode, expected, monkeypatch):
    cache = make_cache()
    requests = []
    try:
        ov = cache._imprint_overlay
        turn = ExecutionFeedback(mode)
        ov.set_execution_feedback(turn)
        ov._raw_injector_pool = ThreadPoolExecutor(max_workers=1)
        ov._raw_width = 1
        monkeypatch.setattr(ov, "_has_raw_injector", lambda: True)
        def fetch(layer, eids):
            requests.append((layer, tuple(eids)))
            return {e: (torch.tensor([layer]),)*3 for e in eids}, None, 0
        monkeypatch.setattr(ov, "_fetch_raw_u8_async", fetch)
        scale = ov.post_prefill_warmup_scale
        scale.record_prefill_layer(1, {2:9., 5:1.}, {2:1.})
        before = dict(scale._prefill_hypotheses)
        turn.finish_prefill()
        compare_rules(turn.region(0), 71, 72, 72, 0.)
        turn.region(1).last_demand = (5,)
        ov._pump_raw_injector(0, lambda *_: False)
        ov._raw_inflight[1][0].result(timeout=5)
        assert requests == [(1, (expected,))]
        assert not ov._consume_raw_window_for_layer(1, [3])
        assert cache.routed_slots_executed == 0
        assert before == scale._prefill_hypotheses
        if mode != "off":
            assert turn.region(1).last_demand == (3,)
        print(mode, requests, "router asked for 3, delivered nothing")
    finally:
        cache.close()


def test_paused_prefix_only_and_no_policy_on_resume(engine, monkeypatch):
    # Actual CPU prefill and KV park. Inject measurements instead of requiring
    # a particular MoE checkpoint; routing is tested separately on real layers.
    original = engine.engine._forward_step
    starts = []
    def observe(*args, **kw):
        turn = engine._turn_feedback
        if kw.get("prefill"):
            if not starts or starts[-1][0] is not turn:
                starts.append((turn, turn.prompt.reused, dict(turn.grid.gain),
                               {k: dict(v) for k,v in turn.prompt.body.items()}))
            if turn.prefilling:
                turn.prompt.append(2, {5:1.}, {5:1.})
                compare_rules(turn.region(1), 1, 2, 2, 0.)
        return original(*args, **kw)
    monkeypatch.setattr(engine.engine, "_forward_step", observe)
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES, pause_id="partial",
            cancel_check=lambda: getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32,
            **OPTIONS))
    parked = engine._paused_turn
    assert parked.router_evidence is not None
    prefix_len = len(parked.cache.fed)
    assert parked.router_evidence[0] == prefix_len
    before = parked.router_evidence
    with pytest.raises(ValueError):
        list(engine.stream_chat(MESSAGES, resume_id="partial", pause_owner="other", **OPTIONS))
    assert parked.router_evidence == before
    response = list(engine.stream_chat(MESSAGES, resume_id="partial", **OPTIONS))[-1]
    assert response["metrics"]["execution_feedback"]["prior_prompt_tokens"] == prefix_len
    assert starts[1][1:] == (prefix_len, {}, {2:{5:1.}})
    assert parked.router_evidence is None
    assert engine._turn_feedback is None
    engine.reset_session(clear_ledger=False)
    list(engine.stream_chat(MESSAGES, **OPTIONS))
    assert starts[2][1:] == (0, {}, {})
