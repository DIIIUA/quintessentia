"""Check which operations are allowed to change, including held-out predictions."""
from concurrent.futures import Future, ThreadPoolExecutor
import json
import time

import pytest
import torch

from src.execution_feedback import DeliveryClock, ExecutionFeedback, ProcessForecast, RegionForecast
from src.observation_field import ObservationField
from test_lan_server_cancel import _post, server
from test_prefill_expert_relay import make_cache


def test_process_forecast_is_held_out_and_can_return_to_rest():
    p = ProcessForecast("signal")
    assert p.observe(1) == 1 and p.last_error is None
    initial = p.field.latest
    assert p.observe(2) == 2  # a new trend has not proved itself yet
    assert p.observe(3) == 4  # future value unknown when the rule is changed
    assert p.rules.choice == "continue_change"
    assert p.last_error == 1
    assert dict(initial.Prediction) == {"signal": 1}
    assert p.observe(4) == 5 and p.last_error == 0
    for _ in range(40):
        p.observe(4)
    assert p.observe(4) == 4
    assert len(p.field.archive) == len(p.rules.losses) == 32
    with pytest.raises(ValueError):
        p.observe(float("nan"))


def test_sparse_seam_counts_disappeared_and_new_expert():
    field = ObservationField()
    field.observe({"e1": 1}, {}, Prediction={"e1": 0.4, "e2": 0.6}, sparse=True)
    step = field.observe({"e2": 0.7, "e3": 0.3}, {}, sparse=True)
    assert dict(step.prediction_error) == pytest.approx({"e1": -0.4, "e2": 0.1, "e3": 0.3})


@pytest.mark.parametrize("mode", ["off","shadow","active"])
def test_same_snapshot_different_processes_and_release(mode):
    def run(first):
        f = ExecutionFeedback(mode).prefill
        def choose(remaining, available):
            return f.advise(limit=256, remaining=remaining, available=available, reserve=200, sensor="host")
        assert choose(1024, first) == 256
        second = choose(768, 328)
        assert choose(768-second, 328) == 256
        return second, f.stats()
    assert run(328)[0] == 256
    actual, stats = run(584)
    assert actual == (128 if mode == "active" else 256)
    assert stats["proposed_limits"] == (0 if mode == "off" else 1)
    assert stats["applied_limits"] == int(mode == "active")
    assert stats["releases"] == int(mode != "off")


def test_chunk_normalizes_actual_tokens_and_never_overrides_guard():
    f = ExecutionFeedback("active").prefill
    def choose(remaining, available, sensor="cuda"):
        return f.advise(limit=40, remaining=remaining, available=available, reserve=100,
                        sensor=sensor, stride=4)
    assert choose(1024, 500) == 40
    assert choose(864, 180) == 10
    assert choose(824, 140) <= 40
    assert f.last["observed_tokens"] == 40
    assert choose(784, 105, "host") == 40
    assert choose(744, 99, "host") == 1


def test_request_time_and_mtp_bursts_are_separate(monkeypatch):
    # Simulate expensive client processing between iterator pulls.
    clock = DeliveryClock()
    clock.begin = 0
    instants = iter([0., .500, .900, .910, .990, 1.005, 1.1])
    monkeypatch.setattr(time, "perf_counter", lambda: next(instants))
    items = [{"kind": "tokens", "new_ids": x} for x in ([1], [2,3,4], [5])]
    assert list(clock.measure(iter(items))) == items
    m = clock.stats()
    assert m["tokens"] == 5 and m["groups"] == 3 and m["multi_token_groups"] == 1
    assert not m["per_token_intervals_observable"]
    assert m["first_group_ms"] == 500
    assert m["arrival"]["max_ms"] == 410 and m["service"]["max_ms"] == 15
    assert m["wall_decode_tok_s"] == pytest.approx(4/.505)
    assert m["service_forecast"]["steps"] == 2


def test_late_hit_changes_when_to_prepare_even_with_perfect_hit_rate():
    def exercise(ready):
        r = RegionForecast("active")
        issued, plans = r.propose([5,3], 2)
        r.issued(issued, plans, 1., early=False)
        r.feedback([3,5], [5,3], ready=ready, demand_time=1.05, wait_ms=0 if ready else 4.)
        return r
    late, early = exercise(False), exercise(True)
    assert late.totals["matched"] == early.totals["matched"] == 2
    assert late.early and not early.early
    assert late.totals["on_time"] == 0 and early.totals["on_time"] == 2


@pytest.mark.parametrize("mode", ["active","shadow"])
def test_demand_creates_new_order_after_comparison(mode):
    r = RegionForecast(mode)
    for _ in range(2):
        ids, alternatives = r.propose([1,2], 1)
        assert ids == (1,)
        r.issued(ids, alternatives, 1., early=False)
        r.feedback([2], ids, ready=True, demand_time=2., wait_ms=0)
    assert r.rules.changes == 1 and r.rules.last_change["paired_samples"] == 1
    assert r.propose([1,2], 1)[0] == ((2,) if mode == "active" else (1,))
    assert r.propose([1], 1)[0] == (1,)  # resident or otherwise ineligible


def test_trunk_feedback_respects_physical_caps():
    for mode in ("active","shadow","off"):
        turn = ExecutionFeedback(mode)
        turn.streamed(io_ms=6,compute_ms=4,wait_ms=2,was_ready=False)
        assert turn.constrain_window(5) == (2 if mode == "active" else 5)
        assert turn.constrain_window(0) == 0
        assert turn.constrain_window(1) == 1


def test_recover_after_waste_only_on_later_evidence_no_timer_or_fake_hits():
    policy = RegionForecast("active")
    ids, candidates = policy.propose([1,2], 1)
    policy.issued(ids, candidates, 1., early=False)
    policy.feedback([2], ids, ready=True, demand_time=2., wait_ms=0.)
    assert policy.probe_only
    for i in range(10):
        _, candidates = policy.propose([1,2], 1)
        policy.probe(candidates, 3. + i)
        policy.feedback([], (), ready=None, demand_time=3.5+i, wait_ms=0.)
        assert policy.probe_only
    _, candidates = policy.propose([1,2], 1)
    policy.probe(candidates, 14.)
    policy.feedback([1], (), ready=None, demand_time=15., wait_ms=0.)
    assert not policy.probe_only
    assert policy.totals["submitted"] == 1
    assert policy.totals["matched"] == policy.totals["delivered"] == 0
    assert policy.totals["probe_recoveries"] == 1


def test_raw_delivery_physical_feedback_and_no_wait_on_wrong_future(monkeypatch):
    cache = make_cache()
    ov = cache._imprint_overlay
    ov.relay = None
    ov._raw_injector_pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(ov, "_has_raw_injector", lambda: True)
    cache.raw_expert_bytes = lambda layer: 128
    cache.raw_u8_dequantizer = lambda li, data, ids, dtype: {i: data[i][:2] for i in ids}
    monkeypatch.setattr(ov.load_dispatcher, "can_admit_bytes", lambda size, **kw: size <= 128)
    class PendingDMA:
        def query(self):
            return False
    def read(layer, ids):
        return {i: (torch.ones(1),)*3 for i in ids}, PendingDMA(), 128 * len(ids)
    monkeypatch.setattr(ov, "_fetch_raw_u8_async", read)
    try:
        feedback = ExecutionFeedback("active")
        ov.set_execution_feedback(feedback)
        ov.post_prefill_warmup_scale.record_prefill_layer(1, {1:.9,2:.1}, {})
        ov._pump_raw_injector(0, lambda *_: False)
        future, chosen = ov._raw_inflight[1]
        assert chosen == (1,)
        future.result()
        assert list(ov._consume_raw_window_for_layer(1, [1])) == [1]
        assert feedback.region(1).early
        assert feedback.region(1).totals["not_ready"] == 1
        ov._pump_raw_injector(0, lambda *_: False, early=True)
        assert feedback.region(1).pending[-1] is True
        ov._raw_inflight[1][0].result()
        wrong = Future()
        ov._raw_inflight[1] = (wrong, (1,))
        assert ov._consume_raw_window_for_layer(1,[2]) == {}
        assert wrong.cancelled()
        assert not cache.routed_slots_executed
        ov.set_execution_feedback(None)
        assert not ov._raw_inflight and not ov._raw_window
    finally:
        cache.close()


def test_sse_payload_count_excludes_role_and_terminal(server):
    from test_compaction_stream import FragmentEngine, MAP, NEXT, URL, messages, events
    srv, eng = server(FragmentEngine())
    code, body = _post(srv.http_port, URL, {"messages": messages(MAP, NEXT+"one"), "stream": True})
    assert code == 200
    data = events(body)
    flushed = data[-1]["quintessentia_metrics"]["sse_delivery"]
    assert flushed["data_chunks"] == len(eng.pieces) + 2  # thinking and summary tail
    assert flushed["flush_intervals"]["count"] == flushed["data_chunks"] - 1


def test_real_tiny_model_generates_identically_across_modes(tmp_path, monkeypatch):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    tiny_checkpoint(tmp_path)
    monkeypatch.setenv("QUINTESSENTIA_LIVE_HUD","0")
    with QuintessentiaUnifiedEngine(tmp_path, weight_format="bf16", device="cpu", speculation="off",
                                    enable_token_ledger=False, max_context_tokens=1024,
                                    prefill_chunk_tokens=128, verbose=False) as u:
        generated, ids = [], []
        original = u._stream_token_ids
        def capture(*args, **kwargs):
            for event in original(*args, **kwargs):
                if event["kind"] == "tokens":
                    ids.extend(event["new_ids"])
                yield event
        monkeypatch.setattr(u, "_stream_token_ids", capture)
        for mode in ("off","shadow","active"):
            ids.clear()
            u.execution_feedback = mode
            u.reset_session(clear_ledger=False)
            events = list(u.stream_chat([{"role":"user","content":"ab "*95}], enable_thinking=False,
                                        max_new_tokens=10, use_session_cache=False, stop_on_eos=False))
            assert len(ids) == 10
            generated.append((tuple(ids), events[-1]["answer_text"]))
            m = events[-1]["metrics"]["execution_feedback"]
            assert m["mode"] == mode and m["decode"]["tokens"] == 10
            assert m["decode"]["arrival"]["count"] == 9
            assert m["decode"]["service"]["count"] == 9
            assert u._turn_feedback is None
            json.dumps(m, allow_nan=False)
        assert generated[0] == generated[1] == generated[2]
        # A simulated sensor, but a real prefill with changed batch sizes.
        import psutil
        from types import SimpleNamespace
        original_chunk = u._effective_prefill_chunk
        windows = []
        def chunk(remaining):
            sensor = SimpleNamespace(total=2048 << 20, available=(412 if not windows else 236) << 20)
            with monkeypatch.context() as test:
                test.setattr(psutil, "virtual_memory", lambda: sensor)
                size = original_chunk(remaining)
            windows.append(size)
            return size
        with monkeypatch.context() as pressure:
            pressure.setattr(u, "_effective_prefill_chunk", chunk)
            ids.clear()
            result = list(u.stream_chat([{"role":"user","content":"ab "*95}], enable_thinking=False,
                                        max_new_tokens=10, use_session_cache=False, stop_on_eos=False))
            assert windows[:3] == [128,32,128]
            assert result[-1]["metrics"]["execution_feedback"]["prefill"]["applied_limits"] == 1
            assert tuple(ids) == generated[0][0]
        stream = u.stream_chat([{"role":"user","content":"ab"}], max_new_tokens=4)
        next(stream)
        stream.close()
        assert u._turn_feedback is None


def test_prompt_evidence_reuses_only_proven_prefix_and_forgets_mtp_and_abort(monkeypatch):
    cache = make_cache()
    ov = cache._imprint_overlay
    monkeypatch.setattr(ov, "_has_raw_injector", lambda: True)
    try:
        first = ExecutionFeedback("active")
        ov.set_execution_feedback(first)
        ov._observe_prompt(0, {1: 2.}, {1: 1.})
        ov._observe_prompt(0, {3: 1.}, {3: 1.})
        first.decode.arrive(1)
        ov._observe_prompt(0, {6: 1.}, {6: 1.})
        frozen = first.prompt.snapshot([5, 6, 7])
        ov.set_execution_feedback(None)
        assert not ov.post_prefill_warmup_scale._prefill_hypotheses
        for seq, reused in (([5, 6, 8], 3), ([5, 6, 7], 2), ([5, 6, 7], 0)):
            turn = ExecutionFeedback("active")
            turn.prompt.restore(frozen, seq, reused)
            assert not turn.prompt.body
        turn.prompt.restore(frozen, [5, 6, 7, 8], 3)
        ov.set_execution_feedback(turn)
        assert turn.prompt.body[0] == {1: 2., 3: 1.}
        assert turn.prompt.tail[0] == {3: 1.}
        ov._observe_prompt(0, {1: 4.}, {1: 1.})
        assert turn.prompt.body[0][1] == 6.
        assert first.prompt.body[0][1] == 2.
        assert turn.stats()["prior_prompt_tokens"] == 3
        ov.set_execution_feedback(None)
        assert not ov.post_prefill_warmup_scale._prefill_hypotheses
    finally:
        cache.close()


def test_real_moe_layer_uses_every_selected_expert_when_forecast_wrong_or_late(monkeypatch):
    gen = torch.Generator().manual_seed(2971)
    x = torch.randn(1, 64, generator=gen).bfloat16()
    weights = {e: (torch.randn(128, 64, generator=gen).bfloat16() * .05,
                   torch.randn(64, 64, generator=gen).bfloat16() * .05) for e in range(8)}
    class Late:
        def query(self):
            return False
    def run(forecast):
        cache = make_cache()
        ov = cache._imprint_overlay
        cache.expert_reader = lambda layer, eid: weights[eid]
        ov.relay = None
        turn = ExecutionFeedback("active" if forecast else "off")
        ov.set_execution_feedback(turn)
        turn.decode.arrive(1)
        try:
            if forecast:
                ov._raw_injector_pool = ThreadPoolExecutor(max_workers=1)
                monkeypatch.setattr(ov, "_has_raw_injector", lambda: True)
                monkeypatch.setattr(ov.load_dispatcher, "can_admit_bytes", lambda *a, **kw: True)
                cache.raw_u8_dequantizer = lambda li, data, ids, dtype: {e:data[e][:2] for e in ids}
                def prepare(layer, ids):
                    return {e: (*weights[e], x) for e in ids}, Late(), 24576 * len(ids)
                monkeypatch.setattr(ov, "_fetch_raw_u8_async", prepare)
                ov.post_prefill_warmup_scale.record_prefill_layer(1, {e:1. for e in forecast}, {})
                ov._pump_raw_injector(0, lambda *_: False)
                ov._raw_inflight[1][0].result()
            y = ov.forward_layer(1, x, torch.tensor([[5, 3]]), torch.tensor([[.7, .3]]),
                                 torch.nn.functional.silu)
            assert cache.routed_slots_executed == cache.routed_slots_total == 2
            if forecast:
                assert turn.region(1).totals["delivered"] == len(set(forecast) & {5,3})
                assert turn.region(1).totals["submitted_bytes"] == 24576 * len(forecast)
                assert turn.region(1).totals["on_time"] == 0
            return y
        finally:
            cache.close()
    baseline = run(())
    assert torch.count_nonzero(baseline)
    for offered in ((1,2), (3,1), (3,5)):
        assert torch.equal(baseline, run(offered))


def test_pressure_stops_only_lookahead_and_keeps_full_plane_count():
    from types import SimpleNamespace as NS
    from src.binary_halving_q1 import AirLLMLazyBinaryHalvingRunner
    runner = NS(_v4_m1=NS(evaluate_load=lambda **kw: NS(target_budget_bytes=0, dispatch_mode="SHED_PROTECT")),
                _v4_m2=NS(reap_exhaled=lambda: None, live_bytes=0, max_pool_bytes=1024),
                _v4_pool=object(), resident_layers=0, num_layers=32,
                _v4_est_layer_bytes=128, _v4_slab_pool=None, _v4_plane_shed=99)
    AirLLMLazyBinaryHalvingRunner._v4_schedule_ahead(runner, 0)
    assert runner._v4_window_depth == runner._v4_plane_shed == 0


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_real_host_queue_read_ahead_reacts_to_early_late_failed_and_expired(mode, monkeypatch):
    from collections import OrderedDict
    import threading
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader
    monkeypatch.delenv("QUINTESSENTIA_DISABLE_PREFETCH", raising=False)
    loader = _GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    loader._closed = False
    loader._prefetch_lock = threading.Lock()
    loader._cache_lock = threading.RLock()
    loader._layer_meta = {i: {"num_experts": 8} for i in range(4)}
    loader._prefetch_ready = OrderedDict()
    loader._prefetch_futures = {}
    loader.prefetch_submitted = loader.prefetch_ready_at_demand = loader.prefetch_late_at_demand = 0
    loader._expert_is_resident = lambda _: False
    loader._read_single_expert_cpu_u8 = lambda layer, eid: bytes([layer, eid])
    feedback = ExecutionFeedback(mode).host
    with ThreadPoolExecutor(max_workers=1) as pool:
        loader._prefetch_pool = pool
        loader.bind_prefetch_feedback(feedback)
        # Wrap around 3 -> 0. Layer 1 is three steps ahead of 2.
        regions = {3: [], 0: [], 1: [4]}
        assert loader.prefetch_expert_regions(regions, current_layer=2) == 1
        loader._prefetch_futures[(1,4)].result(timeout=5)
        loader.prefetch_expert_regions({0: [], 1: [], 2: []}, current_layer=3)
        loader.prefetch_expert_regions({1: [], 2: [], 3: []}, current_layer=0)
        assert loader._pop_prefetched_cpu((1,4)) == bytes([1,4])
        assert feedback.lead[1] == 2
        assert loader.prefetch_expert_regions(regions, current_layer=2) == int(mode == "shadow")
        if mode == "active":
            assert loader.prefetch_expert_regions({0: [], 1: [4], 2: []}, current_layer=3) == 1
        loader._prefetch_futures[(1,4)].result(timeout=5)
        class Late:
            def done(self): return False
            def result(self, timeout): return bytes([1,4])
        loader._prefetch_futures[(1,4)] = Late()
        assert loader._pop_prefetched_cpu((1,4)) == bytes([1,4])
        assert feedback.lead[1] == 3
        loader._read_single_expert_cpu_u8 = lambda *_: None
        assert loader.prefetch_expert_regions({1:[5,6]},current_layer=0) == 2
        assert loader._pop_prefetched_cpu((1,5)) is None
        loader.bind_prefetch_feedback(None)
        assert not loader._prefetch_futures and not feedback.pending
        assert [feedback.totals[k] for k in ("ready","late","failed","expired")] == [1,1,1,1]


def test_q8_file_host_queue_preserves_source_bytes_and_bf16_scale_contract(tmp_path, monkeypatch):
    """Check actual positioned reads independently of the engine's unpacker."""
    import numpy as np
    from test_model_source import _write_tiny_qwen35moe_gguf
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader, open_model_source
    monkeypatch.delenv("QUINTESSENTIA_DISABLE_PREFETCH", raising=False)
    gguf = tmp_path / "tiny.gguf"
    _write_tiny_qwen35moe_gguf(gguf)
    source = open_model_source(tmp_path)
    loader = _GGUFExpertCacheAndLoader(source.gguf_path, source._routed_experts, source._per_expert_gguf,
              source._routed_expert_biases, source=source, device=torch.device("cpu"),
              dtype=torch.bfloat16, budget_bytes=0)
    try:
        policy = ExecutionFeedback("active").host
        loader.bind_prefetch_feedback(policy)
        direct, byte_count = loader.fetch_raw_u8(1, [3,2])
        assert loader.prefetch_expert_regions({1:[1,2]}, current_layer=0) == 2
        # Same demand, with expert 2 from the queue and 3 from the fallback.
        mixed, size = loader.fetch_raw_u8(1, [3,2])
        assert size == byte_count == 2 * loader.raw_expert_bytes(1)
        assert policy.totals["ready"] + policy.totals["late"] == 1
        decoded = loader.dequant_raw_u8(1, mixed, [3,2], torch.bfloat16)
        with gguf.open("rb") as file:
            for e in (3,2):
                gu, down = decoded[e]
                matrices = (*gu.chunk(2, dim=0), down)
                for i, name in enumerate(("gate","up","down")):
                    entry = source._routed_experts[1][name]
                    assert entry["ggml_type"] == 8
                    n, rows, cols = entry["torch_shape"]
                    length = entry["nbytes"] // n
                    file.seek(entry["abs_offset"] + e * length)
                    payload = file.read(length)
                    assert direct[e][i].numpy().tobytes() == mixed[e][i].numpy().tobytes() == payload
                    blocks = np.frombuffer(payload, dtype=np.uint8).reshape(-1,34)
                    # The Transformers-compatible BF16 path rounds the scale
                    # before multiplying. FP32-scale math is a different oracle.
                    d = torch.from_numpy(blocks[:,:2].copy().view("<f2")).bfloat16().float()
                    codes = torch.from_numpy(blocks[:,2:].copy().view("i1")).float()
                    assert torch.equal(matrices[i], (d * codes).reshape(rows,cols).bfloat16())
        loader.bind_prefetch_feedback(None)
        assert policy.totals["expired"] == 1
        assert not loader._prefetch_futures and not loader._prefetch_ready
    finally:
        loader.close()
        source.close()
