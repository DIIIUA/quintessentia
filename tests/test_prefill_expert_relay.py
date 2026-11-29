"""Prefill forecasts prepare B before router demand; misses never select experts."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
from quintessentia_cli.host_memory_pool import PoolExhausted


def make_cache(**kwargs):
    return LazyMoEBinaryHalvingCache(
        lambda l, e: (torch.zeros(128, 64), torch.zeros(64, 64)),
        num_layers=3, num_experts=8, device=torch.device('cpu'),
        store_cubes=5, root_bits=8, group_size=64, imprint_puzzle=True,
        graphify_feedback='v4', enable_expert_relay=True, **kwargs)


def test_prefill_baton_prepares_next_layer_while_current_payload_is_active(monkeypatch):
    cache = make_cache()
    ov = cache._imprint_overlay
    requests, payloads = [], {}
    ov._raw_injector_pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(ov, '_has_raw_injector', lambda: True)
    def fetch(layer, eids):
        requests.append((layer, tuple(eids)))
        raw = {e: (torch.tensor([layer]),) * 3 for e in eids}
        payloads[layer] = raw
        with ov._relay_lock:
            ov.relay.publish_prepared(raw, gpu_bytes=0)
        return raw, None, 0
    monkeypatch.setattr(ov, '_fetch_raw_u8_async', fetch)
    try:
        for layer in range(3):
            ov.post_prefill_warmup_scale.record_prefill_layer(layer, {2: 0.8, 5: 0.2}, {2: 1.0})
        original = dict(ov.post_prefill_warmup_scale._prefill_hypotheses)
        ov._pump_raw_injector(2, lambda l, e: False)
        ov._raw_inflight[0][0].result()
        assert requests == [(0, (2, 5))]  # No actual-router call was made.
        for layer in range(3):
            ov._begin_relay_layer(layer)
            assert ov.relay.active_payload() is payloads[layer]
            assert ov.relay.area_used_bytes[ov.relay.standby_area] == 0
            ov._pump_raw_injector(layer, lambda l, e: False)
            next_layer = (layer + 1) % 3
            ov._raw_inflight[next_layer][0].result()
            assert requests[-1][0] == next_layer
            assert ov.relay.active_payload() is payloads[layer]
        assert ov.relay.transitions == {'A->B': 3, 'B->C': 3, 'C->A': 3, 'B->A': 0}
        # A prediction miss adds observations without changing original hypotheses.
        ov.post_prefill_warmup_scale.observe_and_plan_next(0, [7], [1.0], lambda l, e: False)
        assert ov.post_prefill_warmup_scale._prefill_hypotheses == original
    finally:
        cache.close()


def test_failed_warmup_does_not_fail_handoff_or_replace_router(monkeypatch):
    cache = make_cache()
    ov = cache._imprint_overlay
    ov._raw_injector_pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(ov, '_has_raw_injector', lambda: True)
    def fail():
        raise OSError('read failed')
    ov._raw_inflight[0] = (ov._raw_injector_pool.submit(fail), (2,))
    try:
        ov._begin_relay_layer(0)
        assert ov.relay.active_payload() is None
        assert ov.relay_preparation_failures == 1
        assert 'read failed' in ov.relay_last_error
        assert ov.cache.routed_slots_executed == 0
    finally:
        cache.close()


def test_optional_host_cache_exhaustion_declines_admission(monkeypatch):
    import src.binary_halving_q1 as module
    cache = make_cache(host_cache_bytes=4096)
    def exhausted(*args, **kwargs):
        raise PoolExhausted('test full pool')
    monkeypatch.setattr(module, 'pooled_cpu', exhausted)
    original = torch.ones(4)
    try:
        cache._put_host((0, 0), {'x': original}, {'x': original}, 32)
        assert cache.host_admission_failures == 1
        assert cache._host_cached_bytes == 0 and not cache._host_lru
        assert torch.equal(original, torch.ones(4))
    finally:
        cache.close()


@pytest.mark.parametrize('mode', ['v4', 'pure_mirror', 'spiral_sphere'])
def test_no_feedback_mode_silently_enables_expert_skipping(mode):
    cache = LazyMoEBinaryHalvingCache(
        lambda l, e: (torch.zeros(128, 64), torch.zeros(64, 64)),
        num_layers=3, num_experts=8, device=torch.device('cpu'),
        store_cubes=5, root_bits=8, group_size=64, imprint_puzzle=True,
        graphify_feedback=mode)
    try:
        assert cache._imprint_overlay.rest_tol == 0.0
    finally:
        cache.close()


def test_accelerator_timing_cannot_admit_finite_but_unequal_state():
    from src.mirror_scales_v4 import MirrorAcceleratorRouter
    router = MirrorAcceleratorRouter()
    result, backend = router.select_and_run('shape', 'reference', lambda: (1.0, 2.0),
        'candidate', lambda: (1.0, 3.0), validate_fn=lambda value: True,
        equivalence_fn=lambda reference, candidate: reference == candidate)
    assert backend == 'reference' and result == (1.0, 2.0)
    assert router.stats()['scars']['shape'] == 'candidate:numerical_mismatch'


def test_prefill_expired_hot_entries_are_reloaded_instead_of_skipped(monkeypatch):
    import torch.nn.functional as F
    generator = torch.Generator().manual_seed(541)
    weights = {e: (torch.randn(128, 64, generator=generator).to(torch.bfloat16)*0.05,
                   torch.randn(64, 64, generator=generator).to(torch.bfloat16)*0.05) for e in range(2)}
    cache = LazyMoEBinaryHalvingCache(lambda l, e: weights[e], num_layers=1, num_experts=2,
        device=torch.device('cpu'), imprint_puzzle=True, graphify_feedback='v4')
    ov = cache._imprint_overlay
    monkeypatch.setattr(ov, '_in_l3', lambda l, e: True)
    monkeypatch.setattr(ov, '_get_hot_or_host', lambda *args: None)
    x = torch.randn(4, 64, generator=generator).to(torch.bfloat16)
    ids = torch.tensor([[0, 1]]*4)
    router = torch.tensor([[0.7, 0.3]]*4)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(2):
        gate, up = F.linear(x, weights[expert][0]).chunk(2, dim=-1)
        expected += F.linear(F.silu(gate)*up, weights[expert][1]).float()*router[:, expert, None]
    try:
        got = cache.forward_layer_moe(0, x, ids, router, F.silu)
        torch.testing.assert_close(got, expected.to(x.dtype), rtol=0, atol=0)
        assert cache.routed_slots_total == cache.routed_slots_executed == 8
        assert cache.cold_experts_rested == 0
    finally:
        cache.close()


@pytest.mark.parametrize('prepaid_pool', [False, True])
def test_commit_relief_does_not_buy_new_unpooled_host_storage(monkeypatch, prepaid_pool):
    from quintessentia_cli import host_memory_pool as memory
    cache = make_cache(host_cache_bytes=4096)
    ov = cache._imprint_overlay
    retained = []
    cache._lru[(0, 1)] = ({'x': torch.ones(2)}, {'x': torch.ones(2)}, 128)
    cache._cached_bytes = 128
    cache.max_cache_bytes = 0
    ov.last_host_commit_bytes = 0
    monkeypatch.setattr(memory, 'active_pool', lambda: object() if prepaid_pool else None)
    monkeypatch.setattr(cache, '_put_host', lambda *args: retained.append(args[0]))
    try:
        ov._make_room_physical(0, 1, set())
        assert cache._cached_bytes == 0 and not cache._lru
        assert retained == ([(0, 1)] if prepaid_pool else [])
        assert ov.commit_host_admissions_declined == int(not prepaid_pool)
        assert cache.routed_slots_total == cache.routed_slots_executed == 0
    finally:
        cache.close()
