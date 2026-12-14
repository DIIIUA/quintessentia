"""Regression cases for the observed OOM being masked by allocator teardown."""
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli import host_memory_pool as memory


def fail(error):
    def action(*args, **kwargs):
        raise error
    return action


def test_cleanup_keeps_original_failure_and_attempts_remaining_resources():
    original = MemoryError('original registration OOM')
    released = []
    memory.cleanup_resources([
        ('allocator', fail(RuntimeError('empty_cache OOM'))),
        ('pool', lambda: released.append('pool')),
    ], primary=original)
    assert released == ['pool']
    assert original._resource_cleanup_failed
    assert any('empty_cache OOM' in note for note in original.__notes__)


def test_clean_shutdown_reports_its_first_error_after_attempting_all_resources():
    first = RuntimeError('allocator unavailable')
    called = []
    with pytest.raises(RuntimeError) as caught:
        memory.cleanup_resources([
            ('allocator', fail(first)),
            ('pool', lambda: called.append(True)),
            ('driver', fail(OSError('driver unavailable'))),
        ])
    assert caught.value is first and called == [True]
    assert any('driver unavailable' in note for note in first.__notes__)


def test_rejected_candidate_with_unsafe_cleanup_never_starts_another_candidate():
    original = MemoryError('probe ran out of host workspace')
    calls = []
    candidate = SimpleNamespace(capacity=8192, close=fail(RuntimeError('DMA fence failed')))
    def factory(*args, **kwargs):
        calls.append(args[0])
        return candidate
    with pytest.raises(MemoryError) as caught:
        memory.reserve_auto_pool({'requested_bytes': 8192}, pool_factory=factory,
                                 validate=lambda pool: fail(original)(), quantum_bytes=4096)
    assert caught.value is original and calls == [8192]
    assert caught.value._resource_cleanup_failed


@pytest.fixture
def startup_blocks(monkeypatch):
    from quintessentia_cli import gpu_memory
    sizes = []
    def allocate(n, *, dtype, device):
        assert dtype == torch.uint8 and str(device).startswith("cuda")
        sizes.append(n)
        return SimpleNamespace(zero_=lambda: None, numel=lambda: n)
    monkeypatch.setattr(gpu_memory, 'measure_gpu_memory', lambda device: {'free_bytes': 512*memory.MiB})
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (512*memory.MiB, memory.GiB))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(torch, 'empty', allocate)
    return sizes


def test_startup_reservation_teardown_does_not_mask_a_registration_oom(monkeypatch, startup_blocks):
    original = MemoryError('host register OOM')
    monkeypatch.setattr(torch.cuda, 'empty_cache', fail(RuntimeError('CUDA context lost')))
    with pytest.raises(MemoryError) as caught:
        with memory._cuda_startup_reservation('cuda') as reservation:
            assert sum(startup_blocks) == reservation['target_device_bytes'] > 0
            raise original
    assert caught.value is original
    assert any('CUDA context lost' in note for note in original.__notes__)


def test_selected_but_unpublished_pool_is_closed_if_startup_teardown_fails(monkeypatch, startup_blocks):
    original = RuntimeError('startup empty cache failed')
    closed, started = [], []
    pool = SimpleNamespace(close=lambda: closed.append(True))
    class Warmup:
        device = 'cuda'
        def sum(self): return self
        def item(self): return 0
    class Engine:
        @memory.with_host_pool
        def __init__(self, *, ram_pool='auto', device='auto'):
            started.append(True)
    sample = dict(total=16*memory.GiB, available=12*memory.GiB,
                  guest_total=12*memory.GiB, guest_available=10*memory.GiB,
                  source='wsl_guest_and_windows_physical_and_commit')
    monkeypatch.setattr(memory, '_ACTIVE', None)
    monkeypatch.setattr(memory, 'measure_pool_memory', lambda: sample)
    monkeypatch.setattr(memory, 'reserve_auto_pool', lambda *a, **k: (pool, {}))
    monkeypatch.setattr(torch, 'zeros', lambda *a, **k: Warmup())
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', fail(original))
    with pytest.raises(RuntimeError) as caught:
        Engine()
    assert caught.value is original
    assert sum(startup_blocks) > 0
    assert closed == [True] and not started
    assert memory.active_pool() is None


def test_pool_context_fence_preserves_the_original_generation_error(monkeypatch):
    original = ValueError('bad token input')
    monkeypatch.setattr(memory, '_ACTIVE', None)
    pool = SimpleNamespace(reclaim=fail(RuntimeError('fence unavailable')))
    with pytest.raises(ValueError) as caught:
        with memory.using_pool(pool):
            raise original
    assert caught.value is original
    assert memory.active_pool() is None


def test_failed_constructor_preserves_cause_when_engine_close_also_fails():
    original = ValueError('invalid checkpoint')
    class Engine:
        @memory.with_host_pool
        def __init__(self, *, ram_pool='off', device='cpu'):
            raise original
        def close(self):
            raise RuntimeError('cleanup error')
    with pytest.raises(ValueError) as caught:
        Engine()
    assert caught.value is original
    assert any('cleanup error' in note for note in original.__notes__)


def test_engine_context_does_not_replace_a_generation_error():
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    original = MemoryError('generation OOM')
    engine = SimpleNamespace(close=fail(RuntimeError('empty cache failed')))
    QuintessentiaUnifiedEngine.__exit__(engine, type(original), original, None)
    assert any('empty cache failed' in note for note in original.__notes__)


def test_optional_cpu_expert_cache_admission_failure_keeps_computation_alive(monkeypatch):
    from src import binary_halving_q1 as binary
    cache = binary.LazyMoEBinaryHalvingCache(
        lambda *args: None, num_layers=1, num_experts=2, device=torch.device('cpu'),
        store_cubes=3, root_bits=4, group_size=64, max_cache_bytes=4096, cache_on_gpu=False,
    )
    monkeypatch.setattr(binary, 'pooled_cpu', fail(memory.PoolExhausted('full fixed arena')))
    original = torch.tensor([1., 2.])
    try:
        cache._put_primary((0, 0), {'packed_lo': original}, {'packed_lo': original}, 16)
        assert not cache._lru and cache._cached_bytes == 0
        assert cache.host_admission_failures == 1
        assert original.tolist() == [1., 2.]
    finally:
        cache.close()


def test_mirror_anchor_is_invalidated_when_precision_policy_changes():
    from src.binary_halving_q1 import BinaryHalvingQ1Linear, halve_weight_to_q1_tree
    tensors, meta = halve_weight_to_q1_tree(torch.randn(8, 64), root_bits=4, group_size=64)
    layer = BinaryHalvingQ1Linear(64, 8, tensors, meta)
    layer.mirror_diff_tol = 0.0
    layer.seed_mirror_anchor(torch.randn(64), torch.randn(8))
    layer._validate_mirror_operator()
    assert layer._mirror_x_last is not None
    layer.mirror_diff_tol = 0.1
    layer._validate_mirror_operator()
    assert layer._mirror_x_last is None and layer.mirror_anchor_invalidations == 1


def test_exact_moe_does_not_enable_cross_operator_bf16_residual_anchors():
    from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
    for tolerance in (None, 0.0, 0.18):
        cache = LazyMoEBinaryHalvingCache(
            lambda *a: None, num_layers=2, num_experts=4, device=torch.device('cpu'),
            store_cubes=4, root_bits=8, group_size=64, max_cache_bytes=4096,
            imprint_puzzle=True, graphify_feedback='mirror_scales', expert_rest_tol=tolerance,
        )
        try:
            overlay = cache._imprint_overlay
            assert overlay.reuse_numerical_anchors == (tolerance == 0.18)
            assert overlay.mirror_diff_tol == (0.02 if tolerance == 0.18 else 0.0)
        finally:
            cache.close()


def test_public_overlay_defaults_do_not_opt_in_to_dropping_experts():
    import inspect
    from src.probability_imprint_puzzle import ImprintPuzzleMoEOverlay
    from src.mirror_scales_v4 import MirrorIsolatedMoEOverlayV4
    for overlay in (ImprintPuzzleMoEOverlay, MirrorIsolatedMoEOverlayV4):
        assert inspect.signature(overlay).parameters['rest_tol'].default == 0.0


def test_session_reset_discards_moe_and_trunk_anchors_but_keeps_weight_cache():
    from src.binary_halving_q1 import AirLLMLazyBinaryHalvingRunner
    weights = {(0, 0): object()}
    cache = SimpleNamespace(_mirror_anchors={(0, 0): object()}, _lru=weights)
    runner = AirLLMLazyBinaryHalvingRunner.__new__(AirLLMLazyBinaryHalvingRunner)
    runner._trunk_q1_modules = []
    runner._trunk_mirror_anchors = {(0, 'x'): object()}
    runner._trunk_anchor_operators = {(0, 'x'): object()}
    runner.moe_cache = cache
    runner.clear_mirror_anchors()
    assert not cache._mirror_anchors and not runner._trunk_mirror_anchors
    assert not runner._trunk_anchor_operators
    assert cache._lru is weights and len(weights) == 1


def test_recarved_trunk_does_not_inherit_an_unverified_operator_anchor():
    from src.binary_halving_q1 import AirLLMLazyBinaryHalvingRunner, BinaryHalvingQ1Linear, halve_weight_to_q1_tree
    tensors, meta = halve_weight_to_q1_tree(torch.randn(8, 64), root_bits=4, group_size=64)
    layer = BinaryHalvingQ1Linear(64, 8, tensors, meta)
    runner = AirLLMLazyBinaryHalvingRunner.__new__(AirLLMLazyBinaryHalvingRunner)
    runner.mirror_v4_trunk = True
    runner._trunk_mirror_anchors = {(0, 'proj'): (torch.randn(64), torch.randn(8))}
    runner._trunk_anchor_operators = {(0, 'proj'): ('different_operator',)}
    runner._restore_trunk_anchor_if_any(layer, 0, 'proj')
    assert layer._mirror_x_last is None and not runner._trunk_mirror_anchors


def test_actual_stream_entry_enables_inference_mode_in_the_request_thread():
    import threading
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    class Entered(Exception): pass
    with torch.inference_mode():
        tensor = torch.zeros(1)
    seen, errors = [], []
    def enter():
        tensor.add_(1)
        seen.append(torch.is_inference_mode_enabled())
        raise Entered()
    engine = SimpleNamespace(_effective_eos_token_ids=enter)
    def worker():
        assert not torch.is_inference_mode_enabled()
        try:
            next(QuintessentiaUnifiedEngine.stream_chat(engine, []))
        except Entered:
            pass
        except Exception as exc:
            errors.append(exc)
        assert not torch.is_inference_mode_enabled()
    thread = threading.Thread(target=worker)
    thread.start(); thread.join(timeout=5)
    assert not thread.is_alive() and not errors
    assert seen == [True] and tensor.tolist() == [1.0]


def test_expert_slot_map_created_in_inference_mode_is_writable_from_another_thread():
    import threading
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader
    with torch.inference_mode():
        table = torch.full((4,), -1, dtype=torch.int32)
    loader = SimpleNamespace(_l1_eids_tracked=False, _l1_eids_by_layer={}, _l1_slot_map_gpu={0:table})
    errors = []
    def worker():
        try: _GGUFExpertCacheAndLoader._set_l1_slot_gpu(loader, (0, 2), 7)
        except Exception as exc: errors.append(exc)
    thread = threading.Thread(target=worker)
    thread.start(); thread.join(timeout=5)
    assert not thread.is_alive() and not errors
    assert table.tolist() == [-1, -1, 7, -1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native/Q1 integration needs CUDA')
def test_exact_v4_keeps_source_experts_and_repeats_logits_with_warm_caches(tmp_path):
    from test_ideal_q1_and_modes import _make_tiny_olmoe
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    _make_tiny_olmoe(tmp_path, hidden_size=128, intermediate_size=128, num_layers=2, num_experts=8)
    with QuintessentiaUnifiedEngine(
        tmp_path, device='auto', weight_format='q1_cubes', q1_planes=4, cube_root_bits=8,
        ram_pool='off', speculation='off', enable_mtp=False, q1_graphify_feedback='mirror_scales',
        q1_imprint_puzzle=True, q1_expert_rest_tol=0.0, enable_token_ledger=False,
        max_context_tokens=128, prefill_chunk_tokens=8, verbose=False,
    ) as engine:
        runner = engine._q1_cubes_runner
        assert runner.expert_operator_contract == 'source_native_cache_invariant'
        assert runner.moe_cache is None
        rows = []
        for _ in range(3):
            engine.reset_session(clear_ledger=True)
            logits, cache = engine.engine._forward_step(
                torch.tensor([[3, 7, 11, 5]], device=engine.device), prefill=True,
                return_all_logits=True)
            rows.append(logits.detach().cpu().clone())
            del logits, cache
        assert all(torch.equal(rows[0], row) for row in rows[1:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='asynchronous H2D lifetime needs CUDA')
@pytest.mark.parametrize('staging_available', [True, False])
def test_promoted_l2_row_survives_immediate_host_slot_reuse(tmp_path, monkeypatch, staging_available):
    """A cold read reuses L2 while the preceding promotion is queued on GPU."""
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader
    monkeypatch.setenv('QUINTESSENTIA_DISABLE_O_DIRECT', '1')
    elements, experts = 256, 6
    data = b''.join(bytes([7 + 6 * eid]) * elements for eid in range(experts))
    path = tmp_path / 'expert-bytes.bin'
    path.write_bytes(data * 3)
    def decode(raw, kind, shape, dtype):
        return raw.to(dtype=dtype).reshape(shape)
    source = SimpleNamespace(_decode_u8_tensor=decode)
    meta = {name: dict(torch_shape=(experts,16,16), nbytes=experts*elements,
                       abs_offset=p*len(data), ggml_type=0, shard_path=str(path))
            for p,name in enumerate(('gate','up','down'))}
    loader = _GGUFExpertCacheAndLoader(
        path, {0:meta}, {}, {}, source=source, device='cuda', dtype=torch.bfloat16,
        budget_bytes=4*3*elements)
    try:
        loader._host_arena = torch.full((1,3*elements),7,dtype=torch.uint8,pin_memory=True)
        loader._host_slots = 1
        loader._host_lru[(0,0)] = 0
        loader._prefill_l1_targets[0] = {0}
        loader._prefill_l2_targets[0] = {1}
        # Warm file/worker setup so the test's delay covers admission, not imports.
        loader._fetch_grouped_u8(loader._layer_meta[0],[2])
        torch.cuda.synchronize()
        if not staging_available:
            from quintessentia_cli import model_source
            original_empty = model_source.pooled_empty
            def refuse_optional_staging(*args, **kwargs):
                if kwargs.get('pool_tag') == 'io_staging':
                    raise memory.PoolExhausted('no optional DMA batch capacity')
                return original_empty(*args, **kwargs)
            monkeypatch.setattr(model_source,'pooled_empty',refuse_optional_staging)
        torch.cuda._sleep(100_000_000)
        weights = loader.load_batch(0,[0,1],torch.device('cuda'),torch.bfloat16,False)
        torch.cuda.synchronize()
        assert loader._host_lru[(0,1)] == 0  # the old host slot really was reused
        for tensor in weights:
            assert torch.equal(tensor[0],torch.full_like(tensor[0],7))
            assert torch.equal(tensor[1],torch.full_like(tensor[1],13))
        assert getattr(loader,'host_staging_fallbacks',0) == int(not staging_available)
    finally:
        loader.close()


def test_failed_prefetch_dma_fence_never_returns_buffer_for_reuse():
    import threading
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader
    class BrokenEvent:
        def synchronize(self):
            raise RuntimeError('DMA completion could not be established')
    loader = _GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    loader._pf_slot_lock = threading.Lock()
    loader._pf_pool_bufs = [object()]
    loader._pf_free_slots = [(0,BrokenEvent())]
    with pytest.raises(RuntimeError,match='DMA completion'):
        loader._borrow_pf_slot(1)
    assert not loader._pf_free_slots
