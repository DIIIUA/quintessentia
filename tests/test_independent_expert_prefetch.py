"""Queued raw reads remain usable when Q1/ABC owns the expert VRAM cache."""
import gc
import threading
from types import SimpleNamespace

import torch
import pytest

from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader


def test_prefill_map_queues_host_bytes_without_waiting_for_actual_router(monkeypatch):
    from collections import OrderedDict
    monkeypatch.delenv('QUINTESSENTIA_DISABLE_PREFETCH', raising=False)
    source = _GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    source._closed = False
    source._cache_lock = threading.RLock()
    source._prefetch_lock = threading.RLock()
    source._layer_meta = {l: {'num_experts': 8} for l in range(4)}
    source._prefetch_pool = None
    source._prefetch_ready = OrderedDict()
    source._prefetch_futures = {}
    source.prefetch_submitted = 0
    source._expert_is_resident = lambda key: key == (1, 2)
    reads = []
    def read(layer, expert):
        reads.append((layer, expert))
        return bytes([layer, expert])
    source._read_single_expert_cpu_u8 = read
    try:
        assert source.prefetch_expert_regions({1: [2, 3, 3, 99], 2: [4], 3: [5]}, current_layer=0) == 3
        assert set(source._prefetch_futures) == {(1, 3), (2, 4), (3, 5)}
        for key, future in source._prefetch_futures.items():
            assert future.result() == bytes(key)
        assert source.prefetch_expert_regions({1: [3], 2: [4], 3: [5]}, current_layer=0) == 0
        monkeypatch.setenv('QUINTESSENTIA_DISABLE_PREFETCH', '1')
        assert source.prefetch_expert_regions({0: [7]}, current_layer=0) == 0
        assert source.prefetch_submitted == 3
    finally:
        if source._prefetch_pool is not None:
            source._prefetch_pool.shutdown(wait=True)


def test_external_cache_is_weak_and_excludes_already_resident_experts():
    class Cache:pass
    cache=Cache();cache._lru={(2,3):object()};cache._host_lru={(4,5):object()}
    source=_GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    source.device=torch.device('cuda');source.arena=None
    source._lru={};source._host_lru={}
    source.bind_external_expert_cache(cache)
    assert source._has_external_expert_cache()
    assert source._expert_is_resident((2,3))
    assert source._expert_is_resident((4,5))
    assert not source._expert_is_resident((1,7))
    del cache;gc.collect()
    assert not source._has_external_expert_cache()


@pytest.mark.parametrize('legacy_targets',[{}, {0:{7}}])
def test_queued_bytes_are_consumed_without_a_native_expert_arena(monkeypatch,legacy_targets):
    source=_GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    source.device=torch.device('cpu');source.arena=source._host_arena=None
    source._lru={};source._host_lru={};source._cache_lock=threading.RLock()
    source._layer_meta={0:dict(bg=4,bu=4,bd=4,tot=12)}
    source._prefill_l1_targets=legacy_targets;source._prefill_l2_targets={};source.num_slots=0
    source.hits=source.host_hits=source.misses=source.prefetch_hits=0
    # Exercise the raw-byte adoption logic on CPU tensors. The real external
    # residency gate is GPU-only and is checked independently above.
    monkeypatch.setattr(source,'_has_external_expert_cache',lambda:True)
    pops=[];reads=[]
    def prefetched(key):
        pops.append(key)
        return torch.arange(12,dtype=torch.uint8) if key==(0,3) else None
    source._pop_prefetched_cpu=prefetched
    def fetch(meta,ids,on_cpu_ready=None):
        reads.extend(ids)
        return (torch.full((len(ids),4),71,dtype=torch.uint8),
                torch.full((len(ids),4),72,dtype=torch.uint8),
                torch.full((len(ids),4),73,dtype=torch.uint8))
    source._fetch_grouped_u8=fetch
    source._dequant_packed=lambda packed,meta,dtype:packed
    actual=source.load_batch(0,[7,3],torch.device('cpu'),torch.bfloat16,False)
    assert pops==[(0,7),(0,3)]
    assert reads==[7]  # expert 3 must not be read from disk a second time
    assert source.prefetch_hits==1
    assert torch.equal(actual[0],torch.tensor([71]*4+[72]*4+[73]*4,dtype=torch.uint8))
    assert torch.equal(actual[1],torch.arange(12,dtype=torch.uint8))


def test_direct_v4_raw_injection_also_consumes_the_independent_queue():
    source=_GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    source.device=torch.device('cpu');source.prefetch_hits=0
    source._layer_meta={0:dict(bg=4,bu=4,bd=4,tot=12)}
    source._pop_prefetched_cpu=lambda key:torch.arange(12,dtype=torch.uint8)
    def no_disk(*args,**kwargs):raise AssertionError('Prepared bytes were bypassed')
    source._fetch_grouped_u8=no_disk
    raw,nbytes=source.fetch_raw_u8(0,[3])
    assert nbytes==12 and source.prefetch_hits==1
    assert torch.equal(torch.cat(raw[3]),torch.arange(12,dtype=torch.uint8))


def test_timed_out_read_keeps_its_slot_reclamation_callback():
    from collections import OrderedDict
    source=_GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    source._prefetch_lock=threading.Lock();source._prefetch_ready=OrderedDict()
    class Pending:
        def done(self):return False
        def result(self,timeout):raise TimeoutError('slow disk')
    pending=Pending();source._prefetch_futures={(0,7):pending}
    recycled=[];source._recycle_future_slot=lambda future:recycled.append(future)
    assert source._pop_prefetched_cpu((0,7)) is None
    assert recycled==[pending]


def test_direct_io_scratch_exhaustion_uses_existing_staging_buffer(monkeypatch, tmp_path):
    import quintessentia_cli.model_source as source_module
    from quintessentia_cli.host_memory_pool import PoolExhausted
    payload = bytes(range(256))*32
    path = tmp_path/'source.bin'; path.write_bytes(payload)
    reader = source_module._ParallelSliceStagingPool(len(payload), torch.device('cpu'))
    monkeypatch.setattr(reader, '_probe_direct_path', lambda *a: True)
    monkeypatch.setattr(source_module, '_get_libc_pread', lambda: object())
    def no_workspace(*args):
        raise PoolExhausted('no aligned scratch')
    monkeypatch.setattr(reader, '_borrow_direct', no_workspace)
    actual = bytearray(len(payload))
    try:
        reader._read_one((str(path), 0, 0, len(payload)), memoryview(actual))
        assert bytes(actual) == payload
    finally:
        reader.close()
