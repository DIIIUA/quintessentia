"""Regression coverage for staging allocation lifetime under memory pressure.

CPU tensors and injected CUDA OOM exceptions exercise the allocation transaction
without exhausting the user's GPU or depending on a model fixture.
"""
import weakref

import pytest
import torch

from quintessentia_cli import kv_offload


@pytest.mark.parametrize('available,commit',[(64*2**20,8*2**30),(8*2**30,64*2**20),(0,0)])
def test_kv_pinning_respects_windows_physical_commit_and_unknown_measurement(monkeypatch,available,commit):
    import quintessentia_cli.cache_budget as budget
    monkeypatch.setattr(budget,'read_host_cache_memory',
                        lambda:budget.HostCacheMemory(16*2**30,available,commit,'scenario'))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(kv_offload,'empty_host_pinned_cache',lambda:None)
    original=torch.empty
    flags=[]
    def allocate(shape,**kwargs):
        if 'pin_memory' in kwargs:
            flags.append(kwargs.pop('pin_memory'))
        return original(shape,**kwargs)
    monkeypatch.setattr(torch,'empty',allocate)
    layer_type=next(cls for cls in kv_offload._get_classes() if cls.__name__=='PinnedOffloadedDynamicLayer')
    layer=layer_type(target_device=torch.device('cpu'))
    k,v=layer._alloc_cpu_pair(1,2,256,4,torch.float32)
    assert flags==[False,False]
    assert k.shape==v.shape==(1,256,2,4)


@pytest.mark.parametrize("failed_allocation", [1, 2])
def test_staging_oom_releases_partial_pair_before_exact_retry(monkeypatch, failed_allocation):
    pool = kv_offload._SharedGPUStagingPool(num_slots=2, initial_capacity=4096)
    original_empty = torch.empty
    allocations = []
    calls = []

    def allocate(shape, **kwargs):
        calls.append(shape)
        if len(calls) == failed_allocation:
            raise torch.cuda.OutOfMemoryError("injected preferred-capacity OOM")
        if len(calls) == failed_allocation + 1:
            assert all(ref() is None for ref in allocations), "partial preferred allocation still live during retry"
        tensor = original_empty(shape, **kwargs)
        allocations.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(torch, "empty", allocate)
    slot, k, v = pool.acquire_next(1, 2, 7, 4, torch.float32, torch.device("cpu"), dv=3)

    assert k.shape == (1, 7, 2, 4)
    assert v.shape == (1, 7, 2, 3)
    assert pool._slots[slot] == (k, v, 7)
    assert calls[-2:] == [(1, 7, 2, 4), (1, 7, 2, 3)]


def test_staging_retry_oom_does_not_retain_partial_pair_in_traceback(monkeypatch):
    pool = kv_offload._SharedGPUStagingPool(num_slots=1, initial_capacity=4096)
    original_empty = torch.empty
    allocations = []
    calls = 0

    def allocate(shape, **kwargs):
        nonlocal calls
        calls += 1
        if calls in (2, 4):
            raise torch.cuda.OutOfMemoryError("injected V allocation OOM")
        tensor = original_empty(shape, **kwargs)
        allocations.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(torch.cuda.OutOfMemoryError) as failure:
        pool.acquire_next(1, 2, 7, 4, torch.float32, torch.device("cpu"))

    # Keep the exception/traceback alive: a caller may log it before retrying.
    assert failure.value.__traceback__ is not None
    assert all(ref() is None for ref in allocations)
    assert pool._slots == [(None, None, 0)]

    monkeypatch.setattr(torch, "empty", original_empty)
    _, k, v = pool.acquire_next(1, 2, 7, 4, torch.float32, torch.device("cpu"))
    assert k.shape == v.shape == (1, 4096, 2, 4)


def test_staging_pool_reuses_successful_pairs_and_preserves_mla_dims():
    pool = kv_offload._SharedGPUStagingPool(num_slots=2, initial_capacity=256)
    device = torch.device("cpu")
    slot0, k0, v0 = pool.acquire_next(1, 2, 7, 4, torch.float32, device, dv=3)
    slot1, _, _ = pool.acquire_next(1, 2, 8, 4, torch.float32, device, dv=3)
    slot2, k2, v2 = pool.acquire_next(1, 2, 9, 4, torch.float32, device, dv=3)
    assert slot0 == slot2 and slot0 != slot1
    assert k2 is k0 and v2 is v0
    assert k2.shape == (1, 256, 2, 4)
    assert v2.shape == (1, 256, 2, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocator")
def test_cuda_staging_releases_partial_pair_before_empty_cache(monkeypatch):
    """Use real CUDA buffers but inject OOM instead of exhausting physical VRAM."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    pool = kv_offload._SharedGPUStagingPool(num_slots=1, initial_capacity=4096)
    original_empty = torch.empty
    original_empty_cache = torch.cuda.empty_cache
    allocations = []
    calls = 0
    cache_checks = []

    def allocate(shape, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise torch.cuda.OutOfMemoryError("injected CUDA V allocation OOM")
        tensor = original_empty(shape, **kwargs)
        allocations.append(weakref.ref(tensor))
        return tensor

    def empty_cache():
        assert allocations[0]() is None
        assert torch.cuda.memory_allocated() <= before
        cache_checks.append(True)
        original_empty_cache()

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    _, k, v = pool.acquire_next(1, 2, 7, 4, torch.float32, torch.device("cuda:0"), dv=3)
    assert k.is_cuda and v.is_cuda
    assert k.shape == (1, 7, 2, 4)
    assert v.shape == (1, 7, 2, 3)
    assert cache_checks == [True]
