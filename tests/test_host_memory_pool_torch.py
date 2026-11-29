"""Joint host-pool coverage: real tensor aliases, IO/ring/KV/cache and engine."""
import gc
import os
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli import host_memory_pool as memory


class TestOnlyLocker:
    name, cuda_registered = 'test_only_unpinned', False
    def lock(self, address, size):pass
    def unlock(self, address, size):pass
    def synchronize(self):pass
    def close(self):pass


@pytest.fixture
def pool():
    # Ownership tests are CPU-only; physical locking is tested separately on the
    # real Windows/WSL backend, not inferred from this injected locker.
    p=memory.HostMemoryPool(8*memory.MiB,locker=TestOnlyLocker())
    with memory.using_pool(p):yield p
    gc.collect();p.close()
    assert p.stats()['backing_released']


def inside(pool, tensor):
    assert pool.region.address <= tensor.data_ptr()
    assert tensor.data_ptr()+tensor.nbytes <= pool.region.address+pool.capacity


def test_torch_alias_keeps_lease_until_last_storage_owner(pool):
    a=memory.pooled_empty((64,32),dtype=torch.bfloat16)
    inside(pool,a)
    a.fill_(7)
    alias=a[8:16].reshape(-1)
    ptr=a.data_ptr()
    del a;gc.collect()
    assert pool.stats()['used_bytes']==4096
    assert torch.all(alias==7)
    del alias;gc.collect()
    assert pool.stats()['used_bytes']==0
    b=memory.pooled_empty((64,32),dtype=torch.bfloat16)
    assert b.data_ptr()==ptr


def test_io_ring_kv_and_optional_expert_cache_share_the_same_arena(pool):
    from quintessentia_cli.model_source import _ParallelSliceStagingPool, _GGUFExpertCacheAndLoader
    from quintessentia_cli import kv_offload
    from src.bounded_memory_manager import BoundedPinnedBufferPool
    import threading
    io=_ParallelSliceStagingPool(4096,device='cpu')
    inside(pool,io._slots[0])
    template={'weight':torch.arange(32,dtype=torch.float32).reshape(4,8)}
    ring=BoundedPinnedBufferPool(template,num_slots=3,dtype=torch.float32,device=torch.device('cpu'))
    for lane in range(3):
        views=ring.copy_into_slot(lane,template)
        inside(pool,views['weight'])
        assert torch.equal(views['weight'],template['weight'])
    layer_type=next(cls for cls in kv_offload._get_classes() if cls.__name__=='PinnedOffloadedDynamicLayer')
    layer=layer_type(target_device=torch.device('cpu'))
    k,v=layer._alloc_cpu_pair(1,2,256,4,torch.float32)
    inside(pool,k);inside(pool,v)
    loader=SimpleNamespace(_cache_lock=threading.RLock(),_closed=False,_host_arena=None,
        max_expert_bytes=4096,_host_slots=0,_total_experts=20,num_slots=0,
        device=torch.device('cpu'),_h2d_pin=None,_h2d_event=None,_host_free_slots=[])
    assert _GGUFExpertCacheAndLoader.configure_host_cache(loader,64*1024)==16
    inside(pool,loader._host_arena)
    assert {'io_staging','ring_staging','kv','moe_l2'} <= set(pool.stats()['allocations_by_tag_bytes'])
    io.close();ring.close()


def test_pool_capacity_is_used_instead_of_subtracting_os_free_twice(pool):
    from quintessentia_cli.unified_runtime import _streaming_ram_budget_bytes
    assert _streaming_ram_budget_bytes()==pool.available_bytes*35//100
    assert memory.arena_allowance(1024,128,lambda:0)==896
    assert memory.optional_cache_bytes(lambda:0)>0


def test_gpu_allocation_dispatch_is_unchanged(pool,monkeypatch):
    calls=[]
    marker=object()
    monkeypatch.setattr(torch,'empty',lambda *args,**kwargs:calls.append((args,kwargs)) or marker)
    assert memory.pooled_empty((4,5),device='cuda:0',dtype=torch.float32) is marker
    assert calls==[(((4,5),),dict(device='cuda:0',dtype=torch.float32))]


def test_cache_copy_and_park_preserve_values_and_independent_ownership(pool):
    from quintessentia_cli.unified_runtime import _detach_park_cpu
    raw=torch.arange(128,dtype=torch.float32)
    owned=memory.pooled_cpu(raw)
    inside(pool,owned)
    raw.zero_()
    assert torch.equal(owned,torch.arange(128,dtype=torch.float32))
    parked=_detach_park_cpu(owned,True)
    assert parked.data_ptr()==owned.data_ptr()
    clone=memory.pooled_tree({'weight':owned})['weight']
    assert clone.data_ptr()!=owned.data_ptr()
    assert torch.equal(clone,owned)


def test_cli_tui_ram_options_roundtrip_without_allocating(tmp_path):
    from quintessentia_cli.cli import build_parser
    from quintessentia_cli.tui import TuiConfig
    parser=build_parser()
    for value in ['auto','off','10GiB','512MiB','62.5%']:
        cfg=TuiConfig(ram_pool=value)
        path=tmp_path/'tui.json';cfg.save(path)
        loaded=TuiConfig.load(path)
        for action in ['chat','serve','bench','doctor']:
            args=parser.parse_args(loaded.build_argv(action))
            assert args.ram_pool==value
    assert memory.active_pool() is None


@pytest.mark.skipif(os.name!='nt',reason='Native Windows VirtualLock engine integration')
@pytest.mark.parametrize('fmt',['bf16','q4','q6'])
@torch.no_grad()
def test_native_windows_streamed_tiny_model_matches_full_reference_and_releases(tmp_path,monkeypatch,fmt):
    from test_cpu_independence import tiny_checkpoint,forbid_cuda,reference_weights
    import quintessentia_cli.unified_runtime as unified
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    reference=tiny_checkpoint(tmp_path)
    forbid_cuda(monkeypatch)
    monkeypatch.setattr(unified,'_streaming_ram_budget_bytes',lambda:48*1024)
    with QuintessentiaUnifiedEngine(tmp_path,device='cpu',weight_format=fmt,
          ram_pool='32MiB',verbose=False,max_context_tokens=128,prefill_chunk_tokens=4,
          enable_mtp=False,enable_token_ledger=False) as runtime:
        p=runtime._host_memory_pool
        reference_weights(reference,runtime)
        actual_cache=expected_cache=None
        for tokens in ([[3,7,4]],[[9]],[[11]],[[13]]):
            ids=torch.tensor(tokens)
            actual,actual_cache=runtime.engine._forward_step(ids,actual_cache)
            expected=reference(ids,past_key_values=expected_cache,use_cache=True,logits_to_keep=1)
            expected_cache=expected.past_key_values
            torch.testing.assert_close(actual,expected.logits[:,-1],rtol=0,atol=0)
        assert p.stats()['physically_locked_bytes']==32*memory.MiB
        assert p.stats()['allocations']>0
        assert p.stats()['reuse_count']>0
        for layer in actual_cache.layers:
            inside(p,layer.keys);inside(p,layer.values)
        del layer,actual_cache,expected_cache
    gc.collect()
    assert memory.active_pool() is None
    assert p.stats()['backing_released'],p.stats()


def test_constructor_failure_does_not_leave_active_or_locked_pool(monkeypatch):
    fake_memory=dict(total=16*memory.GiB,available=12*memory.GiB,commit_available=12*memory.GiB,
                     guest_total=16*memory.GiB,guest_available=12*memory.GiB)
    monkeypatch.setattr(memory,'measure_pool_memory',lambda:fake_memory)
    created=[]
    original=memory.HostMemoryPool
    def make(*args,**kwargs):
        kwargs['locker']=TestOnlyLocker()
        p=original(*args,**kwargs);created.append(p);return p
    monkeypatch.setattr(memory,'HostMemoryPool',make)
    class Broken:
        @memory.with_host_pool
        def __init__(self,ram_pool='off',device='cpu'):
            self.data=memory.pooled_empty((64,),dtype=torch.float32)
            raise ValueError('intentional failed load')
        def close(self):
            self.data=None
            memory.close_engine_pool(self)
    with pytest.raises(ValueError,match='intentional failed load'):
        Broken(ram_pool='64MiB')
    gc.collect()
    assert memory.active_pool() is None
    assert created[0].stats()['backing_released']


@pytest.mark.parametrize('successful_copies', [0, 1, 3])
def test_exhausted_optional_session_parking_discards_partial_state(monkeypatch, successful_copies):
    from quintessentia_cli import unified_runtime as runtime
    session = runtime.QuintessentiaKVPrefixSession()
    session.parked_mtp = {'keys': torch.ones(4), 'values': torch.ones(4)}
    copies = 0
    def copy(tensor, allow_pin):
        nonlocal copies
        if copies == successful_copies:
            raise memory.PoolExhausted('optional session is full')
        copies += 1
        return tensor.clone()
    monkeypatch.setattr(runtime, '_detach_park_cpu', copy)
    past = SimpleNamespace(layers=[SimpleNamespace(keys=torch.ones(1, 2, 1, 4),
                                                   values=torch.ones(1, 2, 1, 4)) for _ in range(2)])
    elapsed = session.record_turn_end(config=None, all_ids_full=[2, 3], past_key_values=past,
        last_fed_h_post=None, engine=SimpleNamespace(device='cpu'), mtp_head=None,
        captured={}, consumed_tokens=2)
    assert elapsed == 0.0 and session.tainted
    assert session.fed == [] and session.parked_backbone is None and session.parked_mtp is None
    assert 'optional session is full' in session.last_park_error


def test_host_pinning_keeps_commit_for_measured_gpu_work(monkeypatch):
    sample = dict(guest_available=12*memory.GiB, commit_available=9*memory.GiB)
    monkeypatch.setattr(memory, 'measure_pool_memory', lambda: sample.copy())
    plan = dict(capacity_ceiling_bytes=12*memory.GiB, vm_limited=True,
                guest_overhead_reserve_bytes=512*memory.MiB,
                gpu_commit_reserve_bytes=7*memory.GiB)
    admit = memory.live_admission(plan)
    assert admit(0, memory.GiB)
    assert not admit(0, 2*memory.GiB)
    # No fixed RAM percentage is enforced by the admission callback. More
    # actual system commit allows a correspondingly larger host reservation.
    sample['commit_available'] = 14*memory.GiB
    admit = memory.live_admission(plan)
    assert admit(0, 6*memory.GiB)
