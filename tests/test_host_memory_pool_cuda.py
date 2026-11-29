"""Live CUDA tests on tiny data; never load/download a user's model."""
import gc
from dataclasses import replace

import pytest
import torch

from quintessentia_cli import host_memory_pool as memory

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA PyTorch required')


@torch.no_grad()
def test_auto_grant_validates_transfers_and_reuses_the_same_locked_pages():
    plan=memory.plan_pool('32MiB',memory.measure_pool_memory())
    plan['exact_size_required']=False
    initial=torch.cuda.memory_allocated()
    pool=None
    try:
        with memory._cuda_startup_reservation('cuda',bytes_limit=32*memory.MiB) as backing:
            assert backing['device_bytes_held']==32*memory.MiB
            assert torch.cuda.memory_allocated()>=initial+32*memory.MiB
            pool,search=memory.reserve_auto_pool(
                plan,cuda=True,validate=lambda p:memory._probe_cuda_workspace(p,'cuda'))
            before_release=torch.cuda.memory_allocated()
        # BLAS may have initialized its own persistent workspace during the
        # probe. Only our reservation must disappear; do not mislabel BLAS as a leak.
        assert before_release-torch.cuda.memory_allocated()==32*memory.MiB
        assert pool.capacity==32*memory.MiB
        assert search['selected_bytes']==pool.capacity
        assert search['attempts'][-1]['validation']['scalar_readback']
        assert pool.stats()['free_bytes']==pool.capacity
        assert pool.stats()['pending_dma_bytes']==0
    finally:
        if pool is not None:pool.close()
    assert pool.stats()['backing_released']


@torch.no_grad()
def test_registered_pool_tensor_aliases_and_nondefault_dma_stream():
    p=memory.HostMemoryPool(32*memory.MiB,cuda=True,block_bytes=memory.MiB)
    with memory.using_pool(p):
        stream=torch.cuda.Stream()
        source=memory.pooled_empty((2*memory.MiB,),dtype=torch.uint8)
        expected=torch.arange(source.numel(),dtype=torch.int64).to(torch.uint8)
        source.copy_(expected)
        assert source.is_pinned()
        out=memory.pooled_empty(source.shape,dtype=source.dtype)
        with torch.cuda.stream(stream):
            device=source.to('cuda',non_blocking=True)
            out.copy_(device,non_blocking=True)
        del source;gc.collect()
        assert p.stats()['pending_dma_bytes']>0
        p.reclaim()
        assert torch.equal(out,expected)
        del out,device;gc.collect()
    p.close()
    assert p.stats()['backing_released']


@torch.no_grad()
def test_gpu_three_slots_io_and_host_kv_use_one_physically_locked_pool():
    from src.bounded_memory_manager import BoundedPinnedBufferPool
    from quintessentia_cli.model_source import _ParallelSliceStagingPool
    from quintessentia_cli.kv_offload import _get_classes
    p=memory.HostMemoryPool(32*memory.MiB,cuda=True)
    with memory.using_pool(p):
        raw=torch.arange(512,dtype=torch.float32).reshape(16,32)
        io=_ParallelSliceStagingPool(4096,device='cuda')
        ring=BoundedPinnedBufferPool({'w':raw},num_slots=3,dtype=torch.float32,device=torch.device('cuda'))
        outputs=[]
        for lane in range(3):
            prepared=ring.copy_into_slot(lane,{'w':raw})['w']
            assert prepared.is_pinned()
            stream=torch.cuda.Stream()
            with torch.cuda.stream(stream):
                outputs.append(prepared.to('cuda',non_blocking=True))
                ring.record_dma_in_flight(lane,stream)
            ring.copy_into_slot(lane,{'w':raw+1})
        torch.cuda.synchronize()
        assert all(torch.equal(t.cpu(),raw) for t in outputs)
        cls=next(c for c in _get_classes() if c.__name__=='PinnedOffloadedDynamicLayer')
        layer=cls(target_device=torch.device('cuda'))
        k,v=layer._alloc_cpu_pair(1,2,256,8,torch.bfloat16)
        assert k.is_pinned() and v.is_pinned()
        assert {'io_staging','ring_staging','kv'}<=set(p.stats()['allocations_by_tag_bytes'])
        ring.close();io.close()
        del prepared,k,v;gc.collect()
    p.close()
    assert p.stats()['backing_released']


@torch.no_grad()
def test_streamed_gpu_model_ring_and_offloaded_kv_match_pool_off(tmp_path,monkeypatch):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli import unified_runtime as unified
    from quintessentia_cli.kv_offload import make_offloaded_kv_cache
    tiny_checkpoint(tmp_path)
    original=unified.plan_for_checkpoint
    def force_stream(*args,**kwargs):
        # Retain measured free VRAM and all safety reserves. Only force the tiny
        # model through the three streaming slots instead of keeping it resident.
        profile,plan,has_mtp=original(*args,**kwargs)
        return profile,replace(plan,resident_layers=0,full_residency=False,ring_slots=3,slot_bytes=memory.MiB),has_mtp
    monkeypatch.setattr(unified,'plan_for_checkpoint',force_stream)
    monkeypatch.setattr(unified,'_streaming_ram_budget_bytes',lambda:48*1024)
    observations=[]
    for mode in ('off','64MiB'):
        with unified.QuintessentiaUnifiedEngine(tmp_path,device='auto',weight_format='bf16',
             ram_pool=mode,verbose=False,max_context_tokens=128,prefill_chunk_tokens=4,
             progressive_start=False,enable_mtp=False,enable_token_ledger=False) as runtime:
            assert runtime.engine.pipeline.num_slots==3
            cache=make_offloaded_kv_cache(runtime.engine.config,device=torch.device('cuda'),
                 initial_capacity=256,chunk_pad=4,offload_layer_count=4)
            rows=[]
            for tokens in ([[3,7,4]],[[9]],[[11]],[[13]]):
                logits,cache=runtime.engine._forward_step(torch.tensor(tokens),cache)
                rows.append(logits.cpu())
            if mode!='off':
                p=runtime._host_memory_pool
                assert p.stats()['physically_locked_bytes']==64*memory.MiB
                assert {'ring_staging','kv','weight_reader'}<=set(p.stats()['allocations_by_tag_bytes'])
            observations.append(torch.stack(rows))
            del cache,logits;gc.collect()
        if mode!='off':
            gc.collect();assert p.stats()['backing_released'],p.stats()
    torch.testing.assert_close(observations[0],observations[1],rtol=0,atol=0)
