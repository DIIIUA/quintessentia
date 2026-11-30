import pytest
import torch
from types import SimpleNamespace
import threading

from quintessentia_cli.slot_arena import SlotArena


def test_native_bf16_expert_rows_cross_blocks_without_changing_values():
    shape = (5, 3, 4, 8)
    row_bytes = 3*4*8*2
    arena = SlotArena(shape, dtype=torch.bfloat16, device='cpu', block_bytes=2*row_bytes)
    values = torch.arange(5*3*4*8).reshape(shape).to(torch.bfloat16)
    arena.index_copy_(0, torch.arange(5), values)
    ids = torch.tensor([4, 0, 2, 4])
    assert torch.equal(arena.index_select(0, ids), values.index_select(0, ids))
    assert [b.shape[0] for b in arena.blocks] == [2, 2, 1]
    assert arena.numel()*arena.element_size() == 5*row_bytes


def test_expert_rows_cross_blocks_without_changing_packed_bytes():
    arena = SlotArena((7,17),dtype=torch.uint8,device='cpu',block_bytes=34)
    assert [tuple(b.shape) for b in arena.blocks] == [(2,17),(2,17),(2,17),(1,17)]
    expected = torch.arange(119,dtype=torch.uint8).reshape(7,17)
    arena.index_copy_(0,torch.arange(7),expected)
    ids = torch.tensor([6,1,4,0,6])
    assert torch.equal(arena.index_select(0,ids),expected.index_select(0,ids))
    assert arena.numel()*arena.element_size() == 119
    assert torch.equal(arena[6,:12],expected[6,:12])
    assert arena.block_ptrs.tolist() == [b.data_ptr() for b in arena.blocks]


def test_partial_row_writes_preserve_other_bytes_and_slots():
    arena = SlotArena((5,17),dtype=torch.uint8,device='cpu',block_bytes=34)
    for b in arena.blocks:
        b.fill_(123)
    arena[:,:3].index_copy_(0,torch.tensor([4,1]),torch.tensor([[1,2,3],[4,5,6]],dtype=torch.uint8))
    assert arena[4,:5].tolist() == [1,2,3,123,123]
    assert arena[1,:5].tolist() == [4,5,6,123,123]
    assert arena[0].tolist() == [123]*17
    with pytest.raises(IndexError):
        arena[5]


def test_failed_block_allocation_does_not_retain_partial_arena(monkeypatch):
    original = torch.empty
    allocated = []
    def empty(shape,**kwargs):
        if shape:
            if allocated:
                raise MemoryError('injected block allocation failure')
            allocated.append(True)
        return original(shape,**kwargs)
    monkeypatch.setattr(torch,'empty',empty)
    arena = SlotArena.__new__(SlotArena)
    with pytest.raises(MemoryError):
        arena.__init__((5,17),dtype=torch.uint8,device='cpu',block_bytes=34)
    assert arena.blocks == [] and arena.block_ptrs is None


def test_live_admission_can_shrink_optional_cache_without_changing_slot_mapping():
    calls = []
    def admit(nbytes):
        calls.append(nbytes)
        return len(calls) <= 2
    arena = SlotArena((10,17),dtype=torch.uint8,device='cpu',block_bytes=34,admit_block=admit)
    assert arena.shape == (4,17)
    assert len(arena.blocks) == 2
    arena[3].fill_(19)
    assert arena[3].tolist() == [19]*17
    with pytest.raises(IndexError):
        arena[4]


def test_late_gpu_cache_initializes_routing_maps_and_uses_actual_slot_count(monkeypatch):
    import quintessentia_cli.slot_arena as slots
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader
    monkeypatch.setattr(slots,'allocate_slot_arena',lambda *a,**kw:SimpleNamespace(shape=(12,1024)))
    original_full=torch.full
    def full(shape,value,**kw):
        kw['device']='cpu'
        return original_full(shape,value,**kw)
    monkeypatch.setattr(torch,'full',full)
    loader=SimpleNamespace(_cache_lock=threading.RLock(),_closed=False,arena=None,num_slots=0,
                           max_expert_bytes=1024,_total_experts=100,device=torch.device('cuda:0'),
                           _l1_slot_map_gpu={},_layer_meta={0:{'num_experts':8},1:{'num_experts':16}})
    assert _GGUFExpertCacheAndLoader.configure_gpu_cache(loader,50*1024)==12
    assert loader.num_slots==12
    assert loader._l1_slot_map_gpu[0].tolist()==[-1]*8
    assert loader._l1_slot_map_gpu[1].tolist()==[-1]*16


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA kernel and pointer-table verification')
def test_fused_mxfp4_blocked_slots_match_contiguous_including_staging_and_graph():
    from src.quintessentia_mxfp4_nvrtc import launch_mxfp4_combinatorial_moe_t1

    device = torch.device('cuda:0')
    torch.manual_seed(81)
    hidden = inter = 64
    projection_bytes = 64*2*17
    row_bytes = 3*projection_bytes
    packed = torch.randint(0,256,(8,row_bytes),dtype=torch.uint8,device=device)
    packed[:,::17] = 127
    arena = SlotArena(packed.shape,dtype=packed.dtype,device=device,block_bytes=2*row_bytes)
    arena.index_copy_(0,torch.arange(8,device=device),packed)
    stage = packed[:1].clone()
    x = torch.randn((1,hidden),device=device,dtype=torch.bfloat16)
    slots = torch.tensor([7,2,-1],device=device,dtype=torch.int32)
    weights = torch.tensor([.5,.3,.2],device=device)
    def run(storage):
        return launch_mxfp4_combinatorial_moe_t1(
            x=x,arena=storage,stage=stage,slot_ids_gpu=slots,router_weights=weights,
            inter_dim=inter,hidden_dim=hidden,arena_stride=row_bytes,stage_stride=row_bytes,
            gate_off=0,up_off=projection_bytes,down_off=2*projection_bytes,
            alpha=1.702,limit=7.0,up_plus_one=True)
    reference = run(packed).clone()
    actual = run(arena).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual,reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(arena)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(captured,reference)
def test_reused_slot_views_remain_writable_after_an_inference_scope():
    import torch
    from src.bounded_memory_manager import SlotArenaLayout
    layout = SlotArenaLayout.from_templates({'weight': torch.empty((4, 8))}, slot_alignment=256)
    arena = torch.zeros(layout.slot_stride, dtype=torch.uint8)
    with torch.inference_mode():
        views = layout.bind_slot_views(arena, 0)
    assert not views['weight'].is_inference()
    views['weight'].fill_(7)
    again = layout.bind_slot_views(arena, 0)
    assert again['weight'].data_ptr() == views['weight'].data_ptr()
    assert torch.all(again['weight'] == 7)
