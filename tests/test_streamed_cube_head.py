"""Bounded head construction must preserve the existing quantization, not fit a new result."""
from types import SimpleNamespace
import pytest
import torch


class Rows:
    def __init__(self,weight,limit):self.weight,self.limit,self.reads=weight,limit,[]
    def get_shape(self):return tuple(self.weight.shape)
    def __getitem__(self,part):
        assert part.start is not None and part.stop is not None
        assert part.stop-part.start<=self.limit,'Whole output matrix materialized'
        self.reads.append((part.start,part.stop))
        return self.weight[part]


def test_deferred_head_is_not_reloaded_by_global_parameter_loop():
    from src.quintessentia_integrated import QuintessentiaModel
    engine=object.__new__(QuintessentiaModel)
    engine.model=torch.nn.Module()
    engine.model.lm_head=torch.nn.Linear(2048,131072,bias=False,device='meta')
    class Globals(dict):
        def get_tensor_slice(self,key):return SimpleNamespace(get_shape=lambda:(131072,2048))
    engine.weight_manager=SimpleNamespace(globals=Globals({'lm_head.weight':object()}))
    engine.device=torch.device('cpu');engine.dtype=torch.bfloat16
    engine.lazy_embed_lookup=True;engine.progressive=None;engine.streamed_lm_head=False
    engine.quant_bits=0;engine.fast_qwen=False;engine.defer_q1_cube_head=True
    engine._load_bf16_lm_head_from_slice=lambda *a:pytest.fail('Full BF16 head loaded')
    engine._setup_permanent_weights()
    assert engine._deferred_q1_cube_head
    assert engine.model.lm_head.weight.is_meta
    assert 'lm_head.weight' in engine.weight_manager.globals


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@torch.no_grad()
def test_streamed_sinkhorn_and_packed_head_match_resident_bit_for_bit():
    from src.pure_mirror_agents_nvrtc import launch_pure_mirror_sinkhorn_l2,launch_pure_mirror_sinkhorn_l2_rows
    from src.binary_halving_q1 import _install_q1_cubes_lm_head
    torch.manual_seed(915)
    weight=torch.randn(1031,128,dtype=torch.bfloat16)
    rows=Rows(weight,256)
    a,b,_=launch_pure_mirror_sinkhorn_l2(weight.cuda(),apply=False)
    c,d=launch_pure_mirror_sinkhorn_l2_rows(weight.shape,lambda s,e:rows[s:e],'cuda',chunk_rows=256)
    assert torch.equal(a,c)
    assert torch.equal(b,d)
    resident=torch.nn.Module();resident.lm_head=torch.nn.Linear(128,1031,bias=False,device='cuda',dtype=torch.bfloat16)
    resident.lm_head.weight.copy_(weight)
    streamed=torch.nn.Module();streamed.lm_head=torch.nn.Linear(128,1031,bias=False,device='meta',dtype=torch.bfloat16)
    kwargs=dict(device=torch.device('cuda'),cubes_per_proj=4,root_bits=8,
                min_bf16_bytes=0,lm_head_cubes=5,chunk_rows=256)
    assert _install_q1_cubes_lm_head(resident,**kwargs)
    assert _install_q1_cubes_lm_head(streamed,weight_slice=rows,**kwargs)
    for name in ('packed_lo','qscale','qzero','row_scale','col_scale'):
        assert torch.equal(getattr(resident.lm_head,name),getattr(streamed.lm_head,name)),name
    x=torch.randn(1,128,device='cuda',dtype=torch.bfloat16)
    assert torch.equal(resident.lm_head(x),streamed.lm_head(x))
    assert rows.reads and max(e-s for s,e in rows.reads)==256
