"""Resource bounds and scale changes, without allocating simulated device memory."""
import threading
import os
from types import SimpleNamespace

import pytest

from quintessentia_cli.cache_budget import HostCacheMemory, plan_moe_cache_budget, safe_host_arena_bytes

GiB = 1024**3
MiB = 1024**2


def make_plan(gpu, ram):
    layers = [32*MiB]*36
    return plan_moe_cache_budget(weight_budget_bytes=int(gpu*GiB), lm_head_bytes=512*MiB,
                                layer_bytes=layers, host_budget_bytes=int(ram*GiB),
                                extra_workspace_bytes=768*MiB)


def test_cache_capacity_scales_past_previous_machine_ceilings():
    laptop = make_plan(3.2, 3.0)
    desktop = make_plan(21, 17.5)
    server = make_plan(74, 80.5)
    assert laptop.gpu_expert_bytes < desktop.gpu_expert_bytes < server.gpu_expert_bytes
    assert desktop.gpu_expert_bytes > 3*GiB
    assert desktop.host_expert_bytes > 5*GiB
    assert server.gpu_expert_bytes >= 4608*12_600_000
    assert server.resident_layers == 36


@pytest.mark.parametrize('gpu',[0,.5,1,2,3.2,5.6,21,74])
@pytest.mark.parametrize('ram',[0,.05,3,80])
def test_cache_allocations_never_consume_reserved_weight_or_host_budget(gpu,ram):
    p=make_plan(gpu,ram)
    usable=max(0,int(gpu*GiB)-512*MiB-768*MiB)
    assert p.gpu_expert_bytes+p.resident_trunk_bytes+p.streaming_layer_bytes <= usable
    assert p.host_layer_bytes+p.host_expert_bytes <= int(ram*GiB)
    assert 0 <= p.resident_layers <= 36


def test_partial_trunk_has_a_live_layer_and_bounded_host_share():
    p=plan_moe_cache_budget(weight_budget_bytes=3*GiB,lm_head_bytes=256*MiB,
                           layer_bytes=[700*MiB]*8,host_budget_bytes=20*GiB,
                           extra_workspace_bytes=768*MiB)
    assert p.resident_layers < 8
    assert p.streaming_layer_bytes == 700*MiB
    assert p.host_layer_bytes > GiB
    assert p.host_expert_bytes > 5*GiB


def test_unknown_or_exhausted_ram_does_not_allocate_a_minimum_cache():
    for memory in (HostCacheMemory(0,0,0,'unknown'),
                   HostCacheMemory(16*GiB,8*GiB,0,'commit_exhausted')):
        assert memory.optional_cache_bytes() == 0
        assert safe_host_arena_bytes(100*GiB,memory) == 0
    tiny=HostCacheMemory(16*GiB,50*MiB,None,'low_ram')
    assert tiny.optional_cache_bytes() < 50*MiB
    assert safe_host_arena_bytes(GiB,tiny) == 0


def test_host_arena_accounts_for_dma_and_actual_commit_headroom():
    memory=HostCacheMemory(16*GiB,12*GiB,3*GiB,'measured')
    p=safe_host_arena_bytes(10*GiB,memory,auxiliary_bytes=256*MiB)
    assert p+256*MiB+max(512*MiB,memory.total_bytes//10) <= 3*GiB
    assert p < 2*GiB


def test_real_gguf_host_cache_configurator_can_cache_more_than_five_gib(monkeypatch):
    import torch
    import quintessentia_cli.cache_budget as budget
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader

    monkeypatch.setattr(budget,'read_host_cache_memory',
                        lambda:HostCacheMemory(128*GiB,100*GiB,90*GiB,'scenario'))
    allocations=[]
    def fake_empty(shape,**kwargs):
        allocations.append(shape)
        return SimpleNamespace(shape=shape)
    monkeypatch.setattr(torch,'empty',fake_empty)
    loader=SimpleNamespace(_cache_lock=threading.RLock(),_closed=False,_host_arena=None,
                           max_expert_bytes=MiB,_host_slots=0,_total_experts=10000,
                           num_slots=255,device=torch.device('cpu'),_h2d_pin=None,
                           _h2d_event=None,_host_free_slots=[])
    slots=_GGUFExpertCacheAndLoader.configure_host_cache(loader,16*GiB)
    assert slots == 9745
    assert slots*MiB > 5*GiB
    assert allocations == [(9745,MiB)]
    assert loader._host_cache_budget_probe['requested_bytes'] == 16*GiB


@pytest.mark.skipif(os.name == 'nt', reason='Linux / WSL memory reader')
@pytest.mark.parametrize('host', [(6*GiB, GiB), None])
def test_wsl_cache_budget_uses_windows_limits_or_disables_optional_cache(monkeypatch, host):
    import quintessentia_cli.cache_budget as budget

    original_read = budget.Path.read_text
    def read_memory_file(path, *args, **kwargs):
        if str(path) == '/proc/meminfo':
            return 'MemTotal: 16777216 kB\nMemAvailable: 12582912 kB\n'
        if str(path) == '/proc/sys/kernel/osrelease':
            return '6.6.87.2-microsoft-standard-WSL2'
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(budget.Path, 'read_text', read_memory_file)
    monkeypatch.setattr(budget, '_windows_host_headroom_from_wsl', lambda: host)
    memory = budget.read_host_cache_memory()
    if host is None:
        assert memory.optional_cache_bytes() == 0
        assert memory.source == 'wsl_host_commit_unknown'
    else:
        assert memory.available_bytes == 6*GiB
        assert memory.commit_available_bytes == GiB
        assert memory.optional_cache_bytes() == GiB*35//100


@pytest.mark.parametrize('commit,expected_slots', [(0, 0), (2*GiB, 1)])
def test_real_host_cache_accepts_one_expert_and_respects_exhausted_commit(monkeypatch, commit, expected_slots):
    import torch
    import quintessentia_cli.cache_budget as budget
    from quintessentia_cli.model_source import _GGUFExpertCacheAndLoader

    monkeypatch.setattr(budget, 'read_host_cache_memory',
                        lambda: HostCacheMemory(8*GiB, 4*GiB, commit, 'scenario'))
    allocations = []
    def fake_empty(shape, **kwargs):
        allocations.append(shape)
        return SimpleNamespace(shape=shape)
    monkeypatch.setattr(torch, 'empty', fake_empty)
    loader = SimpleNamespace(_cache_lock=threading.RLock(), _closed=False,
                             _host_arena=None, max_expert_bytes=MiB, _host_slots=0,
                             _total_experts=2, num_slots=1, device=torch.device('cpu'),
                             _h2d_pin=None, _h2d_event=None, _host_free_slots=[])
    slots = _GGUFExpertCacheAndLoader.configure_host_cache(loader, 16*GiB)
    assert slots == expected_slots
    assert allocations == ([(1, MiB)] if expected_slots else [])
