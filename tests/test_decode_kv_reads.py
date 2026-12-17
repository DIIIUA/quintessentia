"""Decode-only staging accounting without a GPU, model, or disk files."""
import json
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli.kv_offload import DecodeKVReads, _get_classes, _SharedGPUStagingPool


def fixture_layer():
    _, Layer, _ = _get_classes()
    pool = _SharedGPUStagingPool(num_slots=1)
    layer = Layer(initial_capacity=256, pin_memory=False, staging_pool=pool)
    cache = SimpleNamespace(layers=[object(), layer], _staging_pool=pool)
    return cache, layer


def rows(n):
    return torch.arange(2*3*n*4.).view(2,3,n,4), torch.ones(2,3,n,5)


def test_only_old_prefix_counts_and_each_decode_starts_empty():
    cache, layer = fixture_layer()
    a, b = rows(4)
    layer.update(a,b)
    layer.offload()
    read = DecodeKVReads(cache)
    c,d = rows(2)
    k,v = layer.update(c,d)
    assert torch.equal(k, torch.cat((a,c),dim=2))
    assert torch.equal(v, torch.cat((b,d),dim=2))
    size = (a.numel()+b.numel())*4
    report = json.loads(json.dumps(read.finish()))
    assert report == dict(offloaded_layers=1, staging_slots=1, prefix_loads=1,
                          source_bytes=size, prefetched_updates=0,
                          loads=[dict(source="pageable",path="demand",count=1,bytes=size)])
    assert layer._decode_kv_reads is None
    assert DecodeKVReads(cache).finish()["prefix_loads"] == 0


def test_prefetch_is_counted_only_once(monkeypatch):
    cache, layer = fixture_layer()
    layer.update(*rows(4))
    layer.offload()
    read = DecodeKVReads(cache)
    # Exercise the prefetch branch with host-backed staging tensors.
    layer.device = torch.device("cuda")
    buffers = torch.empty(2,8,3,4), torch.empty(2,8,3,5)
    monkeypatch.setattr(layer, "_acquire_gpu_staging", lambda *a,**kw: buffers)
    layer.prefetch(force=True)
    layer.prefetch(force=True)
    layer.device = torch.device("cpu")
    k,v = layer.update(*rows(1))
    assert torch.equal(k[:,:,:4],rows(4)[0])
    assert torch.equal(v[:,:,:4],rows(4)[1])
    report = read.finish()
    assert report["prefix_loads"] == report["prefetched_updates"] == 1
    assert report["loads"][0]["path"] == "prefetch"


@pytest.mark.parametrize("quant,source", [(True,"disk_int8"),(False,"disk")])
def test_disk_uses_stored_size_including_scales(quant,source):
    cache, layer = fixture_layer()
    read = DecodeKVReads(cache)
    layer._disk_layer = SimpleNamespace(quant_int8=quant,bytes_per_token=78 if quant else 216)
    read.record(layer,7,"prefetch")
    read.record(layer,8,"demand")
    report = read.finish()
    assert report["prefix_loads"] == 2
    assert report["source_bytes"] == 15*layer._disk_layer.bytes_per_token
    assert {item["source"] for item in report["loads"]} == {source}


def test_pinned_and_pageable_do_not_merge():
    cache, layer = fixture_layer()
    layer.update(*rows(1))
    read = DecodeKVReads(cache)
    for pinned in (True,False,True):
        read.record(layer,1,"demand",pinned)
    assert {r["source"]:r["count"] for r in read.finish()["loads"]} == {"pinned":2,"pageable":1}
    assert DecodeKVReads(None).finish()["source_bytes"] == 0
