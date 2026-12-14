"""KV pin admission without requiring a GPU or real host memory pressure."""
from types import SimpleNamespace

import pytest

from quintessentia_cli import commit_monitor as cm

M = cm.MiB
FLOOR = 1536*M


def publish(watcher, spare):
    watcher._accept(dict(available=FLOOR+spare, commit_available=FLOOR+spare))


def test_no_double_spend_or_accumulating_old_credit():
    monitor = cm.HostCommitMonitor()
    publish(monitor, 128*M)
    with monitor.kv_pin_credit(64*M, FLOOR, 8*FLOOR) as first:
        assert first is True
        with monitor.kv_pin_credit(64*M, FLOOR, 8*FLOOR) as other:
            assert other is True
        with monitor.kv_pin_credit(1, FLOOR, 8*FLOOR) as extra:
            assert extra is False
    with monitor.kv_pin_credit(1, FLOOR, 8*FLOOR) as reuse:
        assert not reuse
    publish(monitor, 64*M)
    with monitor.kv_pin_credit(64*M, FLOOR, 8*FLOOR) as fresh:
        assert fresh is True


def test_refresh_while_allocating_partial_kv_and_exception():
    monitor = cm.HostCommitMonitor()
    publish(monitor, 128*M)
    with pytest.raises(RuntimeError, match="allocation"):
        with monitor.kv_pin_credit(128*M, FLOOR, 8*FLOOR) as ok:
            assert ok
            publish(monitor, 128*M)
            with monitor.kv_pin_credit(1, FLOOR, 8*FLOOR) as other:
                assert other is False
            raise RuntimeError("allocation of values failed")
    with monitor.kv_pin_credit(1, FLOOR, 8*FLOOR) as other:
        assert other is False
    publish(monitor, 1)
    with monitor.kv_pin_credit(1, FLOOR, 8*FLOOR) as other:
        assert other is True


@pytest.mark.parametrize("limited", ["available", "commit_available", "guest"])
def test_both_host_limits_and_wsl_ram(limited):
    monitor = cm.HostCommitMonitor()
    m = dict(available=4*FLOOR, commit_available=4*FLOOR, guest=4*FLOOR)
    m[limited] = FLOOR+42
    monitor._accept(m)
    with monitor.kv_pin_credit(43, FLOOR, m['guest']) as too_much:
        assert too_much is False
    with monitor.kv_pin_credit(42, FLOOR, m['guest']) as exact:
        assert exact is True


@pytest.mark.parametrize("state", ["fresh", "partial", "low", "absent", "stale", "stopped", "native", "no_monitor"])
def test_actual_pair_allocator(monkeypatch, state):
    torch = pytest.importorskip("torch")
    from quintessentia_cli import cache_budget as budget, kv_offload as kv, host_memory_pool as pool
    # Cold import of the cache classes can itself exceed the freshness window.
    # Control the monitor's clock, without changing time in torch or pytest.
    monkeypatch.setattr(cm, 'time', SimpleNamespace(monotonic=lambda: 100.0))
    monitor = cm.HostCommitMonitor()
    if state != "absent":
        publish(monitor, 0 if state == "low" else 32*M)
    if state == "stale":
        monitor.sampled_at -= 1.5
    if state == "stopped":
        monitor.close()
    monkeypatch.setattr(cm, "_ACTIVE", None if state == "no_monitor" else monitor)
    monkeypatch.setattr(pool, "is_wsl", lambda: state != "native")
    monkeypatch.setattr(kv, "active_pool", lambda: None)
    monkeypatch.setattr(kv, "_available_host_ram_bytes", lambda: 3*FLOOR)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls, flags, flushes = [], [], []
    def sync():
        calls.append(True)
        return budget.HostCacheMemory(8*FLOOR, 2*FLOOR, 2*FLOOR, "fallback")
    monkeypatch.setattr(budget, 'read_host_cache_memory', sync)
    monkeypatch.setattr(kv,'empty_host_pinned_cache',lambda:flushes.append(1))
    empty = torch.empty
    def allocate(shape, **kwargs):
        if 'pin_memory' in kwargs:
            flags.append(kwargs.pop('pin_memory'))
            if state=="partial" and len(flags)==2:
                raise RuntimeError("pin failed")
        return empty(shape, **kwargs)
    monkeypatch.setattr(torch, "empty", allocate)
    typ = next(x for x in kv._get_classes() if x.__name__ == "PinnedOffloadedDynamicLayer")
    layer = typ(target_device=torch.device("cpu"))
    k,v = layer._alloc_cpu_pair(1, 2, 8, 4, torch.float32, dv=6)
    assert k.shape == (1,8,2,4) and v.shape == (1,8,2,6)
    assert len(calls) == int(state in ("absent","stale","stopped","native","no_monitor"))
    assert len(flushes) == int(state == "low")
    assert flags == {"partial":[True,True,False,False],"low":[False,False]}.get(state,[True,True])
    if state in ("fresh","partial"):
        assert monitor._kv_since_sample == 1*2*8*(4+6)*4
