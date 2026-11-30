import time
from types import SimpleNamespace

from quintessentia_cli import commit_monitor as module


def test_cache_retention_tracks_commit_without_changing_model_work(monkeypatch):
    monkeypatch.setattr(module.time, 'monotonic', lambda: 200.0)
    monitor = module.HostCommitMonitor()
    monkeypatch.setattr(module, '_ACTIVE', monitor)
    monitor._accept({'commit_available': 128*module.MiB, 'available': 1})
    assert module.optional_gpu_cache_budget(1024*module.MiB, 4096*module.MiB) == (640*module.MiB, 128*module.MiB)
    # Reaching that allowance must not trigger a second 384 MiB eviction from
    # the exact same half-second observation.
    assert module.optional_gpu_cache_budget(640*module.MiB, 4096*module.MiB) == (640*module.MiB, 128*module.MiB)
    monitor._accept({'commit_available': 2048*module.MiB, 'available': 1})
    assert module.optional_gpu_cache_budget(1024*module.MiB, 4096*module.MiB) == (2560*module.MiB, 2048*module.MiB)
    # Low free physical RAM alone is not an eviction signal.
    monitor._accept({'commit_available': 8192*module.MiB, 'available': 0})
    assert module.optional_gpu_cache_budget(1024*module.MiB, 4096*module.MiB)[0] == 4096*module.MiB


def test_stale_or_absent_host_reading_does_not_fabricate_a_limit(monkeypatch):
    monitor = module.HostCommitMonitor()
    monkeypatch.setattr(module, '_ACTIVE', monitor)
    assert module.optional_gpu_cache_budget(10, 100) == (100, None)
    monitor._accept({'commit_available': 0, 'available': 0})
    monitor.sampled_at = time.monotonic()-4
    assert module.optional_gpu_cache_budget(10, 100) == (100, None)


def test_monitor_detaches_even_without_a_ram_pool(monkeypatch):
    from quintessentia_cli.host_memory_pool import close_engine_pool
    closed = []
    monitor = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(module, '_ACTIVE', monitor)
    engine = SimpleNamespace(_host_commit_monitor=monitor, _host_memory_pool=None)
    close_engine_pool(engine)
    assert closed == [True] and module._ACTIVE is None


def test_cli_tui_expose_prefill_relay_without_changing_saved_config(tmp_path):
    from quintessentia_cli.cli import build_parser
    from quintessentia_cli.tui import TuiConfig, _build_menu_rows
    cfg = TuiConfig(model='local-model', expert_relay=True)
    path = tmp_path/'config.json'
    cfg.save(path)
    loaded = TuiConfig.load(path)
    assert loaded.expert_relay
    parser = build_parser(lang='en')
    for action in ('chat', 'serve', 'bench'):
        args = parser.parse_args(loaded.build_argv(action))
        assert args.expert_relay
    rows = _build_menu_rows(loaded, [])
    assert any(row['id']=='expert_relay' for row in rows)
    assert parser.parse_args(['chat', '--no-expert-relay']).expert_relay is False


def test_cuda_commit_monitor_is_independent_of_reservation_mode(monkeypatch):
    import torch
    from quintessentia_cli import host_memory_pool as memory
    attached = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(module, 'attach_monitor', lambda owner: attached.append(owner))
    class Engine:
        @memory.with_host_pool
        def __init__(self, device='auto', ram_pool='off'):
            self.initialized = True
    engine = Engine(ram_pool='off')
    assert engine.initialized and attached == [engine]
    assert engine._host_memory_pool is None
