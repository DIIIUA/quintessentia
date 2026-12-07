"""RAM ownership/admission contracts; runnable with stdlib unittest, no Torch."""
import ctypes
import gc
import io
import os
from pathlib import Path
import random
import sys
import threading
import tempfile
import unittest
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quintessentia_cli.host_memory_pool import (
    HostMemoryPool, MiB, GiB, PoolExhausted, _AddressRange,
    parse_pool_size, plan_pool,
)


class Locker:
    name = 'test_only_unpinned'
    cuda_registered = False
    def __init__(self, limit=16*MiB, dma=False):
        self.limit, self.locked, self.syncs, self.closed = limit, 0, 0, False
        self.cuda_registered = dma
    def lock(self, address, size):
        if self.locked+size > self.limit:
            raise OSError('test admission denied')
        self.locked += size
    def unlock(self, address, size):
        self.locked -= size
    def synchronize(self):
        self.syncs += 1
    def close(self):
        self.closed = True


class PoolContracts(unittest.TestCase):
    def test_tui_enter_opens_manual_ram_size_and_presets_still_cycle(self):
        from quintessentia_cli import tui
        class TTY(io.StringIO):
            def isatty(self):return True
        for entered in ('3.5GiB','75%'):
            with self.subTest(entered=entered),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                cfg=tui.TuiConfig(language='en',hud=False)
                cfg.save(root/'cli_config.json')
                rows=tui._build_menu_rows(cfg,[])
                ids=[row['id'] for row in rows if row['id']!='section']
                keys=['HOME']+['DOWN']*ids.index('ram_pool')+['RIGHT','ENTER','s','Q']
                with patch.object(tui,'_read_key',side_effect=keys), \
                     patch.object(tui,'_prompt_line',return_value=entered) as prompt, \
                     patch.object(tui,'_gpu_banner',return_value='not queried'), \
                     patch.object(tui,'_discover_models',return_value=[]), \
                     patch.object(tui,'_enable_windows_vt100'), \
                     patch('quintessentia_cli.runtime_config.find_quintessentia_root',return_value=root), \
                     patch('sys.stdin',TTY()),patch('sys.stdout',TTY()):
                    self.assertEqual(tui.run_tui(quintessentia_root=root,lang='en'),0)
                prompt.assert_called_once_with('RAM pool','off')
                loaded=tui.TuiConfig.load(root/'cli_config.json')
                self.assertEqual(loaded.ram_pool,entered)
                for action in ('chat','serve','bench','doctor'):
                    argv=loaded.build_argv(action)
                    self.assertEqual(argv[argv.index('--ram-pool')+1],entered)

    def test_manual_units_and_validation(self):
        self.assertEqual(parse_pool_size('10GiB'), ('bytes', 10*GiB))
        self.assertEqual(parse_pool_size('0.5 GiB'), ('bytes', GiB//2))
        self.assertEqual(parse_pool_size('64MiB'), ('bytes', 64*MiB))
        self.assertEqual(parse_pool_size('75%'), ('percent', 75.0))
        for value in ('nan', 'inf', '-1', '0', '101%', '12TB', '1e12'):
            with self.assertRaises(ValueError, msg=value):
                parse_pool_size(value)

    def test_operator_ceiling_and_real_guest_capacity_are_separate(self):
        memory = dict(total=16*GiB, available=12*GiB, commit_available=7*GiB,
                      guest_total=10*GiB, guest_available=8*GiB)
        auto = plan_pool('auto', memory)
        # Under WSL/VM, Linux already owns its allocated guest_total (10 GiB),
        # not 75% of Windows host RAM (12 GiB).
        self.assertEqual(auto['operator_ceiling_bytes'], 10*GiB)
        self.assertEqual(auto['requested_bytes'], int(7.5*GiB))
        self.assertEqual(plan_pool('25%', memory)['requested_bytes'], int(2.5*GiB))
        # On a large machine where WSL is allocated 52 GiB of 64 GiB, auto does
        # not artificially cap WSL below its own allocated memory at 75% (48 GiB).
        big_wsl = dict(total=64*GiB, available=8*GiB, commit_available=60*GiB,
                       guest_total=52*GiB, guest_available=50*GiB,
                       source='wsl_guest_and_windows_physical_and_commit')
        big_auto = plan_pool('auto', big_wsl)
        self.assertEqual(big_auto['operator_ceiling_bytes'], 52*GiB)
        self.assertEqual(big_auto['requested_bytes'], int(49.5*GiB))
        manual = plan_pool('9GiB', memory)
        self.assertEqual(manual['operator_ceiling_bytes'], 9*GiB)
        self.assertEqual(manual['requested_bytes'], 9*GiB)
        self.assertTrue(manual['exact_size_required'])
        with self.assertRaisesRegex(MemoryError, 'request was not reduced'):
            plan_pool('10GiB', memory)

    def test_low_windows_free_ram_does_not_refuse_a_reservation(self):
        memory = dict(total=16*GiB, available=MiB, commit_available=GiB,
                      guest_total=10*GiB, guest_available=9*GiB)
        self.assertEqual(plan_pool('auto', memory)['requested_bytes'],int(8.5*GiB))
        native={**memory,'guest_total':16*GiB,'guest_available':MiB,'source':'windows_physical_and_commit'}
        self.assertEqual(plan_pool('10GiB',native)['requested_bytes'],10*GiB)
        self.assertEqual(plan_pool('auto',native)['requested_bytes'],12*GiB)

    def test_fixed_request_does_not_reserve_all_free_vram_against_host_commit(self):
        from quintessentia_cli.host_memory_pool import live_admission
        sample = dict(total=16*GiB, available=MiB, commit_available=2*GiB,
                      guest_total=16*GiB, guest_available=10*GiB,source='windows_physical_and_commit')
        fixed = plan_pool('9GiB', sample)
        fixed['gpu_commit_reserve_bytes'] = 7*GiB
        auto = {**fixed, 'exact_size_required': False}
        with patch('quintessentia_cli.host_memory_pool.measure_pool_memory', return_value=sample):
            self.assertTrue(live_admission(fixed)(0, 64*MiB))
            self.assertFalse(live_admission(auto)(0, 64*MiB))
        critical = {**sample, 'commit_available': 64*MiB}
        with patch('quintessentia_cli.host_memory_pool.measure_pool_memory', return_value=critical):
            self.assertFalse(live_admission(fixed)(0, 4096))

    def test_wsl_pool_budget_uses_linux_available_and_guards_windows_commit(self):
        from quintessentia_cli.host_memory_pool import live_admission
        # Low Windows free physical RAM (1 MiB) does NOT restrict WSL when Windows Commit has room.
        ample_commit = dict(total=16*GiB, available=MiB, commit_available=20*GiB,
                            guest_total=10*GiB, guest_available=9.5*GiB,
                            source='wsl_guest_and_windows_physical_and_commit')
        plan = plan_pool('auto', ample_commit)
        plan['gpu_commit_reserve_bytes'] = 7*GiB
        self.assertEqual(plan['budget_authority'], 'linux_guest')
        self.assertFalse(plan['windows_load_controls_pool_size'])
        guest_only = dict(total=10*GiB, available=9.5*GiB, guest_total=10*GiB,
                          guest_available=9.5*GiB, commit_available=None, source='linux_physical')
        with patch('quintessentia_cli.host_memory_pool.measure_linux_pool_memory', return_value=guest_only), \
             patch('quintessentia_cli.host_memory_pool.measure_pool_memory', side_effect=AssertionError('Windows load queried')):
            self.assertTrue(live_admission(plan)(0, 9*GiB))
            reduced = {**guest_only, 'guest_available': 2*GiB}
            with patch('quintessentia_cli.host_memory_pool.measure_linux_pool_memory', return_value=reduced):
                self.assertFalse(live_admission(plan)(0, 2*GiB))
        # Exhausted Windows Commit (RAM + pagefile) MUST stop auto admission before 0x800705AF.
        starved_commit = {**ample_commit, 'commit_available': 512*MiB}
        starved_plan = plan_pool('auto', starved_commit)
        starved_plan['host_runtime_commit_reserve_bytes'] = GiB
        with patch('quintessentia_cli.host_memory_pool.measure_linux_pool_memory', return_value=guest_only), \
             patch('quintessentia_cli.host_memory_pool.measure_pool_memory', side_effect=AssertionError('Windows load queried')):
            self.assertFalse(live_admission(starved_plan)(0, 64*MiB))

    def test_cuda_startup_reservation_uses_90_percent_and_backs_off_on_oom(self):
        from types import SimpleNamespace
        from quintessentia_cli.host_memory_pool import _cuda_startup_reservation
        allocated_chunks = []
        oom_limit = 5 * GiB

        class FakeTensor:
            def __init__(self, n):
                self._n = n
            def zero_(self):
                return self
            def numel(self):
                return self._n

        def fake_empty(n, dtype=None, device=None):
            if sum(allocated_chunks) + n > oom_limit:
                raise RuntimeError('CUDA out of memory')
            allocated_chunks.append(n)
            return FakeTensor(n)

        empty_cache_calls = []
        fake_torch = SimpleNamespace(
            uint8='uint8',
            empty=fake_empty,
            cuda=SimpleNamespace(
                mem_get_info=lambda *a: (10*GiB, 10*GiB),
                synchronize=lambda *a: None,
                empty_cache=lambda: empty_cache_calls.append(True),
            ),
        )
        # Physical NVML min says 8 GiB free (even though CUDA reports 10 GiB shared WDDM).
        with patch.dict(sys.modules, {'torch': fake_torch}), \
             patch('quintessentia_cli.gpu_memory.measure_gpu_memory', return_value={'free_bytes': 8*GiB, 'total_bytes': 8*GiB}):
            with _cuda_startup_reservation('cuda:0') as info:
                # 90% of 8 GiB = 7.2 GiB target, capped cleanly at 5 GiB OOM limit without crashing.
                self.assertEqual(info['vram_fraction'], 0.90)
                self.assertAlmostEqual(info['target_device_bytes'] / GiB, 7.2, places=3)
                self.assertEqual(info['device_bytes_held'], 5 * GiB)
                self.assertTrue(info['oom_capped'])
        self.assertEqual(empty_cache_calls, [True])

    def test_auto_pool_clamps_immediately_to_live_ceiling(self):
        from quintessentia_cli.host_memory_pool import reserve_auto_pool
        tried = []
        class Candidate:
            def __init__(self, size, **kwargs):
                tried.append(size)
                self.capacity = self.requested_bytes = size
            def close(self):
                pass
        pool, search = reserve_auto_pool(
            {'requested_bytes': 10 * GiB},
            pool_factory=Candidate,
            live_ceiling=lambda: int(6.2 * GiB),
        )
        # Jumped straight to 6.0 GiB (aligned to 256 MiB quantum) in 1 attempt instead of 16+ wall-hits.
        self.assertEqual(len(tried), 1)
        self.assertEqual(pool.capacity, 6 * GiB)
        self.assertEqual(search['selected_bytes'], 6 * GiB)
        pool.close()

    def test_engine_fixed_request_cannot_keep_a_partial_grant(self):
        from quintessentia_cli.host_memory_pool import with_host_pool
        class Engine:
            @with_host_pool
            def __init__(self, ram_pool='off', device='cpu'):
                pass
        sample = dict(total=16*GiB, available=12*GiB, commit_available=20*GiB,
                      guest_total=12*GiB, guest_available=10*GiB)
        with patch('quintessentia_cli.host_memory_pool.measure_pool_memory', return_value=sample), \
             patch('quintessentia_cli.host_memory_pool.HostMemoryPool', side_effect=MemoryError('pin denied')) as create:
            with self.assertRaisesRegex(MemoryError, 'pin denied'):
                Engine(ram_pool='9GiB')
            self.assertFalse(create.call_args.kwargs['automatic'])

    def test_auto_descends_and_releases_candidates_that_starve_cuda(self):
        from quintessentia_cli.host_memory_pool import reserve_auto_pool
        pages = 4096
        calls, closed = [], []
        class Candidate:
            def __init__(self, size, **kwargs):
                self.capacity = size
                self.requested_bytes = size
                self.assert_no_live_candidate()
                calls.append(self)
                if size > 29*pages:
                    raise MemoryError('driver registration limit')
            def assert_no_live_candidate(self):
                if any(c.capacity <= 29*pages and c not in closed for c in calls):
                    raise AssertionError('candidate backing overlapped')
            def close(self):
                closed.append(self)
        def validate(pool):
            if pool.capacity > 22*pages:
                raise MemoryError('CUDA workspace unavailable')
            return {'tested': True}
        pool, search = reserve_auto_pool({'requested_bytes':32*pages}, pool_factory=Candidate,
                                         validate=validate, quantum_bytes=pages)
        self.assertEqual(pool.capacity,22*pages)
        self.assertEqual(pool.requested_bytes,32*pages)
        self.assertEqual(search['selected_bytes'],22*pages)
        self.assertEqual(calls[0].capacity,32*pages)
        self.assertEqual([c.capacity for c in calls],list(range(32*pages,21*pages,-pages)))
        self.assertEqual(search['attempts'][-1]['validation'],{'tested':True})
        self.assertTrue(any('workspace' in a.get('error','') for a in search['attempts']))
        self.assertEqual([c for c in calls if c.capacity <=29*pages and c not in closed],[pool])
        pool.close()

    def test_auto_does_not_treat_an_unrelated_probe_error_as_memory_pressure(self):
        from quintessentia_cli.host_memory_pool import reserve_auto_pool
        class Candidate:
            capacity = requested_bytes = 4096
            closed = False
            def close(self):self.closed=True
        candidate = Candidate()
        def invalid(pool):raise ValueError('bad CUDA argument')
        with self.assertRaisesRegex(ValueError,'bad CUDA argument'):
            reserve_auto_pool({'requested_bytes':4096}, pool_factory=lambda *a,**k:candidate,
                              validate=invalid)
        self.assertTrue(candidate.closed)

    def test_wsl_auto_keeps_gpu_backing_live_during_host_selection(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from quintessentia_cli import host_memory_pool as memory
        events = []
        class Warmup:
            device = 'cuda:0'
            def sum(self): return self
            def item(self): return 0
        class Pool:
            capacity = GiB
            def stats(self): return {'allocated_bytes': self.capacity}
            def close(self): events.append('pool_closed')
        pool = Pool()
        sample = dict(total=16*GiB, available=GiB, commit_available=20*GiB,
                      guest_total=12*GiB, guest_available=10*GiB,
                      source='wsl_guest_and_windows_physical_and_commit')
        @contextmanager
        def backing(device):
            events.append('gpu_held')
            try: yield {'device_bytes_held': 6*GiB}
            finally: events.append('gpu_released')
        def select(plan, **kwargs):
            self.assertEqual(events, ['gpu_held'])
            self.assertEqual(plan['budget_authority'], 'linux_guest')
            self.assertFalse(plan['windows_load_controls_pool_size'])
            self.assertEqual(plan['gpu_commit_reserve_bytes'], 0)
            self.assertGreater(plan['requested_bytes'], sample['available'])
            events.append('host_selected')
            return pool, {'selected_bytes': GiB}
        fake_torch = SimpleNamespace(zeros=lambda *a, **k: Warmup(), cuda=SimpleNamespace(
            is_available=lambda: True, synchronize=lambda *a: None,
            mem_get_info=lambda *a: (7*GiB, 8*GiB)))
        class Engine:
            @memory.with_host_pool
            def __init__(self, ram_pool='auto', device='auto'):
                self.order = list(events)
        with patch.dict(sys.modules, {'torch': fake_torch}), \
             patch.object(memory, '_ACTIVE', None), \
             patch.object(memory, 'measure_pool_memory', return_value=sample), \
             patch.object(memory, '_process_working_set_bytes', return_value=0), \
             patch.object(memory, '_cuda_startup_reservation', backing), \
             patch.object(memory, 'reserve_auto_pool', side_effect=select), \
             patch('quintessentia_cli.commit_monitor.attach_monitor'), \
             patch('quintessentia_cli.commit_monitor.detach_monitor'):
            engine = Engine()
            self.assertEqual(engine.order, ['gpu_held', 'host_selected', 'gpu_released'])
            selection = engine._host_memory_pool_status['auto_selection']
            self.assertEqual(selection['budget_authority'], 'linux_guest')
            self.assertEqual(selection['startup_cuda_reservation']['device_bytes_held'], 6*GiB)
            memory.close_engine_pool(engine)

    def test_manual_failed_pin_releases_every_owned_page(self):
        locker = Locker(limit=128*1024)
        regions = []
        def factory(size):
            region = _AddressRange(size); regions.append(region); return region
        with self.assertRaises(MemoryError):
            HostMemoryPool(MiB, locker=locker, block_bytes=64*1024, region_factory=factory)
        self.assertEqual(locker.locked, 0)
        self.assertTrue(locker.closed)
        self.assertEqual(regions[0].address, 0)

    def test_auto_keeps_only_actually_granted_prefix(self):
        locker = Locker(limit=160*1024)
        p = HostMemoryPool(MiB, automatic=True, locker=locker, block_bytes=64*1024)
        self.assertEqual(p.capacity, 160*1024)
        self.assertEqual(p.available_bytes, p.capacity)
        self.assertIsNotNone(p.last_admission_error)
        p.close()
        self.assertEqual(locker.locked, 0)

    def test_live_admission_stops_auto_and_rolls_back_manual(self):
        for automatic in (False,True):
            locker=Locker()
            kwargs=dict(locker=locker,block_bytes=64*1024,automatic=automatic,
                        admit_bytes=lambda capacity,size:capacity+size<=128*1024)
            if automatic:
                p=HostMemoryPool(MiB,**kwargs)
                self.assertEqual(p.capacity,128*1024)
                p.close()
            else:
                with self.assertRaises(MemoryError):HostMemoryPool(MiB,**kwargs)
            self.assertEqual(locker.locked,0)

    def test_reuse_coalescing_and_data_are_disjoint(self):
        p = HostMemoryPool(16*1024, locker=Locker())
        a, b, c = [p.buffer(4096) for _ in range(3)]
        addresses = [ctypes.addressof(x) for x in (a,b,c)]
        self.assertEqual(len(set(addresses)), 3)
        a[0], b[0], c[0] = 11, 22, 33
        self.assertEqual((a[0],b[0],c[0]), (11,22,33))
        del a,b; gc.collect()
        large = p.buffer(8192)
        self.assertEqual(ctypes.addressof(large), addresses[0])
        self.assertEqual(c[0], 33)
        self.assertGreater(p.stats()['reuse_count'], 0)
        del c,large;gc.collect();p.close()
        self.assertTrue(p.stats()['backing_released'])

    def test_alias_delays_reuse_and_backing_destruction(self):
        p = HostMemoryPool(4096, locker=Locker())
        a = p.buffer(4096)
        alias = memoryview(a)
        del a;gc.collect()
        with self.assertRaises(PoolExhausted):
            p.buffer(1)
        p.close()
        self.assertFalse(p.stats()['backing_released'])
        del alias;gc.collect()
        self.assertTrue(p.stats()['backing_released'])

    def test_dma_memory_is_reclaimed_only_after_all_stream_fence(self):
        locker = Locker(dma=True)
        p = HostMemoryPool(4096, locker=locker)
        a = p.buffer(4096);address=ctypes.addressof(a)
        del a;gc.collect()
        self.assertEqual(p.available_bytes, 0)
        self.assertEqual(p.stats()['pending_dma_bytes'], 4096)
        b = p.buffer(4096)
        self.assertEqual(locker.syncs, 1)
        self.assertEqual(ctypes.addressof(b), address)
        del b;gc.collect();p.close()
        self.assertEqual(locker.locked, 0)

    def test_fixed_capacity_never_silently_allocates_another_buffer(self):
        p = HostMemoryPool(4096, locker=Locker())
        a = p.buffer(4096)
        with self.assertRaises(PoolExhausted):p.buffer(64)
        self.assertEqual(p.stats()['allocated_bytes'], 4096)
        del a;gc.collect();p.close()

    def test_thousands_of_dma_leases_reclaim_in_one_conserved_arena(self):
        p=HostMemoryPool(MiB,locker=Locker(dma=True))
        blocks=[p.buffer(64) for _ in range(4096)]
        self.assertEqual(p.stats()['used_bytes'],4096*64)
        del blocks;gc.collect()
        stats=p.stats()
        self.assertEqual(stats['used_bytes']+stats['pending_dma_bytes']+stats['free_bytes'],p.capacity)
        p.reclaim()
        self.assertEqual(p._free,[(0,p.capacity)])
        self.assertEqual(p.stats()['used_bytes'],0)
        p.close()

    def test_parallel_clients_keep_budget_and_ownership(self):
        p = HostMemoryPool(64*1024, locker=Locker())
        errors = []
        def client(seed):
            rng = random.Random(seed)
            try:
                for _ in range(100):
                    size = rng.randint(1, 512)
                    a = p.buffer(size)
                    a[0] = seed
                    self.assertEqual(a[0], seed)
                    del a
            except Exception as exc:
                errors.append(exc)
        threads=[threading.Thread(target=client,args=(n,)) for n in range(8)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertEqual(errors, [])
        self.assertEqual(p.available_bytes, p.capacity)
        p.close()

    @unittest.skipUnless(os.name=='nt', 'Live Windows VirtualLock test')
    def test_windows_real_physical_lock_and_release(self):
        p=HostMemoryPool(64*1024,block_bytes=16*1024)
        self.assertEqual(p.stats()['backend'], 'windows_virtual_lock')
        self.assertEqual(p.stats()['physically_locked_bytes'], 64*1024)
        a=p.buffer(4096);a[0]=55;self.assertEqual(a[0],55)
        del a;gc.collect();p.close()
        self.assertEqual(p.stats()['physically_locked_bytes'],0)

    @unittest.skipUnless(os.name=='nt', 'Live overlapping Windows pool lifetimes')
    def test_windows_old_borrowed_pool_and_new_pool_share_process_lock_quota(self):
        old=HostMemoryPool(2*MiB)
        alias=old.buffer(4096)
        old.close()
        new=HostMemoryPool(2*MiB)
        self.assertEqual(new.stats()['physically_locked_bytes'],2*MiB)
        new.close()
        self.assertFalse(old.stats()['backing_released'])
        del alias;gc.collect()
        self.assertTrue(old.stats()['backing_released'])


def test_deferred_dma_recycling_keeps_a_contiguous_io_workspace():
    from collections import deque
    from quintessentia_cli.host_memory_pool import HostMemoryPool, MiB
    class DeferredLocker:
        name, cuda_registered = 'test_deferred_fence', True
        def lock(self, address, size): pass
        def unlock(self, address, size): pass
        def synchronize(self): pass
        def close(self): pass
    pool = HostMemoryPool(64*MiB, locker=DeferredLocker())
    cache = deque()
    try:
        workspace = pool.buffer(MiB, tag='weight_reader')
        persistent = pool.buffer(MiB, tag='host_cache')
        assert pool.stats()['reuse_count'] == 0
        del workspace, persistent
        pool.reclaim()
        for index in range(300):
            temporary = pool.buffer((1+index%6)*MiB, tag='weight_reader')
            cache.append(pool.buffer(MiB, tag='host_cache'))
            if len(cache)>16:
                cache.popleft()
            del temporary
            if index%9==8:
                workspace = pool.buffer(24*MiB, tag='direct_io')
                del workspace
    finally:
        cache.clear()
        pool.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
