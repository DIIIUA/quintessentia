"""Bind operator shape to the shared premise without adding KV positions."""
from contextvars import copy_context
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli.event_read import PathRead, private_chunks
from src import binary_halving_q1 as q1
from test_adjacent_read import run
from test_pause_resume import engine
from test_witness_read import EVENT, Q, setup_runtime


def test_private_partition_preserves_order_and_exact_endpoints():
    for total in range(1, 25):
        for cap in (1, 4, 7, 17, 50):
            for split in (None, *range(1, total)):
                chunks = list(private_chunks(total, cap, split))
                assert all(0 < b-a <= cap for a,b in chunks)
                assert [i for a,b in chunks for i in range(a,b)] == list(range(total))
                if split is not None:
                    assert split in [b for _,b in chunks]
                    assert [c for c in chunks if c[1] <= split] == list(private_chunks(split, cap))
    for args in ((0,1), (1,0), (8,3,0), (8,3,8), (8,3,-1)):
        with pytest.raises(ValueError):
            list(private_chunks(*args))


def test_projection_lifetime_even_when_cancelled():
    for args in ((0,4), (9,8)):
        with pytest.raises(ValueError), q1.prefix_matrix_scope(*args):
            pass
    with q1.prefix_matrix_scope(7,32) as outer:
        with pytest.raises(InterruptedError), q1.prefix_matrix_scope(10,32) as inner:
            ctx = copy_context()
            assert q1._PREFIX_MATRIX.get() is inner
            raise InterruptedError
        assert not ctx.run(q1._PREFIX_MATRIX.get).active
        assert q1._PREFIX_MATRIX.get() is outer and outer.active
    assert q1._PREFIX_MATRIX.get() is None and not outer.active


def test_host_ids_get_the_plan_and_cancel_without_committing():
    observed = []
    def stop(ids, **kw):
        plan = q1._PREFIX_MATRIX.get()
        assert (plan.rows, plan.capacity) == (5, 16)
        assert ids.tolist() == [[3, 4, 5, 6, 7]]
        assert kw['cache_position'].tolist() == list(range(19, 24))
        observed.append(plan)
        raise InterruptedError
    view = SimpleNamespace(local=SimpleNamespace(cursor=19, capacity=64, returning=lambda: True,
                           root_positions=16), adjacent=False, chunk=16, path_positions=0,
                           cache=object(), prefill_policy='matrix', shared_positions=3, extra_tokens=5,
                           row_calls=0, path_ids=(3,4,5,6,7))
    primary = SimpleNamespace(cursor=19, user_span=SimpleNamespace(start=3,end=19))
    runtime = SimpleNamespace(engine=SimpleNamespace(_forward_step=stop))
    with pytest.raises(InterruptedError):
        PathRead.extend(view, runtime, primary, torch.ones(1,1,dtype=torch.long),
                        object(), dict(prefill=True))
    assert len(observed) == 1 and not observed[0].active and q1._PREFIX_MATRIX.get() is None
    assert view.row_edits == () and view.local.cursor == 19


def test_verified_cut_on_both_sides_and_isolation(engine, monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer = engine._contact_develop_transfer = True
    engine._common_develop_transfer = engine._directed_develop_transfer = True
    engine._grounded_develop_transfer = True
    step = engine.engine._forward_step
    plans = []
    def record(ids, *args, **kwargs):
        plan = q1._PREFIX_MATRIX.get()
        if plan is not None:
            assert ids.device.type == 'cpu' and ids.shape == (1, plan.rows)
            assert plan.capacity > plan.rows and plan.active and kwargs['prefill']
            plans.append(plan)
        return step(ids, *args, **kwargs)
    monkeypatch.setattr(engine.engine, '_forward_step', record)
    cuts = set()
    for roles in (False, True):
        engine._roles_develop_transfer = roles
        length = set()
        for policy in ('boundary', 'matrix', 'natural'):
            engine._develop_prefill = policy
            plans.clear()
            result = run(engine, EVENT+Q)
            assert all(not plan.active for plan in plans)
            assert not plans or policy == 'matrix'
            assert q1._PREFIX_MATRIX.get() is None
            assert result['operator'] == ('role_centre_v25' if roles else 'grounded_centre_v24')
            stats = result['source_return']['conditional']
            assert stats['path_used']
            length.add(stats['path_positions'])
            if policy == 'natural':
                assert 'prefill_shape' not in stats
                continue
            shape = stats['prefill_shape']
            cuts.add(shape['shared'])
            assert 0 < shape['shared'] < stats['path_positions']
            assert shape['policy'] == policy
            assert shape['chunks'] >= (2 if policy == 'boundary' else 1)
            assert shape['projections'] == shape['extra_matrix_rows'] == 0
        assert len(length) == 1
    assert len(cuts) == 1
    assert not engine.engine._develop_source_history


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_projection_is_row_local_and_never_aligns_head(monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip('requires BF16')
    monkeypatch.setattr(q1, '_Q1_PREFILL_SCRATCH', {})
    gen = torch.Generator().manual_seed(186)
    w = (torch.randn((512,4096), generator=gen)/64).bfloat16().cuda()
    x = torch.randn((32,4096), generator=gen).bfloat16().cuda()
    packed, meta = q1.carve_q1_cubes_incremental(w, 5, root_bits=8)
    layer = q1.BinaryHalvingQ1Linear(4096,512,packed,meta,layer_idx=0,proj_name='q_proj')
    with torch.inference_mode():
        baseline = layer(x)
        for n in (1,7,8,19,31):
            with q1.prefix_matrix_scope(n,32) as plan:
                y = layer(x[:n])
                assert y.untyped_storage().nbytes() == y.numel()*y.element_size()
                assert torch.equal(y,baseline[:n])
                layer(x[:n+1])
                assert plan.calls == 1
        layer.proj_name = 'lm_head'
        plain = layer(x[:1])
        with q1.prefix_matrix_scope(1,32) as plan:
            assert torch.equal(layer(x[:1]),plain)
            assert plan.calls == 0
