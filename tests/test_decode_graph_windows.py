from collections import Counter
from types import SimpleNamespace

import src.dense_cudagraph_runner as graph_module


def fake_graph_types(monkeypatch, *, fail_mtp=False, allow_plain=True):
    events = []
    class Plain:
        @staticmethod
        def safe_target_seq(past,cursor,remaining):
            return cursor+4
        @staticmethod
        def can_use(*args,**kwargs):
            return allow_plain
        def __init__(self,u,past,*,max_seq,**kwargs):
            self.past,self.max_seq = past,max_seq
            self.max_drafts = 2
        def capture(self,token,cursor):
            self.last = cursor
            events.append(('capture',cursor))
        def close(self,*,sync_back):
            events.append(('close',self.last,sync_back))
            if sync_back:
                self.past.committed = self.last
    class MTP(Plain):
        @staticmethod
        def can_use(*args,**kwargs):
            return fail_mtp
        def capture(self,token,cursor):
            self.last = cursor
            raise MemoryError('injected capture pressure')
    monkeypatch.setattr(graph_module,'StaticDenseGraphRunner',Plain)
    monkeypatch.setattr(graph_module,'StaticDenseMTPGraphRunner',MTP)
    return events


def test_graph_rollover_commits_old_window_and_continues_graphs(monkeypatch):
    events = fake_graph_types(monkeypatch)
    counters = Counter()
    session = graph_module.RollingDenseGraphs(SimpleNamespace(max_drafts=2),counters)
    past = SimpleNamespace(committed=0)
    for cursor in range(10):
        mtp,plain = session.ensure(past,cursor,1,10-cursor,False)
        assert mtp is None and plain is not None
        plain.last = cursor+1
    session.close()
    assert [e for e in events if e[0]=='capture'] == [('capture',0),('capture',4),('capture',8)]
    assert [e for e in events if e[0]=='close'] == [('close',4,True),('close',8,True),('close',10,True)]
    assert past.committed == 10
    assert counters['cudagraph_window_rollovers'] == 2


def test_failed_mtp_capture_still_tries_plain_graph(monkeypatch):
    events = fake_graph_types(monkeypatch,fail_mtp=True)
    counters = Counter()
    session = graph_module.RollingDenseGraphs(SimpleNamespace(max_drafts=2),counters)
    mtp,plain = session.ensure(SimpleNamespace(),0,1,64,True)
    assert mtp is None and plain is not None
    assert counters['cudagraph_mtp_capture_failures'] == 1
    assert counters['cudagraph_plain_captures'] == 1
    assert ('close',0,False) in events
    assert session.events[-1]['route'] == 'plain'
    session.close()


def test_capture_unavailable_does_not_retry_for_every_token(monkeypatch):
    fake_graph_types(monkeypatch,allow_plain=False)
    counters = Counter()
    session = graph_module.RollingDenseGraphs(SimpleNamespace(max_drafts=2),counters)
    for cursor in range(64):
        assert session.ensure(SimpleNamespace(),cursor,1,100,False) == (None,None)
    assert counters['cudagraph_unavailable_attempts'] == 1


def test_long_offloaded_window_reports_segmented_limit_without_disabling_decode():
    for cursor, target in [(56900, 57444), (65484, 66028), (75992, 76536)]:
        counters = Counter()
        session = graph_module.RollingDenseGraphs(SimpleNamespace(engine=None), counters)
        past = SimpleNamespace(offloaded_kv_layer_count=7, layers=[])
        assert session.ensure(past, cursor, 1, 8192, True) == (None, None)
        event = session.events[-1]
        assert event["target_seq"] == target
        assert event.get("segmented_target_limit") == (65536 if target > 65536 else None)
        assert counters["cudagraph_segmented_over_limit"] == int(target > 65536)


def test_mtp_probe_failure_falls_back_to_plain(monkeypatch):
    fake_graph_types(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError('eligibility OOM')
    monkeypatch.setattr(graph_module.StaticDenseMTPGraphRunner, 'can_use', fail)
    counters = Counter()
    session = graph_module.RollingDenseGraphs(SimpleNamespace(max_drafts=2), counters)
    mtp, plain = session.ensure(SimpleNamespace(), 0, 1, 64, True)
    assert mtp is None and plain is not None
    assert counters['cudagraph_mtp_eligibility_failures'] == 1
    assert session.events[-1]['route'] == 'plain'
    session.close()


def test_plain_probe_failure_leaves_eager_decode_available(monkeypatch):
    fake_graph_types(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError('eligibility OOM')
    monkeypatch.setattr(graph_module.StaticDenseGraphRunner, 'can_use', fail)
    counters = Counter()
    session = graph_module.RollingDenseGraphs(SimpleNamespace(), counters)
    for cursor in range(64):
        assert session.ensure(SimpleNamespace(), cursor, 1, 100, False) == (None, None)
    assert counters['cudagraph_plain_eligibility_failures'] == 1
    assert counters['cudagraph_unavailable_attempts'] == 1
    assert 'eligibility OOM' in session.events[-1]['plain_error']
