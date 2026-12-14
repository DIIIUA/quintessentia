"""Content-free reasons for a prefix miss, independent of the public token ledger."""
import json
from test_pause_resume import engine, MESSAGES
from test_lan_server_cancel import _post, server


def test_trace_scoped_gateway(server, engine, tmp_path):
    srv,_=server(engine)
    headers={"X-Quintessentia-Gateway":"a"*32,"X-Quintessentia-Cache-Request":"null"}
    def turn(msgs,**opts):
        status,data=_post(srv.http_port,"/v1/chat/completions",
                          {"messages":msgs,"stream":False,"enable_thinking":False,"max_tokens":8,**opts},
                          headers=headers,timeout=40)
        assert status==200, data[:200]
        t=engine.last_metrics["prefix_trace"]
        assert "private-" not in json.dumps(t)
        return msgs+[{"role":"assistant","content":json.loads(data)["choices"][0]["message"]["content"]},
                     {"role":"user","content":"Continue now."}],t
    a,t=turn(MESSAGES)
    assert t["reason"]=="empty" and t["has_past"] and t["save_skip_reason"]=="none"
    b,t=turn(a)
    assert t["reason"]=="reused" and t["prior_fed"]>0
    b[0]={"role":"system","content":"Be concise. private-unique"}
    c,t=turn(b)
    assert t["reason"]=="history_changed"
    assert t["changed_message"]==0 and t["changed_role"]=="system" and t["system_common_chars"]==11
    assert t["common_prefix_tokens"]>0 and t["changed_field"]=="content"
    c[-2]["content"]="private-changed-answer"
    d,t=turn(c)
    assert t["reason"]=="assistant_changed"
    _,t=turn(d,use_session_cache=False)
    assert not t["effective_use_session_cache"] and t["save_skip_reason"]=="disabled_by_request"
    assert not engine.token_ledger.turns
    log=(tmp_path/"logs"/"server.log").read_text(encoding="utf-8")
    assert "req_use_session_cache_raw=null" in log
    assert "private-" not in log


def test_trace_prefill_plan(monkeypatch):
    from test_kv_capacity import test_host_limited_probe_can_be_realized_with_one_slot as exercise
    from quintessentia_cli import kv_offload
    plan = kv_offload.plan_kv_cache
    traces = []
    def measured(engine, tokens):
        engine._prefill_plan_trace = {}
        result = plan(engine, tokens)
        traces.append(engine._prefill_plan_trace)
        assert traces[-1]["prefill_planned_total_tokens"] == tokens
        return result
    monkeypatch.setattr(kv_offload, "plan_kv_cache", measured)
    exercise(monkeypatch)
    assert traces[0]["prefill_gpu_kv_layers"] == 1
    assert traces[0]["prefill_offloaded_kv_layers"] == 7
    assert traces[0]["prefill_free_vram_mib"] > 0 and traces[0]["prefill_chunk_cap"] > 0
