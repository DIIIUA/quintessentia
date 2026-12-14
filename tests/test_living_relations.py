"""Distinguish sampler influence, model identity and transport behaviour."""
import json
import pytest
import torch

from test_lan_server_cancel import FakeEngine, server, _post
from test_pause_resume import engine, MESSAGES, OPTIONS
from quintessentia_cli.unified_runtime import SamplingConfig, sample_next_token
from src.relational_state import TurnRelations
from src.general_speculation import verify_stochastic_speculative_rows


def trained():
    r = TurnRelations([0])
    r.seed([1,2,1,2,0, 3,4,3,4,0, 5,6,5])
    return r


def test_new_binding_transfers_without_rewriting_model_or_self_confirming():
    scores = torch.tensor([-5., -2., -3., -2., -0., 1., .8])
    baseline = scores.clone().view(torch.uint8)
    r = trained()
    assert r.proposal() == (6, 3., 3)
    assert sample_next_token(scores, [], None) == 5
    assert sample_next_token(scores, [], None, relations=r) == 6
    assert r.stats()["greedy_changed"] == 1
    assert torch.equal(scores.view(torch.uint8), baseline)
    assert list(r.history)[-1] == 6
    # A changed choice counts as contrary evidence. Never count it as a hit.
    r.seed([0,7,8,7])
    assert r.proposal() == (8, 1.5, 3)
    r.commit(8, 7)
    r.seed([0,9,10,9])
    assert r.proposal() is None


def test_shared_boundary_can_change_local_conclusion():
    r = TurnRelations([0])
    # Local aba -> b, enclosing cabab -> c. Neither copies a former ID.
    for i in range(1, 25, 2):
        r.seed([i, i+1, i, i+1, 0])
    for c in (30, 40):
        r.seed([c, c+1, c+2, c+1, c+2, c, 0])
    r.seed([50,51,52,51,52])
    assert r.proposal() is None
    r.seed([0])
    for c in (60, 70):
        r.seed([c,c+1,c+2,c+1,c+2,c,0])
    r.seed([50,51,52,51,52])
    assert r.proposal() == (50, 3., 5)
    r.seed([0,52,51,52])
    assert r.proposal()[0] == 51


def test_repeated_binding_and_replayed_answer_do_not_create_support():
    r = TurnRelations([0])
    r.seed([1,2,1,2,0]*30, [3,4,3,4,0,5,6,5])
    assert r.proposal() is None
    r.seed([0,3,4,3,4,0,5,6,5])
    assert r.proposal()[0] == 6
    r.commit(0, 0)
    assert not r.history and r.proposal() is None
    r = TurnRelations(limit=4)
    r.seed(([1,1,2,1,3,1,4,4,4,5,6,1,6]*200))
    assert r.position == 2048 and len(r.history) == 33 and len(r.rules) == 4


@pytest.mark.parametrize("cfg", [None, SamplingConfig(repetition_penalty=1.1)])
def test_no_override_eos_or_strong_model_or_mask(cfg):
    for winner in (0, 5):
        s = torch.zeros(7)
        s[winner] = .1 if winner == 0 else 4.
        assert sample_next_token(s, [2], cfg, relations=trained()) == winner
    s[6] = -torch.inf
    s[5] = .1
    assert sample_next_token(s, [], cfg, relations=trained()) == 5


def test_probabilities_and_control_mass_survive_filtering():
    p = torch.tensor([.1,0.,0.,0.,0.,.5,.4])
    before = p.clone()
    new, teacher = trained().distribution(p)
    assert torch.equal(before, p) and teacher == 5
    assert new[0] == p[0] and new[6] > new[5] and torch.isclose(new.sum(), torch.tensor(1.))
    ids = torch.tensor([5,6,0])
    small, teacher = trained().distribution(p[ids], ids)
    assert teacher == 5 and torch.allclose(small, new[ids])
    for cfg in [SamplingConfig(temperature=1, top_k=1), SamplingConfig(temperature=1, top_p=.1)]:
        r = trained()
        assert sample_next_token(p.log(), [], cfg, relations=r) == 5
        assert r.steps == 1 and r.reweighted == 0


def test_mtp_rejects_without_observing_draft_or_unused_suffix():
    p = torch.tensor([0.,0.,0.,0.,0.,.55,.45])
    q = torch.tensor([0.,1.,0.,0.,0.,0.,0.])
    r = trained()
    out, accepted, _ = verify_stochastic_speculative_rows(
        p.log().repeat(1, 3, 1), [1, 1], [q, q], gen_history=[], eos={0},
        sampling_cfg=SamplingConfig(temperature=1), stop_on_eos=True,
        rng=torch.Generator().manual_seed(0), relations=r)
    assert accepted == 0 and len(out) == r.steps == r.reweighted == 1
    assert list(r.history) == [5,6,5,out[0]] and out[0] in [5,6]


def test_mtp_uses_modified_target_before_acceptance():
    p = torch.tensor([0.,0.,0.,0.,0.,.55,.45])
    q = torch.tensor([0.,0.,0.,0.,0.,1.,0.])
    draw = float(torch.rand((), generator=torch.Generator().manual_seed(0)))
    assert .55/(.55+3*.45) < draw < .55
    for r, expected in [(None, 1), (trained(), 0)]:
        out, accepted, _ = verify_stochastic_speculative_rows(
            p.log().repeat(1, 2, 1), [5], [q], gen_history=[], eos={0},
            sampling_cfg=SamplingConfig(temperature=1), stop_on_eos=True,
            rng=torch.Generator().manual_seed(0), relations=r)
        assert accepted == expected
        if r:
            assert out == [6] and r.steps == 1


def test_actual_engine_modes_and_isolation(engine):
    def run(**kw):
        events = list(engine.stream_chat(MESSAGES, **{**OPTIONS, "use_session_cache":False, **kw}))
        assert engine._turn_relations is None
        return events[-1]
    before = run()
    assert before["metrics"]["relations"] == {"mode":"original"}
    enabled = run(relation_mode="develop")
    assert enabled["metrics"]["relations"]["steps"] == OPTIONS["max_new_tokens"]
    after = run(relation_mode="original")
    assert after["answer_text"] == before["answer_text"]
    it = engine.stream_chat(MESSAGES, relation_mode="develop", **OPTIONS)
    next(it)
    it.close()
    assert engine._turn_relations is None and run()["metrics"]["relations"]["mode"] == "original"
    assert run(compaction=True, relation_mode="develop")["metrics"]["relations"]["reason"] == "compaction"
    with pytest.raises(ValueError, match="relation_mode"):
        run(relation_mode="typo")


def test_http_mode_is_explicit_per_request(server):
    received = []
    class Probe(FakeEngine):
        def stream_chat(self, messages, relation_mode="original", **kwargs):
            received.append(relation_mode)
            yield from super().stream_chat(messages, **kwargs)
    srv, _ = server(Probe(step_s=0))
    body = dict(messages=MESSAGES, max_tokens=2)
    def call(**kw):
        return _post(srv.http_port, "/v1/chat/completions", {**body, **kw})[0]
    for invalid in (True, None, "active", ["develop"]):
        assert call(quintessentia_relation_mode=invalid) == 400
    assert call(quintessentia_relation_mode="develop", stream=True) == 200
    assert call() == 200
    assert received == ["develop","original"]


def test_relation_modes_cli(monkeypatch):
    from quintessentia_cli.cli import build_parser
    monkeypatch.delenv("QUINTESSENTIA_RELATION_MODE", raising=False)
    parser = build_parser()
    for command in ("serve", "chat"):
        assert parser.parse_args([command, "--model", "test"]).relation_mode == "original"
        args = parser.parse_args([command, "--model", "test", "--relation-mode", "develop"])
        assert args.relation_mode == "develop"


def test_tiled_desktop_launcher_defaults_only_serve(monkeypatch):
    from quintessentia_cli.cli import build_parser
    monkeypatch.setenv("QUINTESSENTIA_GRAPH_ATTENTION", "tiled")
    monkeypatch.setenv("QUINTESSENTIA_RELATION_MODE", "develop")
    parser = build_parser()
    server = parser.parse_args(["serve", "--model", "test"])
    assert (server.graph_attention, server.relation_mode) == ("tiled", "develop")
    assert parser.parse_args(["serve", "--relation-mode", "original"]).relation_mode == "original"
    assert parser.parse_args(["chat", "--model", "test"]).relation_mode == "original"
    for value in ("true", "original", "typo", ""):
        monkeypatch.setenv("QUINTESSENTIA_RELATION_MODE", value)
        assert build_parser().parse_args(["serve"]).relation_mode == "original"


def test_no_automatic_transfer_to_other_modes(engine):
    engine.relation_mode = "develop"
    kwargs = {**OPTIONS, "use_session_cache":False}
    assert list(engine.stream_chat(MESSAGES, **kwargs))[-1]["metrics"]["relations"]["mode"] == "develop"
    assert list(engine.stream_chat(MESSAGES, relation_mode="original", **kwargs))[-1]["metrics"]["relations"] == {"mode":"original"}
    tools = [{"type":"function", "function":{"name":"example", "parameters":{"type":"object","properties":{}}}}]
    for extra in (dict(tools=tools), dict(tool_choice="none"), dict(tools=tools, tool_choice="auto")):
        report = list(engine.stream_chat(MESSAGES, **extra, **kwargs))[-1]["metrics"]["relations"]
        assert report["mode"] == "develop" and report["path"] == "residual_stream_v1"
        assert "reason" not in report and report["sampler_override"] is False
    report = list(engine.stream_chat(MESSAGES, tools=tools, relation_mode="original", **kwargs))[-1]["metrics"]["relations"]
    assert report == {"mode": "original"}
    summary = list(engine.stream_chat(MESSAGES, compaction=True, **kwargs))[-1]["metrics"]["relations"]
    assert summary == {"mode": "original", "requested": "develop", "reason": "compaction"}
    assert engine._turn_relations is None


def test_tools_and_returned_result_preserve_requested_decoder_over_http(engine, server):
    srv, _ = server(engine)
    tools = [{"type":"function", "function":{"name":"lookup", "parameters":{"type":"object","properties":{}}}}]
    messages = [{"role":"user","content":"Look up the status."}]
    call = {"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}
    continued = messages + [
        {"role":"assistant","content":None,"tool_calls":[call]},
        {"role":"tool","tool_call_id":"call_1","content":"available"},
    ]
    for default, override, stream, history, choice in [
        ("original","develop",True,messages,"auto"),
        ("original","develop",False,continued,"none"),
        ("develop",None,True,continued,"auto"),
        ("develop","original",False,messages,"auto"),
        ("original",None,False,continued,"auto"),
    ]:
        engine.relation_mode = default
        body = dict(messages=history, tools=tools, tool_choice=choice,
                    stream=stream, enable_thinking=False, max_tokens=3, use_session_cache=True)
        if override is not None:
            body["quintessentia_relation_mode"] = override
        status, raw = _post(srv.http_port, "/v1/chat/completions", body, timeout=30)
        assert status == 200
        payload = (next(json.loads(line[6:]) for line in raw.splitlines()
                        if line.startswith(b"data: ") and b"quintessentia_metrics" in line)
                   if stream else json.loads(raw))
        stats = payload["quintessentia_metrics"]["relations"]
        assert stats["mode"] == (override or default)
        if stats["mode"] == "develop":
            assert stats["path"] == "residual_stream_v1" and "reason" not in stats
        assert engine._turn_relations is None


def test_real_server_isolation(engine, server):
    srv, _ = server(engine)
    for mode in ("develop", None, "original"):
        body = dict(messages=MESSAGES, max_tokens=3, stream=mode=="develop",
                    enable_thinking=False, use_session_cache=False)
        if mode:
            body["quintessentia_relation_mode"] = mode
        status, raw = _post(srv.http_port, "/v1/chat/completions", body)
        assert status == 200
        if body["stream"]:
            result = next(json.loads(row[6:]) for row in raw.splitlines()
                          if row.startswith(b"data: ") and b"quintessentia_metrics" in row)
        else:
            result = json.loads(raw)
        stats = result["quintessentia_metrics"]["relations"]
        assert stats["mode"] == (mode or "original")
        if mode == "develop":
            assert stats["steps"] == result["usage"]["completion_tokens"]
        assert engine._turn_relations is None


def test_surprise_on_the_same_axis_can_reverse_the_decision():
    from src.relational_state import Evidence
    evidence = Evidence()
    for i, target in enumerate((0, 0, 1, 1, 1)):
        evidence.observe((i,), target, (i+1)*6, 5)
        if i == 1:
            assert evidence.resolve((99,)) == (0, 3.0)
        if i == 3:
            assert evidence.resolve((99,)) is None
    assert evidence.resolve((99,))[0] == 1
    # A third outcome provides no evidence for either rule.
    evidence.observe((11,), -1, 36, 5)
    assert evidence.resolve((99,)) is None
