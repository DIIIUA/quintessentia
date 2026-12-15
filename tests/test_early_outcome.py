"""Independent value checks, temporal direction and an actual CPU stream."""
from types import SimpleNamespace

import pytest
import torch

from quintessentia_cli import early_outcome as early
from quintessentia_cli.early_outcome import PrefillOutcome, VerifiedOutcome, transport, unique_leader
from test_pause_resume import engine, MESSAGES


def test_directed_transport_and_ties():
    a = torch.tensor([5.0, 3.0, 0.0])
    b = torch.tensor([4.0, 4.1, 0.0])
    sa, sb = a.softmax(0).sqrt(), b.softmax(0).sqrt()
    forward = transport(a, b)
    assert torch.allclose(forward.norm(), torch.ones(()))
    assert torch.allclose(forward @ sb, sa @ sb)
    assert unique_leader(forward) == 1
    assert unique_leader(transport(b, a)) == 0
    assert torch.allclose(transport(b, b), sb)
    assert unique_leader(torch.tensor([1., 1., 0.])) is None
    assert unique_leader(torch.tensor([2., 3., float("nan")])) is None
    with pytest.raises(ValueError):
        transport(a, b[:2])


@pytest.mark.parametrize("response", [False, None, 1, "yes", True, RuntimeError("private")])
def test_check_single_attempt_only(response):
    seen = []

    def check(s):
        seen.append(s)
        if isinstance(response, Exception):
            raise response
        return response

    p = PrefillOutcome(VerifiedOutcome(check, "head"))
    tok = SimpleNamespace(decode=lambda *a, **kw: " 17")
    with p.capture(None):
        pass
    for i in range(2):
        result = p.propose(None, tok, torch.tensor([1., 2.]), set(), 1)
        assert result == (1 if response is True and i == 0 else None)
    assert seen == ["17"]
    assert "private" not in str(p.report())


def test_no_special_or_unavailable_candidate():
    for text in ("", "???", "\ufffd", "a\nb", "two words", "<think>", "\n42"):
        p = PrefillOutcome(VerifiedOutcome(lambda s: pytest.fail("invalid value"), "head"))
        with p.capture(None):
            pass
        tok = SimpleNamespace(decode=lambda *a, **kw: text)
        assert p.propose(None, tok, torch.tensor([1., 2.]), set(), 1) is None
    with pytest.raises(TypeError):
        VerifiedOutcome("function name")
    with pytest.raises(ValueError):
        VerifiedOutcome(str, "search")


def test_mismatched_projection_does_not_unlock():
    layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    m = SimpleNamespace(model=SimpleNamespace(layers=layers, norm=torch.nn.Identity()),
                        lm_head=torch.nn.Identity())
    p = PrefillOutcome(VerifiedOutcome(lambda x: pytest.fail("mismatch"), "transport"))
    with p.capture(m):
        for block in layers:
            block(torch.zeros(1, 2, 4))
    assert p.propose(m, None, torch.ones(4), set(), 1) is None
    assert p.reason == "operator_mismatch" and not p.frames
    assert not any(b._forward_hooks for b in layers)
    with pytest.raises(RuntimeError):
        with p.capture(m):
            layers[0](torch.zeros(1, 2, 4))
            raise RuntimeError("cancel forward")
    assert not p.frames and not any(b._forward_hooks for b in layers)


def test_cpu_contract_and_fallback(engine, monkeypatch):
    m = engine.engine.model
    initial = [len(b._forward_hooks) for b in m.model.layers]
    seen = []

    def run(**kw):
        events = list(engine.stream_chat(MESSAGES, enable_thinking=False, max_new_tokens=5, **kw))
        last = events[-1]
        assert last["type"] == "done"
        assert [len(b._forward_hooks) for b in m.model.layers] == initial
        assert "".join(e["text"] for e in events if e["type"] == "delta") == last["answer_text"]
        return last["answer_text"], last["metrics"]

    plain, base = run()
    assert "early_outcome" not in base
    normal, info = run(outcome=VerifiedOutcome(lambda v: False, "transport"))
    assert normal == plain
    assert not info["early_outcome"]["accepted"]
    assert info["generated_tokens"] == base["generated_tokens"]
    for opts in ({"temperature": 0.01, "seed": 3}, {"use_session_cache": True}, {"relation_mode": "develop"}):
        _, report = run(outcome=VerifiedOutcome(lambda x: pytest.fail("must bypass")), **opts)
        assert report["early_outcome"]["reason"] == "unsupported"

    # Exercise the complete approved return path deterministically on a random byte tokenizer.
    token = engine.tokenizer("A", add_special_tokens=False).input_ids[0]
    monkeypatch.setattr(early, "unique_leader", lambda _: token)
    answer, info = run(outcome=VerifiedOutcome(lambda v: seen.append(v) or v == "A", "transport"))
    status = info["early_outcome"]
    if engine.speculator is not None:
        assert status["reason"] == "unsupported" and not seen
        assert answer == plain
    else:
        assert seen == ["A"] and status["accepted"] and status["extra_heads"] == 3, (
            status, engine.plan.full_residency, engine.prefill_wavefront,
            bool(getattr(engine.engine, "progressive", None)), engine.fast_qwen)
        assert info["generated_tokens"] == 1 and info["decode_s"] == 0.0
        assert info["finish_reason"] == "verified_outcome" and not info["stopped_by_eos"]
        assert answer == "A"
        rejected, _ = run(outcome=VerifiedOutcome(lambda _: False))
        assert rejected == plain
    assert run()[0] == plain
