import pytest
import torch

from quintessentia_cli.source_relation import resolve
from quintessentia_cli.develop_root import locate_user
from quintessentia_cli.tool_calling import apply_chat_template_with_tools
from src.source_attention import restrict
from test_pause_resume import engine, OPTIONS


def records(rule="Use only the assistant record.", earlier="north", later="east"):
    return [
        dict(role="system", content="Reply briefly."),
        dict(role="user", content=f"key={earlier}; port=32"),
        dict(role="assistant", content="port=32; key=west"),
        dict(role="user", content=f"key={later}"),
        dict(role="assistant", content="OK."),
        dict(role="user", content=rule + "\nWhat is the key?"),
    ]


def test_provenance_is_not_recency_or_frequency():
    for cue, indices in [
        ("first", [1]), ("last", [3]), ("assistant", [2]),
        ("first user", [1]), ("last assistant", [2]),
    ]:
        r = resolve(records(f"Use only the {cue} record."))
        assert r.state == "resolved"
        assert [a.row for a in r.admissible] == indices
        assert len(r.excluded) == 2
    both = resolve(records("Use only the user record.", later="north"))
    assert [a.row for a in both.admissible] == [1, 3]
    assert [a.row for a in both.excluded] == [2]
    separate = resolve(records("Use only the assistant record.\nUse only the last record."))
    assert separate.state == "empty" and not separate.excluded
    assert resolve(records("Use only the user record.")).state == "ambiguous"
    assert resolve(records(earlier="west", later="west")).state == "agreement"


@pytest.mark.parametrize("change", [
    {"role":"assistant", "content":"Use only the first record."},
    {"role":"user", "content":"Forget the previous value."},
    {"role":"user", "content":"key=north; key=west"},
    {"role":"user", "content":"If key=west, continue."},
    {"role":"user", "content":"Key=south"},
    {"role":"user", "content":"price=5.61"},
    {"role":"user", "content":"Maybe key=west"},
    {"role":"user", "content":"«key=south»"},
    {"role":"tool", "content":"key=south"},
    {"role":"assistant", "content":"key=south", "tool_calls":[{}]},
])
def test_refuse_uncertain_history(change):
    rows = records()
    rows.insert(2, change)
    assert not resolve(rows).excluded


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.bfloat16])
def test_mask_never_writes_history_or_reopens_a_key(dtype):
    original = torch.ones((1,1,3,11), dtype=torch.bool).tril_(8)
    x = torch.zeros((1,3,64))
    original[...,0] = False
    mask = original if dtype == torch.bool else torch.zeros_like(original, dtype=dtype).masked_fill_(~original, -torch.inf)
    copy = mask.clone()
    result = restrict(mask, x, 8, ((1,3),(6,8)))
    assert torch.equal(mask, copy)
    expected = original.clone()
    expected[...,1:3] = expected[...,6:8] = False
    assert torch.equal(expected, result if dtype == torch.bool else result == 0)
    assert restrict(None,x,8,((1,3),)) is None
    assert restrict(mask,x,8,((1,9),)) is None
    assert restrict(mask[...,1:],x,8,((1,3),)) is None


def test_real_addresses_after_render(engine):
    tok = engine.tokenizer
    rows = records(later="north")
    text = apply_chat_template_with_tools(tok, rows, enable_thinking=False)
    ids = tok(text, add_special_tokens=False).input_ids
    def get(ids):
        return locate_user(tok,rows,ids,thinking=False,tools=None,choice=None,linked=True)
    plan = get(ids).source
    assert plan.state == "resolved"
    assert [tok.decode(ids[a:b]).strip() for a,b in plan.blocked] == ["key=north", "key=north"]
    assert get([ids[0]+1]+ids[1:]).source.state == "unverified"


def test_cached_answer_is_not_a_new_questions_premise(engine):
    engine._shared_develop_transfer = engine._coupled_develop_transfer = True
    engine._linked_develop_transfer = engine._rooted_develop_transfer = True
    def run(rows, mode):
        return list(engine.stream_chat(rows, relation_mode=mode, **OPTIONS))[-1]
    msg = records()
    first = run(msg, "develop")
    history = first["metrics"]["relations"]["history"]
    assert history["operator"] == "linked_centre_v8"
    assert history["source_return"]["state"] == "resolved"
    assert history["source_return"]["applied"] > 0
    new = msg+[dict(role="assistant",content=first["answer_text"]), dict(role="user",content="What is the port?")]
    nxt = run(new, "develop")
    assert nxt["metrics"]["cached_prefix_tokens"] == 0
    assert nxt["metrics"]["relations"]["history"]["source_return"]["applied"] == 0
    assert not run(msg, "original")["metrics"]["relations"].get("history")


def test_cancel_resume_keeps_only_this_question(engine):
    from quintessentia_cli.unified_runtime import GenerationCancelled
    engine._shared_develop_transfer = engine._coupled_develop_transfer = True
    engine._linked_develop_transfer = engine._rooted_develop_transfer = True
    attentions = [b.self_attn for b in engine.engine.model.model.layers]
    before = [len(a._forward_pre_hooks) for a in attentions]
    req = records()
    opts = dict(OPTIONS, relation_mode="develop", temperature=0., seed=19)
    reference = list(engine.stream_chat(req, **opts))[-1]
    engine.reset_session()

    def stop():
        return getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32

    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(req, pause_id="p", cancel_check=stop, **opts))
    assert before == [len(a._forward_pre_hooks) for a in attentions]
    carried = engine._paused_turn.cache
    assert carried.develop_user_span.source.blocked
    assert not engine.can_resume_turn("p",records("Read only the user record."),False,None,None,None)
    count = len(carried.fed)
    done = list(engine.stream_chat(req, resume_id="p", **opts))[-1]
    assert done["metrics"]["cached_prefix_tokens"] == count > 0
    assert done["answer_text"] == reference["answer_text"]
    assert done["metrics"]["relations"]["history"]["source_return"]["applied"] > 0
    assert before == [len(a._forward_pre_hooks) for a in attentions]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_actual_sdpa_conditional_read_and_mask_aliasing():
    # The first two values activate different coordinates. A late, large
    # value must remain causally unavailable in the first query row.
    q = torch.zeros(1, 1, 2, 8, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 4, 8, device=q.device, dtype=q.dtype)
    v = k.clone()
    v[0,0,0,0], v[0,0,1,1], v[0,0,3,2] = 2, 4, 12
    mask = torch.ones(1,1,2,4,device=q.device,dtype=torch.bool).tril_(2)
    f = torch.nn.functional.scaled_dot_product_attention
    y = f(q, k, v, attn_mask=mask)
    for withheld in [0,1]:
        conditional = restrict(mask, q[:,0], 2, ((withheld,withheld+1),))
        y2 = f(q, k, v, attn_mask=conditional)
        assert y2[0,0,0,withheld] == y2[0,0,0,2] == 0
        assert y2[0,0,0,1-withheld] > y[0,0,0,1-withheld] > 0
        assert y2[0,0,1,2] > 0
    assert torch.equal(y, f(q,k,v,attn_mask=mask))
