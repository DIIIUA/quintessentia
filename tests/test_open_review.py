"""Open conversation review. No model downloads or CUDA required."""

from types import SimpleNamespace as NS
import json

import pytest
import torch
from transformers import cache_utils as cu

from quintessentia_cli.open_review import Decline, OpenReview, _copy_boundary, resolve
from quintessentia_cli.paused_turn import PausePoint
from quintessentia_cli.unified_runtime import GenerationCancelled, QuintessentiaUnifiedEngine


class Text:
    all_special_ids = [0, 1]
    chat_template = "test"

    def apply_chat_template(self, messages, **kwargs):
        return "|".join(m["content"] for m in messages) + "|"

    def encode(self, s, **kwargs):
        return [2] if s == "</think>" else list(map(ord, s))

    def decode(self, ids, **kwargs):
        return "".join("</think>" if x == 2 else chr(x) for x in ids)


def cache():
    c = cu.DynamicCache()
    x = torch.ones(1, 1, 3, 4)
    c.update(x, x.clone(), 0)
    return c


def review(**kwargs):
    u = NS(
        tokenizer=Text(),
        engine=NS(
            device=torch.device("cpu"),
            config=dict(hidden_size=4, num_hidden_layers=1, num_attention_heads=1),
        ),
        _effective_eos_token_ids=lambda: {0},
        open_review_tokens=96,
        prefill_chunk_tokens=7,
        _kv_chunk_cap=5,
        speculator=None,
        captured={"keep": True},
        _pause_point=PausePoint(),
    )
    opts = dict(
        prompt_size=3,
        limit=2048,
        output_limit=96,
        opened=False,
        policy="selective",
        check=lambda phase: None,
    )
    return OpenReview(u, **dict(opts, **kwargs))


def scene(r, ids, *, live=False, groups=None):
    original = cache()
    final = dict(kind="final_state", past=original, all_ids=[7, 8, 9] + ids, decode_s=1)

    def events():
        r.capture(original)
        for chunk in groups or [ids]:
            yield {"kind": "tokens", "new_ids": chunk}
        yield final

    return r.stream(events(), live)


def unpack(events):
    out = list(events)
    assert out[-1]["kind"] == "final_state"
    return [i for e in out[:-1] for i in e["new_ids"]], out[-1]


def script(r, *responses):
    queue = iter(responses)
    calls = []

    def predict(ids, budget, *, label=False):
        calls.append((r._decode(ids), budget))
        x = next(queue)
        if isinstance(x, BaseException):
            raise x
        return x if label else r._encode(x)

    r._predict = predict
    return calls


@pytest.mark.parametrize(
    "votes, status",
    [
        ("AB", "retain"),
        ("BA", "replace"),
        ("AA", "order_sensitive"),
        ("BB", "order_sensitive"),
        ("AX", "undecided"),
        ("XB", "undecided"),
        ("XX", "undecided"),
        ("?A", "undecided"),
    ],
)
def test_blind_check_is_not_an_additional_vote(votes, status):
    r = review()
    calls = script(r, "my-test", "F", "my-fix", *votes)
    ids = r._encode("my-draft") + [0]
    answer, final = unpack(scene(r, ids))
    assert resolve(*votes) == r.metrics["status"] == status
    assert r.metrics["changed"] == (votes == "BA")
    assert answer == (r._encode("my-fix") + [0] if votes == "BA" else ids)
    assert final["all_ids"] == [7, 8, 9] + answer
    assert all("my-draft" not in prompt for prompt, _ in calls[0:3:2])
    assert "my-test" not in calls[0][0] and "my-test" in calls[2][0]
    assert json.loads(calls[1][0].split("|")[0]) == {"test": "my-test", "reply": "my-draft"}
    assert r.metrics["finding"] == "suspected_failure"
    for (request, n), values in zip(calls[3:], [("my-draft", "my-fix"), ("my-fix", "my-draft")]):
        assert n == 1 and "my-test" not in request
        assert json.loads(request.split("|")[0]) == dict(zip("AB", values))
    assert "my-" not in json.dumps(r.metrics)
    assert r.root is None and r.u.engine._auxiliary_depth == 0


@pytest.mark.parametrize(
    "steps,status",
    [
        (["X"], "no_test"),
        (["ok", "F", "old"], "unchanged"),
        (["ok", "P"], "test_passed"),
        (["ok", "X"], "test_inconclusive"),
        (["ok", "?"], "test_inconclusive"),
        (["ok", "F", "<think>uh"], "unsafe_text"),
        (["ok", "F", "<tool_call>"], "unsafe_text"),
        (["ok", "F", "\ufffd"], "unsafe_text"),
        (["ok", "F", Decline("incomplete_revision")], "incomplete_revision"),
        ([torch.OutOfMemoryError()], "review_oom"),
    ],
)
def test_declines_preserve_original(steps, status):
    r = review()
    script(r, *steps)
    ids = r._encode("old") + [0]
    answer, final = unpack(scene(r, ids, live=True))
    assert answer == ids and final["past"] is not None
    assert not r.metrics["changed"] and r.metrics["status"] == status
    assert r.root is None


def test_native_chunk_boundary_thinking_and_session_commit():
    r = review(opened=True)
    prefix = r._encode("thought-417") + [2]
    body = r._encode("old") + [0]
    calls = script(r, "hypothesis", "F", "new", "B", "A")
    seen = []

    def forward(ids, past_key_values, cache_position, **kw):
        assert r.u.engine._auxiliary_depth == 1
        assert ids.shape[1] <= 5
        assert cache_position[0].item() == 3 + len(seen)
        seen.extend(ids[0].tolist())
        x = torch.ones(1, 1, ids.shape[1], 4)
        past_key_values.update(x, x, 0)
        return None, past_key_values

    r.u.engine._forward_step = forward
    result, final = unpack(
        scene(r, prefix + body, live=True, groups=[prefix[:-1], [2, body[0]], body[1:]])
    )
    assert all("thought-417" not in prompt for prompt, _ in calls)
    assert seen == prefix + r._encode("new")
    assert result == seen + [0] == final["all_ids"][3:]
    assert final["past"].get_seq_length() == final["consumed_tokens"] == 3 + len(seen)
    assert r.metrics["commit_positions"] == len(seen)
    assert r.u.captured == {"keep": True}


@pytest.mark.parametrize(
    "opened,ids,status",
    [
        (True, [70, 0], "unfinished_thinking"),
        (False, [70], "unfinished"),
        (False, [70] * 100 + [0], "answer_over_window"),
        (False, [1, 0], "structured_answer"),
        (False, [0], "unfinished"),
    ],
)
def test_no_extra_read_on_ineligible_answer(opened, ids, status):
    r = review(opened=opened)
    assert unpack(scene(r, ids))[0] == ids
    assert r.metrics["status"] == status and not r.metrics["calls"]


def test_cancel_during_private_read_and_publication():
    r = review()
    script(r, GenerationCancelled("decode"))
    with pytest.raises(GenerationCancelled):
        list(scene(r, [65, 0]))
    assert r.root is None and r.u.engine._auxiliary_depth == 0
    assert r.u._pause_point.cursor == 0
    r = review()
    script(r, "probe", "F", "fresh", "B", "A")
    events = scene(r, [65, 0])
    assert next(events)["new_ids"] == [ord("f")]

    def cancel(phase):
        raise GenerationCancelled(phase)

    r.check = cancel
    with pytest.raises(GenerationCancelled):
        next(events)
    assert r.root is None and r.u._pause_point.past is None


def test_budget_and_unsupported_cache():
    r = review(limit=10)
    assert unpack(scene(r, [65, 0]))[0] == [65, 0]
    assert r.metrics["status"] == "context_limit"
    for c in [None, NS(is_quintessentia_offloaded=True), NS(offloaded_kv_layer_count=1)]:
        assert _copy_boundary(c, None) is None
    r = review()
    r.tk.chat_template = None
    r.capture(cache())
    assert r.root is None and r.metrics["status"] == "no_template"


def test_resident_preallocated_snapshot_does_not_alias_reused_slab():
    from quintessentia_cli.kv_offload import _get_classes

    preallocated = _get_classes()[0](target_device=torch.device("cpu"))
    x = torch.ones(1, 1, 3, 4)
    preallocated.update(x, x)
    past = NS(layers=[preallocated], offloaded_kv_layer_count=0, is_quintessentia_offloaded=False)
    new = _copy_boundary(past, None)
    preallocated.keys.zero_()
    preallocated.values.zero_()
    assert new.get_seq_length() == 3
    assert torch.equal(new.layers[0].keys, x) and torch.equal(new.layers[0].values, x)


@pytest.mark.parametrize("a,b,expect", [(1.0, 2.0, "B"), (2.0, 2.0, "?"), (2.0, float("nan"), "?")])
def test_judge_reads_complete_distribution_and_abstains_on_tie(a, b, expect):
    r = review()
    r.capture(cache())
    logits = torch.zeros(1, 128)
    logits[0, 65:67] = torch.tensor([a, b])
    r._forward = lambda *args: (logits, None)
    assert r._predict([7], 1, label="ABX") == expect


def test_direct_cpu_session_parks_only_approved_ids(tmp_path, monkeypatch):
    from test_cpu_independence import tiny_checkpoint

    monkeypatch.delenv("QUINTESSENTIA_DEVELOP_TRANSFER", raising=False)
    monkeypatch.setenv("QUINTESSENTIA_OPEN_REVIEW", "selective")
    for key in ("HUD_TELEMETRY", "KV_DISK_DIR", "TOKEN_LEDGER_DIR"):
        monkeypatch.setenv("QUINTESSENTIA_" + key, str(tmp_path / key))
    tiny_checkpoint(tmp_path)
    torch.set_num_threads(1)
    with QuintessentiaUnifiedEngine(
        tmp_path,
        device="cpu",
        weight_format="bf16",
        speculation="off",
        prefill_chunk_tokens=32,
        max_context_tokens=1024,
        verbose=False,
        enable_token_ledger=False,
    ) as u:
        u.tokenizer.chat_template = (
            "{% for m in messages %}{{m.role}}: {{m.content}}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}"
        )
        enc = lambda s: list(u.tokenizer.encode(s, add_special_tokens=False))
        eos = next(iter(u._effective_eos_token_ids()))
        old = enc("Wrong")
        new = enc("Fixed")

        def ask(mode, msgs, **kwargs):
            seq = iter(old + [eos])
            monkeypatch.setattr(u, "_sample_next_token", lambda *_: next(seq))
            out = list(
                u.stream_chat(
                    msgs,
                    relation_mode=mode,
                    use_session_cache=True,
                    enable_thinking=False,
                    temperature=0.0,
                    max_new_tokens=32,
                    **kwargs,
                )
            )
            assert u._open_review is None and u._selective_contact is None
            assert "".join(x["text"] for x in out if x["type"] == "delta") == out[-1]["answer_text"]
            return out[-1]

        messages = [dict(role="user", content="Check the invoice.")]
        assert ask("original", messages)["answer_text"] == "Wrong"
        u.reset_session()
        # Run the actual model and all private cache operations, controlling
        # only next-token logits to exercise replacement deterministically.
        forward = u.engine._forward_step
        stream = iter(enc("count") + [eos] + enc("F") + new + [eos] + enc("BA") + enc("X") + [eos])

        def controlled(ids, **kw):
            y, cache = forward(ids, **kw)
            if (
                getattr(u.engine, "_auxiliary_depth", 0)
                and kw.get("prefill_end")
                and u._open_review.metrics["status"] != "replace"
            ):
                y = torch.zeros_like(y)
                y[0, next(stream)] = 1
            return y, cache

        monkeypatch.setattr(u.engine, "_forward_step", controlled)
        res = ask("develop", messages)
        rel = res["metrics"]["relations"]
        assert rel["open_review"]["status"] == "replace", rel
        assert rel["open_review"]["private_positions"] > 0
        assert res["metrics"]["execution_feedback"]["decode"]["wall_decode_tok_s"] is None
        assert res["answer_text"] == "Fixed"
        assert u._session_messages[-1]["content"] == "Fixed"
        assert (u.session.fed + u.session.unfed_tail)[-len(new) - 1 :] == new + [eos]
        again = u._session_messages + [dict(role="user", content="And tomorrow?")]
        next_turn = ask("develop", again)
        assert next_turn["metrics"]["relations"]["open_review"]["status"] == "no_test"
        assert next_turn["answer_text"] == "Wrong"
        assert next(stream, None) is None


def test_unconditional_control_does_not_report_a_positive_finding():
    r = review(policy="always")
    script(r, "probe", "new")
    assert unpack(scene(r, [65, 0]))[0] == r._encode("new") + [0]
    assert r.metrics["finding"] == "untested" and r.metrics["status"] == "unconditional"


def test_no_snapshot_if_reserve_would_be_consumed(monkeypatch):
    from quintessentia_cli import runtime_config

    r = review()
    monkeypatch.setattr(runtime_config, "_available_host_ram_bytes", lambda: 1)
    r.capture(cache())
    assert r.metrics["status"] == "unknown_budget" and r.root is None
    r = review()
    r.u.engine.device = torch.device("cuda")
    r.u.plan = object()
    r.budget(4096, 8, 64, 128)
    monkeypatch.setattr(runtime_config, "_query_physical_avail_vram", lambda *_: (150, 10000))
    r.capture(cache())
    assert r.metrics["status"] == "memory_limit" and r.root is None


def test_failed_replay_cannot_publish_the_revision_or_its_cache():
    r = review()
    script(r, "probe", "F", "edit", "B", "A")
    original = cache()
    r.capture(original)
    ids = [65, 0]
    final = dict(kind="final_state", all_ids=[7, 8, 9] + ids, past=original)

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("branch")

    r.u.engine._forward_step = fail
    events = iter([dict(kind="tokens", new_ids=ids), final])
    answer, state = unpack(r.stream(events, True))
    assert answer == ids and state["past"] is original and state["all_ids"][3:] == ids
    assert not r.metrics["changed"] and r.metrics["status"] == "review_oom"
    assert r.root is None and r.u.engine._auxiliary_depth == 0


def test_no_decision_if_the_buffer_does_not_belong_to_the_committed_prefix():
    r = review()
    r.capture(cache())
    ids = [65, 0]
    final = dict(kind="final_state", all_ids=[7, 8, 9, 66, 0])
    events = iter([dict(kind="tokens", new_ids=ids), final])
    assert unpack(r.stream(events, False))[0] == ids
    assert r.metrics["status"] == "boundary_mismatch" and r.metrics["calls"] == 0


def test_no_hidden_exception_on_finished_but_invalid_private_read():
    r = review()
    r.capture(cache())
    row = torch.zeros(1, 128)
    row[0, 65] = float("nan")
    r._forward = lambda *args: (row, None)
    with pytest.raises(Decline, match="invalid_prediction"):
        r._predict([7], 1)
    row[0, 65] = 1
    with pytest.raises(Decline, match="incomplete_revision"):
        r._predict([7], 1)
