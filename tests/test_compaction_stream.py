"""Exercise the public HTTP endpoint on loopback without loading a user's model."""
import json

import pytest

from test_lan_server_cancel import FakeEngine, _post, server
from quintessentia_cli.unified_runtime import GenerationCancelled


URL = "/v1/chat/completions"
MAP = "You summarize conversation memory so work can continue accurately.\nPreserve decisions.\n/no_think"
MERGE = "You merge partial conversation summaries into one concise, deduplicated memory so work can continue accurately."
NEXT = "=== NEXT TRANSCRIPT FRAGMENT ===\n"
JOIN = "=== MERGE MEMORY PARTS INTO ONE CONCISE SUMMARY ===\n=== PART 1 ===\n"


def messages(system, text):
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


def events(payload):
    return [json.loads(line[6:]) for line in payload.decode().splitlines()
            if line.startswith("data: {")]


def content(payload):
    assert payload.count(b"[DONE]") == 1 and payload.endswith(b"data: [DONE]\n\n")
    choices = [event["choices"][0] for event in events(payload)]
    assert [choice["finish_reason"] for choice in choices if choice["finish_reason"]] == ["stop"]
    return "".join(choice["delta"].get("content", "") for choice in choices)


class FragmentEngine(FakeEngine):
    pieces = ["Код 🌊 ", "да", "да", '\n<tool_call>{"name":"f","arguments":{}}</tool_call>']
    summary = "".join(pieces) + " хвост"
    mode = "ok"

    def stream_chat(self, messages, **opts):
        self.options = opts
        try:
            yield {"type": "delta", "phase": "thinking", "text": "separate"}
            for piece in self.pieces:
                yield {"type": "delta", "phase": "answer", "text": piece}
            if self.mode == "cancel":
                raise GenerationCancelled("decode")
            if self.mode == "disconnect":
                return
            answer = {"mismatch": "different", "empty": ""}.get(self.mode, self.summary)
            yield {"type": "done", "answer_text": answer, "thinking_text": "separate",
                   "metrics": {"finish_reason": "length" if self.mode == "length" else "stop",
                               "prompt_tokens": 6, "generated_tokens": 4}}
        finally:
            self.cleanups += 1


def test_map_reduce_legacy_and_ordinary_chat(server):
    srv, eng = server(FragmentEngine())
    for system, text in [
        (MAP, NEXT + "one"),
        (MAP, "=== FRAGMENT 1/2 ===\n" + NEXT + "=== SAVED MEMORY TO REPACK ===\nold"),
        (MAP, "=== FRAGMENT 2/2 ===\n" + NEXT + "two"),
        (MAP, "=== PREVIOUS MEMORY ===\nold\n\n" + NEXT + "three"),
        (MERGE, JOIN + "a\n\n=== PART 2 ===\nb"),
        (MERGE, "=== CONDENSE OVERSIZED SUMMARY PART ===\nlarge"),
    ]:
        for stream in (True, False):
            code, payload = _post(srv.http_port, URL, {"messages": messages(system, text), "stream": stream})
            assert code == 200
            assert eng.options["compaction"] and not eng.options["use_session_cache"]
            answer = content(payload) if stream else json.loads(payload)["choices"][0]["message"]["content"]
            assert answer == eng.summary
    assert eng.cleanups == 12
    for system, text in [(MAP, "a normal question"), ("chat", NEXT + "quoted"), (MERGE, NEXT + "other")]:
        assert _post(srv.http_port, URL, {"messages": messages(system, text)})[0] == 200
        assert eng.options["use_session_cache"] and not eng.options.get("compaction")


def test_incomplete_summary_never_signals_success(server):
    srv, eng = server(FragmentEngine())
    body = {"messages": messages("chat", "input"), "quintessentia_purpose": "compaction",
            "use_session_cache": True}
    for mode in ("length", "cancel", "disconnect", "mismatch", "empty"):
        eng.mode = mode
        code, payload = _post(srv.http_port, URL, {**body, "stream": True})
        assert code == 200 and b"[DONE]" not in payload
        assert not eng.options["use_session_cache"]
        assert events(payload)[-1]["error"]["type"] == ("cancelled" if mode == "cancel" else "incomplete_compaction")
        assert all(not ev["choices"][0]["finish_reason"] for ev in events(payload)[:-1])
        if mode != "mismatch":  # only the streaming case has a prefix to compare
            code, payload = _post(srv.http_port, URL, body)
            assert code == (499 if mode == "cancel" else 422)
            assert "error" in json.loads(payload)
    eng.mode = "ok"
    assert content(_post(srv.http_port, URL, {**body, "stream": True})[1]) == eng.summary


def test_restart_ignores_legacy_fragment_without_deleting_history(tmp_path):
    from quintessentia_cli.token_ledger import DiskTokenLedger

    def restart():
        return DiskTokenLedger(storage_dir=tmp_path, model_id="test", tokenizer_fingerprint="same")

    old = restart()
    saved = messages(MAP, "=== FRAGMENT 3/5 ===\n" + NEXT + "old data") + [
        {"role": "assistant", "content": "old summary"}]
    old.record_turn(full_messages=saved, all_token_ids=[1, 2, 3, 4], prompt_token_len=2,
                    committed_len=3, eos_ended=True)
    before = old.active_path.read_bytes(), old.archive_path.read_bytes()
    reopened = restart()
    assert not reopened.active_tokens and not reopened.turns
    assert reopened.match_messages(saved + [{"role": "user", "content": "next"}]).kind == "none"
    assert before == (old.active_path.read_bytes(), old.archive_path.read_bytes())


def test_cpu_compaction_uses_disk_temporarily_and_preserves_parked_chat(server, tmp_path, monkeypatch):
    """Real CPU prefill/decode, controlled token selection and forced Disk L3 for small inputs."""
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli import kv_offload
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmp_path / "kv"))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_L3", "on")
    monkeypatch.setenv("QUINTESSENTIA_LIVE_HUD", "1")
    monkeypatch.setenv("QUINTESSENTIA_HUD_TELEMETRY", str(tmp_path / "hud.json"))
    monkeypatch.setenv("QUINTESSENTIA_TELEMETRY_PREVIEWS", "1")
    tiny_checkpoint(tmp_path)
    ledger = tmp_path / "ledger"
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16", speculation="off",
                                     prefill_chunk_tokens=64, max_context_tokens=1024, verbose=False,
                                     token_ledger_dir=ledger, enable_token_ledger=True) as eng:
        srv, _ = server(eng)
        main_store = eng._get_kv_disk_l3_store()
        stores = []
        paths = set()
        output = []
        disk_sizes = []

        def sample(logits, history):
            if stores and stores[-1].temp_dir is not None:
                disk_sizes.append(stores[-1].total_disk_bytes())
                paths.add(stores[-1].temp_dir)
            return output[len(history)] if len(history) < len(output) else 0

        monkeypatch.setattr(eng, "_sample_next_token", sample)
        monkeypatch.setattr(eng, "_effective_eos_token_ids", lambda: {0})
        output[:] = eng.tokenizer.encode("ok", add_special_tokens=False)
        chat = [{"role": "user", "content": "ordinary chat"}]
        code, payload = _post(srv.http_port, URL, {"messages": chat, "max_tokens": 8, "enable_thinking": False})
        assert code == 200 and json.loads(payload)["choices"][0]["message"]["content"] == "ok"
        before = {p: p.read_bytes() for p in ledger.rglob("*") if p.is_file()}
        parked = eng.session.parked_backbone
        assert before and parked is not None and len(eng.token_ledger.turns) == 1
        previous = list(eng._session_messages)
        sentinel = main_store.ensure_dir() / "other-context.bin"
        sentinel.write_bytes(b"unrelated")

        def check_cleanup():
            assert srv.coordinator.wait_idle(5)
            assert eng.session.parked_backbone is parked and eng._session_messages == previous
            assert before == {p: p.read_bytes() for p in ledger.rglob("*") if p.is_file()}
            assert len(eng.token_ledger.turns) == 1
            assert stores and stores[-1] is not main_store
            assert stores[-1].total_disk_bytes() == 0 and stores[-1].stats()["active_files"] == 0
            assert stores[-1].temp_dir is None
            assert all(not path.exists() for path in paths)
            assert sentinel.read_bytes() == b"unrelated"
            assert list((tmp_path / "kv").iterdir()) == [main_store.temp_dir]
            hud = eng._hud_beacon._state
            assert not hud["answer_preview"] and not hud["thinking_preview"]

        original = kv_offload.make_offloaded_kv_cache

        def on_disk(*args, **kwargs):
            cache = original(*args, **{**kwargs, "pin_memory": False})
            stores.append(cache._disk_l3_store)
            return cache

        with monkeypatch.context() as force:
            force.setattr(kv_offload, "plan_kv_cache", lambda *a, **kw: (True, 4, True))
            force.setattr(kv_offload, "_available_host_ram_bytes", lambda: 64 * 1024**2)
            force.setattr(kv_offload, "make_offloaded_kv_cache", on_disk)
            parts = []
            for i, expected in enumerate(("часть 1", "часть 2", "итог 🌍")):
                msg = (messages(MAP, f"=== FRAGMENT {i+1}/2 ===\n" + NEXT + "data " * 15) if i < 2
                       else messages(MERGE, JOIN + parts[0] + "\n\n=== PART 2 ===\n" + parts[1]))
                output[:] = eng.tokenizer.encode(expected, add_special_tokens=False)
                disk_sizes.clear()
                code, payload = _post(srv.http_port, URL, {"messages": msg, "stream": True, "max_tokens": 32})
                assert code == 200 and content(payload) == expected
                assert max(disk_sizes) > 0 and eng.last_metrics["cached_prefix_tokens"] == 0
                assert eng.last_metrics["compaction"]
                spill = events(payload)[-1]["quintessentia_metrics"]["compaction_kv"]
                assert spill["temp_created"] and spill["temp_cleaned"]
                assert spill["disk_bytes_at_finish"] > 0 and spill["disk_layers_at_finish"] > 0
                parts.append(content(payload))
                check_cleanup()
            assert len(paths) == len(stores) == 3

            # Client closes before the last delta or the GPU/CPU worker is stopped mid-decode.
            stream = eng.stream_chat(msg, compaction=True, use_session_cache=True, enable_thinking=False, max_new_tokens=32)
            next(stream)
            assert stores[-1].total_disk_bytes() > 0
            stream.close()
            check_cleanup()
            with pytest.raises(GenerationCancelled):
                stream = eng.stream_chat(msg, compaction=True, max_new_tokens=32,
                                         cancel_check=lambda: stores[-1].total_disk_bytes() > 0)
                list(stream)
            check_cleanup()
            # Fail after writing actual K/V data, while traceback references are still alive.
            def fail(logits, history):
                assert stores[-1].total_disk_bytes() > 0
                raise MemoryError("simulated allocation failure")

            force.setattr(eng, "_sample_next_token", fail)
            with pytest.raises(MemoryError) as caught:
                list(eng.stream_chat(msg, compaction=True, max_new_tokens=32))
            assert caught.value
            check_cleanup()

        output[:] = eng.tokenizer.encode("yes", add_special_tokens=False)
        code, payload = _post(srv.http_port, URL, {"messages": previous + [{"role": "user", "content": "more"}],
                                                  "max_tokens": 8, "enable_thinking": False})
        assert code == 200 and json.loads(payload)["quintessentia_metrics"]["cached_prefix_tokens"] > 0


def test_hybrid_compaction_releases_recurrent_state_and_native_drafts(tmp_path, monkeypatch):
    import weakref
    import torch
    from test_general_speculation import tiny_native_checkpoint
    from quintessentia_cli import kv_offload
    from quintessentia_cli.unified_runtime import HybridSpecSnapshotManager, QuintessentiaUnifiedEngine

    spill = tmp_path / "spill"
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(spill))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_L3", "on")
    monkeypatch.setattr(kv_offload, "plan_kv_cache", lambda *a, **kw: (True, 2, True))
    monkeypatch.setattr(kv_offload, "_available_host_ram_bytes", lambda: 64 * 1024**2)
    head = tiny_native_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="q6", speculation="native",
                                     mtp_head_path=head, verbose=False) as eng:
        native = eng.speculator.native
        seen = []
        monkeypatch.setattr(native, "_observe_fast_vocab_tokens", lambda ids: seen.extend(ids))
        # The fixture tokenizer has a dummy vocabulary. Feed fixed input IDs, leaving decode real.
        monkeypatch.setattr(eng, "_prepare_prompt_and_cache", lambda *a, **kw: ([3, 7, 4, 9], 0, None, 0.0))
        snapshots = eng.snap_mgr = HybridSpecSnapshotManager(eng.engine.config, torch.device("cpu"), 2)
        snapshots.snap_conv.fill_(1)
        snapshots.snap_rec.fill_(1)
        original = kv_offload.make_offloaded_kv_cache
        cache_refs = []

        def track(*args, **kwargs):
            cache = original(*args, **{**kwargs, "pin_memory": False})
            cache_refs.append(weakref.ref(cache))
            return cache

        monkeypatch.setattr(kv_offload, "make_offloaded_kv_cache", track)
        stream = eng.stream_chat(messages(MAP, NEXT + "x"), compaction=True, use_session_cache=True,
                                 enable_thinking=False, max_new_tokens=6, stop_on_eos=False)
        next(stream)
        assert native.committed > 0 and cache_refs[0]().disk_kv_bytes() > 0
        done = list(stream)[-1]
        assert done["metrics"]["spec_gate"]["source"] == "native_mtp"
        assert done["metrics"]["spec_gate"]["native_head_rows"] > 4
        assert not seen and native.committed == 0 and native.last_hidden is None and native.last_normed is None
        assert not snapshots.snap_conv.any() and not snapshots.snap_rec.any()
        assert all(ref() is None for ref in cache_refs)
        assert not eng.session.fed and not eng.token_ledger.turns
        assert not list(spill.iterdir())
