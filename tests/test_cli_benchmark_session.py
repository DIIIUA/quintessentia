"""The benchmark must save turn one before it can exercise KV reuse on turn two."""
from types import SimpleNamespace

from quintessentia_cli import cli


def test_benchmark_captures_first_turn_and_resets_before_third(monkeypatch, tmp_path):
    class Engine:
        def __init__(self): self.calls, self.resets = [], 0
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def reset_session(self): self.resets += 1
        def stream_chat(self, messages, **kwargs):
            self.calls.append((len(messages), kwargs["use_session_cache"]))
            yield {"type": "done", "answer_text": "Visible answer", "metrics": {"generated_tokens": 8, "decode_tok_per_s": 10}}
    engine = Engine()
    monkeypatch.setattr(cli, "_engine_from_args", lambda args: engine)
    args = SimpleNamespace(runs=3, max_tokens=8, no_think=True, model="test", json_out=str(tmp_path / "bench.json"))
    assert cli.cmd_bench(args) == 0
    assert engine.calls == [(1, True), (3, True), (1, False)]
    assert engine.resets == 2


def test_benchmark_does_not_label_reasoning_only_as_a_visible_answer(monkeypatch, tmp_path):
    import json
    class Engine:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def reset_session(self): pass
        def stream_chat(self, messages, **kwargs):
            yield {"type": "done", "answer_text": "", "thinking_text": "Considering the question", "metrics": {"generated_tokens": 8}}
    monkeypatch.setattr(cli, "_engine_from_args", lambda args: Engine())
    output = tmp_path / "bench.json"
    assert cli.cmd_bench(SimpleNamespace(runs=1, max_tokens=8, no_think=True, model="test", json_out=str(output))) == 0
    row = json.loads(output.read_text())["results"][0]
    assert row["output_status"] == "thinking_only"
    assert row["visible_answer_chars"] == 0 and row["thinking_chars"] > 0
