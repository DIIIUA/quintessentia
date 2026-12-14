"""Guard the answer boundary for both OpenAI transports, including tool requests."""
import json
import pytest

from quintessentia_cli.unified_runtime import _IncrementalThinkSplitter
from test_lan_server_cancel import FakeEngine, server, _post


def split(start, parts):
    parser = _IncrementalThinkSplitter(start_in_thinking=start)
    for chunk in parts:
        yield from parser.push(chunk)
    yield from parser.push("", final=True)


@pytest.mark.parametrize("start,raw,reason,answer", [
    (True, "initial</think>\nБ\n</think>\nБ", "initialБ\n", "Б"),
    (False, "Б\n</think>\nБ", "Б\n", "Б"),
    (False, "</think>\nAnswer", "", "Answer"),
    (True, "ok</think></think>Ok", "ok", "Ok"),
    (False, "Б", "", "Б"),
    (False, "<think>idea</think>\nБ", "idea", "Б"),
    (False, "Use </think> here", "", "Use </think> here"),
    (False, "`</think>`", "", "`</think>`"),
    (False, "Б</th", "", "Б</th"),
    (False, "abc\n</think>\nxyz", "", "abc\n</think>\nxyz"),
])
def test_every_boundary(start, raw, reason, answer):
    for chunks in [list(raw)] + [[raw[:n], raw[n:]] for n in range(len(raw)+1)]:
        parts = list(split(start, chunks))
        assert "".join(v for k,v in parts if k == "answer") == answer
        assert "".join(v for k,v in parts if k == "thinking") == reason


class Parts(FakeEngine):
    def stream_chat(self, messages, **kw):
        acc = {"answer": "", "thinking": ""}
        for i, (phase, text) in enumerate(split(True, ["initial", "</think>\n", "Б\n</th", "ink>\nБ"])):
            acc[phase] += text
            yield {"type":"delta", "phase":phase, "text":text, "tokens":i+1}
        yield {"type":"done", "thinking_text":acc["thinking"], "answer_text":acc["answer"],
               "metrics":{"generated_tokens":4, "prompt_tokens":15, "finish_reason":"stop"}}


@pytest.mark.parametrize("streaming", [False, True])
def test_openai_answer_with_mcp_tools(server, streaming):
    srv, _ = server(Parts())
    status, data = _post(srv.http_port, "/v1/chat/completions", {
        "messages":[{"role":"user", "content":"letter"}], "stream":streaming,
        "tools":[{"type":"function", "function":{"name":"draw","parameters":{"type":"object"}}}],
        "tool_choice":"auto"})
    assert status == 200
    if streaming:
        assert b"data: [DONE]" in data
        parts = [json.loads(line[6:])["choices"][0]["delta"]
                 for line in data.splitlines() if line.startswith(b"data: {")]
    else:
        parts = [json.loads(data)["choices"][0]["message"]]
    assert "".join(p.get("content") or "" for p in parts) == "Б"
