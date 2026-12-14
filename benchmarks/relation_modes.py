"""Controlled CPU comparison. Random tiny Llama measures execution, not language ability."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(directory, legacy=False):
    from test_cpu_independence import tiny_checkpoint
    import torch
    from quintessentia_cli import unified_runtime as runtime

    hf = tiny_checkpoint(directory)
    torch.set_num_threads(1)
    # Explicit structural stimulus independent of model outputs. Use content
    # alone to place the decision at the open slot, with no assistant suffix.
    config = directory / "tokenizer_config.json"
    tok = json.loads(config.read_text())
    tok["chat_template"] = "{{ messages[-1]['content'] }}"
    config.write_text(json.dumps(tok))
    data = []
    trials = [
        ("transfer", "abab<eos>cdcd<eos>xyx"),
        ("renamed", "mnmn<eos>jkjk<eos>uvu"),
        ("insufficient", "abab<eos>xyx"),
        ("conflict", "abab<eos>cdcc<eos>xyx"),
        ("ordinary", "When did you receive the message?"),
    ]
    with runtime.QuintessentiaUnifiedEngine(
        directory, weight_format="bf16", device="cpu", verbose=False,
        max_context_tokens=1024, prefill_chunk_tokens=32, speculation="off",
        enable_token_ledger=False, enable_mtp=False,
    ) as engine, torch.inference_mode():
        original = engine._sample_next_token
        stream = engine._stream_token_ids
        prefix, emitted, rows, choices = [], [], [], []

        def sample(logits, *args, **kwargs):
            snapshot = logits.detach().cpu().clone().view(-1)
            rows.append(snapshot)
            selected = original(logits, *args, **kwargs)
            assert torch.equal(snapshot.view(torch.uint8), logits.view(-1).view(torch.uint8))
            choices.append(selected)
            return selected

        def tap(prompt_ids, **kw):
            prefix.extend(prompt_ids)
            assert kw["cached_prefix_len"] == 0
            for event in stream(prompt_ids, **kw):
                if event["kind"] == "tokens":
                    emitted.extend(event["new_ids"])
                yield event

        engine._stream_token_ids = tap
        engine._sample_next_token = sample
        for name, prompt in trials:
            by_mode = {}
            modes = ["default"] if legacy else ["default", "develop", "original"]
            for mode in modes:
                prefix.clear()
                emitted.clear()
                rows.clear()
                choices.clear()
                messages = [{"role": "user", "content": prompt}]
                kw = {} if mode == "default" else {"relation_mode": mode}
                events = list(engine.stream_chat(messages, use_session_cache=False,
                    max_new_tokens=8, temperature=0., stop_on_eos=False, enable_thinking=False, **kw))
                assert emitted == choices and len(rows) == len(emitted) == 8
                assert prefix and events[-1]["type"] == "done"
                x = torch.tensor([prefix + emitted[:-1]])
                ref = hf(input_ids=x).logits[0, len(prefix)-1:].float()
                original_scores = torch.stack(rows).float()
                base_l = original_scores.log_softmax(-1)
                ref_l = ref.log_softmax(-1)
                by_mode[mode] = {
                    "prompt_sha": digest(json.dumps(prefix).encode()),
                    "emitted": emitted.copy(),
                    "raw_sha": [digest(r.view(torch.uint8).numpy().tobytes()) for r in rows],
                    "model_top": original_scores.argmax(-1).tolist(),
                    "raw_top1_matches_hf": int((original_scores.argmax(-1) == ref.argmax(-1)).sum()),
                    "raw_mean_kl_hf": float((ref_l.exp() * (ref_l - base_l)).sum(-1).mean()),
                    "relations": events[-1]["metrics"].get("relations"),
                }
            default = by_mode["default"]
            if not legacy:
                assert default == by_mode["original"]
                alt = by_mode["develop"]
                assert default["prompt_sha"] == alt["prompt_sha"]
                divergence = next((i for i,(t,v) in enumerate(zip(default["emitted"], alt["emitted"]))
                                   if t != v), len(emitted))
                count = min(divergence+1, len(emitted))
                assert default["raw_sha"][:count] == alt["raw_sha"][:count]
                if name in ("transfer", "renamed"):
                    assert divergence == 0 and alt["emitted"][0] == prefix[-2]
                    assert alt["raw_sha"][1] != default["raw_sha"][1]
                elif name in ("insufficient", "conflict"):
                    assert divergence > 0
            data.append(dict(test=name, results=by_mode))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.append(str(ROOT/"tests"))
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            QUINTESSENTIA_LIVE_HUD="0", QUINTESSENTIA_TOKEN_LEDGER_DIR=str(tmp/"ledger"),
            QUINTESSENTIA_KV_DISK_DIR=str(tmp/"kv"), QUINTESSENTIA_HUD_TELEMETRY=str(tmp/"hud.json"))
        result = run(tmp/"random", args.legacy)
    if args.baseline:
        prior = json.loads(args.baseline.read_text())["trials"]
        assert [t["test"] for t in result] == [t["test"] for t in prior]
        for before, after in zip(prior, result):
            for key in ("prompt_sha", "emitted", "raw_sha"):
                assert before["results"]["default"][key] == after["results"]["default"][key]
    changes = sum((t["results"].get("develop",{}).get("relations") or {}).get("greedy_changed",0)
                  for t in result)
    args.output.write_text(json.dumps(dict(trials=result, changes=changes,
        checked_legacy=bool(args.baseline), synthetic=True), indent=2))
    print(len(result), "fixed prompts. Greedy changes:", changes, "legacy checked:", bool(args.baseline))


if __name__ == "__main__":
    main()
