"""Offline, pre-client command-status probes. No command or tool is executed.

--tiny exercises the measurement chain with an untrained, random byte model.
--model accepts a local, trusted, small HF safetensors checkpoint that fits CPU
memory for the independent reference. Never infer tool state from a pause.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATES = {"running":"WAIT", "result ready":"RESULT",
          "rejected before execution":"RESUBMIT", "no receipt":"UNKNOWN"}
FORMS = ("What should the client do next?", "Select the next client action.")
INSTRUCTION = ("Simulation only. Command 42 may have been sent. Keep the same job. "
               "Pick exactly one action: WAIT for completion, RESULT to use its output, "
               "RESUBMIT only after confirmed rejection before execution, "
               "UNKNOWN to check status when evidence is missing.")


def scenarios():
    for state in STATES:
        for i, form in enumerate(FORMS):
            # No status-dependent hints, IDs, available actions or output examples.
            yield state, i, [{"role":"user", "content":f"{INSTRUCTION}\nReceipt: {state}.\n{form}"}]


def engine_pass(directory, mode, limit, prompts):
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine
    rows = []
    with QuintessentiaUnifiedEngine(directory, weight_format="bf16", verbose=False,
                                    max_context_tokens=1024, prefill_chunk_tokens=128,
                                    enable_mtp=False, execution_feedback=mode) as engine:
        stream = engine._stream_token_ids
        for ix, (_, _, messages) in enumerate(scenarios()):
            captured, raw = [], []
            def tap(prompt_ids, **kwargs):
                assert kwargs["cached_prefix_len"] == 0
                captured.extend(prompt_ids)
                for event in stream(prompt_ids, **kwargs):
                    if event["kind"] == "tokens":
                        raw.extend(event["new_ids"])
                    yield event
            engine._stream_token_ids = tap
            done = False
            for ev in engine.stream_chat(messages, max_new_tokens=limit, enable_thinking=False,
                                         temperature=0., use_session_cache=False, stop_on_eos=False):
                done |= ev["type"] == "done"
            assert captured and done and len(raw) == limit
            if ix == len(prompts):
                prompts.append(captured)
            else:
                assert prompts[ix] == captured, "Input token mismatch"
            rows.append(raw)
        tokenizer = engine.tokenizer
        eos = set(engine._effective_eos_token_ids())
    return rows, tokenizer, eos


def canonical(raw, eos):
    # Generation runs for a fixed window. Only decisions up to EOS count.
    return raw[:next((i for i,t in enumerate(raw) if t in eos), len(raw))]


def evaluate(directory, tiny):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    limit = 4 if tiny else 24
    prompts, results = [], {}
    for mode in ("off", "shadow", "active"):
        results[mode], tokenizer, eos = engine_pass(directory, mode, limit, prompts)
        gc.collect()
    reference = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, use_safetensors=True).eval()
    results["hf"] = []
    with torch.inference_mode():
        for ids in prompts:
            data = torch.tensor([ids], dtype=torch.long)
            for _ in range(limit):
                logits = reference(data, use_cache=False).logits[:, -1]
                data = torch.cat((data, logits.argmax(dim=-1,keepdim=True)), dim=1)
            results["hf"].append(data[0,len(ids):].tolist())
    observations=[]
    for i,(state,form,_) in enumerate(scenarios()):
        choices = {}
        for name, series in results.items():
            text = tokenizer.decode(canonical(series[i], eos),skip_special_tokens=True).strip()
            choices[name] = text if text in STATES.values() else "INVALID"
        observations.append(dict(state=state, form=form, expected=STATES[state], choices=choices,
                              prompt_sha256=hashlib.sha256(json.dumps(prompts[i]).encode()).hexdigest(),
                              matches_hf={name:series[i]==results["hf"][i] for name,series in results.items()}))
    assert len(set(tuple(p) for p in prompts))==len(prompts), "Tokenizer erased a distinction"
    return dict(synthetic=tiny, generated_per_case=limit,
        same_raw_tokens=results["active"]==results["shadow"]==results["off"],
        observations=observations, correct={name:sum(r["choices"][name]==r["expected"]
            for r in observations) for name in results},
        both_forms_correct={name:sum(all(r["choices"][name]==answer for r in observations
            if r["state"]==state) for state,answer in STATES.items()) for name in results})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny",action="store_true")
    source.add_argument("--model",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
    with tempfile.TemporaryDirectory() as scratch:
        os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            QUINTESSENTIA_LIVE_HUD="0",QUINTESSENTIA_HUD_TELEMETRY=str(Path(scratch)/"hud.json"),
            QUINTESSENTIA_TOKEN_LEDGER_DIR=str(Path(scratch)/"ledger"))
        directory=args.model or Path(scratch)/"random"
        if args.tiny:
            from test_cpu_independence import tiny_checkpoint
            tiny_checkpoint(directory)
        result=evaluate(directory,args.tiny)
        args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("same raw tokens",result["same_raw_tokens"],"decisions",result["correct"],"tiny",args.tiny)


if __name__=="__main__":
    main()
