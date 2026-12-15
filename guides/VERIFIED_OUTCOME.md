# Verified single-value inference

This experimental Python option can finish a stateless request after prefill when the caller needs one value and can check it independently. Normal chat is unchanged. The check runs inside the local process. There is no HTTP facility for sending executable code.

## Example

A caller has a multiplication constraint and needs only a positive integer. It can verify a proposed factor without asking another model, enumerating tokens, or passing a list of solutions. In production a direct arithmetic operation is usually cheaper than invoking a model for this example.

```python
from quintessentia_cli.early_outcome import VerifiedOutcome

def satisfies(value: str) -> bool:
    return (value.isascii() and value.isdecimal() and len(value) <= 2
            and not value.startswith("0") and int(value) * 7 == 42)

# engine is a loaded QuintessentiaUnifiedEngine with speculation="off".
messages = [{"role": "user", "content": "What positive integer times 7 equals 42? Digits only."}]
for event in engine.stream_chat(
    messages, enable_thinking=False, use_session_cache=False,
    max_new_tokens=32, outcome=VerifiedOutcome(satisfies),
):
    if event["type"] == "done":
        print(event["answer_text"], event["metrics"]["early_outcome"])
```

An accepted value has `finish_reason="verified_outcome"`, one emitted token and zero decode passes. It can differ from a normal completion. A rejected value leaves the original sampler and existing prefill in place. A normal answer after fallback has no correctness guarantee. Callers that require a valid value must also validate ordinary output.

## Contract

- Use only when a single alphanumeric token is sufficient. The verifier receives one decoded candidate, with leading spaces removed. It must check the complete task, including ambiguity, units and applicable constraints. A length or formatting check cannot certify a fact. For example, knowing that an unopened envelope contains one of two names cannot certify either name.
- Supply a pure, bounded local function. Only a literal Python `True` accepts. A rejected check or regular verifier exception falls back to generation. Cancellation propagates. Do not use untrusted callbacks, model calls, tools, expensive searches, or saved future outputs. A verifier which approves an incorrect value can produce a wrong answer.
- The scope is a single stateless, greedy, non-thinking request with the Original operator and no tools. Cached sessions, pauses, compaction, Develop, stochastic sampling, speculative decoding including MTP, overlapping prefill, Harmony, legacy fast Qwen, streaming experts, and unsupported placement use ordinary generation. No selection or thresholds from the caller are applied to regular chat.
- Keep normal generation for explanations, multi-token answers, unconstrained text or tasks without a reliable independent check. If the first token is only the start of the answer, the checker must reject it. The ordinary generation limit still applies after fallback.

## Readout and costs

`VerifiedOutcome(check, readout="head")` uses the unique leader of the ordinary first logit row. This is the default when the caller opts in. A tie, special token or unusable string cannot trigger an early answer.

`readout="previous"` reads the penultimate decoder block. `readout="transport"` uses the two blocks preceding the final block. Both reuse the same final normalization and output head and compare a replay of the final projection against the actual last logits. If the two differ, the proposal is discarded. Only the last position of the final prefill chunk is observed. There are no candidate labels, new weights or second prefill.

For transport, a and b are consecutive square-root probability vectors over the full vocabulary. The continuation on their unit sphere is `2 dot(a,b) b - a`. Its largest signed component proposes a token. This is an extrapolation across depth, with no guarantee of predicting the final token or the meaning of an explanation. Agreement within a single network can preserve the same mistake across layers. All three readouts require the independent check.

`metrics["early_outcome"]` reports the selected readout, reason, whether the verifier ran and accepted, whether the proposal differed from the ordinary first token, any extra head calls, and readout/check time. Measure total request latency as well. The projection check and extra heads can cost more than they save. One emitted value does not stand in for a long answer when the user needs the explanation.

## How to compare

Keep the checkpoint, precision, inputs, prompt template and generation options fixed. Compare ordinary generation, the head check, the previous block, transport, and a verifier that always declines. Shuffle the order per question. Count accepted values, rejections, unsupported cases, discrepancies after rejection and total elapsed time including the verifier. Change an input condition and test whether the resulting value remains valid. Also include cases where no valid value can be established.

Run `python -B -m pytest tests/test_early_outcome.py -q` for local CPU contracts. The tests include a deterministic injected proposal for stream control, distinct from measurements on actual checkpoints.
