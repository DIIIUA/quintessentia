"""CPU ablation on an untrained decoder. Run python -m benchmarks.develop_hierarchy.

The control arm stops after the first transfer decision. Inputs and
parameters are identical. Differences establish reach, never answer quality.
"""
import json
from functools import partial
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from src.develop_history import choose_rule
from src.develop_state import DevelopState


def limited(vote, past, lower, *, levels=2):
    # Resolve only the allowed prefix. Higher slots receive no evidence.
    choice, evidence, effects = choose_rule(vote, past[:levels], lower[:, :levels])
    pad = (0, max(0, len(past)-levels))
    return choice, torch.nn.functional.pad(evidence, pad), torch.nn.functional.pad(effects, pad)


def run(model, ids, policy):
    state = DevelopState(model)
    state.enable_history(ids.shape[1], ids.device)
    state.install()
    try:
        with patch("src.develop_history.choose_rule", policy):
            logits = model(input_ids=ids, use_cache=False).logits
            state.history.commit(ids.shape[1])
            return logits, state.history.stats()
    finally:
        state.close()


@torch.inference_mode()
def ablate(seed):
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=259, hidden_size=64, intermediate_size=128,
        num_hidden_layers=10, num_attention_heads=2, num_key_value_heads=2,
    )).eval()
    ids = torch.randint(1, 255, (1, 256))
    original = model(input_ids=ids, use_cache=False).logits
    baseline, control = run(model, ids, limited)
    active, stats = run(model, ids, choose_rule)
    by_level = {}
    previous = baseline
    for n in range(3, len(stats["by_block"])+1):
        current, _ = run(model, ids, partial(limited, levels=n))
        by_level[n] = dict(changed_rows=int((current != previous).any(-1).sum()),
                           changed_top1=int((current.argmax(-1) != previous.argmax(-1)).sum()),
                           max_delta=float((current-previous).abs().max()))
        previous = current
    assert torch.equal(previous, active)
    after = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(original, after)
    assert control["review_changed_choices"] == 0
    assert torch.isfinite(active).all() and torch.isfinite(baseline).all()
    return dict(seed=seed, positions=ids.shape[1], original_exact_after=True,
                changed_logit_rows=int((active != baseline).any(-1).sum()),
                changed_top1=int((active.argmax(-1) != baseline.argmax(-1)).sum()),
                largest_logit_delta=float((active - baseline).abs().max()),
                marginal_effect=by_level, history=stats)


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps([ablate(seed) for seed in (853, 177, 22)], indent=2))
