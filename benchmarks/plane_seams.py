"""Offline CPU controls for triangular Q1 delivery. A random tiny Llama tests the
measurement chain, NOT semantic quality. No model files, HTTP or downloads.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.binary_halving_q1 import BinaryHalvingQ1Linear, halve_weight_to_q1_tree
from src.plane_topology import PlaneCut, compare_prefill


def quality(logits, reference, target):
    p = reference.double().log_softmax(-1)
    q = logits.double().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1).mean()
    nll = F.cross_entropy(logits.double(), target)
    return dict(kl=float(kl), top1=float((logits.argmax(-1) == reference.argmax(-1)).double().mean()),
                ppl=math.exp(float(nll)), max_abs=float((logits-reference).abs().max()))


@torch.inference_mode()
def trial(seed, k):
    from transformers import LlamaConfig, AutoModelForCausalLM
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=259, hidden_size=64, intermediate_size=128,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2),
        dtype=torch.bfloat16).eval()
    prefix = torch.randint(1, 259, (1, 32))
    heldout = torch.randint(1, 259, (1, 65))
    proj = model.model.layers[0].mlp.down_proj
    recorded = []
    handle = proj.register_forward_pre_hook(lambda m, args: recorded.append(args[0].detach()))
    try:
        model(prefix, use_cache=False)
    finally:
        handle.remove()
    original = proj.weight.detach().clone()
    hidden = recorded[0][0].float()
    oracle = F.linear(hidden, original.float())
    tree = BinaryHalvingQ1Linear(128, 64, *halve_weight_to_q1_tree(original.float()))
    identical = PlaneCut(k-1, 8, 16, 32)
    # Same footprint for all permutations, including a precommitted random control.
    options = [PlaneCut(k-1, 8, 16, 32, order) for order in
               ((1,0,2,3),(2,1,0,3),(0,2,1,3),(0,1,3,2),(0,3,2,1),(3,1,2,0))]
    control = rng.choice(options)
    start = time.perf_counter()
    winner, errors = compare_prefill(tree, hidden, oracle, options, cubes=k)
    cost_ms = 1000 * (time.perf_counter() - start)
    # Cross both inputs with both operators. The difference of the two
    # differences isolates the interaction, not a claim about model quality.
    x0, x1 = hidden[0].double(), hidden[-1].double()
    w0 = tree.reconstruct_weight(k).double()
    w1 = tree.reconstruct_weight(k, plane_cut=control).double()
    measured = (w1 @ x1 - w1 @ x0) - (w0 @ x1 - w0 @ x0)
    predicted = (w1 - w0) @ (x1 - x0)
    torch.testing.assert_close(measured, predicted, rtol=1e-10, atol=1e-14)
    crossed = dict(changed_coefficients=int((w0 != w1).sum()),
                   zero_to_nonzero=int(((w0 == 0) & (w1 != 0)).sum()),
                   interaction_norm=float(measured.norm()),
                   identity_max_error=float((measured-predicted).abs().max()))
    # Only now inspect held-out predictions, with identical prefixes for every path.
    def predict():
        return model(torch.cat((prefix, heldout[:,:-1]), dim=1),
                     use_cache=False).logits[0,-64:].float()
    ref = predict()
    results = {"bf16": quality(ref, ref, heldout[0,1:])}
    try:
        for label, cut in (("base", None), ("delivery", identical),
                           ("random", control), ("prefill", winner)):
            proj.weight.copy_(tree.reconstruct_weight(k, plane_cut=cut))
            logits = predict()
            if label == "base":
                base = logits
            results[label] = dict(quality(logits, ref, heldout[0,1:]),
                                  equal_to_base=torch.equal(base, logits))
    finally:
        proj.weight.copy_(original)
    assert results["delivery"]["equal_to_base"]
    return dict(seed=seed, depth=k, selection_ms=cost_ms, reference_mse=errors[0],
                best_mse=min(errors), winner=winner.destinations if winner else None,
                control=control.destinations, interaction=crossed, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [trial(seed, k) for seed in range(853, 859) for k in (3, 5, 8)]
    payload = dict(description=__doc__, heldout_per_trial=64, results=rows)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print("trials", len(rows), "selected", sum(r["winner"] is not None for r in rows))
