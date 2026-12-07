"""CPU-only unit tests for `QuintessentiaThoughtBuffer` and `InitialProbabilityAnchor`."""
from __future__ import annotations

import torch
import pytest
from types import SimpleNamespace

from quintessentia_cli.thought_buffer import (
    QuintessentiaThoughtBuffer,
    InitialProbabilityAnchor,
    blend_recurrent_anchor,
    capture_cache_snapshot,
    restore_cache_snapshot,
)


class _FakeKVLayer:
    def __init__(self, seq_len: int):
        self.keys = torch.randn(1, 2, seq_len, 4)
        self.values = torch.randn(1, 2, seq_len, 4)

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            new_len = self.keys.shape[-2] + max_length
        else:
            new_len = max_length
        self.keys = self.keys[..., :new_len, :]
        self.values = self.values[..., :new_len, :]


class _FakeDeltaNetLayer:
    def __init__(self):
        self.keys = None
        self.is_conv_states_initialized = {0: True}
        self.conv_states = [torch.randn(1, 8, 4)]
        self.recurrent_states = [torch.randn(1, 2, 8, 8)]


class _FakeHybridCache:
    def __init__(self, seq_len: int = 10):
        self.layers = [_FakeKVLayer(seq_len), _FakeDeltaNetLayer()]


def test_snapshot_and_restore_hybrid_cache():
    cache = _FakeHybridCache(seq_len=12)
    orig_keys = cache.layers[0].keys.clone()
    orig_conv = cache.layers[1].conv_states[0].clone()
    orig_rec = cache.layers[1].recurrent_states[0].clone()

    snap = capture_cache_snapshot(cache)
    assert snap.kv_lengths == {0: 12}
    assert snap.vram_bytes > 0

    # Mutate KV (append 5 draft/wave tokens) and overwrite recurrent state
    cache.layers[0].keys = torch.cat([cache.layers[0].keys, torch.randn(1, 2, 5, 4)], dim=-2)
    cache.layers[0].values = torch.cat([cache.layers[0].values, torch.randn(1, 2, 5, 4)], dim=-2)
    cache.layers[1].conv_states[0].zero_()
    cache.layers[1].recurrent_states[0].fill_(99.0)

    restore_cache_snapshot(cache, snap)
    assert cache.layers[0].keys.shape[-2] == 12
    assert torch.equal(cache.layers[0].keys, orig_keys)
    assert torch.equal(cache.layers[1].conv_states[0], orig_conv)
    assert torch.equal(cache.layers[1].recurrent_states[0], orig_rec)


def test_unknown_state_rejected_before_probe():
    import pytest
    with pytest.raises(NotImplementedError, match="state format"):
        capture_cache_snapshot([torch.ones(2)])


def test_conv_only_snapshot_and_no_false_reanchor_counter():
    cache = _FakeHybridCache()
    cache.layers[1].recurrent_states = [None]
    snap = capture_cache_snapshot(cache)
    assert not snap.rec_states
    cache.layers[1].conv_states[0].zero_()
    restore_cache_snapshot(cache, snap)
    assert torch.equal(cache.layers[1].conv_states[0], snap.conv_states[1])
    anchor = InitialProbabilityAnchor(rec_reanchor_every=1)
    anchor.snap0 = snap
    anchor.on_step_committed(cache, 10)
    assert anchor.telemetry.recurrent_reanchors == 0


def test_blend_recurrent_anchor_preserves_s0_channel():
    cache = _FakeHybridCache(seq_len=8)
    s0 = cache.layers[1].recurrent_states[0].clone()
    snap = capture_cache_snapshot(cache)

    # Simulate total erasure of S_0 in recurrent state
    cache.layers[1].recurrent_states[0].zero_()
    blend_recurrent_anchor(cache, snap, lam=0.125)
    assert torch.allclose(cache.layers[1].recurrent_states[0], 0.125 * s0, atol=1e-6)


def test_syntactic_support_mask_prevents_ungrammatical_intrusion():
    anchor = InitialProbabilityAnchor(
        alpha=0.5,
        syntax_margin=4.0,
        entropy_low=0.1,
        entropy_high=1.0,
    )
    vocab = 16
    phi = torch.zeros(vocab, dtype=torch.bfloat16)
    # Token 7 ("Во-первых") has maximal initial probability boost, but is syntactically invalid here
    phi[7] = 4.0
    # Token 3 is syntactically valid and supported by initial task constraints
    phi[3] = 3.0
    anchor.phi0 = phi.clone()
    anchor.phi_buf = phi.clone()

    logits = torch.full((1, 1, vocab), -15.0, dtype=torch.float32)
    logits[0, 0, 2] = 5.10  # slight local favorite
    logits[0, 0, 3] = 5.00  # valid syntactic alternative (within syntax_margin=4.0)
    logits[0, 0, 4] = 4.60  # raises step entropy into semantic fork regime
    logits[0, 0, 7] = -12.0  # outside syntax_margin -> MUST NOT receive boost

    out = anchor.transform_logits(logits, past_key_values=None, step_index=5)
    assert out.shape == (1, 1, vocab)
    assert float(out[0, 0, 7].item()) == -12.0
    assert int(out[0, 0].argmax().item()) == 3
    assert anchor.telemetry.argmax_corrections == 1
    assert anchor.telemetry.fork_rows_gated == 1


def test_entropy_gate_zero_on_deterministic_steps():
    anchor = InitialProbabilityAnchor(alpha=0.6, entropy_low=0.25, entropy_high=1.8)
    anchor.phi0 = torch.full((12,), 4.0, dtype=torch.bfloat16)
    anchor.phi_buf = anchor.phi0.clone()

    # Deterministic step (entropy ~ 0): anchor must not interfere at all
    logits = torch.zeros((1, 1, 12), dtype=torch.float32)
    logits[0, 0, 1] = 30.0
    out = anchor.transform_logits(logits, past_key_values=None, step_index=2)
    assert anchor.telemetry.fork_rows_gated == 0
    assert anchor.telemetry.argmax_corrections == 0
    assert torch.allclose(out, logits)


def test_mtp_speculative_rows_and_committed_reanchor():
    cache = _FakeHybridCache(seq_len=6)
    anchor = InitialProbabilityAnchor(alpha=0.4, rec_anchor_lambda=0.1, rec_reanchor_every=4)
    anchor.snap0 = capture_cache_snapshot(cache)
    anchor.phi0 = torch.linspace(-1.0, 2.0, steps=20, dtype=torch.bfloat16)
    anchor.phi_buf = anchor.phi0.clone()

    # 3 MTP speculative verification rows in bfloat16
    logits_mtp = torch.randn(1, 3, 20, dtype=torch.bfloat16)
    out = anchor.transform_logits(logits_mtp, past_key_values=cache, step_index=10)
    assert out.shape == (1, 3, 20)
    assert out.dtype == torch.float32  # preserve close rankings through sampling
    assert anchor.telemetry.total_rows_scored == 3

    cache.layers[1].recurrent_states[0].zero_()
    anchor.on_step_committed(cache, committed_tokens=2)
    assert anchor.telemetry.recurrent_reanchors == 0
    anchor.on_step_committed(cache, committed_tokens=2)
    assert anchor.telemetry.recurrent_reanchors == 1
    assert cache.layers[1].recurrent_states[0].abs().sum().item() > 0.0


def test_working_conclusion_can_change_without_erasing_original_probabilities():
    anchor = InitialProbabilityAnchor()
    anchor.phi0 = torch.tensor([3.2, 0.1, -0.5, 1.6], dtype=torch.bfloat16)
    anchor.phi_buf = anchor.phi0.clone()
    original = anchor.phi0.clone()

    # Intermediate wave strongly dislikes token 0, likes token 1
    step_logits = torch.tensor([[[ -5.0, 6.0, 0.0, -4.0 ]]], dtype=torch.float32)
    lp_neutral = torch.log_softmax(torch.zeros(4, dtype=torch.float32), dim=-1)
    anchor.layer_conclusion_into_buffer(step_logits, lp_neutral, weight=0.5)

    buf = anchor.phi_buf.float()
    assert torch.equal(anchor.phi0, original)
    assert buf[0].item() < 0.74 * 3.2
    # Token 1 gained positive support from the verified wave conclusion
    assert buf[1].item() > 0.5


def test_original_prior_cannot_override_explicit_input_revision():
    anchor = InitialProbabilityAnchor()
    anchor.phi0 = torch.tensor([4.0, -2.0, 1.0])
    anchor.phi_buf = anchor.phi0.clone()
    original = anchor.phi0.clone()
    anchor.revise_input(torch.tensor([-2.0, 4.0, 1.0]))
    logits = torch.tensor([[3.0, 3.01, 1.5]])
    result = anchor.transform_logits(logits, None, 0)
    assert result.argmax().item() == 1
    assert torch.equal(anchor.phi0, original)
    assert anchor.telemetry.initial_rows_active > 0  # uncontradicted channel survives


def test_log_odds_bound_and_observed_tokyo_regression():
    anchor = InitialProbabilityAnchor()
    anchor.phi0 = torch.tensor([4.0, 3.28125, 3.40625, 4.0, 4.0])
    anchor.phi_buf = anchor.phi0.clone()
    # Actual Granite top candidates: N, To, The, Os, J. The old bias chose N.
    logits = torch.tensor([[17.75, 18.0, 17.125, 16.125, 16.0]], dtype=torch.bfloat16)
    result = anchor.transform_logits(logits, None, 0)
    assert result.dtype == torch.float32 and result.argmax().item() == 1
    delta = result - logits.float()
    assert (delta.max()-delta.min()).item() <= anchor.max_log_odds_shift + 1e-6
    assert not torch.equal(result, logits.float())  # bounded participation, not alpha=0


def test_default_anchor_preserves_recurrent_transition_state():
    cache = _FakeHybridCache()
    anchor = InitialProbabilityAnchor(rec_reanchor_every=1)
    anchor.snap0 = capture_cache_snapshot(cache)
    cache.layers[1].recurrent_states[0].zero_()
    anchor.on_step_committed(cache, 32)
    assert cache.layers[1].recurrent_states[0].count_nonzero() == 0
    assert anchor.telemetry.recurrent_reanchors == 0


def test_ask_anchored_parses_stream_chat_events():
    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3] if text.strip() else []

    class _FakeUnifiedEngine:
        tokenizer = _FakeTokenizer()
        _active_thought_anchor = None

        def stream_chat(self, messages, **kwargs):
            anchor = self._active_thought_anchor
            assert anchor is not None
            anchor.phi0 = torch.tensor([0.0, 1.5, 2.0, 2.5, 0.5], dtype=torch.bfloat16)
            yield {"type": "delta", "phase": "thinking", "text": "step 1 "}
            yield {"type": "delta", "phase": "answer", "text": "set_wifi(ON)"}
            yield {
                "type": "done",
                "thinking_text": "step 1 ",
                "answer_text": "set_wifi(ON)",
                "metrics": {"decode_tok_per_s": 42.5, "generated_tokens": 12},
            }

    eng = _FakeUnifiedEngine()
    tb = QuintessentiaThoughtBuffer(eng)
    res = tb.ask_anchored([{"role": "user", "content": "plan"}], enable_thinking=True)
    assert res["answer"] == "set_wifi(ON)"
    assert res["thinking"].strip() == "step 1"
    assert res["metrics"]["decode_tok_per_s"] == 42.5
    assert res["phi0_alignment"] > 1.5
    assert eng._active_thought_anchor is None


def test_original_channel_participates_even_when_working_field_is_empty():
    anchor = InitialProbabilityAnchor(alpha=0.5, initial_weight=0.75)
    anchor.phi0 = torch.tensor([0.0, 3.0, -1.0, 0.2])
    original = anchor.phi0.clone()
    anchor.phi_buf = torch.zeros(4)
    raw = torch.zeros(1, 4)
    for step in (1, 40, 1000):
        actual = anchor.transform_logits(raw, None, step)
        assert actual.argmax(-1).item() == 1
        assert not torch.equal(actual.softmax(-1), raw.softmax(-1))
        assert torch.equal(anchor.phi0, original)
    assert anchor.telemetry.initial_rows_active == 3
    assert anchor.telemetry.initial_logit_l1 > 0
    with pytest.raises(ValueError):
        InitialProbabilityAnchor(initial_weight=0)


def test_failed_mid_probe_restores_borrowed_cache_and_capture_metadata():
    cache = _FakeHybridCache(seq_len=12)
    original = capture_cache_snapshot(cache)
    keys = cache.layers[0].keys.clone()
    sentinel = torch.ones(2)
    engine = SimpleNamespace(_prefetch_next_step=False)
    u = SimpleNamespace(engine=engine, fast_qwen=False, captured={'post_norm':sentinel},
                        _last_prompt_opened_think=True, _last_prompt_chatml_think=True)
    u._neutral_logprob_cache = (torch.zeros(4),torch.zeros(4),[1,2])
    def fail(*args, **kwargs):
        cache.layers[0].keys = torch.cat([keys,keys[...,:2,:]],-2)
        cache.layers[0].values = torch.cat([cache.layers[0].values,keys[...,:2,:]],-2)
        cache.layers[1].recurrent_states[0].zero_()
        engine._prefetch_next_step = True
        u.captured['post_norm'] = torch.zeros(2)
        u._last_prompt_opened_think = False
        raise RuntimeError('mid-probe failed after mutation')
    engine._forward_step = fail
    anchor = InitialProbabilityAnchor()
    with pytest.raises(RuntimeError,match='mid-probe failed'):
        anchor.on_prefill_end(u,cache,torch.zeros(1,4))
    assert torch.equal(cache.layers[0].keys,keys)
    assert cache.layers[0].values.shape[-2] == 12
    assert torch.equal(cache.layers[1].recurrent_states[0],original.rec_states[1])
    assert u.captured['post_norm'] is sentinel
    assert u._last_prompt_opened_think and u._last_prompt_chatml_think
    assert engine._prefetch_next_step is False
    assert anchor.snap0 is None and anchor.phi0 is None


def test_rowwise_restore_preserves_prealloc_and_pinned_kv_layers():
    from quintessentia_cli.kv_offload import _get_classes

    PreallocCls, PinnedCls, _ = _get_classes()
    dev = torch.device("cpu")
    for layer in (
        PreallocCls(initial_capacity=256, target_device=dev),
        PinnedCls(initial_capacity=256, chunk_pad=32, pin_memory=False, target_device=dev),
    ):
        # Prefill 5 tokens
        k_pre = torch.randn(1, 2, 5, 4)
        v_pre = torch.randn(1, 2, 5, 4)
        layer.update(k_pre, v_pre)
        assert layer.get_seq_length() == 5

        # Simulate RowwiseVerification across 3 speculative rows (row 0, row 1, row 2)
        k0, v0 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
        k1, v1 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
        k2, v2 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)

        layer.update(k0, v0)
        snap_row0 = capture_cache_snapshot(SimpleNamespace(layers=[layer]))
        layer.update(k1, v1)
        snap_row1 = capture_cache_snapshot(SimpleNamespace(layers=[layer]))
        layer.update(k2, v2)
        assert layer.get_seq_length() == 8

        # Exact RowwiseVerification.restore() rollback to keep=1 (row 0 -> seq_len 6)
        state = snap_row0.layer_states[0]
        vars(layer).clear()
        vars(layer).update(state)

        assert layer.get_seq_length() == 6
        expected_k6 = torch.cat([k_pre, k0], dim=2)
        expected_v6 = torch.cat([v_pre, v0], dim=2)
        assert torch.equal(layer.keys, expected_k6)
        assert torch.equal(layer.values, expected_v6)

        # Next normal decode step must append cleanly at position 6 -> seq_len 7
        k_next, v_next = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
        out_k, out_v = layer.update(k_next, v_next)
        assert layer.get_seq_length() == 7
        assert torch.equal(out_k, torch.cat([expected_k6, k_next], dim=2))
        assert torch.equal(out_v, torch.cat([expected_v6, v_next], dim=2))

        # Also verify restore_cache_snapshot() crop path works on the new state format
        restore_cache_snapshot(SimpleNamespace(layers=[layer]), snap_row1)
        # snap_row1 had target_len=7, cur_len=7 -> offload/no-op without error
        assert layer.get_seq_length() == 7
        restore_cache_snapshot(SimpleNamespace(layers=[layer]), snap_row0)
        assert layer.get_seq_length() == 6
        layer.reset()
        assert "_quintessentia_pinned_seq_len" not in vars(layer)
