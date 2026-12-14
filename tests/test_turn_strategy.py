"""Request boundaries for predictions. No live model, server or GPU required."""
import torch
import pytest

from test_cpu_independence import tiny_checkpoint
from test_pause_resume import MESSAGES, OPTIONS
from src.general_speculation import MirrorSpeculationScale
from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for key, sub in (("HUD_TELEMETRY", "hud.json"), ("KV_DISK_DIR", "kv"),
                     ("TOKEN_LEDGER_DIR", "sessions")):
        monkeypatch.setenv("QUINTESSENTIA_" + key, str(tmp_path / sub))
    tiny_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16",
            speculation="lookup", prefill_chunk_tokens=32, max_context_tokens=1024,
            verbose=False, enable_token_ledger=True) as eng:
        eng.speculator.mirror_spec = MirrorSpeculationScale(max_drafts=3)
        yield eng


def test_identical_fresh_first_step_after_other_request(runtime, monkeypatch):
    engine = runtime
    mirror = engine.speculator.mirror_spec
    prepare = engine._prepare_prompt_and_cache
    sample = engine._sample_next_token
    probes = []

    def wrapped_prepare(*a, **kw):
        result = prepare(*a, **kw)
        probes.append(dict(ids=tuple(result[0]), cached=result[1]))
        return result

    def wrapped_sample(row, *a, **kw):
        probe = probes[-1]
        if "logits" not in probe:
            probe.update(logits=row.detach().cpu().clone(), status=mirror._last_state,
                         cap=mirror._current_cap, scar=mirror.latest_scar is not None,
                         map=dict(engine._turn_feedback.prompt.body))
        return sample(row, *a, **kw)

    monkeypatch.setattr(engine, "_prepare_prompt_and_cache", wrapped_prepare)
    monkeypatch.setattr(engine, "_sample_next_token", wrapped_sample)
    results = []
    for old, cancel in (("alpha", False), ("beta", True)):
        other = [dict(role="system", content=old), dict(role="user", content=old*15)]
        previous = engine.stream_chat(other, pause_id=old, **OPTIONS)
        next(previous)
        # Exercise the real decision function with a controlled rejected MTP draft.
        engine._turn_feedback.prompt.append(1, {5: 1.}, {5: 1.})
        mirror.pick_depth([.1, .2, .3], 3)
        mirror.record_verification(proposed=3, accepted=0, position=4, drafts=[5,6,7],
                    verified_token=8, reject_hidden=torch.ones(4), reject_out=torch.ones(2))
        assert mirror._current_cap == 1 and mirror.latest_scar is not None
        if cancel:
            previous.close()
        else:
            list(previous)
        end = (mirror._last_state, mirror._current_cap, mirror.latest_scar is not None)
        list(engine.stream_chat(MESSAGES, **OPTIONS))
        probe = probes[-1]
        print("old",old,"cancel",cancel,"end",end,"next",probe["status"],probe["cap"],
              "scar",probe["scar"],"map",probe["map"],"cached",probe["cached"])
        results.append((end, probe))
    a, b = [probe for _,probe in results]
    print("same ids",a["ids"] == b["ids"], "equal logits",torch.equal(a["logits"], b["logits"]))
    assert a["ids"] == b["ids"] and torch.equal(a["logits"], b["logits"])
    for end, probe in results:
        assert not probe["cached"] and not probe["map"]
        assert end == ("UNKNOWN", 3, False)
        assert (probe["status"],probe["cap"],probe["scar"]) == end


def test_fast_vocab_forgets_dynamic_rows_but_preserves_address():
    from src.native_mtp import NativeMTPHead
    h = NativeMTPHead.__new__(NativeMTPHead)
    torch.nn.Module.__init__(h)
    h.fast_vocab_enabled = True
    h._shortlist_static_len = 2
    h._initial_shortlist_tail = (2, 3)
    h._shortlist_ring_cursor = 0
    h._shortlist_ids = list(range(4))
    h._shortlist_vocab_size = 12
    h._shortlist_pos = {n:n for n in h._shortlist_ids}
    h._shortlist_gpu = torch.arange(4, dtype=torch.int32)
    h._shortlist_long = h._shortlist_gpu.long()
    gpu = h._shortlist_gpu
    h._observe_fast_vocab_tokens([9, 10])
    assert h._sync_fast_vocab_gpu()[0].tolist() == [0, 1, 9, 10]
    h.reset_draft_history()
    a,b = h._sync_fast_vocab_gpu()
    assert a is gpu and a.tolist() == b.tolist() == [0,1,2,3]
    assert h._shortlist_ring_cursor == 0 and h._shortlist_pos == {n:n for n in range(4)}


def test_prefill_forecast_credits_inactive_blocks_within_physical_cap(monkeypatch):
    f = QuintessentiaUnifiedEngine._prefill_forecast_available
    stats = {"reserved_bytes.all.current": 6100, "active_bytes.all.current": 5600,
             "inactive_split_bytes.all.current": 120}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _:stats)
    assert f(950, 360, None) == 860
    assert f(520, 360, None) == 520
    assert f(360, 450, None) == 360
    stats["active_bytes.all.current"] = 6100
    assert f(950, 360, None) == 360
    stats.clear()
    assert f(950, 360, None) == 360


def test_moe_next_prefill_does_not_use_previous_probe(tmp_path):
    from test_mirror_scales_v4 import _make_synthetic_experts
    from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
    from src.execution_feedback import ExecutionFeedback
    from torch.nn.functional import silu
    weights = _make_synthetic_experts(2, 4, 128, 128)
    cache = LazyMoEBinaryHalvingCache(lambda li,e: weights[li,e],
        num_layers=2, num_experts=4, device=torch.device("cpu"), store_cubes=5,
        root_bits=8, group_size=64, use_fwht=True, cache_on_gpu=False,
        max_cache_bytes=4<<20, host_cache_bytes=4<<20, expert_rest_tol=0.,
        imprint_puzzle=True, imprint_depths=(5,4,3,2), graphify_feedback="v4")
    ov = cache._imprint_overlay
    x = torch.randn(8,128,generator=torch.Generator().manual_seed(82)).bfloat16()
    idx = torch.tensor([[0,1]] * 8)
    w = torch.tensor([[.6,.4]] * 8)
    try:
        def run(v):
            ov.set_execution_feedback(ExecutionFeedback("active"))
            y = cache.forward_layer_moe(0, v, idx, w, silu)
            assert ov.post_prefill_warmup_scale.prefill_layers_mapped
            assert ov._crystal_scars or cache._lru
            ov.set_execution_feedback(None)
            return y.clone()
        ref=run(x)
        run(x.flip(0).neg())
        other=run(x)
        diff = (ref.float()-other.float()).abs().max().item()
        print("MoE prefill next turn max abs", diff)
        assert torch.equal(ref,other)
    finally:
        cache.close()
