"""Regression & invariant test suite for v2.2 unified organism components:
  1. Canonical Stone-Law projection Strategy_t = alpha * ObservedBehavior_(t-1) + accelerator router fix.
  2. Honest weighted MoE SPLIT signal & plane-margin SPLIT signal.
  3. Strict positional 2D-A2 (exact 2^(2k) codebook), 4D-D4, 8D-E8 lattices & RaggedSeamPermutedLinear.
  4. FDS (E - lambda*S) loop/end detector & RSSF generation-level collapse monitor (Phi_0 drift).
  5. StaticHybridKVCache snapshot/restore/sync_back & dp4a M=1 graph flag.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from src.dense_cudagraph_runner import StaticHybridKVCache
from src.fds_generation_monitor import FDSLoopAndEndMonitor, RSSFGenerationMonitor
from src.mirror_scales_v4 import MirrorAcceleratorRouter, eval_legacy_mirror_equality_step
from src.prefill_layer_verifier import (
    compute_plane_remainder_split_signal,
    compute_weighted_moe_split_signal,
)
from src.quintessentia_lattice_geometry import (
    RaggedSeamPermutedLinear,
    quantize_d4_lattice_fwht,
    quantize_e8_lattice_fwht,
    quantize_strict_a2_matrix,
)
from src.quintessentia_q1_cube_nvrtc import set_dp4a_m1_graph_active


def test_historical_projection_adapter_and_router_fix() -> None:
    # Preserve the historical ablation, not a contract for the new center path.
    eval_mirror_equality_step = eval_legacy_mirror_equality_step
    p0, p1, p2, p3 = (0.9, 0.2, 0.1), (0.3, 0.8, 0.4), (0.4, 0.7, 0.9), (0.1, 0.2, 0.95)
    res = eval_mirror_equality_step(p0, p1, p2, p3)
    # Stone Law projection: Strategy_t == scar_alpha * ObservedBehavior_(t-1)
    for a, b in zip(res.strategy, p1):
        assert abs(a - res.scar_alpha * b) < 1e-12
    # Exact reversible scar identity: alpha * P1 + r == P2
    for a, b, r in zip(p1, p2, res.scar_residual):
        assert abs(res.scar_alpha * a + r - b) < 1e-12
    # Opposite past & future -> canonical SPLIT
    res_opp = eval_mirror_equality_step((1.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (-1.0, 0.0))
    assert res_opp.state == "SPLIT"
    # Strictly orthogonal past & future -> canonical SPLIT (never false UNKNOWN)
    res_orth = eval_mirror_equality_step((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0))
    assert res_orth.state == "SPLIT"
    # Legacy weighted mode still supported when explicitly requested
    res_w = eval_mirror_equality_step(p0, p1, p2, p3, strategy_mode="weighted")
    assert res_w.strategy != res.strategy

    # Accelerator router: distinct Outcome vs ObservedBehavior can genuinely trigger non-EQUAL and pick faster path
    router = MirrorAcceleratorRouter("test_router")
    def slow_fn():
        s = 0
        for i in range(40000):
            s += i
        return s
    def fast_fn():
        return 42
    out, winner = router.select_and_run("b0", "slow", slow_fn, "fast", fast_fn, is_cuda=False)
    rec = router.stats()["records"]["b0"]
    assert winner == "fast" and out == 42
    assert rec["mirror_state"] in ("TENSION", "SPLIT")


def test_weighted_moe_split_and_plane_margin() -> None:
    # Exact mode: ANY missing expert forces SPLIT (never silent substitution)
    sig_ex = compute_weighted_moe_split_signal([0.7, 0.2, 0.08, 0.02], [True, True, True, False], exact_mode=True)
    assert sig_ex.is_split and sig_ex.missing_count == 1
    assert abs(sig_ex.miss_router_mass - 0.02) < 1e-6

    sig_all = compute_weighted_moe_split_signal([0.7, 0.2, 0.1], [True, True, True], exact_mode=True)
    assert not sig_all.is_split and sig_all.state == "EQUAL"

    # Approximate draft check: weighted missing mass threshold 0.50
    sig_lo = compute_weighted_moe_split_signal([0.6, 0.25, 0.15], [True, False, True], exact_mode=False, mass_threshold=0.50)
    sig_hi = compute_weighted_moe_split_signal([0.6, 0.25, 0.15], [False, True, True], exact_mode=False, mass_threshold=0.50)
    assert not sig_lo.is_split and sig_hi.is_split

    # Plane remainder logit margin
    st_eq, m_eq = compute_plane_remainder_split_signal(torch.tensor([5.0, 1.0, 0.0]), margin_threshold=2.0)
    st_sp, m_sp = compute_plane_remainder_split_signal(torch.tensor([5.0, 4.5, 0.0]), margin_threshold=2.0)
    assert st_eq == "EQUAL" and abs(m_eq - 4.0) < 1e-5
    assert st_sp == "SPLIT" and abs(m_sp - 0.5) < 1e-5


def test_strict_a2_d4_e8_lattices_and_ragged_seam_permutation() -> None:
    torch.manual_seed(123)
    w = torch.randn(128, 256, dtype=torch.float32) * 0.05
    w_norm = float(w.norm().item())

    # 1. Strict 2D-A2 codebook fits strictly in 2^(2k) indices with 0 overflow and beats 1D-Q1!
    a2 = quantize_strict_a2_matrix(w, k_bits=3, group_size=64, use_fwht=True)
    assert int(a2.codes.max().item()) < (1 << 6)
    e_a2 = float((w - a2.dequantize(torch.float32)).norm().item()) / w_norm

    d4_rec = quantize_d4_lattice_fwht(w, k_bits=3, group_size=64)
    e_d4 = float((w - d4_rec).norm().item()) / w_norm
    e8_rec = quantize_e8_lattice_fwht(w, k_bits=3, group_size=64)
    e_e8 = float((w - e8_rec).norm().item()) / w_norm

    # Baseline uniform 1D-Q1 at k=3
    rp_unif = RaggedSeamPermutedLinear.build_from_weight(w, None, zone_ks=(3, 3, 3, 3), group_size=64, lattice="q1")
    eye_x = torch.eye(256)
    e_q1 = float((w - rp_unif.forward(eye_x).T).norm().item()) / w_norm
    assert e_a2 < e_q1, f"Expected strict 2D-A2 ({e_a2:.5f}) < 1D-Q1 ({e_q1:.5f})"
    assert e_d4 < e_q1 and e_e8 < e_d4, f"Expected E8 ({e_e8:.5f}) < D4 ({e_d4:.5f}) < Q1 ({e_q1:.5f})"

    # 2. RaggedSeamPermutedLinear beats uniform k=3 on heavy-tailed live activations at equal avg 3.0 bpw
    ch_scale = torch.exp(torch.randn(256) * 1.4)
    x = torch.randn(32, 256) * ch_scale.unsqueeze(0)
    y_ref = F.linear(x, w)
    y_norm = float(y_ref.norm().item()) + 1e-12

    e_unif_y = float((y_ref - rp_unif.forward(x)).norm().item()) / y_norm
    rp_mix = RaggedSeamPermutedLinear.build_from_weight(w, x, zone_ks=(5, 3, 2, 2), group_size=64, lattice="q1")
    e_mix_y = float((y_ref - rp_mix.forward(x)).norm().item()) / y_norm
    assert e_mix_y < e_unif_y, f"Expected ragged-seam mixed-k ({e_mix_y:.5f}) < uniform ({e_unif_y:.5f})"

    # Dropping cold 25% zone (k=0) reduces stored zone weights from 4 to 3
    rp_drop = RaggedSeamPermutedLinear.build_from_weight(w, x, zone_ks=(5, 4, 3, 0), group_size=64, lattice="a2")
    assert len(rp_drop.zone_weights) == 3
    assert rp_drop.forward(x).shape == y_ref.shape


def test_fds_loop_end_monitor_and_rssf_drift() -> None:
    mon = FDSLoopAndEndMonitor(window=6, min_steps_before_loop=8)
    # 1. Active developing generation (moderate E & S, fresh tokens) -> should NOT false-trigger LOOP_LOCKED
    for step in range(12):
        snap = mon.observe_scalars(token_id=100 + step, energy_e=1.1 + 0.3 * math.sin(step), entropy_s=1.8 + 0.4 * math.cos(step))
        assert snap.regime == "DEVELOPING"
    assert mon.first_fds_loop_step is None

    # 2. Enter repetition loop (low E, low S, flat F, repeating tokens) -> triggers LOOP_LOCKED
    for step in range(12):
        snap = mon.observe_scalars(token_id=50 + (step % 3), energy_e=0.04, entropy_s=0.08)
    assert mon.first_fds_loop_step is not None
    assert mon.history[-1].regime == "LOOP_LOCKED"

    # 3. RSSF generation monitor tracks Phi_0 drift and observer coherence KL
    rmon = RSSFGenerationMonitor(drift_threshold=0.5, coherence_kl_threshold=0.25)
    phi0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    rmon.anchor_phi0(phi0)
    h_ok = rmon.observe(torch.tensor([0.95, 0.1, 0.0, 0.0]), observer_coherence_kl=0.05)
    assert not h_ok.strategy_collapse
    h_bad = rmon.observe(torch.tensor([0.0, 1.0, 0.0, 0.0]), observer_coherence_kl=0.60)
    assert h_bad.unbounded_result_drift and h_bad.loss_of_observer_coherence and h_bad.strategy_collapse


def test_static_hybrid_kv_cache_and_dp4a_flag() -> None:
    # Verify dp4a flag toggle restores cleanly
    prev = set_dp4a_m1_graph_active(True)
    assert set_dp4a_m1_graph_active(prev) is True

    # Verify StaticHybridKVCache snapshot/restore/sync_back round-trip on CPU
    class _FakeKVLayer:
        def __init__(self):
            self.keys = torch.randn(1, 2, 4, 8)
            self.values = torch.randn(1, 2, 4, 8)

    class _FakeCache:
        def __init__(self):
            self.layers = [_FakeKVLayer(), _FakeKVLayer()]

    ref = _FakeCache()
    sc = StaticHybridKVCache(ref, max_seq=16, device=torch.device("cpu"))
    snap = sc.snapshot_tensors()
    new_k = torch.ones(1, 2, 1, 8) * 7.0
    new_v = torch.ones(1, 2, 1, 8) * -3.0
    sc.pos_gpu.fill_(4)
    sc.update(new_k, new_v, layer_idx=0)
    assert float(sc._k[0][0, 0, 4, 0].item()) == 7.0
    sc.restore_tensors(snap)
    assert float(sc._k[0][0, 0, 4, 0].item()) == 0.0
    sc.pos_gpu.fill_(4)
    sc.update(new_k, new_v, layer_idx=0)
    sc.sync_back_to(ref, final_seq_len=5)
    assert ref.layers[0].keys.shape == (1, 2, 5, 8)
    assert float(ref.layers[0].keys[0, 0, 4, 0].item()) == 7.0


def test_moe_static_sliding_window_kv_cache_model_agnostic() -> None:
    from src.moe_cudagraph_runner import StaticSlidingWindowKVCache

    # Test arbitrary layer count (e.g. 5 layers, NOT hardcoded 36!) with mixed full & sliding layers
    class _FakeLayer:
        def __init__(self, sw=None):
            self.keys = torch.randn(1, 2, 4, 8)
            self.values = torch.randn(1, 2, 4, 8)
            self.sliding_window = sw
            self.cumulative_length = 4

    class _FakeHFCache:
        def __init__(self):
            self.layers = [_FakeLayer(sw=4 if i % 2 == 0 else None) for i in range(5)]

    ref = _FakeHFCache()
    kv = StaticSlidingWindowKVCache(num_layers=5, num_kv_heads=2, head_dim=8, max_seq=16, device=torch.device("cpu"), dtype=torch.float32)
    assert kv.load_from_hf_cache(ref) == 4
    kv.graph_mode = True
    kv.pos_gpu.fill_(4)
    k_new = torch.ones(1, 2, 1, 8) * 3.0
    v_new = torch.ones(1, 2, 1, 8) * -2.0
    kv.update(k_new, v_new, layer_idx=0)
    assert float(kv.k[0][0, 0, 4, 0].item()) == 3.0
    # Sync back respects sliding_window=4 (keeps last 3 tokens) on even layers and full 5 tokens on odd layers
    kv.sync_back_to_hf_cache(ref, final_seq_len=5)
    assert ref.layers[0].keys.shape == (1, 2, 3, 8)
    assert ref.layers[1].keys.shape == (1, 2, 5, 8)
    assert float(ref.layers[0].keys[0, 0, -1, 0].item()) == 3.0


def test_universal_mtp_diagnostics_all_families():
    from src.mtp_diagnostics import diagnose_checkpoint_mtp

    class _FakeSource:
        def __init__(self, name, cfg, names, mtp_entries=None, shapes=None):
            self.model_dir = name
            self.config = cfg
            self._post_shapes = {k: () for k in names}
            self._mtp = mtp_entries or {}
            self._shapes = shapes or {}

        def mtp_entries(self):
            return dict(self._mtp)

        def tensor_shape(self, entry):
            return self._shapes[entry]

    # 1. Qwen3.5 / Qwythos native MTP -> detected & auto-enabled; chat routes to CUDAGraph
    q_mtp = {"mtp.fc.weight": "fc", "mtp.layers.0.mlp.gate_proj.weight": "g"}
    s_qwen = _FakeSource(
        "Qwythos-9B-v2-MTP-BF16",
        {"model_type": "qwen3_5_text", "num_hidden_layers": 32},
        ["blk.0.attn_q.weight", "blk.32.ffn_gate.weight"],
        mtp_entries=q_mtp,
        shapes={"fc": (4096, 8192), "g": (12288, 4096)},
    )
    r_qwen = diagnose_checkpoint_mtp(s_qwen, device_type="cuda", free_vram_bytes=6 * 1024**3, trunk_vram_bytes=4 * 1024**3)
    assert r_qwen.has_mtp_weights is True
    assert r_qwen.family == "qwen3_5_native"
    assert r_qwen.adapter_supported is True
    assert r_qwen.auto_enable_mtp is True
    assert r_qwen.decode_route_greedy == "native_mtp_cudagraph_dp4a"
    assert r_qwen.decode_route_stochastic == "native_mtp_stochastic_cudagraph_dp4a"

    # 2. DeepSeek-V3 NextN -> honestly detected as unsupported family (never pretends absent or crashes!)
    s_ds = _FakeSource(
        "DeepSeek-V3",
        {"model_type": "deepseek_v3", "num_hidden_layers": 61, "num_nextn_predict_layers": 1, "n_routed_experts": 256},
        ["model.layers.61.eh_proj.weight", "model.layers.61.enorm.weight"],
    )
    r_ds = diagnose_checkpoint_mtp(s_ds, device_type="cuda")
    assert r_ds.has_mtp_weights is True
    assert r_ds.family == "deepseek_nextn"
    assert r_ds.adapter_supported is False
    assert r_ds.auto_enable_mtp is False

    # 3. Standard dense model WITHOUT MTP -> auto_enable_mtp=False, routes straight to CUDAGraph
    s_llama = _FakeSource(
        "Llama-3-8B",
        {"model_type": "llama", "num_hidden_layers": 32},
        ["model.layers.0.self_attn.q_proj.weight"],
    )
    r_llama = diagnose_checkpoint_mtp(s_llama, device_type="cuda", full_residency=True)
    assert r_llama.has_mtp_weights is False
    assert r_llama.family == "none"
    assert r_llama.auto_enable_mtp is False
    assert r_llama.decode_route_greedy == "dense_cudagraph_dp4a"
    assert r_llama.decode_route_stochastic == "dense_cudagraph_dp4a"

    # 4. Giant MoE WITHOUT MTP -> auto_enable_mtp=False, routes straight to Pre-Gating O_DIRECT
    s_moe = _FakeSource(
        "GPTOSS-120B",
        {"model_type": "gpt_oss", "num_hidden_layers": 36, "num_local_experts": 128},
        ["blk.0.ffn_gate_exps.weight"],
    )
    r_moe = diagnose_checkpoint_mtp(s_moe, device_type="cuda")
    assert r_moe.has_mtp_weights is False
    assert r_moe.auto_enable_mtp is False
    assert r_moe.decode_route_greedy == "moe_exact_pregating_o_direct"

    # 5. Already-allocated trunk/lm_head VRAM is NOT double-subtracted when sizing Q1 MTP placement
    r_alloc = diagnose_checkpoint_mtp(
        s_qwen,
        device_type="cuda",
        free_vram_bytes=2 * 1024**3,
        trunk_vram_bytes=2 * 1024**3,
        already_allocated_vram_bytes=2 * 1024**3,
    )
    assert r_alloc.fits_vram_without_eviction is True
    assert r_alloc.preferred_device == "cuda"
    assert r_alloc.auto_enable_mtp is True


def test_kv_preallocated_canonical_device_no_realloc() -> None:
    from quintessentia_cli.kv_offload import _build_kv_classes

    PreallocatedGPUDynamicLayer = _build_kv_classes()[0]
    assert PreallocatedGPUDynamicLayer._same_device(torch.device("cpu"), torch.device("cpu")) is True
    assert PreallocatedGPUDynamicLayer._same_device(torch.device("cuda"), torch.device("cuda:0")) is True
    assert PreallocatedGPUDynamicLayer._same_device(torch.device("cuda:0"), torch.device("cuda:1")) is False

    layer = PreallocatedGPUDynamicLayer(initial_capacity=256)
    k0 = torch.randn(1, 2, 16, 8)
    v0 = torch.randn(1, 2, 16, 8)
    layer.update(k0, v0)
    ptr_k = layer._gpu_k.data_ptr()
    ptr_v = layer._gpu_v.data_ptr()
    # Re-ensuring capacity within existing cap must reuse exact storage with zero reallocation
    layer._ensure_gpu_capacity(1, 2, 32, 8, k0.dtype, torch.device("cpu"))
    assert layer._gpu_k.data_ptr() == ptr_k
    assert layer._gpu_v.data_ptr() == ptr_v


def test_exact_stochastic_speculative_rejection_sampling() -> None:
    from quintessentia_cli.unified_runtime import SamplingConfig, sampling_probs_from_logits
    from src.general_speculation import verify_stochastic_speculative_rows

    cfg = SamplingConfig(temperature=0.8, top_p=1.0, top_k=0)
    p_logits = torch.tensor([[2.2, 1.4, 0.3, -0.5]], dtype=torch.float32)
    q_logits = torch.tensor([[1.0, 2.0, 0.8, 0.2]], dtype=torch.float32)
    p_true = sampling_probs_from_logits(p_logits[0], [], cfg)
    q_dist = sampling_probs_from_logits(q_logits[0], [], cfg)

    # 1. Identical draft & target distributions -> 100% acceptance across depth=2
    rng_eq = torch.Generator().manual_seed(7)
    logits_3 = p_logits.unsqueeze(0).expand(1, 3, 4).contiguous()
    emitted, accepted, hit_eos = verify_stochastic_speculative_rows(
        logits_3,
        [0, 1],
        [p_true, p_true],
        gen_history=[],
        sampling_cfg=cfg,
        eos=set(),
        stop_on_eos=True,
        rng=rng_eq,
    )
    assert accepted == 2 and len(emitted) == 3 and hit_eos is False

    # 2. Mismatched draft q vs target p -> empirical first-token distribution matches exact target p!
    rng = torch.Generator().manual_seed(42)
    counts = torch.zeros(4, dtype=torch.float64)
    trials = 2500
    logits_2 = p_logits.unsqueeze(0).expand(1, 2, 4).contiguous()
    for _ in range(trials):
        d0 = int(torch.multinomial(q_dist, 1, generator=rng).item())
        em, _acc, _eos = verify_stochastic_speculative_rows(
            logits_2,
            [d0],
            [q_dist],
            gen_history=[],
            sampling_cfg=cfg,
            eos=set(),
            stop_on_eos=True,
            rng=rng,
        )
        counts[em[0]] += 1.0
    emp = counts / trials
    max_err = float((emp - p_true.double()).abs().max().item())
    assert max_err < 0.035, f"Rejection sampling distribution drift too high: emp={emp.tolist()} vs p={p_true.tolist()}"


def test_mirror_v4_cache_lock_and_null_io_pool_safety() -> None:
    import threading
    from collections import OrderedDict
    from src.mirror_scales_v4 import MirrorIsolatedMoEOverlayV4

    class _FakeCache:
        def __init__(self):
            self.device = torch.device("cpu")
            self.num_layers = 48
            self.num_experts = 512
            self.root_bits = 8
            self.group_size = 64
            self.use_fwht = False
            self.sinkhorn_iters = 1
            self.max_cache_bytes = 64 * 1024
            self.host_cache_bytes = 0
            self.cache_on_gpu = False
            self._lru = OrderedDict()
            self._host_lru = OrderedDict()
            self._cached_bytes = 0
            self._host_cached_bytes = 0
            self._mirror_anchors = {}
            self.expert_cubes = {}
            self.unique_experts_carved = set()
            self.total_cubes_carved = 0
            self.hits = 0
            self.host_hits = 0
            self.misses = 0
            self.evictions = 0
            self.routed_slots_total = 0
            self.routed_slots_executed = 0
            self.expert_calls = 0
            self.expert_cubes_executed = 0.0
            self.expert_reader = lambda li, eid: (torch.zeros(4, 4), torch.zeros(4, 2))
            self.expert_batch_reader = None

    fc = _FakeCache()
    ov = MirrorIsolatedMoEOverlayV4(fc, enable_l3_cache=False)
    try:
        # High-expert MoE (512 experts) keeps large sequential burst floor (>= 16)
        assert ov.load_dispatcher.min_batch_span >= 16
        assert ov.load_dispatcher.batch_span >= 16

        # _submit_io safely falls back synchronously even when _io_pool is None
        saved_pool = ov._io_pool
        ov._io_pool = None
        fut = ov._submit_io(lambda a, b: a + b, 19, 23)
        assert fut.done() and fut.result() == 42
        ov._io_pool = saved_pool

        # Concurrent stats() + cache mutation/eviction never raises KeyError or OrderedDict mutation error
        errors: list[BaseException] = []
        def _mutator():
            try:
                for i in range(120):
                    t_gu = {
                        "packed_lo": torch.zeros((3, 4), dtype=torch.uint8),
                        "qscale": torch.ones((3, 4), dtype=torch.float16),
                        "qzero": torch.zeros((3, 4), dtype=torch.float16),
                        "row_scale": torch.ones((4,), dtype=torch.float16),
                        "col_scale": torch.ones((4,), dtype=torch.float16),
                    }
                    t_dn = {
                        "packed_lo": torch.zeros((3, 4), dtype=torch.uint8),
                        "qscale": torch.ones((3, 4), dtype=torch.float16),
                        "qzero": torch.zeros((3, 4), dtype=torch.float16),
                        "row_scale": torch.ones((4,), dtype=torch.float16),
                        "col_scale": torch.ones((4,), dtype=torch.float16),
                    }
                    ov._store_crystal((i % 8, i), t_gu, t_dn, 4096, 0, set())
            except BaseException as exc:
                errors.append(exc)
        def _reader():
            try:
                for _ in range(120):
                    ov.stats()
            except BaseException as exc:
                errors.append(exc)
        t1 = threading.Thread(target=_mutator)
        t2 = threading.Thread(target=_reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, f"Concurrent cache/stats raised: {errors}"
    finally:
        ov.close()


def test_def001_sliced_experts_forward_t1_returns_2d():
    from quintessentia_cli.model_source import _fast_moe_dispatch

    exp = torch.nn.Module()
    exp.act_fn = torch.nn.SiLU()
    hs = torch.randn((1, 8), dtype=torch.float32)
    idx = torch.tensor([[0, 1]], dtype=torch.long)
    wts = torch.tensor([[0.6, 0.4]], dtype=torch.float32)

    # Fast L1 GPU path returns strict 2D (1, hidden_dim)
    out = _fast_moe_dispatch(
        exp,
        hs,
        idx,
        wts,
        num_exp=4,
        load_batch_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use fast fn")),
        bias_lookup_fn=None,
        input_weighted=False,
        layer_idx=0,
        gpu_l1_fast_fn=lambda self_exp, x0, ti, tw: torch.ones((1, 8), dtype=torch.float32),
    )
    assert out.shape == (1, 8)
    assert out.ndim == 2

    # Fallback T=1 CPU dispatch path also returns strict 2D (1, hidden_dim)
    def _fake_load_batch(sub_ids, dev, comp_dtype, allow_evict):
        k_n = len(sub_ids)
        gate_w = torch.ones((k_n, 4, 8), dtype=comp_dtype, device=dev)
        up_w = torch.ones((k_n, 4, 8), dtype=comp_dtype, device=dev)
        down_w = torch.ones((k_n, 8, 4), dtype=comp_dtype, device=dev)
        return gate_w, up_w, down_w

    out_fb = _fast_moe_dispatch(
        exp,
        hs,
        idx,
        wts,
        num_exp=4,
        load_batch_fn=_fake_load_batch,
        bias_lookup_fn=None,
        input_weighted=False,
        layer_idx=0,
    )
    assert out_fb.shape == (1, 8)
    assert out_fb.ndim == 2


def test_def002_def004_mirror_speculation_and_metrics_wireup():
    from src.general_speculation import MirrorSpeculationScale

    m7 = MirrorSpeculationScale(max_drafts=3)
    depth = m7.pick_depth([0.95, 0.90, 0.85], max_allowed=3)
    assert depth >= 1
    m7.record_verification(proposed=depth, accepted=depth, position=4, drafts=[1] * depth, verified_token=1)
    st = m7.stats()
    assert "rssf_balance" in st
    metrics = {"spec_gate": {"mirror_spec": st}}
    ms7 = (metrics.get("spec_gate") or {}).get("mirror_spec")
    assert ms7 is not None and ms7.get("rssf_balance") == st["rssf_balance"]


def test_def005_def007_def009_def018_def038_sliced_loader_cpu(tmp_path, monkeypatch):
    import os
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import threading
    from quintessentia_cli.model_source import GGML_TYPE_MXFP4, _GGUFExpertCacheAndLoader

    loader = _GGUFExpertCacheAndLoader.__new__(_GGUFExpertCacheAndLoader)
    loader.device = torch.device("cpu")
    loader.dtype = torch.float32
    loader.max_expert_bytes = 32
    loader.num_slots = 4
    loader.arena = torch.zeros((4, 32), dtype=torch.uint8)
    loader._lru = OrderedDict()
    loader._l1_eids_by_layer = {0: {0, 1}}
    loader._l1_eids_tracked = True
    loader._l1_slot_map_gpu = {0: torch.tensor([0, 1, 2, 3], dtype=torch.int32)}
    loader._cache_lock = threading.RLock()
    loader._closed = False
    loader._host_slots = 4
    loader._host_arena = torch.zeros((4, 32), dtype=torch.uint8)
    loader._host_lru = OrderedDict()
    loader._host_free_slots = [3, 2, 1, 0]
    loader._h2d_pin = None
    loader._d2h_pin = None
    loader._h2d_event = None
    loader._stage_gpu = None
    loader._freq = {}
    loader._freq_ticks = 0
    loader._force_l1_refresh = False
    loader._prefill_l1_targets = {}
    loader._prefill_l2_targets = {}
    loader._route_trans = {}
    loader._route_trans_h = {
        (2, 0, 1): {2: 5, 3: 5},
    }
    loader._last_layer_top1 = {}
    loader._last_layer_eids = {}
    loader._pregating_layers = []
    loader._pregating_hooks = []
    loader._pregating_active = False
    loader._prefetch_lock = threading.Lock()
    loader._prefetch_pool = ThreadPoolExecutor(max_workers=1)
    loader._prefetch_futures = {}
    loader._prefetch_ready = OrderedDict()
    loader._pf_fd_lock = threading.Lock()
    loader._pf_fds = {}
    loader._pf_slot_lock = threading.Lock()
    loader._pf_pool_bufs = [torch.zeros(32, dtype=torch.uint8) for _ in range(16)]
    loader._pf_free_slots = [(i, None) for i in range(16)]
    loader._pf_pool_cap = 16
    loader._total_experts = 16
    loader._biases = {0: (None, None, None)}
    loader.hits = loader.host_hits = loader.prefetch_hits = loader.misses = 0
    loader.prefetch_submitted = loader.prefetch_ready_at_demand = loader.prefetch_late_at_demand = 0
    loader.gpu_l1_fast_layers = 0
    loader._staging = SimpleNamespace(close=lambda: None, _read_one=lambda *a, **k: None)
    loader._layer_meta = {
        0: {
            "num_experts": 4,
            "bg": 8,
            "bu": 8,
            "bd": 8,
            "tot": 24,
            "kind": "3d",
            "gate": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8)},
            "up": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8)},
            "down": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8)},
        },
        2: {"num_experts": 4, "bg": 8, "bu": 8, "bd": 8, "tot": 24, "kind": "3d"},
    }
    loader._read_single_expert_cpu_u8 = lambda li, eid: (
        loader._pf_free_slots.pop()[0],
        torch.zeros(32, dtype=torch.uint8),
    )

    try:
        # DEF-005 & DEF-007: stale ready eviction returns pinned slots instead of leaking
        sid0, _ = loader._borrow_pf_slot(24)
        loader._prefetch_ready[(0, 0)] = (sid0, torch.zeros(32, dtype=torch.uint8))
        free_before = len(loader._pf_free_slots)
        loader._schedule_next_layer_prefetch(0, [1])
        assert len(loader._pf_free_slots) >= free_before + 1 - len(loader._prefetch_futures)

        # DEF-007 (BLK-P2-001): attach_pregating_layers works via _staging when os.pread is absent,
        # returns 0 only when BOTH os.pread and _staging are absent, and _get_pf_fd preserves binary bytes.
        monkeypatch.delattr(os, "pread", raising=False)
        class _FakePreLayer(torch.nn.Module):
            def __init__(self, has_router: bool):
                super().__init__()
                self.post_attention_layernorm = torch.nn.Identity() if has_router else None
                self.mlp = SimpleNamespace(router=SimpleNamespace(weight=torch.zeros((4, 8)))) if has_router else None

        pg_layers = [_FakePreLayer(True), _FakePreLayer(False), _FakePreLayer(True)]
        attached_cnt = loader.attach_pregating_layers(pg_layers)
        assert attached_cnt == 2 and loader._pregating_active is True
        for hk in list(loader._pregating_hooks):
            hk.remove()
        loader._pregating_hooks.clear()
        loader._pregating_active = False

        orig_staging = loader._staging
        try:
            loader._staging = None
            assert loader.attach_pregating_layers(pg_layers) == 0
            assert loader._pregating_active is False

            # Binary _get_pf_fd check with CRLF bytes (\x0d\x0a must not be translated on Windows)
            bin_file = tmp_path / "expert_crlf.bin"
            payload = (b"\x01\x0d\x0a\x02\x0d\x0a\xfe\xff") * 3  # 24 bytes
            bin_file.write_bytes(payload)
            orig_meta0 = dict(loader._layer_meta[0])
            loader._layer_meta[0] = {
                "num_experts": 4,
                "bg": 8,
                "bu": 8,
                "bd": 8,
                "tot": 24,
                "kind": "3d",
                "gate": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8), "abs_offset": 0, "shard_path": str(bin_file)},
                "up": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8), "abs_offset": 8, "shard_path": str(bin_file)},
                "down": {"ggml_type": GGML_TYPE_MXFP4, "torch_shape": (4, 8, 8), "abs_offset": 16, "shard_path": str(bin_file)},
            }
            try:
                sid_bin, buf_bin = _GGUFExpertCacheAndLoader._read_single_expert_cpu_u8(loader, 0, 0)
                assert bytes(buf_bin[:24].tolist()) == payload
                loader._release_pf_slot(sid_bin, None)
            finally:
                loader._layer_meta[0] = orig_meta0
        finally:
            loader._staging = orig_staging
            for fd in list(loader._pf_fds.values()):
                try:
                    os.close(fd)
                except OSError:
                    pass
            loader._pf_fds.clear()

        # DEF-018: cold CPU early-return AND out-of-range idx0 rejection under CUDA device
        assert loader.try_forward_fused_mxfp4_t1_all_l1_gpu(
            0, SimpleNamespace(), torch.zeros((1, 8)), torch.tensor([[0, 1]]), torch.ones((1, 2)), False
        ) is None
        loader.device = SimpleNamespace(type="cuda")
        try:
            # High out-of-range index (>= n_exp=4) must return None instead of clamping
            assert loader.try_forward_fused_mxfp4_t1_all_l1_gpu(
                0, SimpleNamespace(), torch.zeros((1, 8)), torch.tensor([[0, 99]]), torch.ones((1, 2)), False
            ) is None
            # Negative out-of-range index (< 0) must return None instead of clamping
            assert loader.try_forward_fused_mxfp4_t1_all_l1_gpu(
                0, SimpleNamespace(), torch.zeros((1, 8)), torch.tensor([[-1, 0]]), torch.ones((1, 2)), False
            ) is None
            # Valid index with missing slot (-1) returns None
            loader._l1_slot_map_gpu[0][1] = -1
            assert loader.try_forward_fused_mxfp4_t1_all_l1_gpu(
                0, SimpleNamespace(), torch.zeros((1, 8)), torch.tensor([[0, 1]]), torch.ones((1, 2)), False
            ) is None
        finally:
            loader.device = torch.device("cpu")

        # DEF-009: load_batch uses L2 (_host_lru) and prefetch (_prefetch_ready) cleanly
        loader._host_lru[(0, 1)] = loader._host_free_slots.pop()
        sid_pf, buf_pf = loader._borrow_pf_slot(24)
        loader._prefetch_ready[(0, 2)] = (sid_pf, buf_pf)
        loader._dequant_packed = lambda packed, meta, comp_dtype: (packed, packed, packed)
        loader._fetch_grouped_u8 = lambda meta, eids, on_cpu_ready=None: (
            torch.zeros((len(eids), 8), dtype=torch.uint8),
            torch.zeros((len(eids), 8), dtype=torch.uint8),
            torch.zeros((len(eids), 8), dtype=torch.uint8),
        )
        loader.load_batch(0, [1, 2], torch.device("cpu"), torch.float32, True)
        assert loader.host_hits == 1
        assert loader.prefetch_hits == 1

        # DEF-038: concurrent stats() + _admit_l1_slot() stays race-free
        errs = []
        def _w():
            try:
                for i in range(40):
                    loader._admit_l1_slot((0, i % 4), set())
            except BaseException as e:
                errs.append(e)
        def _r():
            try:
                for _ in range(40):
                    loader.stats()
            except BaseException as e:
                errs.append(e)
        tw, tr = threading.Thread(target=_w), threading.Thread(target=_r)
        tw.start(); tr.start(); tw.join(); tr.join()
        assert not errs
    finally:
        loader.close()


def test_def010_progressive_q1_lm_head_and_kl_wireup(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import src.binary_halving_q1 as bhq1
    import quintessentia_cli.model_source as ms
    import src.quintessentia_integrated as qi
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    captured = {}
    kl_calls = []

    class _DummyQModel:
        def __init__(self, *a, **k):
            self.device = torch.device("cpu")
            self.model = SimpleNamespace(embed_tokens=None)
            self.tokenizer = None
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.progressive = None
        def close(self):
            pass

    monkeypatch.setattr(qi, "QuintessentiaModel", _DummyQModel)
    monkeypatch.setattr(ms, "open_model_source", lambda *a, **k: SimpleNamespace(kind="hf"))
    monkeypatch.setattr(ms, "resolve_model_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(ms, "runtime_profile", lambda *a, **k: {"fast_qwen": False})
    monkeypatch.setattr(ms, "load_runtime_config", lambda *a, **k: SimpleNamespace(num_hidden_layers=2))
    monkeypatch.setattr(QuintessentiaUnifiedEngine, "_attach_unified_primary_components", lambda self, **k: None)
    monkeypatch.setattr(QuintessentiaUnifiedEngine, "_init_token_ledger", lambda self: None)
    monkeypatch.setattr(QuintessentiaUnifiedEngine, "_configure_general_stream", lambda *a, **k: None)
    monkeypatch.setattr(QuintessentiaUnifiedEngine, "calibrate_q1_planes_by_kl", lambda self, **k: kl_calls.append(k) or {"ok": True, "chosen_k": 3, "reference_k": 5, "chosen_kl": 0.01})
    monkeypatch.setattr("quintessentia_cli.live_hud_beacon.LiveTelemetryBeacon.publish_engine_ready", lambda *a, **k: None)
    monkeypatch.setattr(bhq1, "attach_q1_cubes_to_engine", lambda *a, **kw: captured.update(kw) or SimpleNamespace(stats=lambda: {}, close=lambda: None, moe_cache=None))

    # Exercise _init_progressive directly without requiring full repo layout on tmp_path
    u = QuintessentiaUnifiedEngine.__new__(QuintessentiaUnifiedEngine)
    u.root = tmp_path
    u.q1_planes = 5
    u.q1_planes_loaded = 5
    u.cube_root_bits = 16
    u.cube_blueprint = None
    u.cube_expert_blueprint = None
    u.cube_relay = True
    u.q1_micro_agent_tol = None
    u.q1_moe_fabric = False
    u.q1_expert_relay = False
    u.q1_expert_rest_tol = None
    u.q1_expert_rest_min = 3
    u.q1_imprint_puzzle = False
    u.q1_imprint_depths = (5, 4, 3, 2)
    u.q1_fixation_cov_thresh = 1.0
    u.q1_graphify_feedback = False
    u.q1_lm_head_planes = 3
    u.q1_kl_target = 0.05
    u.q1_kl_calibration = None
    u.min_q1_planes = 2
    u.max_q1_planes = 8
    u.q1_early_stop = True
    u.puzzle_overlay = False
    u.puzzle_slice_ratio = 0.35
    u.max_slot_bytes = None
    u.thought_anchor_enabled = False
    u.enable_rssf_balance = False
    u.enable_token_ledger = False
    u.stanok_contour = None
    u.probability_bus = None
    u.cold_warmup_scale = None
    u.survivor_tracker = None
    u.speculator = None
    u._region_controller = None
    u._q1_cubes_runner = None
    u._hud_beacon = None
    u._diagnostics = {}
    u._lifecycle_lock = __import__("threading").RLock()
    u._closed = False
    u._init_progressive(tmp_path, "normal", False, False, 0, False, 512, 64, False, "q1_cubes", False, allow_gpu=False)
    assert captured["lm_head_cubes"] == 3
    assert kl_calls and kl_calls[0]["kl_target"] == 0.05


def test_def011_def023_def032_def039_contracts(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from src.moe_cudagraph_runner import StaticL1ExpertNotebook
    from quintessentia_cli.kv_offload import _get_classes
    from quintessentia_cli.gpu_memory import PhysicalVRAMMonitor, measure_gpu_memory
    import quintessentia_cli.kv_offload as kv_mod
    import quintessentia_cli.lan_server as lan_mod
    import quintessentia_cli.model_source as ms_mod
    import quintessentia_cli.runtime_config as rc_mod
    import quintessentia_cli.unified_runtime as ur_mod
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    PreallocatedGPUDynamicLayer, PinnedOffloadedDynamicLayer, _ = _get_classes()

    # DEF-011: mixed None biases and fp32->fp16 cast in StaticL1ExpertNotebook
    fake_loader = SimpleNamespace(
        _lru={(0, 1): 2},
        _biases={0: (None, torch.full((4, 6), 2.5, dtype=torch.float32), None)},
    )
    nb = StaticL1ExpertNotebook(fake_loader, 1, hidden_dim=4, inter_dim=6, device=torch.device("cpu"), max_res=4, dtype=torch.float16)
    assert nb.has_bias == [True]
    assert nb.ub[0].dtype == torch.float16 and float(nb.ub[0][0, 0]) == 2.5

    # DEF-023 & BUG-WSL-001: cuda vs cuda:0 equivalence in shared _same_device on BOTH KV layer classes
    assert PreallocatedGPUDynamicLayer._same_device(torch.device("cuda"), torch.device("cuda:0")) is True
    assert PreallocatedGPUDynamicLayer._same_device(torch.device("cuda:0"), torch.device("cuda:1")) is False
    assert PinnedOffloadedDynamicLayer._same_device(torch.device("cuda"), torch.device("cuda:0")) is True
    assert PinnedOffloadedDynamicLayer._same_device(torch.device("cuda:0"), torch.device("cuda:1")) is False
    assert PinnedOffloadedDynamicLayer.is_quintessentia_pinned_layer is True

    # BUG-WSL-001: PinnedOffloadedDynamicLayer.update() non-None _gpu_k_buf paths (L739 fast append & L748 staging fallback)
    pinned_layer = PinnedOffloadedDynamicLayer(
        initial_capacity=256,
        chunk_pad=16,
        pin_memory=False,
        target_device=torch.device("cpu"),
    )
    k0 = torch.randn((1, 2, 3, 4), dtype=torch.float32)
    v0 = torch.randn((1, 2, 3, 4), dtype=torch.float32)
    out_k0, out_v0 = pinned_layer.update(k0, v0)
    assert out_k0.shape == (1, 2, 3, 4) and torch.equal(out_k0, k0) and torch.equal(out_v0, v0)

    # Path 1 (L736-745): _gpu_k_buf has sufficient capacity (>= new_len=4) and _prefetched_len == old_len == 3
    pinned_layer._gpu_k_buf = torch.zeros((1, 8, 2, 4), dtype=torch.float32)
    pinned_layer._gpu_v_buf = torch.zeros((1, 8, 2, 4), dtype=torch.float32)
    pinned_layer._gpu_k_buf[:, :3, :, :].copy_(k0.transpose(1, 2))
    pinned_layer._gpu_v_buf[:, :3, :, :].copy_(v0.transpose(1, 2))
    pinned_layer._prefetched_len = 3
    k1 = torch.randn((1, 2, 1, 4), dtype=torch.float32)
    v1 = torch.randn((1, 2, 1, 4), dtype=torch.float32)
    out_k1, out_v1 = pinned_layer.update(k1, v1)
    assert out_k1.shape == (1, 2, 4, 4)
    assert torch.allclose(out_k1, torch.cat([k0, k1], dim=2))
    assert torch.allclose(out_v1, torch.cat([v0, v1], dim=2))

    # Path 2 (L748-750): _gpu_k_buf smaller than new_len=5, triggers _acquire_gpu_staging + self._same_device copy
    pinned_layer._gpu_k_buf = pinned_layer._gpu_k_buf[:, :4, :, :].contiguous()
    pinned_layer._gpu_v_buf = pinned_layer._gpu_v_buf[:, :4, :, :].contiguous()
    pinned_layer._prefetched_len = 4
    k2 = torch.randn((1, 2, 1, 4), dtype=torch.float32)
    v2 = torch.randn((1, 2, 1, 4), dtype=torch.float32)
    out_k2, out_v2 = pinned_layer.update(k2, v2)
    assert out_k2.shape == (1, 2, 5, 4)
    assert torch.allclose(out_k2, torch.cat([k0, k1, k2], dim=2))
    assert torch.allclose(out_v2, torch.cat([v0, v1, v2], dim=2))

    # DEF-032: CUDA properties error captured gracefully in PhysicalVRAMMonitor & measure_gpu_memory
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1024, 2048))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: (_ for _ in ()).throw(AssertionError("no driver")))
    mon = PhysicalVRAMMonitor("cuda:0")
    assert mon.nvml_available is False and mon.nvml_unavailable_reason is not None
    res = measure_gpu_memory(0)
    assert res["source"] == "cuda_only" and "physical_counter_unavailable" in res

    # DEF-039: status_snapshot safely handles closed engine and surfaces diagnostics
    u = QuintessentiaUnifiedEngine.__new__(QuintessentiaUnifiedEngine)
    u._lifecycle_lock = __import__("threading").RLock()
    u._closed = True
    u.engine = None
    u.model_id = "m"
    u.model_dir = "."
    u.last_metrics = {}
    u._diagnostics = {"cudagraph_fallback_reason": "capture OOM"}
    snap = u.status_snapshot()
    assert snap["closed"] is True and snap["diagnostics"]["cudagraph_fallback_reason"] == "capture OOM"

    # DEF-019 / DEF-037 / BLK-P2-002: real CPU exception-injection across runtime & telemetry boundaries
    monkeypatch.setattr(ur_mod, "_RUNTIME_WARNED", set())
    monkeypatch.setattr(lan_mod, "_SERVER_WARNED", set())
    monkeypatch.setattr(rc_mod, "_RC_WARNED", set())
    capsys.readouterr()

    # (1) calibrate_q1_planes_by_kl failure inside _init_progressive populates _diagnostics & emits warning
    import src.binary_halving_q1 as bhq1
    import src.quintessentia_integrated as qi

    class _DummyProgQModel:
        def __init__(self, *a, **k):
            self.device = torch.device("cpu")
            self.model = SimpleNamespace(embed_tokens=None)
            self.tokenizer = None
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.progressive = None
        def close(self):
            pass

    monkeypatch.setattr(qi, "QuintessentiaModel", _DummyProgQModel)
    monkeypatch.setattr(ms_mod, "open_model_source", lambda *a, **k: SimpleNamespace(kind="hf"))
    monkeypatch.setattr(ms_mod, "resolve_model_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(ms_mod, "runtime_profile", lambda *a, **k: {"fast_qwen": False})
    monkeypatch.setattr(ms_mod, "load_runtime_config", lambda *a, **k: SimpleNamespace(num_hidden_layers=2))
    monkeypatch.setattr(bhq1, "attach_q1_cubes_to_engine", lambda *a, **kw: SimpleNamespace(stats=lambda: {}, close=lambda: None, moe_cache=None))
    monkeypatch.setattr("quintessentia_cli.live_hud_beacon.LiveTelemetryBeacon.publish_engine_ready", lambda *a, **k: None)

    u_kl = QuintessentiaUnifiedEngine.__new__(QuintessentiaUnifiedEngine)
    u_kl.root = tmp_path
    u_kl.q1_planes = 5
    u_kl.q1_planes_loaded = 5
    u_kl.cube_root_bits = 16
    u_kl.cube_blueprint = None
    u_kl.cube_expert_blueprint = None
    u_kl.cube_relay = True
    u_kl.q1_micro_agent_tol = None
    u_kl.q1_moe_fabric = False
    u_kl.q1_expert_relay = False
    u_kl.q1_expert_rest_tol = None
    u_kl.q1_expert_rest_min = 3
    u_kl.q1_imprint_puzzle = False
    u_kl.q1_imprint_depths = (5, 4, 3, 2)
    u_kl.q1_fixation_cov_thresh = 1.0
    u_kl.q1_graphify_feedback = False
    u_kl.q1_lm_head_planes = 3
    u_kl.q1_kl_target = 0.05
    u_kl.q1_kl_calibration = None
    u_kl.min_q1_planes = 2
    u_kl.max_q1_planes = 8
    u_kl.q1_early_stop = True
    u_kl.puzzle_overlay = False
    u_kl.puzzle_slice_ratio = 0.35
    u_kl.max_slot_bytes = None
    u_kl.thought_anchor_enabled = False
    u_kl.enable_rssf_balance = False
    u_kl.enable_token_ledger = False
    u_kl.stanok_contour = None
    u_kl.probability_bus = None
    u_kl.cold_warmup_scale = None
    u_kl.survivor_tracker = None
    u_kl.speculator = None
    u_kl._region_controller = None
    u_kl._q1_cubes_runner = None
    u_kl._hud_beacon = None
    u_kl._diagnostics = {}
    u_kl._lifecycle_lock = __import__("threading").RLock()
    u_kl._closed = False
    u_kl._attach_unified_primary_components = lambda **k: None
    u_kl._init_token_ledger = lambda: None
    u_kl.calibrate_q1_planes_by_kl = lambda **k: (_ for _ in ()).throw(RuntimeError("kl calibration kaboom"))
    u_kl._init_progressive(tmp_path, "normal", False, False, 0, False, 512, 64, False, "q1_cubes", False, allow_gpu=False)
    assert u_kl.q1_kl_calibration == {"ok": False, "error": "kl calibration kaboom"}
    assert u_kl._diagnostics["kl_calibration_error"] == "kl calibration kaboom"

    # (2) PrefillActivationLayerVerifier + (4) Dense & MoE CUDAGraph capture failure in _stream_bf16
    import src.prefill_layer_verifier as plv_mod
    import src.dense_cudagraph_runner as dgr_mod
    import src.moe_cudagraph_runner as mgr_mod

    monkeypatch.setattr(kv_mod, "plan_kv_cache", lambda *a, **k: (False, 0, True))
    monkeypatch.setattr(kv_mod, "transition_kv_cache_to_decode", lambda *a, **k: None)
    monkeypatch.setattr(
        plv_mod.PrefillActivationLayerVerifier,
        "calibrate_from_projections",
        lambda self, model, run_probe: (_ for _ in ()).throw(RuntimeError("prefill verifier kaboom")),
    )
    monkeypatch.setattr(dgr_mod.StaticDenseGraphRunner, "safe_target_seq", staticmethod(lambda *a, **k: 64))
    monkeypatch.setattr(dgr_mod.StaticDenseGraphRunner, "can_use", staticmethod(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("dense graph capture OOM"))))
    monkeypatch.setattr(mgr_mod.MoEStaticGraphRunner, "can_use", staticmethod(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("moe graph capture OOM"))))

    u_str = QuintessentiaUnifiedEngine.__new__(QuintessentiaUnifiedEngine)
    u_str._diagnostics = {}
    u_str.prefill_chunk_tokens = 8
    u_str.prefill_wavefront = False
    u_str.q1_prefill_verify = True
    u_str._prefill_verified = False
    u_str.enable_fds_monitor = False
    u_str.moe_fast_draft = True
    u_str.moe_split_mass_threshold = 0.5
    u_str.model_source = SimpleNamespace(_expert_loader=None)
    u_str.engine = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(),
        model=torch.nn.Module(),
        _step_cancel_check=None,
        _forward_step=lambda *a, **k: (torch.ones((1, 1, 4)), SimpleNamespace(get_seq_length=lambda: 2)),
    )
    u_str._effective_eos_token_ids = lambda: set()
    u_str._make_cancel_checker = lambda cb: (lambda phase: None)
    u_str._reset_compute_peaks = lambda: None
    u_str._sync_compute = lambda: None
    u_str._effective_prefill_chunk = lambda rem: 8
    u_str._sample_next_token = lambda lg, hist: 0
    u_str._active_thought_anchor = None
    u_str._hud_beacon = None

    events_bf16 = list(u_str._stream_bf16([1, 2], max_new_tokens=1, stop_on_eos=False, cancel_check=None))
    assert events_bf16 and events_bf16[-1]["kind"] == "final_state"
    assert u_str.last_layer_verification_report == {"ok": False, "error": "prefill verifier kaboom"}
    assert u_str._diagnostics["prefill_verifier_error"] == "prefill verifier kaboom"
    assert u_str._diagnostics["cudagraph_fallback_reason"] == "dense graph capture OOM"
    assert u_str._diagnostics["moe_cudagraph_fallback_reason"] == "moe graph capture OOM"

    # (3) speculator.native.reset() exception inside _stream_token_ids populates _diagnostics & warns
    u_str.fast_qwen = False
    u_str._active_sampling = SimpleNamespace(temperature=0.7)
    u_str.mtp_diagnosis = SimpleNamespace(supports_dense_cudagraph=True)
    class _SpeculatorResetGuardStub:
        def __init__(self):
            self._calls = 0
        @property
        def native(self):
            self._calls += 1
            if self._calls == 1:
                return None  # Enter the post-bypass defensive reset guard at L5061
            return SimpleNamespace(
                reset=lambda: (_ for _ in ()).throw(RuntimeError("native mtp reset kaboom"))
            )
    u_str.speculator = _SpeculatorResetGuardStub()
    u_str._stream_bf16 = lambda *a, **k: iter([{"kind": "final_state"}])
    events_tok = list(u_str._stream_token_ids([1, 2], max_new_tokens=1, stop_on_eos=True, cached_prefix_len=0, past_kv=None))
    assert events_tok and events_tok[-1]["kind"] == "final_state"
    assert u_str._diagnostics["native_mtp_reset_error"] == "native mtp reset kaboom"

    # (5) lan_server._allocated_mib() & runtime_config._query_physical_avail_vram() bounded emit-once warnings
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: (_ for _ in ()).throw(RuntimeError("cuda alloc boom")))
    assert lan_mod._allocated_mib() == 0.0
    assert lan_mod._allocated_mib() == 0.0

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (6 * 2**30, 8 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr("quintessentia_cli.gpu_memory.measure_gpu_memory", lambda dev: (_ for _ in ()).throw(RuntimeError("nvml probe boom")))
    avail_fb, tot_fb = rc_mod._query_physical_avail_vram(torch.device("cuda:0"), None)
    assert avail_fb is not None and avail_fb > 0 and tot_fb == 8 * 2**30

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (_ for _ in ()).throw(RuntimeError("cuda mem_get_info boom")))
    assert rc_mod._query_physical_avail_vram(torch.device("cuda:0"), None) == (None, 0)

    err_log = capsys.readouterr().err
    assert "Q1 KL calibration failed: kl calibration kaboom" in err_log
    assert "Prefill verifier calibration failed: prefill verifier kaboom" in err_log
    assert "Dense CUDAGraph capture fallback to eager: dense graph capture OOM" in err_log
    assert "MoE CUDAGraph capture fallback: moe graph capture OOM" in err_log
    assert "Native MTP reset failed: native mtp reset kaboom" in err_log
    assert err_log.count("Failed to query CUDA allocated VRAM telemetry: cuda alloc boom") == 1
    assert "Physical VRAM NVML probe fallback to CUDA counter: nvml probe boom" in err_log
    assert "CUDA physical VRAM query failed: cuda mem_get_info boom" in err_log


def test_def014_def021_def022_def033_def042_cpu_contracts(tmp_path, monkeypatch):
    import ctypes
    import pytest
    from types import SimpleNamespace
    from quintessentia_cli.hud import hud_backend
    from quintessentia_cli.live_hud_beacon import LiveTelemetryBeacon
    from quintessentia_cli.thought_buffer import InitialProbabilityAnchor, QuintessentiaThoughtBuffer
    import quintessentia_cli.kernels as kmod
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    # DEF-014: explicit token_ledger_dir beats QUINTESSENTIA_TOKEN_LEDGER_DIR env var
    env_dir = tmp_path / "env_sessions"
    explicit_dir = tmp_path / "explicit_sessions"
    monkeypatch.setenv("QUINTESSENTIA_TOKEN_LEDGER_DIR", str(env_dir))
    u = QuintessentiaUnifiedEngine.__new__(QuintessentiaUnifiedEngine)
    u.root = tmp_path / "repo"
    u.enable_token_ledger = True
    u.model_id = "tiny"
    u.session_id = "s1"
    u.plan = None
    u.engine = SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=10, encode=lambda s, **k: [1], decode=lambda ids, **k: "x"))
    u._token_ledger_dir = None
    u._init_token_ledger()
    assert u.token_ledger.base_dir == env_dir / "tiny" / "s1"
    assert u.token_ledger.active_path == env_dir / "tiny" / "s1" / "active_window.json"
    assert u.token_ledger.archive_path == env_dir / "tiny" / "s1" / "ledger.jsonl"
    assert not (u.root / "sessions").exists()
    u._token_ledger_dir = explicit_dir
    u._init_token_ledger()
    assert u.token_ledger.base_dir == explicit_dir / "tiny" / "s1"
    assert u.token_ledger.active_path == explicit_dir / "tiny" / "s1" / "active_window.json"
    assert u.token_ledger.archive_path == explicit_dir / "tiny" / "s1" / "ledger.jsonl"
    assert not (u.root / "sessions").exists()

    # DEF-021: live_hud_beacon sums prefetch_hits into moe_host_hits & hud_backend uses wsl_running
    bcn = LiveTelemetryBeacon(enabled=False)
    bcn.enabled = True
    bcn.paths = [tmp_path / "tel.json"]
    try:
        fake_u = SimpleNamespace(
            _q1_cubes_runner=SimpleNamespace(stats=lambda: {"moe_cache": {"hits": 3, "host_hits": 2, "prefetch_hits": 5, "misses": 1}}),
            session=SimpleNamespace(fed=[], parked_bytes=0),
            stanok_contour=None,
        )
        bcn.finish_turn(fake_u, {"decode_tok_per_s": 10.0, "generated_tokens": 4}, "ok")
        assert bcn._state["moe_host_hits"] == 7
    finally:
        bcn.close()

    st_wsl = hud_backend.read_live_telemetry({"telemetry_file": str(tmp_path / "missing.json")}, wsl_running=True)
    assert st_wsl["wsl_running"] is True
    if st_wsl["source"] == "standby":
        assert st_wsl["env"] == "WSL2"

    # DEF-022: SingleReadMultiRowKernels initializes CUDA context before cuModuleLoadData & caches per device
    calls = []
    class _FakeCuda:
        def cuModuleLoadData(self, *a):
            calls.append("cuModuleLoadData")
            return 0
        def cuModuleGetFunction(self, fn_ptr, mod, name):
            return 0
    class _FakeNvrtc:
        def nvrtcCreateProgram(self, *a): return 0
        def nvrtcCompileProgram(self, *a): return 0
        def nvrtcGetPTXSize(self, prog, sz): sz._obj.value = 4; return 0
        def nvrtcGetPTX(self, prog, buf): buf.value = b"ptx"; return 0
        def nvrtcDestroyProgram(self, *a): return 0

    monkeypatch.setattr(kmod, "_load_driver_and_nvrtc", lambda: (_FakeCuda(), _FakeNvrtc()))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append("cuda.init"))
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: calls.append(("empty", str(kw.get("device")))) or torch.zeros((4, 12288), dtype=torch.bfloat16) if a and isinstance(a[0], tuple) else torch.zeros(1))
    monkeypatch.setattr(kmod, "_MR_KERNELS", {})
    k0 = kmod.get_mr_kernels(torch.device("cuda:0"))
    k1 = kmod.get_mr_kernels(torch.device("cuda:1"))
    assert k0 is not k1 and kmod.get_mr_kernels(torch.device("cuda:0")) is k0
    assert calls.index("cuda.init") < calls.index("cuModuleLoadData")

    # DEF-042: separate per-channel convex clipping preserves initial channel when phi_buf explodes
    anc_clean = InitialProbabilityAnchor(alpha=0.5, initial_weight=0.5, entropy_low=0.1, entropy_high=1.0)
    anc_huge = InitialProbabilityAnchor(alpha=0.5, initial_weight=0.5, entropy_low=0.1, entropy_high=1.0)
    phi0 = torch.tensor([0.0, 2.0, -1.0, 0.5])
    anc_clean.phi0 = phi0.clone()
    anc_clean.phi_buf = torch.tensor([0.0, 0.2, 0.0, 0.0])
    anc_huge.phi0 = phi0.clone()
    anc_huge.phi_buf = torch.tensor([0.0, 1e6, -1e6, 0.0])
    lg = torch.tensor([[2.0, 1.9, 1.8, 1.5]], dtype=torch.float32)
    out_clean = anc_clean.transform_logits(lg, None, 1)
    out_huge = anc_huge.transform_logits(lg, None, 1)
    assert anc_huge.telemetry.initial_logit_l1 > 0
    assert pytest.approx(float(anc_huge.telemetry.initial_logit_l1), rel=1e-4) == float(anc_clean.telemetry.initial_logit_l1)
    delta_huge = out_huge - lg
    assert (delta_huge.max() - delta_huge.min()).item() <= anc_huge.max_log_odds_shift + 1e-5

    # DEF-033: ask_wave_buffered forwards mirror_mode to both orig_anchor and synth_anchor
    recorded_modes = []
    class _FakeTok:
        def encode(self, text, add_special_tokens=False): return [1, 2] if text.strip() else []
    class _FakeEng:
        device = torch.device("cpu")
        def _forward_step(self, ids, **k): return torch.zeros((1, 1, 8)), None
    class _FakeUEng:
        fast_qwen = False
        q1_graphify_feedback = "mirror_scales"
        engine = _FakeEng()
        tokenizer = _FakeTok()
        _active_thought_anchor = None
        _neutral_logprob_cache = (torch.zeros(8), torch.zeros(8), [1, 2])
        def _prepare_prompt_and_cache(self, *a, **k): return [1, 2], 0, None, 0.0
        def _release_transient_state(self): pass
        def stream_chat(self, *a, **k):
            anc = self._active_thought_anchor
            if anc is not None:
                anc.phi0 = torch.ones(8)
                anc.phi_buf = torch.ones(8)
                anc.initial_log_probs = torch.zeros(8)
            yield {"type": "delta", "phase": "answer", "text": "ok"}
            yield {"type": "done", "thinking_text": "", "answer_text": "ok", "metrics": {}}
    import quintessentia_cli.thought_buffer as tb_mod
    orig_cls = tb_mod.InitialProbabilityAnchor
    class _SpyAnchor(orig_cls):
        def __init__(self, *a, **kw):
            recorded_modes.append(kw.get("mirror_mode"))
            super().__init__(*a, **kw)
        def on_prefill_end(self, *a, **k):
            self.phi0 = torch.ones(8)
            self.phi_buf = torch.ones(8)
            self.initial_log_probs = torch.zeros(8)
            return torch.zeros((1, 1, 8))
    monkeypatch.setattr(tb_mod, "InitialProbabilityAnchor", _SpyAnchor)
    tb = QuintessentiaThoughtBuffer(_FakeUEng())
    tb.ask_wave_buffered([{"role": "user", "content": "q"}], answer_tokens=2, buffer_tokens=2)
    assert len(recorded_modes) >= 3 and all(m is True for m in recorded_modes)


def test_def027_and_def035_cpu_guards(monkeypatch):
    from types import SimpleNamespace
    import src.quintessentia_q1_cube_nvrtc as q1k
    from src.fds_generation_monitor import FDSLoopAndEndMonitor

    # DEF-027: FDSLoopAndEndMonitor distinguishes distinct-token cooling (NATURAL_END) vs repeating cycle (LOOP_LOCKED)
    mon_uniq = FDSLoopAndEndMonitor(min_steps_before_loop=8, window=8)
    snaps_u = [mon_uniq.observe_scalars(token_id=100 + i, energy_e=0.05, entropy_s=0.10) for i in range(12)]
    assert mon_uniq.first_fds_loop_step is None
    assert snaps_u[-1].regime == "NATURAL_END"

    mon_loop = FDSLoopAndEndMonitor(min_steps_before_loop=8, window=8)
    snaps_l = [mon_loop.observe_scalars(token_id=(i % 3), energy_e=0.05, entropy_s=0.10) for i in range(12)]
    assert mon_loop.first_fds_loop_step is not None
    assert snaps_l[-1].regime == "LOOP_LOCKED"

    # DEF-035: launch_ideal_q1_fwht_gemv skips popc10_r2 when K > 32768 or cand_count != 0
    launched: list[bytes] = []
    class _FakeCuda:
        def cuLaunchKernel(self, fn_key, *a):
            launched.append(fn_key)
            return 0
    fake_fns = {
        b"ideal_q1_popc10_r2_gemv_f32": b"ideal_q1_popc10_r2_gemv_f32",
        b"ideal_q1_fwht_gemv_f32": b"ideal_q1_fwht_gemv_f32",
    }
    monkeypatch.setattr(q1k, "get_q1_kernels", lambda dev: (_FakeCuda(), fake_fns))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=0))

    def _run_case(K: int, cand_rows=None):
        x = torch.zeros((1, K), dtype=torch.bfloat16)
        lo = torch.zeros((1, K // 8), dtype=torch.uint8)
        qs = torch.ones((1, K // 64), dtype=torch.float32)
        qz = torch.zeros((1, K // 64), dtype=torch.float32)
        rs = torch.ones((8,), dtype=torch.float32)
        cs = torch.ones((K,), dtype=torch.float32)
        y = torch.zeros((1, 8), dtype=torch.float32)
        q1k.launch_ideal_q1_fwht_gemv(x, lo, qs, qz, rs, cs, y, group_size=64, total_planes=5, plane_start=0, cand_rows=cand_rows)

    _run_case(4096, cand_rows=None)
    _run_case(65536, cand_rows=None)
    _run_case(4096, cand_rows=torch.tensor([0, 1], dtype=torch.int32))
    assert launched == [
        b"ideal_q1_popc10_r2_gemv_f32",
        b"ideal_q1_fwht_gemv_f32",
        b"ideal_q1_fwht_gemv_f32",
    ]

    # OBS-NB-001 (DEF-035): return_telemetry=True returns 3-tuple and gu_q.stride(0) == page_bytes propagates cleanly
    import ctypes
    from src.pure_mirror_agents_nvrtc import launch_pure_mirror_diff_q1_gemv
    import src.quintessentia_nvrtc as qnv_mod

    x_pm = torch.randn((1, 64), dtype=torch.float32)
    pk_pm = torch.zeros((4, 8, 8), dtype=torch.uint8)
    qs_pm = torch.ones((4, 8, 1), dtype=torch.float32)
    qz_pm = torch.zeros((8, 1), dtype=torch.float32)
    rs_pm = torch.ones((8,), dtype=torch.float32)
    cs_pm = torch.ones((64,), dtype=torch.float32)
    y_pm, used_pm, def_pm = launch_pure_mirror_diff_q1_gemv(
        x_pm, pk_pm, qs_pm, qz_pm, rs_pm, cs_pm, group_size=64, return_telemetry=True
    )
    assert y_pm.shape == (1, 8) and used_pm.shape == (1, 1) and def_pm.shape == (1, 1)

    # Verify non-contiguous strided gu_q (gu_q.stride(0) == page_bytes) passes page_bytes in c_stride for Q4 & Q6
    recorded_strides: list[tuple[bytes, int]] = []
    class _FakeNvrtcMoE:
        def cuLaunchKernel(self, fn_key, grid_x, grid_y, grid_z, bx, by, bz, smem, stream, args_ptr, extra):
            n_args = 10 if b"gate_up_swiglu_q4" in fn_key else (11 if b"down_q4" in fn_key else (11 if b"gate_up_swiglu_q6" in fn_key else 12))
            arr = (ctypes.c_void_p * n_args).from_address(ctypes.addressof(args_ptr))
            c_stride_val = ctypes.c_longlong.from_address(arr[n_args - 1]).value
            recorded_strides.append((fn_key, int(c_stride_val)))
            return 0
    fake_moe_fns = {
        b"routed_gate_up_swiglu_q4": b"routed_gate_up_swiglu_q4",
        b"routed_down_q4": b"routed_down_q4",
        b"routed_gate_up_swiglu_q6": b"routed_gate_up_swiglu_q6",
        b"routed_down_q6": b"routed_down_q6",
    }
    monkeypatch.setattr(qnv_mod, "get_kernels", lambda dev: (_FakeNvrtcMoE(), fake_moe_fns))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=0))

    page_bytes = 512
    H_m, I_m, GS_m, E_m = 16, 16, 16, 2
    row_bytes = (2 * I_m) * (H_m // 2)  # 256 bytes < page_bytes=512 -> non-contiguous slice
    arena_gu = torch.zeros((E_m, page_bytes), dtype=torch.uint8)
    gu_q_strided = arena_gu[:, :row_bytes].reshape(E_m, 2 * I_m, H_m // 2)
    assert not gu_q_strided.is_contiguous() and gu_q_strided.stride(0) == page_bytes
    x_bf = torch.zeros((1, H_m), dtype=torch.bfloat16)
    idx_m = torch.tensor([0], dtype=torch.int64)
    w_m = torch.tensor([1.0], dtype=torch.bfloat16)
    gu_s = torch.ones((E_m, 2 * I_m, H_m // GS_m), dtype=torch.bfloat16)
    gu_z = torch.zeros_like(gu_s)
    dn_q = torch.zeros((E_m, H_m, I_m // 2), dtype=torch.uint8)
    dn_s = torch.ones((E_m, H_m, I_m // GS_m), dtype=torch.bfloat16)
    dn_z = torch.zeros_like(dn_s)
    inter_b = torch.zeros((1, I_m), dtype=torch.float32)
    part_b = torch.zeros((1, H_m), dtype=torch.float32)

    qnv_mod.fused_routed_moe_q4(x_bf, idx_m, w_m, gu_q_strided, gu_s, gu_z, dn_q, dn_s, dn_z, inter_b, part_b, GS_m, reduce=None)
    # Q6 with non-contiguous page_bytes gu_qlo
    arena_q6 = torch.zeros((E_m, page_bytes), dtype=torch.uint8)
    gu_qlo_strided = arena_q6[:, :row_bytes].reshape(E_m, 2 * I_m, H_m // 2)
    assert not gu_qlo_strided.is_contiguous() and gu_qlo_strided.stride(0) == page_bytes
    gu_qhi = torch.zeros((E_m, 2 * I_m, H_m // 4), dtype=torch.uint8)
    dn_qhi = torch.zeros((E_m, H_m, I_m // 4), dtype=torch.uint8)
    qnv_mod.fused_routed_moe_q6(x_bf, idx_m, w_m, gu_qlo_strided, gu_qhi, gu_s, gu_z, dn_q, dn_qhi, dn_s, dn_z, inter_b, part_b, GS_m, reduce=None)
    assert recorded_strides == [
        (b"routed_gate_up_swiglu_q4", page_bytes),
        (b"routed_down_q4", page_bytes),
        (b"routed_gate_up_swiglu_q6", page_bytes),
        (b"routed_down_q6", page_bytes),
    ]
