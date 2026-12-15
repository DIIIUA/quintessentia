"""Interventions: change one prior, observe the next action and close against facts."""
import pytest
import torch
from types import SimpleNamespace as NS
from src.scale_network import ScaleNetwork
from src.scale_decision import compare_scales
from src.execution_feedback import ExecutionFeedback
from src.general_speculation import MirrorSpeculationScale, verify_stochastic_speculative_rows
from src.probability_contact import probability_contact
from quintessentia_cli.unified_runtime import SamplingConfig, QuintessentiaSpecGate


def test_same_comparison_at_every_depth_with_different_units():
    from itertools import product
    from src.develop_history import choose_rule
    # Every sign combination, including missing peer evidence and ties.
    for history in product((-1, 0, 1), repeat=3):
        cases = list(product((-1, 0, 1), repeat=3))
        batch = torch.tensor(cases, dtype=torch.int32)
        chosen, rows, _ = choose_rule(batch[:, 0], torch.tensor(history), batch[:, 1:])
        streams = [[(1 if s > 0 else -1)] * abs(s) for s in history]
        def direction(stream):
            # Independent scalar reference. Compare the ordered locations
            # of wins only when the two participants have equal support.
            if not stream:
                return 0
            return sum(stream) or sum(i*v for i,v in enumerate(stream)) or stream[-1]
        for i, (vote, *peers) in enumerate(cases):
            scores = [direction(s) for s in streams]
            decision, evidence, _ = compare_scales(vote, scores, peers, abstain=True)
            assert bool(chosen[i]) == decision and rows[i].tolist() == evidence
            scaled, lifted, _ = compare_scales(vote/8, [s/8 for s in scores], peers, abstain=True)
            assert scaled == decision and lifted == [x/8 for x in evidence]
            for stream, value in zip(streams, evidence):
                if value:
                    stream.append(value)
    # The recurrence is independent of the three levels in the runtime.
    # Replacing the outer comparison with its result must commute.
    for depth in range(2, 8):
        scores = [-1, 1] * depth
        peers = [1, -1] * depth
        decision, evidence, pairs = compare_scales(-1, scores[:depth], peers[:depth-1])
        upper, observations, _ = compare_scales(evidence[1], scores[1:depth], peers[1:depth-1])
        assert decision == pairs[0][int(upper)] and observations == evidence[1:]


def test_execution_network_reviews_forecasts_and_forgets_removed_sources():
    import random
    rng = random.Random(11)
    net = ScaleNetwork("active")
    for _ in range(100):
        for name in ("latency", "capacity", "queue", "bytes", "bus"):
            net.observe(name, rng.randint(1, 100))
    assert any(node.review_changes for node in net.nodes.values())
    assert net.transfer_totals
    for name in list(net.nodes):
        net.reset(name)
    assert not net.transfer_totals


def test_transfer_is_judged_using_readings_sealed_before_the_fact():
    net = ScaleNetwork("active")
    for value in (1, 2, 3, 4):
        net.observe("time", value)
    net.observe("bytes", 400)
    net.observe("bytes", 500)
    node = net.nodes["bytes"]
    pair, history, peers, fallback = node.sealed
    assert fallback
    # Another signal changes before demand arrives. It must not rewrite
    # the assessment of a forecast already issued.
    net.transfer_totals[pair, 0] = -1
    net.transfer_totals[pair, 1] = 1
    net.observe("bytes", 500)
    expected = compare_scales(-1, history, peers, fallback=fallback)[1]
    assert node.assessments[-1] == (pair, expected)
    assert expected == [-1]


def test_inner_move_keeps_observed_update_and_tests_forecast():
    from src.develop_state import advance
    # Old and last agree on (1,1). Observed change (2,0); prediction error
    # energy 2 vs null 4. Only (0,1) survives the directed contact.
    last=torch.tensor([[1.,1.]])
    move=torch.tensor([[2.,0.]])
    native=torch.tensor([[3.,4.]])
    assert torch.allclose(advance(last,last,move,native),torch.tensor([[3.,4.+1./3]]))
    for old in [-last, 0*last, torch.tensor([[1.,-1.]]), last*float('nan')]:
        assert torch.equal(advance(old,last,move,native),native)
    assert torch.equal(advance(move,move,move,native),native)
    assert torch.equal(advance(move,move,0*move,native),native)


def test_inner_contact_precedes_next_block_and_never_crosses_rows():
    from src.develop_state import DevelopState
    class Block(torch.nn.Module):
        def __init__(self, vec):
            super().__init__()
            self.v=torch.nn.Parameter(torch.tensor(vec,dtype=torch.float32),requires_grad=False)
        def forward(self,hidden_states):
            return (hidden_states + self.v,)
    layers=torch.nn.ModuleList(Block(v) for v in ([1,1],[1,1],[2,0],[0,0]))
    model=NS(model=NS(layers=layers))
    def run(x):
        for block in layers:
            x=block(hidden_states=x)[0]
        return x
    start=torch.tensor([[1.,2.],[5.,4.]])
    weights=[p.clone() for p in layers.parameters()]
    baseline=run(start)
    dev=DevelopState(model)
    dev.install()
    try:
        seen=[]
        h=layers[-1].register_forward_pre_hook(lambda m,a,k:seen.append(k['hidden_states'].clone()),with_kwargs=True)
        actual=run(start)
        h.remove()
        assert torch.allclose(seen[0],baseline+torch.tensor([0.,1./3]))
        assert torch.equal(actual,torch.cat([run(row[None]) for row in start]))
        assert dev.old is dev.last is None
        assert dev.stats(2)['first_forward_changed_rows']['2']==2
    finally:
        dev.close()
    assert torch.equal(baseline,run(start))
    assert all(torch.equal(a,b) for a,b in zip(weights,layers.parameters()))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')
@pytest.mark.parametrize('width',[63,4096])
def test_cuda_develop_reference_and_replay(width):
    from src.develop_state import forward_step,advance
    pytest.importorskip('triton')
    def samples():
        a=torch.randn((8,width),device='cuda')
        b=a+torch.randn_like(a)*.1
        x=torch.randn_like(a).bfloat16()
        y=(x+b+.2*torch.randn_like(a)).bfloat16()
        a[0].zero_()
        a[1].neg_()
        return a,b,x,y
    data=samples()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward_step(*data)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        delta,out=forward_step(*data)
    for repeat in range(2):
        if repeat:
            for dst,src in zip(data,samples()):
                dst.copy_(src)
        graph.replay()
        a,b,x,y=data
        assert torch.equal(delta,y.float()-x.float()) and torch.equal(out[:2],y[:2])
        ref=advance(a,b,delta,y)
        assert not torch.equal(out,y)
        torch.testing.assert_close(out.float(),ref.float(),rtol=.008,atol=1.e-5)


def test_relation_boundary_protects_atomic_chat_markers_without_masking_pieces():
    from quintessentia_cli.unified_runtime import _relation_boundary_ids
    from src.relational_state import TurnRelations
    atomic = {"<think>": 7, "</think>": 8, "<|im_start|>": 9}
    reverse = {v: k for k, v in atomic.items()}
    tok = NS(all_special_ids=[0],
             encode=lambda text, **kw: ([atomic[text]] if text in atomic else
                                        [10, 11] if text == "<|end|>" else [12]),
             decode=lambda seq, **kw: reverse.get(seq[0], "<unk>"))
    stops = {1}
    protected = _relation_boundary_ids(tok, stops)
    assert protected == {0, 1, 7, 8, 9} and stops == {1}
    prefix = [2, 3, 2, 3, 0, 4, 5, 4, 5, 0, 6, 8, 6]
    old, live = TurnRelations([0, 1]), TurnRelations(protected)
    old.seed(prefix)
    live.seed(prefix)
    assert old.proposal()[0] == 8 and live.proposal() is None
    live.seed([0, 6, 10, 6])
    assert live.proposal()[0] == 10
    p = torch.zeros(13)
    p[6], p[10], p[8] = .5, .4, .1
    changed, witness = live.distribution(p)
    assert witness == 6 and changed.argmax().item() == 10 and changed[8] == p[8]


def test_offer_is_local_units_and_survives_counterfactual_rejection():
    net = ScaleNetwork("active")
    for x in (1,2,3,4):
        net.observe("time", x)
    assert net.observe("bytes", 400) == 400
    assert net.observe("bytes", 500) == 600
    assert net.nodes["bytes"].choice == "continue_change"
    assert net.observe("bytes", 500) == 500
    assert net.nodes["bytes"].error == -100
    assert net.nodes["bytes"].trials[-1] == ("last","continue_change",-1)
    net.reset("time")
    assert net.observe("other", 20) == 20
    assert net.observe("other", 30) == 30
    assert len(ExecutionFeedback("active").network.nodes) == 0


def test_physical_decision_changes_under_peer_offer_and_recovers():
    def run(mode, prime):
        f = ExecutionFeedback(mode)
        if prime:
            for j in (1,2,3):
                f.network.observe("latency", j)
        return [f.prefill.advise(limit=100, remaining=left, available=free, reserve=100, sensor="gpu")
                for left,free in [(300,700),(290,600),(280,400),(270,800)]]
    assert run("active", False)[-2:] == [15,100]
    assert run("active", True)[-2:] == [10,100]
    assert run("shadow", True) == run("off", True) == [100]*4


@pytest.mark.parametrize("mode,depth", [("active",1), ("shadow",2), ("off",2)])
def test_delivery_decides_depth_without_lock_in(mode, depth):
    f = ExecutionFeedback(mode)
    n = f.network
    n.verified(0,1,1,1,10,[])
    n.verified(0,2,2,2,16,[])
    assert n.draft_limit(0,2) == 2
    f.decode.arrive(1, now=1.)
    f.decode.arrive(2, now=2., service_ms=8.)
    assert n.draft_limit(0,2,fixed_draw_order=True) == 2
    n.defer.clear()
    assert n.draft_limit(0,2) == depth
    assert n.draft_limit(0,2) == 2
    assert n.draft_limit(0,1) == 1
    n.service_per_token = 9
    assert n.draft_limit(0,2) == 2


def test_rejection_and_eos_only_score_judged_prefix():
    m = MirrorSpeculationScale(max_drafts=3)
    m.pick_depth([.1,.3,.5],3)
    m.record_verification(proposed=3, accepted=1, drafts=[2,3,4], position=3, verified_token=2,
                          terminal_match=True, evidence=[dict(accept_prob=.75)])
    assert m.stats()["judged"] == m.stats()["scored"] == 1
    assert m.stats()["acceptance_ratio"] == 1 and not m.split_events
    assert m.stats()["acceptance_brier"] == .25**2
    assert m.stats()["observations"]["prediction_error"] == {"acceptance.0":.25}
    m.reset()
    assert m.stats()["steps"] == m.stats()["scored"] == 0
    assert m.stats()["last_verified"] == []
    m.pick_depth([.1,.3,.5],3)
    m.record_verification(proposed=3, accepted=0, drafts=[2,3,4], position=3, verified_token=1,
                          evidence=[dict(accept_prob=.125)])
    assert m.stats()["judged"] == 1
    row = m.stats()["last_verified"][0]
    assert row["error"] == -.125 and row["draft_probability"] == .1


def test_gate_has_no_synthetic_votes_or_source_probabilities():
    g = QuintessentiaSpecGate()
    assert g.calibrated_p(1,None,0) is None
    assert g.calibrated_p(0,.01,0) == .01
    assert g.summary()["measured_rho_extra_row_cost"] is None
    g.record_result(0,2,1,[.01,.01])
    assert g.calibrated_p(0,.01,0) == 1
    assert g.calibrated_p(0,.01,1) == 0
    assert g.calibrated_p(1,.01,1) == .01


@pytest.mark.parametrize("device", ["cpu","cuda"])
def test_contact_against_independent_f64_reference_and_verifier(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(73)
    for size in (2,1031,248320):
        q,p = torch.randn((2,size),generator=generator).softmax(-1).to(device)
        info = probability_contact(q,p,size-1)
        a,b = q.double().cpu(),p.double().cpu()
        assert info["q"] == float(q[-1]) and info["p"] == float(p[-1])
        assert info["alpha"] == pytest.approx(float((a@b)/(a@a)),rel=1e-6)
        assert info["overlap"] == pytest.approx(float(a.minimum(b).sum()),rel=1e-6)
        assert info["alpha"]*info["q"]+info["residual"] == pytest.approx(info["p"],abs=1e-7)
        if device=="cuda" and __import__("importlib").util.find_spec("triton"):
            assert info["backend"] == "triton"
    logits = torch.tensor([[[0.,-float("inf")]]*3], device=device)
    def verify(rows):
        return verify_stochastic_speculative_rows(logits,[1,0],[torch.tensor([.3,.7],device=device)]*2,
            gen_history=[], sampling_cfg=SamplingConfig(temperature=1),eos=set(),stop_on_eos=False,
            rng=torch.Generator().manual_seed(114),evidence=rows)
    rows = []
    assert verify(rows) == verify(None) == ([0],0,False)
    assert len(rows)==1 and rows[0]["accept_prob"]==0


def test_reuse_is_matched_by_key_and_reset_is_censored():
    from src.mirror_scales_v4 import MirrorRegionBreathingPool
    pool=MirrorRegionBreathingPool("cpu",max_pool_bytes=64,max_warm_regions=2)
    network=ScaleNetwork("active")
    pool.bind_network(network)
    for key in [(1,),(2,)]:
        pool.admit_region(key,torch.ones(8),gpu_bytes=32)
        pool.finish_region(key,keep_if_reusable=True)
    assert pool.lookup_reuse((3,)) is None
    assert pool.stats()["reuse"]["judged"] == 0
    assert pool.lookup_reuse((2,)) is not None
    pool.admit_region((3,),torch.ones(8),gpu_bytes=32)
    reuse=pool.stats()["reuse"]
    assert (reuse["hits"],reuse["judged"],reuse["brier"]) == (1,2,.5)
    pool.finish_region((3,),keep_if_reusable=True)
    pool.bind_network(None)
    assert pool.stats()["reuse"]["pending"] == pool.stats()["reuse"]["judged"] == 0
    pool.close()


def test_noisy_warmup_and_no_implicit_router_truncation():
    from src.mirror_scales_v4 import MirrorColdWarmupScale
    from src.binary_halving_q1 import LazyMoEBinaryHalvingCache
    m=MirrorColdWarmupScale(min_layers_warm=2,plateau_confirm=2,max_warmup_seconds=20)
    for i,x in enumerate([12.,11.,11.4,11.7]):
        d=m.evaluate_step(x,warmed_so_far=i+1,total_targets=10,elapsed_seconds=i)
    assert d.reason=="no_window_improvement" and not d.continue_warmup
    cache=NS(router_depth_schedule=None,feedback_mode="mirror_scales",store_cubes=6)
    for rw in (.001,.999):
        assert LazyMoEBinaryHalvingCache.cubes_for_weight(cache,rw)==6


def test_full_and_shortlist_probabilities_preserve_actual_draw():
    from src.native_mtp import NativeMTPHead
    for short in (False,True):
        for size in (1,2,10,50):
            class Head:
                packed_pkt=True
                def forward_shortlist(self, h, ids):
                    return torch.zeros(1,1,len(ids))
                def __call__(self,h):
                    return torch.zeros(1,1,size)
            ix=torch.arange(size)
            model=NS(get_output_embeddings=lambda: Head())
            m=NS(last_normed=torch.zeros(1,1,2),_trim=lambda _:None,committed=0,
                 engine=NS(model=model,device='cpu'),q1_compressed=False,
                 _sync_fast_vocab_gpu=lambda:(ix.int(),ix) if short else (None,None),
                 _shortlist_pos={k:k for k in range(size)},_shortlist_ids=ix.tolist(),_shortlist_vocab_size=size+3)
            tokens,signals,qs=NativeMTPHead.draft_stochastic(m,1,SamplingConfig(temperature=1),[],torch.Generator().manual_seed(101))
            assert signals[0] == float(qs[0][tokens[0]]) == pytest.approx(1/size)
            _,greedy = NativeMTPHead.draft(m,1)
            assert greedy == pytest.approx([1/size])


def test_draft_planes_order_is_factual_and_never_crosses_modes():
    n = ScaleNetwork("active")
    for k,cost in ((3,8),(2,4),(1,6)):
        assert n.draft_planes(3,2)==k
        n.close_planes(3,k,2,cost,2)
    # Previously unvisited widths must be measured before being trusted.
    for k in (3,2,1):
        n.skipped[k,2]=0
    assert n.draft_planes(3,2)==2
    assert n.draft_planes(3,1)==3
    assert n.draft_planes(3,2,fixed_draw_order=True)==3
    assert ScaleNetwork("shadow").draft_planes(3,2)==3
    n.verified("mtp_k3",2,1,2,8,[],[.4,.6])
    n.verified("mtp_k2",2,1,2,4,[],[.4,.6])
    assert not n.contact_counts
    n.verified("mtp_k3",2,1,2,8,[],[.2,.4])
    assert n.contact_counts["partial"]==2


def test_missing_seams_and_complete_frame_only_after_verified_history():
    net = ScaleNetwork("active")
    for i, mass in enumerate((.75, .50, .80)):
        net.verified(0,1,i%2,1,12,[dict(backend="test",overlap=mass,accept_prob=mass)])
        if i == 0:
            assert not net.contact_counts
        if i == 1:
            assert net.contact_counts == {"partial": 1}
            assert net.last_seam["alpha"] == pytest.approx(.8)
            assert net.last_seam["residual"] == pytest.approx((-.1,.3))
            assert net.nodes["accept/0/0"].pending["seam"] == pytest.approx(.4)
    assert net.contact_counts == {"partial":1, "complete":1}
    assert net.last_seam["residual"] == pytest.approx((.3,-.3))
    net.verified(1,1,1,1,12,[dict(backend="test",overlap=.75,accept_prob=.8)])
    assert net.contact_counts["complete"] == 1


def test_kv_promotion_prices_real_rounding_staging_and_mixed_layer_sizes():
    from quintessentia_cli.kv_offload import _promotion_plan, _promotion_sizes
    assert _promotion_sizes(1024,1024*8,128,4096) == (2048*8,4096*8)
    assert _promotion_sizes(0,0,128,256) is None
    sizes = [(10,10),(80,20),(120,40)]
    assert _promotion_plan(sizes,210,2) == (3,210,0)
    assert _promotion_plan(sizes,130,2) == (2,90,40)
    assert _promotion_plan(sizes,129,2) == (1,10,80)
    assert _promotion_plan(sizes,89,2)[0] == 0
    assert _promotion_plan(sizes,89,1)[0] == 1


def test_m0_reports_actual_residual_even_at_full_depth():
    from src.binary_halving_q1 import carve_trunk_mirror_q1
    gen = torch.Generator().manual_seed(314)
    w = torch.randn((64,128),generator=gen).bfloat16()
    trace = {}
    _, _, k, residual = carve_trunk_mirror_q1(w,5,mirror_tol=0.,balance_out=trace)
    assert k == 5 and 0 < residual < 1
    assert trace["rem_rel"] == pytest.approx(residual,abs=1e-5)


def test_paths_are_fresh_same_support_and_only_last_committed_row():
    probs = torch.tensor([[1.,0.],[.9,.1],[.7,.3],[.4,.6],[0.,1.]])
    tracker = NS(mirror_mode=True, updates=9,
                 probability_path_evidence={"checkpoint_log_probs":probs.log()})
    anchor = NS(observer_only=True, telemetry=NS(total_rows_scored=6),
                mirror_probability_evidence={"fresh_probability":torch.tensor([3.,4.])})
    net = ScaleNetwork("active")
    net.begin_paths(tracker, anchor)
    tracker.updates += 1
    anchor.telemetry.total_rows_scored += 3
    net.committed_paths(tracker, anchor)
    tracker.updates += 1  # A lazy revision in decode cannot replace the initial path.
    net.committed_paths(tracker, anchor)
    assert list(net.nodes["prefill_path_tv"].history) == pytest.approx([.1,.2,.3,.4])
    assert list(net.nodes["anchor_residual_norm"].history) == [5.]
    # A peer can borrow the measured trend without acquiring any probability.
    net.observe("cost", 100)
    assert net.observe("cost", 200) == 300
    for mode in ("active","shadow","off"):
        turn = ScaleNetwork(mode)
        turn.begin_paths(tracker, anchor)
        turn.committed_paths(tracker, anchor)
        assert not turn.nodes
    anchor.telemetry.total_rows_scored += 1
    anchor.mirror_probability_evidence = {}
    net.committed_paths(tracker, anchor)
    assert "anchor_residual_norm" not in net.nodes


def test_cold_resident_install_is_not_a_repeated_per_token_drain():
    def run(cold):
        f = ExecutionFeedback("active")
        def tick(n, free, resident, cap):
            return f.prefill.advise(limit=cap, remaining=n, available=free, reserve=100,
                                    sensor="cuda", resident_bytes=resident)
        assert tick(400, 1300, 0 if cold else 1000, 100) == 100
        second = tick(300, 300, 1000, 80)
        if cold:
            assert "net_bytes_per_token" not in f.network.nodes
            assert f.prefill.stats()["residency_changes"] == 1
            # No credit was added to the current reading. Further pressure
            # on the same resident weights immediately limits the next group.
            assert tick(220, 140, 1000, 80) == 20
        return second
    assert run(True) == 80
    assert run(False) == 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DeltaNet D128 NVRTC")
@pytest.mark.parametrize("delayed_partition", [False, True])
def test_d128_shared_reductions_keep_recurrent_state_and_output_repeatable(
        delayed_partition, monkeypatch, tmp_path):
    from src import quintessentia_deltanet_nvrtc as delta_engine
    if delayed_partition:
        if torch.cuda.get_device_capability()[0] < 7:
            pytest.skip("device nanosleep requires SM 70")
        # Make a legal scheduling skew reproducible. Arithmetic is unchanged.
        # Keep the test module and its PTX separate from the real runtime.
        marker = "float v_val = ld_elem(v_ptr, v_idx, v_dt);"
        src = delta_engine.DELTANET_CUDA_SRC
        assert marker in src
        monkeypatch.setattr(delta_engine, "_DEVICE_MODULES", {})
        monkeypatch.setattr(delta_engine, "PTX_CACHE_DIR", tmp_path)
        monkeypatch.setattr(delta_engine, "DELTANET_CUDA_SRC", src.replace(
            marker, "if (part == 3) { __nanosleep(1000); }\n        " + marker, 1))
    rng = torch.Generator(device="cuda").manual_seed(10104)
    def normal(*shape):
        return torch.randn(shape, generator=rng, device="cuda")
    n, h = 128, 32
    q, k, v = [normal(1, n, heads, 128).bfloat16() for heads in (16, 16, h)]
    g, beta = -normal(1, n, h).abs()*.2, normal(1, n, h).sigmoid()
    start = normal(1, h, 128, 128)*.02
    def scan():
        return delta_engine._launch_gated_delta_rule_cuda(q, k, v, g, beta, start, True, True)
    y, state = scan()
    # Independent FP32 recurrence, including the initial state and grouped heads.
    ref = start.clone()
    qt, kt = [(x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, dim=2)
              for x in (q, k)]
    expected = []
    for t in range(n):
        ref = ref * g[:,t,:,None,None].exp()
        key = kt[:,t].unsqueeze(-1)
        delta = (v[:,t].float() - (key * ref).sum(-2))*beta[:,t,:,None]
        ref = ref + key * delta.unsqueeze(-2)
        expected.append((ref * qt[:,t].unsqueeze(-1)).sum(-2) / (128**.5))
    torch.testing.assert_close(state, ref, atol=1e-5, rtol=0)
    torch.testing.assert_close(y.float(), torch.stack(expected, 1), atol=1e-5, rtol=.005)
    for _ in range(32):
        repeated, end = scan()
        assert torch.equal(repeated, y)
        assert torch.equal(end, state)
