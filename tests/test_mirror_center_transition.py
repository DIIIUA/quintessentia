"""Center-relative proposal and real residual-computation regressions."""
import math

import pytest
import torch
import torch.nn.functional as F

from src.mirror_contacts import RoleFrame, centered_mirror_step, directed_contact, measure_role_contacts
from src.binary_halving_q1 import BinaryHalvingQ1Linear, halve_weight_to_q1_tree
from src.pure_mirror_agents_nvrtc import launch_pure_mirror_diff_q1_gemv


def test_contact_keeps_reversal_orthogonality_and_missing_information_distinct():
    reverse = directed_contact((1, 0), (-2, 0))
    turn = directed_contact((1, 0), (0, 2))
    zero = directed_contact((0, 0), (0, 2))
    assert reverse.relation == "REVERSE" and reverse.signed_tie == -1
    assert turn.relation == "ORTHOGONAL" and turn.signed_tie == 0
    assert zero.relation == "FROM_ZERO" and zero.signed_tie is None
    for c in (reverse, turn, zero):
        assert c.advance() == pytest.approx(c.target)


@pytest.mark.parametrize("growth", [1.0, (1 + math.sqrt(5)) / 2])
def test_quarter_turn_preserves_information_but_is_a_full_projection_residual(growth):
    c = directed_contact((1, 0), (0, growth))
    assert c.alpha == 0 and c.norm_ratio == pytest.approx(growth)
    assert c.residual == (0, growth)
    assert c.advance() == (0, growth)
    # Known inverse rotation+scale recovers the complete input: a large
    # projection residual is not evidence of information loss.
    reconstructed_source = (c.target[1] / growth, -c.target[0] / growth)
    assert reconstructed_source == c.source


def test_growth_and_correct_forecast_are_different_temporal_measurements():
    previous, forecast, actual = (1, 0), (0, 2), (0, 2)
    physical_step = directed_contact(previous, actual)
    temporal_seam = directed_contact(forecast, actual)
    assert physical_step.norm_ratio == 2 and physical_step.alpha == 0
    assert temporal_seam.alpha == pytest.approx(1)
    assert temporal_seam.residual_norm == 0
    aligned_growth = directed_contact(previous, (2, 0))
    assert aligned_growth.alpha == 2 and aligned_growth.residual_norm == 0


def test_orientation_flip_is_not_the_same_as_a_negative_projection_coefficient():
    # Reflection reverses plane orientation but need not send u to -u.
    u = torch.tensor([1.0, 1.0])
    reflection = torch.diag(torch.tensor([1.0, -1.0]))
    v = reflection @ u
    c = directed_contact(u.tolist(), v.tolist())
    assert c.alpha == 0 and torch.linalg.det(reflection) == -1
    torch.testing.assert_close(reflection @ v, u)
    # -I has alpha=-1, yet in 2D it preserves orientation (a half turn).
    half_turn = -torch.eye(2)
    assert torch.linalg.det(half_turn) == 1
    assert directed_contact(u.tolist(), (-u).tolist()).alpha == pytest.approx(-1)


def test_information_loss_requires_an_operator_and_a_domain_not_one_contact():
    inputs = torch.tensor([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0]])
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    projection = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    rotated, collapsed = inputs @ rotation.T, inputs @ projection.T
    assert torch.linalg.matrix_rank(rotation) == 2
    assert torch.unique(rotated, dim=0).shape[0] == len(inputs)
    assert torch.linalg.matrix_rank(projection) == 1
    assert torch.equal(collapsed[0], collapsed[1]) and not torch.equal(inputs[0], inputs[1])
    # A contact with a retained source reconstructs v even after a lossy map;
    # that identity does not prove injectivity or recover all past inputs.
    c = directed_contact(inputs[0].tolist(), collapsed[0].tolist())
    assert c.advance() == pytest.approx(collapsed[0].tolist())


@pytest.mark.parametrize("scale", [1e-90, 1.0, 1e90])
def test_contact_is_directional_and_scale_independent(scale):
    a, b = (scale, 2 * scale), (3 * scale, -scale)
    ab, ba = directed_contact(a, b), directed_contact(b, a)
    assert ab.alpha == pytest.approx(0.2)
    assert ba.alpha == pytest.approx(0.1)
    assert ab.advance() == pytest.approx(b, rel=1e-12, abs=0)
    assert ab.cosine == pytest.approx(ba.cosine)


@pytest.mark.parametrize("bad", [(), (float("nan"),), (float("inf"),)])
def test_contact_rejects_invalid_numeric_input(bad):
    with pytest.raises(ValueError):
        directed_contact(bad, bad)


def test_temporal_diagonals_are_measured_and_advance_their_own_roles():
    expected = RoleFrame(((1, 0), (0, 1), (2, 1), (1, 2)))
    actual = RoleFrame(((1, 1), (1, 1), (-2, 1), (0, 0)))
    measured = measure_role_contacts(actual, expected)
    assert sum(c is not None for row in measured.matrix for c in row) == 16
    assert measured.matrix[0][0].residual == (0, 1)
    assert measured.matrix[2][2].alpha == pytest.approx(-0.6)
    for got, value in zip(measured.advance_roles().roles, actual.roles):
        assert got == pytest.approx(value)
    assert expected.roles[0] == (1, 0)  # future pressure did not rewrite history
    unseeded = measure_role_contacts(actual)
    assert all(unseeded.matrix[i][i] is None for i in range(4))


def test_unchanged_role_measures_identity_instead_of_postulating_it():
    frame = RoleFrame(((1, 2), (2, 3), (3, 4), (4, 5)))
    contacts = measure_role_contacts(frame, frame)
    for i in range(4):
        c = contacts.matrix[i][i]
        assert c is not None and c.alpha == pytest.approx(1)
        assert c.residual_norm < 1e-12


def test_existing_center_is_not_synthesized_from_roles_or_forced_by_a_reversal():
    roles = RoleFrame(((1, 0), (0, 1), (1, 1), (-1, -1)))
    assert centered_mirror_step((2, 3), roles).state == "TENSION"
    step = centered_mirror_step((2, 3), roles, expected_center=(1, 0),
                                split_reason="two independently supported incompatible branches")
    assert step.state == "SPLIT"
    assert step.center == (2, 3) and step.proposed_center == step.center
    assert step.advanced_roles is roles
    assert centered_mirror_step(None, roles).state == "UNKNOWN"


def test_tension_consumes_the_temporal_scar_without_counting_it_twice():
    roles = RoleFrame(((1, 0), (0, 1), (1, 1), (1, 2)))
    expected = RoleFrame(((1, 0), (0, 1), (1, 0), (1, 1)))
    step = centered_mirror_step((1, 2), roles, expected=expected, expected_center=(1, 0))
    assert step.state == "TENSION" and step.action == "residual_reconstruction"
    assert step.seam.residual == pytest.approx((0, 2))
    assert step.proposed_center == pytest.approx((1, 2))
    assert step.proposed_center != tuple(x + r for x, r in zip(step.center, step.seam.residual))
    assert step.advanced_roles.roles == roles.roles


def test_known_zero_and_missing_role_do_not_have_the_same_meaning():
    zero = RoleFrame(((0, 0),) * 4)
    assert centered_mirror_step((0, 0), zero).state == "EQUAL"
    missing = RoleFrame(((0, 0), None, (0, 0), (0, 0)))
    assert centered_mirror_step((0, 0), missing).state == "UNKNOWN"


def test_public_adapter_requires_the_existing_center_and_preserves_it():
    from src.mirror_scales_v4 import eval_mirror_equality_step
    roles = ((1, 0), (0, 1), (1, 1), (1, 2))
    assert eval_mirror_equality_step(*roles).state == "UNKNOWN"
    got = eval_mirror_equality_step(*roles, strategy=(1, 2), expected_center=(1, 0))
    assert got.strategy == (1, 2)
    assert got.center_evidence.proposed_center == pytest.approx((1, 2))
    with pytest.raises(ValueError, match="already exists"):
        eval_mirror_equality_step(*roles, strategy_mode="weighted")


def _high_gain_payload(device="cpu", shared=True):
    n, k = 16, 64
    tensors = {
        "packed_lo": torch.full((1, n, k // 8), 255, dtype=torch.uint8, device=device),
        "qscale": torch.full((1, n, 1), 1e6, dtype=torch.bfloat16, device=device),
        "qzero": torch.zeros((n, 1), dtype=torch.bfloat16, device=device),
        "row_scale": torch.ones(n, dtype=torch.bfloat16, device=device),
        "col_scale": torch.ones(k, dtype=torch.bfloat16, device=device),
    }
    if not shared:
        # Two explicit plane scales force the general (non-POPC10-r2) path.
        tensors["packed_lo"] = tensors["packed_lo"].repeat(2, 1, 1)
        tensors["qscale"] = tensors["qscale"].repeat(2, 1, 1)
    return tensors


@pytest.mark.parametrize("shared", [True, False])
def test_full_depth_kernel6_does_not_discard_a_small_high_gain_residual_cpu(shared):
    t = _high_gain_payload(shared=shared)
    x0 = torch.zeros(64)
    x0[1] = 1
    x = x0.clone().unsqueeze(0)
    x[0, 0] = 1e-5
    # These bitplanes reconstruct a weight with only column 0 nonzero, so the
    # tiny new component produces a large output. The old norm gate lost it.
    y0 = torch.zeros(16)
    y, used, _ = launch_pure_mirror_diff_q1_gemv(
        x, **t, x_last=x0, y_last=y0, mirror_tol=0,
        min_planes=t["packed_lo"].shape[0], return_telemetry=True,
    )
    expected = math.sqrt(64) * float(t["qscale"].sum(dim=0)[0, 0]) * 1e-5
    assert int(used.min()) == t["packed_lo"].shape[0]
    torch.testing.assert_close(y, torch.full_like(y, expected), rtol=0.005, atol=0.001)


def test_module_invalidates_anchors_when_effective_weights_or_depth_change():
    torch.manual_seed(13)
    t, meta = halve_weight_to_q1_tree(torch.randn(16, 64), root_bits=4, group_size=64)
    mod = BinaryHalvingQ1Linear(64, 16, t, meta)
    mod.mirror_diff_tol = 0
    x = torch.randn(1, 64)
    mod.seed_mirror_anchor(x, F.linear(x, mod.reconstruct_weight()))
    mod(x)
    assert mod._mirror_x_last is not None
    mod.active_cubes = 3
    mod(x)
    assert mod._mirror_x_last is None and mod.mirror_anchor_invalidations == 1
    mod.seed_mirror_anchor(x, F.linear(x, mod.reconstruct_weight()))
    mod.qscale.mul_(2)
    mod(x)
    assert mod._mirror_x_last is None and mod.mirror_anchor_invalidations == 2


def test_tensor_shadow_records_live_seams_without_mutating_the_model_center():
    from src.mirror_center_shadow import centered_mirror_shadow
    s = torch.tensor([[1.0, 2.0], [-1.0, 0.0]])
    roles = torch.tensor([[[1, 0], [0, 1], [1, 1], [1, 2]], [[1, 0]] * 4], dtype=torch.float32)
    before, roles_before = s.clone(), roles.clone()
    out = centered_mirror_shadow(s, roles, expected_roles=roles * 0.5,
                                 expected_center=torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    assert out["center"] is s
    torch.testing.assert_close(s, before, rtol=0, atol=0)
    torch.testing.assert_close(roles, roles_before, rtol=0, atol=0)
    torch.testing.assert_close(out["candidate_center"], s)
    torch.testing.assert_close(out["candidate_roles"], roles)
    assert out["statistics"][1, 8, 1] == -1  # reversal was not clamped to empty
    assert out["residuals"][0, 8, 1] == 2
    unseeded = centered_mirror_shadow(s, roles)
    assert unseeded["statistics"][:, 4:, 4].count_nonzero() == 0
    assert torch.isnan(unseeded["statistics"][:, 4:, 0]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="explicitly authorized CUDA run required")
@pytest.mark.parametrize("d", [32, 513])
def test_center_shadow_cuda_cpu_parity_and_input_immutability(d):
    from src.mirror_center_shadow import centered_mirror_shadow
    torch.manual_seed(d)
    s, roles = torch.randn(3, d), torch.randn(3, 4, d)
    expected, expected_s = torch.randn_like(roles), torch.randn_like(s)
    cpu = centered_mirror_shadow(s, roles, expected_roles=expected, expected_center=expected_s)
    sg, pg = s.cuda(), roles.cuda()
    gpu = centered_mirror_shadow(sg, pg, expected_roles=expected.cuda(), expected_center=expected_s.cuda())
    for key in ("candidate_center", "candidate_roles", "statistics", "residuals"):
        torch.testing.assert_close(gpu[key].cpu(), cpu[key], rtol=2e-5, atol=2e-5, equal_nan=True)
    torch.testing.assert_close(sg.cpu(), s, rtol=0, atol=0)
    torch.testing.assert_close(pg.cpu(), roles, rtol=0, atol=0)


def test_fitted_balance_cannot_throttle_a_healthy_prefill(monkeypatch):
    from types import SimpleNamespace
    import src.rssf_dynamic_operators as dynamic
    # Even an adversarial historical label cannot overrule healthy measurements.
    monkeypatch.setattr(dynamic, "observe_hardware_load_balance", lambda **kw: SimpleNamespace(regime="SCALE_BREAK"))
    tracker = dynamic.GenerationBalanceTracker()
    for _ in range(8):
        chunk, _, _ = tracker.advise_prefill_chunk(
            base_chunk=512, remaining_tokens=30000,
            free_bytes=4 * 2**30, total_bytes=8 * 2**30, reserve_bytes=512 * 2**20,
        )
        assert chunk == 512
    assert tracker._prefill_scale_breaks == 8
    assert tracker._prefill_damped_chunks == 0


@pytest.mark.parametrize("free_mib", [1500, 1100, 950, 800])
def test_fitted_labels_cannot_change_physical_kv_placement(monkeypatch, free_mib):
    from types import SimpleNamespace
    from quintessentia_cli import kv_offload as kv
    import src.rssf_dynamic_operators as dynamic
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(kv, "_extract_text_config_dict", lambda obj: {"num_hidden_layers": 4})
    monkeypatch.setattr(kv, "_kv_geometry_from_config_dict", lambda cfg: (16384, 0, 1024))
    monkeypatch.setattr(kv, "_query_physical_avail_vram", lambda *a: (free_mib * 2**20, 8 * 2**30))
    monkeypatch.setattr(dynamic, "is_rssf_balance_enabled", lambda: True)
    wrapper = SimpleNamespace(device=torch.device("cuda"), enable_rssf_balance=True)
    observed = []
    for label in ("BALANCED", "SCALE_BREAK"):
        monkeypatch.setattr(dynamic, "observe_kv_placement_balance",
            lambda **kw: SimpleNamespace(regime=label, as_dict=lambda: {"regime": label}))
        observed.append(kv.plan_kv_cache(wrapper, 32768))
        assert wrapper._last_kv_placement_balance["actuates_placement"] is False
    assert observed[0] == observed[1]
    assert (observed[0][1] == 0) == (free_mib == 1500)


def test_shadow_journal_keeps_provenance_and_vector_scars(tmp_path):
    import json
    from src.mirror_shadow_journal import MirrorShadowJournal
    path = tmp_path / "shadow.jsonl"
    roles = RoleFrame(((1, 0), (0, 1), (1, 1), (1, 2)))
    with MirrorShadowJournal(path) as journal:
        with pytest.raises(ValueError, match="Expectation requires"):
            journal.record(center=(1, 2), roles=roles, origin_ref="fact:1", expected_center=(1, 0))
        journal.record(center=(1, 2), roles=roles, origin_ref="fact:1",
                       expected_center=(1, 0), expected_origin_ref="forecast:0")
    row = json.loads(path.read_text())
    assert row["model_output_replaced"] is False
    assert row["step"]["seam"]["residual"] == [0, 2]
    assert row["step"]["center"] == row["step"]["proposed_center"] == [1, 2]
    assert row["step"]["role_contacts"]["matrix"][0][0] is None
    with pytest.raises(FileExistsError):
        MirrorShadowJournal(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="explicitly authorized CUDA run required")
@pytest.mark.parametrize("shared", [True, False])
def test_full_depth_cuda_keeps_a_small_high_gain_residual(shared):
    t = _high_gain_payload("cuda", shared=shared)
    x0 = torch.zeros(64, device="cuda", dtype=torch.bfloat16)
    x0[1] = 1
    x = x0.clone().unsqueeze(0)
    x[0, 0] = 1e-5
    y, used, _ = launch_pure_mirror_diff_q1_gemv(
        x, **t, x_last=x0, y_last=torch.zeros(16, device="cuda", dtype=torch.bfloat16),
        mirror_tol=0, min_planes=t["packed_lo"].shape[0], return_telemetry=True,
    )
    expected = math.sqrt(64) * float(t["qscale"].sum(dim=0)[0, 0]) * float(x[0, 0])
    assert int(used.min()) == t["packed_lo"].shape[0]
    torch.testing.assert_close(y.float(), torch.full_like(y.float(), expected), rtol=0.01, atol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_cuda_kernel_keeps_the_full_high_gain_residual():
    from src.pure_mirror_agents_nvrtc import launch_pure_mirror_diff_q1_moe_batch
    t = _high_gain_payload("cuda")
    x0 = torch.zeros(64, device="cuda", dtype=torch.bfloat16)
    x0[1] = 1
    x = x0.clone().unsqueeze(0)
    x[0, 0] = 1e-5
    y0 = torch.zeros(16, device="cuda", dtype=torch.bfloat16)
    out = launch_pure_mirror_diff_q1_moe_batch(x, [(t, 1, x0, y0)] * 2,
                     shared_x=True, min_planes=1, mirror_tol=0)
    assert out is not None, "This machine must provide the tested native batched launcher"
    expected = math.sqrt(64) * float(t["qscale"][0, 0, 0]) * float(x[0, 0])
    torch.testing.assert_close(out.float(), torch.full_like(out.float(), expected), rtol=0.01, atol=0.01)


def test_affine_shadow_generates_the_next_output_through_the_full_residual():
    from src.mirror_affine_shadow import AffineMirrorShadow
    torch.manual_seed(64)
    weight, bias = torch.randn(11, 7), torch.randn(11)
    apply = lambda x: F.linear(x, weight, bias)
    probe = AffineMirrorShadow()
    x0, x1 = torch.randn(7), torch.randn(7)
    y0, y1 = apply(x0), apply(x1)
    assert not probe.observe(x0, y0, operator_key="w1", apply_operator=apply, bias=bias).anchored
    seen = []
    def residual_action(r):
        seen.append(r.clone())
        return apply(r)
    step = probe.observe(x1, y1, operator_key="w1", apply_operator=residual_action, bias=bias)
    assert step.model_output is y1 and step.anchored
    torch.testing.assert_close(step.candidate, y1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(seen[0], step.residual)
    assert not torch.equal(seen[0], x1)  # the operator really received the scar
    # Causal intervention: suppressing the scar changes the proposed output.
    broken = AffineMirrorShadow()
    broken.observe(x0, y0, operator_key="w1", apply_operator=apply, bias=bias)
    wrong = broken.observe(x1, y1, operator_key="w1", apply_operator=lambda r: bias, bias=bias)
    assert not torch.allclose(wrong.candidate, y1)
    changed = probe.observe(x0, y0, operator_key="w2", apply_operator=apply, bias=bias)
    assert not changed.anchored  # no inheritance across different operators


def test_shadow_hook_observes_a_real_projection_but_returns_its_original_tensor():
    from src.mirror_affine_shadow import attach_affine_shadow
    layer = torch.nn.Linear(7, 11)
    records = []
    handle, probe = attach_affine_shadow(layer, records.append)
    try:
        for _ in range(3):
            x = torch.randn(1, 7)
            reference = F.linear(x, layer.weight, layer.bias)
            actual = layer(x)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(records[-1].model_output, actual[0], rtol=0, atol=0)
        assert records[-1].anchored
        torch.testing.assert_close(records[-1].candidate, actual[0], rtol=1e-5, atol=1e-5)
    finally:
        handle.remove()
        probe.clear()
    assert len(layer._forward_hooks) == 0


def test_shadow_recording_failure_does_not_abort_or_replace_the_model_output():
    from src.mirror_affine_shadow import attach_affine_shadow
    layer = torch.nn.Linear(3, 2)
    def full_journal(_):
        raise OSError("injected full journal")
    handle, probe = attach_affine_shadow(layer, full_journal)
    try:
        x = torch.randn(1, 3)
        actual = layer(x)
        torch.testing.assert_close(actual, F.linear(x, layer.weight, layer.bias), rtol=0, atol=0)
        assert probe.errors == [{"type": "OSError", "message": "injected full journal"}]
    finally:
        handle.remove()


def test_shadow_hook_works_on_the_existing_q1_projection_and_invalidates_depth():
    from src.mirror_affine_shadow import attach_affine_shadow
    torch.manual_seed(93)
    t, meta = halve_weight_to_q1_tree(torch.randn(16, 64), root_bits=4, group_size=64)
    layer = BinaryHalvingQ1Linear(64, 16, t, meta)
    layer._effective_operator_signature = None  # Exercise the compatibility path.
    records = []
    handle, probe = attach_affine_shadow(layer, records.append)
    try:
        for _ in range(2):
            x = torch.randn(1, 64)
            baseline = F.linear(x, layer.reconstruct_weight())
            result = layer(x)
            torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        assert records[-1].anchored and not probe.errors
        assert records[-1].operator_contract == "q1_numerical_hypothesis"
        torch.testing.assert_close(records[-1].candidate, result[0], rtol=1e-5, atol=1e-5)
        assert layer.packed_pkt is not None
        layer.packed_pkt = layer.packed_pkt.clone()
        layer(x)
        assert not records[-1].anchored
        layer(x)
        assert records[-1].anchored
        layer.packed_pkt[0, 0].bitwise_xor_(1)
        layer(x)
        assert not records[-1].anchored
        layer(x)
        assert records[-1].anchored and not probe.errors
        layer.active_cubes = 3
        layer(torch.randn(1, 64))
        assert not records[-1].anchored
    finally:
        handle.remove()
