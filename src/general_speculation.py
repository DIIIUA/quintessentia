"""Shared streamed draft/verify/commit loop for CPU, GPU and the progressive graph.

Native heads and prompt lookup share verification. Only cache state is snapshotted;
weights remain under the existing bounded layer/expert managers.
"""
from src.observation_field import ObservationField
from collections import Counter, deque
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
import math
import os
import time
from typing import Callable, Optional

import torch

from quintessentia_cli.thought_buffer import _auxiliary_forwards, capture_cache_snapshot, restore_cache_snapshot
from src.rssf_dynamic_operators import DynamicBalanceSnapshot, observe_speculation_step_balance


def _vec_dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _vec_norm(a: tuple[float, ...]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _directed_contact(u: tuple[float, ...], v: tuple[float, ...], eps: float = 1e-12) -> tuple[float, tuple[float, ...], float]:
    """Canonical non-commutative directed contact u -> v (Section 2 of pure-math pack):
      alpha_{u->v} = <u, v> / (||u||^2 + eps)
      r_{u->v}     = v - alpha_{u->v} * u
      delta(u->v)  = ||r_{u->v}|| / (||v|| + eps) in [0, 1]
    """
    uu = _vec_dot(u, u)
    alpha = _vec_dot(u, v) / (uu + eps)
    res = tuple(vi - alpha * ui for ui, vi in zip(u, v))
    delta = _vec_norm(res) / (_vec_norm(v) + eps)
    return alpha, res, delta


def _mirror_tie(a: tuple[float, ...], b: tuple[float, ...], eps: float = 1e-12) -> float:
    """Canonical symmetric convergence measure Tie(a, b) in [0, 1] (Section 2 of pure-math pack)."""
    n_sum = math.sqrt(sum((x + y) ** 2 for x, y in zip(a, b)))
    n_diff = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    val = (n_sum - n_diff) / (n_sum + n_diff + eps)
    return val if val > 0.0 else 0.0


def eval_canonical_l4_mirror(
    p0_out_prev: tuple[float, ...],
    p1_obs_prev: tuple[float, ...],
    strategy: tuple[float, ...],
    p2_obs_next: tuple[float, ...],
    p3_out_next: tuple[float, ...],
    eps: float = 1e-12,
) -> tuple[str, float, float, float]:
    """Canonical bracketless 2-contour mirror equality & 4-valued logic L4 (Sections 3–4 of pure-math pack).

    Zero hand-tuned magic thresholds — uses ONLY the natural mirror threshold 1/2 (0.5) and sign of Tie:
      UNKNOWN : any wing role has zero norm
      SPLIT   : tau_core == 0 or tau_wing == 0
      EQUAL   : tau_core > 0 and tau_wing >= 0.5 and delta_res < 0.5
      TENSION : otherwise

    Returns (state, tau_core, tau_wing, delta_res).
    """
    roles = (p0_out_prev, p1_obs_prev, p2_obs_next, p3_out_next)
    norms = tuple(_vec_norm(r) for r in roles)
    if any(n <= eps for n in norms) or _vec_norm(strategy) <= eps:
        return "UNKNOWN", 0.0, 0.0, 1.0

    # Contour A: inner bracketless central stem (ObservedBehavior_(t-1) ≍ Strategy_t ≍ ObservedBehavior_(t+1))
    tau_core = min(
        _mirror_tie(p1_obs_prev, strategy, eps),
        _mirror_tie(strategy, p2_obs_next, eps),
        _mirror_tie(p1_obs_prev, p2_obs_next, eps),
    )

    # Contour B: outer 4x4 non-commutative contact shell M_ij = alpha_{P_i -> P_j}, R_ij = r_{P_i -> P_j}
    m = [[0.0] * 4 for _ in range(4)]
    r_norms = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            a_ij, r_ij, _ = _directed_contact(roles[i], roles[j], eps)
            m[i][j] = a_ij
            r_norms[i][j] = _vec_norm(r_ij)

    # FuturePressure weights on immutable past wing (P0, P1)
    w0 = 1.0 + abs(m[1][0]) + max(0.0, m[3][0]) + max(0.0, m[2][0])
    w1 = 1.0 + abs(m[0][1]) + max(0.0, m[2][1]) + max(0.0, m[3][1])
    s_left = tuple((w0 * a + w1 * b) / (w0 + w1) for a, b in zip(p0_out_prev, p1_obs_prev))

    # Past-grounded weights on future wing (P2, P3)
    w2 = 1.0 + abs(m[3][2]) + max(0.0, m[1][2]) + max(0.0, m[0][2])
    w3 = 1.0 + abs(m[2][3]) + max(0.0, m[0][3]) + max(0.0, m[1][3])
    s_right = tuple((w2 * a + w3 * b) / (w2 + w3) for a, b in zip(p2_obs_next, p3_out_next))

    tau_wing = _mirror_tie(s_left, s_right, eps)
    delta_res = (r_norms[0][3] + r_norms[1][2] + r_norms[0][2] + r_norms[1][3]) / (
        2.0 * (norms[2] + norms[3]) + eps
    )

    if tau_core <= 0.0 or tau_wing <= 0.0:
        return "SPLIT", tau_core, tau_wing, delta_res
    if tau_wing >= 0.5 and delta_res < 0.5:
        return "EQUAL", tau_core, tau_wing, delta_res
    return "TENSION", tau_core, tau_wing, delta_res


@dataclass
class DraftScar:
    """Reversible tensor scar Gamma_scar captured from a rejected speculative draft position (M7)."""
    position: int
    draft_token: int
    verified_token: int
    logp_gap: float
    x_draft: torch.Tensor
    y_draft: torch.Tensor


class MirrorSpeculationScale:
    """Isolated draft hypotheses, actual verification and reversible rejected-work scars.

    The verified token prefix, rather than a fitted sign/phase, closes a proposal.
    """

    def __init__(
        self,
        max_drafts: int = 3,
        *,
        recycle_residual_tol: float = 0.0,
        max_scars: int = 16,
    ):
        self.max_drafts = max(1, int(max_drafts))
        self.recycle_residual_tol = float(recycle_residual_tol)
        self.max_scars = max(1, int(max_scars))

        # Immutable past roles P0 = Outcome_(t-1), P1 = ObservedBehavior_(t-1) and center Strategy_t
        self._p0_prev: tuple[float, ...] = ()
        self._p1_prev: tuple[float, ...] = ()
        self._strategy: tuple[float, ...] = ()
        self._current_cap: int = self.max_drafts
        self._last_state: str = "UNKNOWN"
        self._last_tau_core: float = 0.0
        self._last_tau_wing: float = 0.0
        self._last_delta_res: float = 0.0
        self._scars: deque[DraftScar] = deque(maxlen=self.max_scars)

        # Telemetry
        self.steps: int = 0
        self.equal_steps: int = 0
        self.tension_steps: int = 0
        self.split_events: int = 0
        self.scars_captured: int = 0
        self.anchors_recycled: int = 0
        self.zero_flop_recycles: int = 0
        self.diff_recycles: int = 0
        self.q1_anchors_retained: int = 0
        self.last_logp_gap: float = 0.0
        self._accept_ema: float = 0.0
        self._accepted_total = self._proposed_total = 0
        self._pending_probabilities = ()
        self._judged = self._scored = 0
        self._brier = 0.
        self._last_verified = []
        self._observations = ObservationField()
        self._last_balance: Optional[DynamicBalanceSnapshot] = None
        self.balance_scale_breaks: int = 0

    def pick_depth(self,probs: list[float],max_allowed: int) -> int:
        """Keep a bounded draft hypothesis; only actual verification changes its cap."""
        limit=min(self.max_drafts,max(0,int(max_allowed)),len(probs),self._current_cap)
        if any(p is not None and (not math.isfinite(float(p)) or not 0.0<=float(p)<=1.0) for p in probs[:limit]):
            raise ValueError("Draft probabilities must be actual finite probabilities")
        self._pending_probabilities=tuple(probs[:limit])
        return limit

    @torch.no_grad()
    def record_verification(self,*,proposed: int,accepted: int,position: int,drafts: list[int],verified_token: int,
                            reject_row_logits: Optional[torch.Tensor]=None,reject_hidden: Optional[torch.Tensor]=None,
                            reject_out: Optional[torch.Tensor]=None, terminal_match=False, evidence=None) -> str:
        """A verified match/rejection is fact; it never rewrites archived observations."""
        prop=int(proposed)
        if prop<=0:
            return "UNKNOWN"
        acc=max(0,min(prop,int(accepted)))
        rejected=acc<prop and not terminal_match
        judged=acc+int(rejected)
        self._judged += judged
        self._last_verified = []
        for i in range(judged):
            row = dict(evidence[i]) if evidence else {}
            row.update(slot=i, accepted=i<acc,
                       draft_probability=self._pending_probabilities[i] if i<len(self._pending_probabilities) else None)
            if "accept_prob" in row:
                row["error"] = int(i<acc) - row["accept_prob"]
                self._brier += row["error"]**2
                self._scored += 1
            self._last_verified.append(row)
        self._pending_probabilities = ()
        gap=0.0
        if rejected and acc<len(drafts) and reject_row_logits is not None:
            logits=reject_row_logits.detach().float().reshape(-1)
            draft_tok,ver_tok=int(drafts[acc]),int(verified_token)
            if 0<=draft_tok<logits.numel() and 0<=ver_tok<logits.numel():
                gap=max(0.0,float((logits[ver_tok]-logits[draft_tok]).item()))
        self.steps+=1
        self.last_logp_gap=gap
        self._proposed_total+=prop
        self._accepted_total+=acc
        self._accept_ema=self._accepted_total/max(1,self._judged)  # compatibility field; empirical ratio, not fitted EMA
        if rejected and acc<len(drafts) and reject_hidden is not None and reject_out is not None:
            self._scars.append(DraftScar(position=int(position),draft_token=int(drafts[acc]),
                verified_token=int(verified_token),logp_gap=gap,
                x_draft=reject_hidden.detach().reshape(1,-1).clone(),y_draft=reject_out.detach().reshape(1,-1).clone()))
            self.scars_captured+=1
        self._observations.observe(
            {"proposed_count":prop,"observed_logit_gap":gap},
            {"accepted_count":acc,"verified_token":int(verified_token),"position":int(position)},
            Prediction={**{f"draft_probability.{i}":row["draft_probability"]
                           for i,row in enumerate(self._last_verified) if row["draft_probability"] is not None},
                        **{f"acceptance.{i}":row["accept_prob"]
                           for i,row in enumerate(self._last_verified) if "accept_prob" in row}},
            verified={f"acceptance.{i}":int(row["accepted"]) for i,row in enumerate(self._last_verified)},
            action="verified_match" if not rejected else "verified_rejection")
        # EQUAL/SPLIT here mean an exact token-prefix match/disagreement, not a
        # half-probability threshold encoded into invented signed coordinates.
        self._last_state="SPLIT" if rejected else "EQUAL"
        self.split_events+=int(rejected)
        self.equal_steps+=int(not rejected)
        # One unresolved position may be tried beyond the actually accepted prefix.
        self._current_cap=min(self.max_drafts,max(1,acc+1))
        self._p0_prev=(float(prop),float(acc))
        self._p1_prev=(float(position),gap)
        return self._last_state

    @property
    def latest_scar(self) -> Optional[DraftScar]:
        return self._scars[-1] if self._scars else None

    @torch.no_grad()
    def recycle_scar_for_projection(
        self,
        x_next: torch.Tensor,
        linear_fn: Callable[[torch.Tensor], torch.Tensor],
        scar: Optional[DraftScar] = None,
    ) -> tuple[torch.Tensor, bool]:
        """Reversibly recycle a rejected draft scar (x_draft, y_draft) via exact non-commutative contact:

            alpha = <x_draft, x_next> / (||x_draft||^2 + eps)
            r_x   = x_next - alpha * x_draft
            delta = ||r_x|| / (||x_next|| + eps)
            y_out = alpha * y_draft + linear_fn(r_x)   (zero-FLOP exact reuse only for zero residual)
        """
        sc = self.latest_scar if scar is None else scar
        if sc is None:
            return linear_fn(x_next), False

        x_flat = x_next.reshape(1, -1)
        x_d = sc.x_draft.to(device=x_flat.device, dtype=torch.float32)
        y_d = sc.y_draft.to(device=x_flat.device, dtype=torch.float32)
        if x_d.shape[-1] != x_flat.shape[-1]:
            return linear_fn(x_next), False

        x_f = x_flat.float()
        denom = float((x_d * x_d).sum().item()) + 1e-12
        if denom <= 1e-10:
            return linear_fn(x_next), False
        alpha = float((x_f * x_d).sum().item()) / denom
        r_x = x_f - alpha * x_d
        x_norm = float(x_f.norm().item()) + 1e-12
        rel_res = float(r_x.norm().item()) / x_norm

        self.anchors_recycled += 1
        if rel_res <= self.recycle_residual_tol:
            self.zero_flop_recycles += 1
            y_rec = (alpha * y_d).to(dtype=x_next.dtype)
            return y_rec.reshape(*x_next.shape[:-1], y_d.shape[-1]), True

        self.diff_recycles += 1
        y_delta = linear_fn(r_x.to(dtype=x_next.dtype).reshape_as(x_next))
        y_rec = (alpha * y_d.reshape_as(y_delta) + y_delta.float()).to(dtype=y_delta.dtype)
        return y_rec, True

    def reset(self) -> None:
        self.steps = self.equal_steps = self.tension_steps = self.split_events = 0
        self.scars_captured = self.anchors_recycled = self.zero_flop_recycles = 0
        self.diff_recycles = self.q1_anchors_retained = self._judged = self._scored = 0
        self._brier = 0.
        self._last_verified = []
        self._p0_prev=self._p1_prev=self._strategy=()
        self._current_cap=self.max_drafts
        self._last_state="UNKNOWN"
        self._last_tau_core=self._last_tau_wing=self._last_delta_res=0.0
        self._scars.clear()
        self.last_logp_gap=0.0
        self._accept_ema=0.0
        self._accepted_total=self._proposed_total=0
        self._pending_probabilities=()
        self._observations=ObservationField()
        self._last_balance=None
        self.balance_scale_breaks=0

    def stats(self) -> dict:
        return {
            "scale": "M7_mirror_speculation",
            "observations": self._observations.stats(),
            "depth_basis": "observed_verified_prefix_plus_one_unresolved",
            "acceptance_ratio": self._accept_ema,
            "judged": self._judged, "proposed": self._proposed_total,
            "scored": self._scored, "last_verified": self._last_verified,
            "acceptance_brier": self._brier/self._scored if self._scored else None,
            "max_drafts": self.max_drafts,
            "current_cap": self._current_cap,
            "last_mirror_state": self._last_state,
            "tau_core": round(self._last_tau_core, 4),
            "tau_wing": round(self._last_tau_wing, 4),
            "delta_res": round(self._last_delta_res, 4),
            "steps": self.steps,
            "equal_steps": self.equal_steps,
            "tension_steps": self.tension_steps,
            "split_events": self.split_events,
            "scars_captured": self.scars_captured,
            "scars_active": len(self._scars),
            "anchors_recycled": self.anchors_recycled,
            "zero_flop_recycles": self.zero_flop_recycles,
            "diff_recycles": self.diff_recycles,
            "q1_anchors_retained": self.q1_anchors_retained,
            "last_logp_gap": round(self.last_logp_gap, 4),
            "balance_scale_breaks": self.balance_scale_breaks,
            "rssf_balance": self._last_balance.as_dict() if self._last_balance is not None else None,
        }


def _iter_q1_modules(model):
    from src.quantized_projection import PackedLinear
    from src.q1_cube_engine import Q1StreamedLinear

    types_list = [PackedLinear, Q1StreamedLinear]
    try:
        from src.ideal_q1_engine import IdealQ1Linear
        types_list.append(IdealQ1Linear)
    except ImportError:
        pass
    try:
        from src.binary_halving_q1 import BinaryHalvingQ1Linear
        types_list.append(BinaryHalvingQ1Linear)
    except ImportError:
        pass
    cls_tuple = tuple(types_list)
    return [m for m in model.modules() if isinstance(m, cls_tuple)]


class Q1SkeletonDrafter:
    """Lossless-speculation skeleton drafter using truncated MSB Q1 planes (P=2)."""

    def __init__(self, runtime, active_planes: int = 2):
        self.runtime = runtime
        self.active_planes = int(active_planes)

    @property
    def supported(self) -> bool:
        return bool(_iter_q1_modules(self.runtime.engine.model))

    @torch.no_grad()
    def draft(self, last_token: int, past, cursor: int, count: int) -> tuple[list[int], list[float]]:
        if count <= 0:
            return [], []
        targets = _iter_q1_modules(self.runtime.engine.model)
        if not targets:
            return [], []
        eng = self.runtime.engine
        tokens: list[int] = []
        probs: list[float] = []
        with _auxiliary_forwards(self.runtime):
            snap = capture_cache_snapshot(past)
            saved_cubes: list[tuple[object, int]] = []
            try:
                for mod in targets:
                    if hasattr(mod, "active_cubes") and hasattr(mod, "root_bits"):
                        saved_cubes.append((mod, int(mod.active_cubes)))
                        mod.active_cubes = min(self.active_planes, int(mod.root_bits))
                        continue
                    bits_val = getattr(mod, "bits", None)
                    if bits_val == 1 or bits_val is None:
                        total_p = (
                            getattr(mod, "total_planes", None)
                            or getattr(mod, "q1_planes", None)
                            or getattr(mod, "planes", None)
                            or bits_val
                            or self.active_planes
                        )
                    else:
                        total_p = bits_val
                    mod.active_planes = min(self.active_planes, int(total_p))
                cur_tok = int(last_token)
                cur_pos = int(cursor)
                draft_past = past
                for _ in range(count):
                    logits, draft_past = eng._forward_step(
                        torch.tensor([[cur_tok]], dtype=torch.long),
                        draft_past,
                        cache_position=torch.tensor([cur_pos], dtype=torch.long),
                        prefill=False,
                        prefill_end=False,
                        return_all_logits=False,
                        prefetch_next=False,
                    )
                    row = logits[0, -1, :] if logits.ndim == 3 else logits[0]
                    row_f = row.float()
                    next_tok = int(row_f.argmax().item())
                    max_logit = float(row_f[next_tok].item())
                    p = float((1.0 / torch.exp(row_f - max_logit).sum()).item())
                    tokens.append(next_tok)
                    probs.append(p)
                    cur_tok = next_tok
                    cur_pos += 1
            finally:
                for mod, old_c in saved_cubes:
                    mod.active_cubes = old_c
                for mod in targets:
                    if not (hasattr(mod, "active_cubes") and hasattr(mod, "root_bits")):
                        mod.active_planes = None
                restore_cache_snapshot(past, snap)
        return tokens, probs


@torch.no_grad()
def verify_stochastic_speculative_rows(
    logits: torch.Tensor,
    drafts: list[int],
    draft_probs: list[torch.Tensor],
    *,
    gen_history: list[int],
    sampling_cfg,
    eos: set[int],
    stop_on_eos: bool,
    rng: torch.Generator | None = None,
    relations=None,
    evidence=None,
) -> tuple[list[int], int, bool]:
    """Exact Leviathan/Chen rejection sampling for stochastic speculative verification (0 distribution bias)."""
    from quintessentia_cli.unified_runtime import sampling_probs_from_logits

    depth = min(len(drafts), len(draft_probs), int(logits.shape[1]) - 1)
    emitted: list[int] = []
    accepted = 0
    hit_eos = False
    for j in range(depth + 1):
        p_j = sampling_probs_from_logits(logits[0, j], gen_history + emitted, sampling_cfg)
        if relations is not None:
            # Change the target p before testing against the proposal q.
            # A rejected draft (and all of its descendants) is never observed.
            p_j, witness = relations.distribution(p_j)
        if j < depth:
            d_j = int(drafts[j])
            q_j = draft_probs[j].to(device=p_j.device, dtype=torch.float32)
            if evidence is not None:
                from src.probability_contact import probability_contact
                contact = probability_contact(q_j, p_j, d_j)
                p_d, q_d = contact["p"], contact["q"]
            else:
                p_d, q_d = float(p_j[d_j].item()), float(q_j[d_j].item())
            if not q_d > 0.:
                raise ValueError("sampled draft has no probability under its proposal")
            accept_prob = min(1., p_d/q_d)
            if evidence is not None:
                evidence.append(dict(contact, accept_prob=accept_prob))
            u_dev = rng.device if rng is not None else p_j.device
            u_rand = float(torch.rand((), generator=rng, device=u_dev).item())
            if u_rand < accept_prob:
                emitted.append(d_j)
                if relations is not None:
                    relations.commit(d_j, witness)
                accepted += 1
                if stop_on_eos and d_j in eos:
                    hit_eos = True
                    break
                continue
            res = torch.clamp(p_j - q_j, min=0.0)
            res_sum = float(res.sum().item())
            dist = (res / res_sum) if res_sum > 0 else p_j
            dist_draw = dist.to(rng.device) if (rng is not None and rng.device != dist.device) else dist
            token = int(torch.multinomial(dist_draw, num_samples=1, generator=rng).item())
            emitted.append(token)
            if relations is not None:
                relations.commit(token, witness)
            hit_eos = stop_on_eos and token in eos
            break
        p_draw = p_j.to(rng.device) if (rng is not None and rng.device != p_j.device) else p_j
        token = int(torch.multinomial(p_draw, num_samples=1, generator=rng).item())
        emitted.append(token)
        if relations is not None:
            relations.commit(token, witness)
        hit_eos = stop_on_eos and token in eos
        break
    return emitted, accepted, hit_eos


class GeneralSpeculation:
    def __init__(self, runtime, mode="auto", head_path=None, head_budget_bytes=512*2**20, *, mirror_mode: bool = False):
        from src.quintessentia_integrated import _NORM_WEIGHT_CANDIDATES
        self.runtime, self.mode = runtime, mode
        self.mirror_mode = bool(mirror_mode)
        self.mirror_spec = (
            MirrorSpeculationScale(max_drafts=max(1, int(getattr(runtime, "max_drafts", 2))))
            if self.mirror_mode
            else None
        )
        self.native = None
        self.native_error = None
        self.q1_drafter = Q1SkeletonDrafter(runtime, active_planes=2) if mode in ("auto", "q1") else None
        self.counters = Counter()
        # Scale state snapshot budget dynamically with available VRAM (minimum 64 MiB, up to 512 MiB on CUDA
        # so 24-layer Qwen3.5 GatedDeltaNet recurrent states ~50 MiB can verify depth=2..3 drafts cleanly).
        state_budget = 64 * 2**20
        eng_dev = getattr(runtime.engine, "device", None)
        if eng_dev is not None and torch.device(eng_dev).type == "cuda" and torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info(eng_dev)
                state_budget = max(64 * 2**20, min(512 * 2**20, int(free_b // 6)))
            except Exception:
                pass
        self.state_budget_bytes = state_budget
        self.snapshot_peak_bytes = 0
        self.hidden = None
        self.capturing = False
        self.hook = None
        self._draft_ctx = None
        modules = dict(runtime.engine.model.named_modules())
        for candidate in _NORM_WEIGHT_CANDIDATES:
            norm = modules.get(candidate.removesuffix(".weight"))
            if norm is not None:
                self.hook = norm.register_forward_hook(self._capture)
                break
        if mode not in ("lookup", "q1", "off"):
            source = runtime.engine.model_source
            available = head_path is not None or (hasattr(source, "mtp_entries") and bool(source.mtp_entries()))
            if available:
                try:
                    from src.native_mtp import NativeMTPHead
                    pref_dev = getattr(getattr(runtime, "mtp_diagnosis", None), "preferred_device", None)
                    rt_wf = str((getattr(runtime, "profile", None) or {}).get("weight_format") or "")
                    q1_p = int(getattr(runtime, "q1_planes", 0) or 0) if rt_wf == "q1_cubes" else 0
                    q1_rb = int(getattr(runtime, "cube_root_bits", 8) or 8)
                    self.native = NativeMTPHead(
                        runtime.engine,
                        head_path,
                        head_budget_bytes,
                        preferred_device=pref_dev,
                        q1_planes=q1_p,
                        q1_root_bits=q1_rb,
                    )
                except (ValueError, NotImplementedError, FileNotFoundError) as exc:
                    self.native_error = str(exc)
                    if mode == "native":
                        self.close()
                        raise
            elif mode == "native":
                self.close()
                raise FileNotFoundError("Native speculation requires trained MTP weights; supply --mtp-head")
        if mode == "q1" and not self.q1_drafter.supported:
            self.close()
            raise NotImplementedError("Q1 speculation requires PackedLinear or Q1StreamedLinear layers")
        if self.native is not None and self.hook is None:
            self.close()
            raise NotImplementedError("Cannot locate the native head's backbone hidden-state boundary")
        from src.rowwise_verification import RowwiseVerification
        self.rowwise = RowwiseVerification(runtime.engine)

    def _capture(self, module, args, output):
        if self.capturing:
            self.hidden = output.detach()

    def _run(self, tokens, past, position, *, prefill=False, prefill_end=True, all_logits=False, prefetch=True):
        self.hidden, self.capturing = None, True
        try:
            result, past = self.runtime.engine._forward_step(
                torch.tensor([tokens], dtype=torch.long), past, cache_position=torch.arange(position, position+len(tokens)),
                prefill=prefill, prefill_end=prefill_end, return_all_logits=all_logits, prefetch_next=prefetch)
            return result, past, self.hidden
        finally:
            self.capturing = False

    def propose(self, history, count, native_ready, *, past=None, cursor=None, gate=None):
        from quintessentia_cli.unified_runtime import QuintessentiaSpecGate, quintessentia_spec_lookup
        if self._draft_ctx is not None and past is None and cursor is None and gate is None:
            past, cursor, gate = self._draft_ctx
        src_q1 = getattr(QuintessentiaSpecGate, "SRC_Q1", 2)
        if self.mode == "off" or count <= 0:
            return [], [], QuintessentiaSpecGate.SRC_LOOKUP
        if native_ready and self.mode in ("auto", "native"):
            tokens, probs = self.native.draft(count)
            return tokens, probs, QuintessentiaSpecGate.SRC_MTP
        if self.mode != "q1":
            tokens = quintessentia_spec_lookup(history, max_drafts=count)
            if tokens:
                return tokens, [None]*len(tokens), QuintessentiaSpecGate.SRC_LOOKUP
        if self.mode in ("auto", "q1") and self.q1_drafter is not None and self.q1_drafter.supported and history and cursor is not None:
            eng_dev = getattr(getattr(self.runtime.engine, "device", None), "type", "cpu")
            allow_q1 = self.mode == "q1" or (
                eng_dev == "cuda"
                and count > 0
            )
            if allow_q1:
                try:
                    tokens, probs = self.q1_drafter.draft(history[-1], past, cursor, count)
                    if tokens:
                        return tokens, probs, src_q1
                except (NotImplementedError, torch.cuda.OutOfMemoryError):
                    self.counters["q1_unsupported_steps"] += 1
        return [], [], QuintessentiaSpecGate.SRC_LOOKUP

    def _boundary(self, past):
        progressive = getattr(self.runtime.engine, "progressive", None)
        if progressive is not None and not progressive.complete:
            if progressive.error is not None and progressive.gpu_enabled:
                past = progressive._continue_on_cpu(past)
            progressive.start()
            past = progressive._adopt_all(past)
        return past

    @contextmanager
    def _verification(self):
        eng = self.runtime.engine
        with ExitStack() as stack:
            progressive = getattr(eng, "progressive", None)
            warmup = getattr(eng, "probability_warmup", None)
            if progressive is not None:
                stack.enter_context(progressive.verification_forwards())
            if warmup is not None:
                stack.enter_context(warmup.verification_forwards())
            yield

    @staticmethod
    def _snapshot_bytes(past):
        seen = set()
        def size(value):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            if isinstance(value, torch.Tensor):
                return value.nbytes
            if isinstance(value, dict):
                return sum(size(v) for v in value.values())
            if isinstance(value, (tuple, list)):
                return sum(size(v) for v in value)
            return 0
        total = 0
        for layer in getattr(past, "layers", ()):
            if getattr(layer, "is_quintessentia_pinned_layer", False) or getattr(
                layer, "is_quintessentia_prealloc_layer", False
            ):
                # Managed preallocated/pinned layers roll back in O(1) by decrementing `_seq_len` (zero copy).
                continue
            seen.clear()
            state = vars(layer)
            # Append-only snapshots retain old KV storage even without cloning;
            # count it conservatively so optional verification cannot pin an
            # unbounded old prefix while the new cache grows.
            total += sum(size(v) for v in state.values())
        return total

    @staticmethod
    def _crop_append_only(past, position):
        from transformers.cache_utils import DynamicLayer
        if hasattr(past, "layers") and all(
            (
                type(layer) is DynamicLayer
                or getattr(layer, "is_quintessentia_pinned_layer", False)
                or getattr(layer, "is_quintessentia_prealloc_layer", False)
            )
            for layer in past.layers
        ):
            remove = int(past.get_seq_length())-position
            if remove > 0:
                past.crop(-remove)
            return True
        return False

    def stream(self, prompt_ids, max_new_tokens, stop_on_eos, cached_prefix_len=0,
               past_kv=None, cancel_check=None, *, compaction_store=None):
        from quintessentia_cli.unified_runtime import QuintessentiaSpecGate, _eos_token_set
        u, eng = self.runtime, self.runtime.engine
        check = u._make_cancel_checker(cancel_check)
        eos = u._effective_eos_token_ids() if hasattr(u, "_effective_eos_token_ids") else _eos_token_set(u.tokenizer.eos_token_id)
        anchor = getattr(u, "_active_thought_anchor", None)
        anchor_observer_only = bool(anchor is not None and getattr(anchor, "observer_only", False))
        gate = QuintessentiaSpecGate(max_drafts=u.max_drafts)
        before = self.counters.copy()
        all_ids = list(prompt_ids)
        gen_history: list[int] = list(getattr(u, "_resumed_output_ids", ()))
        sampling = getattr(u, "_active_sampling", None)
        stochastic_sampling = bool(sampling is not None and float(sampling.temperature) > 0.0)
        # A seeded stochastic run must consume the same draft, acceptance and
        # replacement draws even when the clock, PCIe or prefill load changes.
        fixed_draw_order = stochastic_sampling and getattr(sampling, "seed", None) is not None
        full_head = 0
        requested_planes = int(os.environ.get("QUINTESSENTIA_MTP_DRAFT_PLANES", "0") or 0)
        if getattr(self.native, "q1_compressed", False):
            head = self.native.engine.model.get_output_embeddings()
            full_head = int(getattr(head, "active_cubes", 0) or 0)
        past = past_kv if cached_prefix_len else None
        if past is None:
            from quintessentia_cli.kv_offload import make_offloaded_kv_cache, plan_kv_cache
            target_len = len(prompt_ids) + min(2048, max_new_tokens)
            use_managed, n_offload, disable_pf = plan_kv_cache(u, target_len, device=eng.device)
            if use_managed:
                past = make_offloaded_kv_cache(
                    eng.config,
                    initial_capacity=target_len,
                    chunk_pad=max(1, int(u.prefill_chunk_tokens)),
                    device=eng.device,
                    disable_prefetch=disable_pf,
                    offload_layer_count=n_offload,
                    disk_l3_store=compaction_store,
                )
        contact = getattr(u, "_selective_contact", None)
        if contact is not None:
            contact.prepare(u, past, cached_prefix_len)
        native_ready = self.native is not None and self.native.resume(cached_prefix_len, prompt_ids[cached_prefix_len])
        cursor = cached_prefix_len
        native_rows = 0
        phase = ["prefill"]
        pause = getattr(u, "_pause_point", None)
        history = getattr(u, "_develop_history", None)
        # A recurrent cache has no inexpensive rollback halfway through a
        # layer stack. Pause-enabled requests poll between committed chunks.
        eng._step_cancel_check = None if pause is not None else lambda: check(phase[0])
        try:
            with torch.no_grad():
                u._reset_compute_peaks()
                u._sync_compute()
                started = time.perf_counter()
                hud_beacon = getattr(u, "_hud_beacon", None)
                n_prompt = len(prompt_ids)
                a = cached_prefix_len
                while a < n_prompt:
                    check("prefill")
                    if pause is not None:
                        pause.writing()
                    chunk = u._effective_prefill_chunk(n_prompt - a) if hasattr(u, "_effective_prefill_chunk") else max(1, u.prefill_chunk_tokens)
                    b = min(n_prompt, a + chunk)
                    if getattr(u, "_turn_feedback", None) is not None:
                        u._turn_feedback.prefill_final = b == n_prompt
                    logits, past, hidden = self._run(prompt_ids[a:b], past, a,
                        prefill=True, prefill_end=b == n_prompt,
                        prefetch=b < n_prompt or max_new_tokens > 1)
                    if history is not None:
                        history.commit(b - a)
                    if b == n_prompt:
                        if anchor is not None:
                            logits = anchor.on_prefill_end(u, past, logits)
                        picked = u._sample_next_token(logits[0], gen_history)
                        # Only the verified first prediction participates.
                        # No draft gets a vote and no hidden draft is replayed.
                        if contact is not None and contact.reason == "armed" and contact.prop is not None:
                            picked = contact.begin(u, past, picked)
                        review = getattr(u, "_open_review", None)
                        if review is not None:
                            review.capture(past)
                    del logits
                    if native_ready:
                        next_tokens = prompt_ids[a+1:b+1] if b < n_prompt else prompt_ids[a+1:b]+[picked]
                        self.native.commit(hidden, next_tokens, update_shortlist=compaction_store is None)
                        native_rows += len(next_tokens)
                    del hidden
                    self.hidden = None
                    cursor = b
                    a = b
                    if pause is not None:
                        pause.commit(past, cursor)
                    if hud_beacon is not None and b < n_prompt:
                        hud_beacon.on_prefill_progress(b, n_prompt)
                all_ids.append(picked)
                gen_history.append(picked)
                u._sync_compute()
                prefill_ms = (time.perf_counter()-started)*1000
                yield {"kind": "tokens", "new_ids": [picked]}
                if pause is not None:
                    check("decode")
                    pause.writing()
                generated, passes = 1, 0
                phase[0] = "decode"
                from quintessentia_cli.kv_offload import DecodeKVReads, transition_kv_cache_to_decode
                transition_kv_cache_to_decode(
                    past,
                    u,
                    decode_pad=max(1, int(u.max_drafts) + 1),
                    extra_decode_tokens=min(2048, max(256, max_new_tokens)),
                )
                mtp_graph = None
                plain_graph = None
                from src.dense_cudagraph_runner import RollingDenseGraphs
                graph_session = RollingDenseGraphs(u,self.counters)
                self.graph_window_events = graph_session.events
                if anchor is None or anchor_observer_only:
                    self.capturing = False
                    mtp_graph,plain_graph = graph_session.ensure(past,cursor,picked,max_new_tokens,native_ready)
                u._sync_compute()
                kv_reads = DecodeKVReads(past)
                started = time.perf_counter()
                try:
                 while generated < max_new_tokens and not (stop_on_eos and picked in eos):
                    if pause is not None:
                        pause.commit(past, cursor)
                    check("decode")
                    if pause is not None:
                        pause.writing()
                    if anchor is None or anchor_observer_only:
                        self.capturing = False
                        mtp_graph,plain_graph = graph_session.ensure(
                            past,cursor,picked,max_new_tokens-generated,native_ready)
                    if plain_graph is not None:
                        logits_1 = plain_graph.step(picked, cursor)
                        if history is not None:
                            history.commit(1)
                        if anchor_observer_only:
                            anchor.transform_logits(logits_1, past, generated)
                        if native_ready or (self.native is not None and getattr(self.native, "committed", 0) > 0):
                            self.native.reset()
                            native_ready = False
                        token = u._sample_next_token(logits_1[0], gen_history)
                        cursor += 1
                        passes += 1
                        generated += 1
                        all_ids.append(token)
                        gen_history.append(token)
                        picked = token
                        if anchor_observer_only:
                            anchor.on_step_committed(past, 1)
                        if pause is not None:
                            pause.commit(past, cursor)
                        yield {"kind": "tokens", "new_ids": [token]}
                        continue
                    can_stochastic_mtp = bool(
                        stochastic_sampling
                        and native_ready
                        and (anchor is None or anchor_observer_only)
                        and self.mode in ("auto", "native")
                        and hasattr(self.native, "draft_stochastic")
                    )
                    if mtp_graph is None:
                        past = self._boundary(past)
                    remaining = max_new_tokens-generated
                    fast_snap_mgr = getattr(eng, "_q1_snap_mgr", None)
                    use_fast_batched = bool(
                        mtp_graph is not None
                        or (
                            fast_snap_mgr is not None
                            and getattr(getattr(u, "plan", None), "full_residency", False)
                            and past is not None
                            and hasattr(past, "layers")
                            and len(past.layers) > max(fast_snap_mgr.linear_layers, default=-1)
                            and all(
                                past.get_conv_state(li, state_idx=0) is not None
                                and past.get_recurrent_state(li, state_idx=0) is not None
                                for li in fast_snap_mgr.linear_layers
                            )
                        )
                    )
                    # Recurrent anchor mixing changes state after each token;
                    # stochastic sampling uses exact Leviathan/Chen rejection sampling when native MTP is ready!
                    depth = (
                        0
                        if (
                            (stochastic_sampling and not can_stochastic_mtp)
                            or (anchor is not None and getattr(anchor, "rec_anchor_lambda", 0) > 0)
                        )
                        else min(u.max_drafts, remaining-1)
                    )
                    if mtp_graph is not None and depth:
                        depth = min(
                            depth,
                            int(mtp_graph.max_drafts),
                            max(0, int(mtp_graph.max_m) - 1),
                            max(0, int(mtp_graph.max_seq) - cursor - 1),
                        )
                    elif use_fast_batched and depth and fast_snap_mgr is not None:
                        depth = min(depth, int(fast_snap_mgr.max_slots))
                    if depth and mtp_graph is None and not self.rowwise.supported:
                        depth = 0
                        self.counters["decoder_contract_plain_steps"] += 1
                    # Guard state_budget BEFORE proposing Q1 skeleton drafts so long contexts
                    # never clone a multi-hundred-MiB KV cache only to discard the draft right after.
                    if depth and not use_fast_batched:
                        needed_pre = self._snapshot_bytes(past)
                        contour_pre = getattr(u, "stanok_contour", None)
                        while depth and (
                            needed_pre * (depth + 1) > self.state_budget_bytes
                            or (contour_pre is not None and not contour_pre.can_admit_bytes(needed_pre * (depth + 1)))
                        ):
                            depth -= 1
                        if not depth:
                            self.counters["state_budget_plain_steps"] += 1
                    t_draft = time.perf_counter()
                    self._draft_ctx = (past, cursor, gate)
                    draft_qs = None
                    feedback = getattr(u, "_turn_feedback", None)
                    net = getattr(feedback, "network", None)
                    evidence = [] if net is not None and net.mode != "off" else None
                    draft_req = depth
                    if self.mirror_spec is not None:
                        draft_req = min(draft_req, self.mirror_spec._current_cap)
                    width = 0
                    profile = gate.SRC_MTP
                    if native_ready and net is not None:
                        if full_head and self.mode in ("auto","native"):
                            width = (min(requested_planes, full_head) if requested_planes > 0 else
                                     net.draft_planes(full_head, draft_req, fixed_draw_order=fixed_draw_order))
                            profile = f"mtp_k{width}"
                        draft_req = net.draft_limit(profile, draft_req, fixed_draw_order=fixed_draw_order)
                    try:
                        if width:
                            self.native._turn_planes = width
                        if can_stochastic_mtp and draft_req > 0:
                            drafts, probs, draft_qs = self.native.draft_stochastic(
                                draft_req, sampling, gen_history, getattr(u, "_sampling_rng", None)
                            )
                            source = gate.SRC_MTP
                        else:
                            drafts, probs, source = self.propose(all_ids, draft_req, native_ready)
                    finally:
                        if width:
                            self.native._turn_planes = 0
                        self._draft_ctx = None
                    gate_src = source if source < len(gate.d) else gate.SRC_LOOKUP
                    gate.record_draft_cost(gate_src, time.perf_counter()-t_draft)
                    if self.mirror_spec is not None:
                        depth = self.mirror_spec.pick_depth(probs, len(drafts)) if drafts else 0
                    elif fixed_draw_order:
                        depth = len(drafts)
                    else:
                        depth = min(len(drafts), gate.pick_depth(gate_src, probs)) if drafts else 0
                    if mtp_graph is not None and depth > min(
                        int(mtp_graph.max_drafts),
                        max(0, int(mtp_graph.max_m) - 1),
                        max(0, int(mtp_graph.max_seq) - cursor - 1),
                    ):
                        depth = min(
                            int(mtp_graph.max_drafts),
                            max(0, int(mtp_graph.max_m) - 1),
                            max(0, int(mtp_graph.max_seq) - cursor - 1),
                        )
                    drafts, probs = drafts[:depth], probs[:depth]
                    if draft_qs is not None:
                        draft_qs = draft_qs[:depth]
                    snapshot = None
                    if depth and not use_fast_batched:
                        try:
                            needed = self._snapshot_bytes(past)
                            contour = getattr(u, "stanok_contour", None)
                            while depth and (
                                needed * (depth + 1) > self.state_budget_bytes
                                or (contour is not None and not contour.can_admit_bytes(needed * (depth + 1)))
                            ):
                                depth -= 1
                                drafts, probs = drafts[:depth], probs[:depth]
                                if draft_qs is not None:
                                    draft_qs = draft_qs[:depth]
                            if not depth:
                                self.counters["state_budget_plain_steps"] += 1
                                depth, drafts, probs, draft_qs = 0, [], [], None
                            else:
                                snapshot = capture_cache_snapshot(past)
                                self.snapshot_peak_bytes = max(self.snapshot_peak_bytes, needed*(depth+1))
                        except (NotImplementedError, torch.cuda.OutOfMemoryError):
                            self.counters["unsupported_cache_plain_steps"] += 1
                            depth, drafts, probs, draft_qs = 0, [], [], None
                    inputs = [picked]+drafts
                    routes = getattr(eng, "route_exclusion", None) if mtp_graph is None else None
                    if routes is not None and depth:
                        routes.start_capture()
                    t_forward = time.perf_counter()
                    if mtp_graph is not None:
                        self.capturing = False
                        logits, hidden = mtp_graph.verify_step(inputs, cursor)
                        if draft_qs is not None and depth > 0:
                            emitted, accepted, hit_eos = verify_stochastic_speculative_rows(
                                logits,
                                drafts,
                                draft_qs,
                                gen_history=gen_history,
                                sampling_cfg=sampling,
                                eos=eos,
                                stop_on_eos=stop_on_eos,
                                rng=getattr(u, "_sampling_rng", None),
                                relations=getattr(u, "_turn_relations", None), evidence=evidence,
                            )
                            draft_qs = None
                        else:
                            emitted, accepted, hit_eos = [], 0, False
                            for j in range(len(inputs)):
                                row = logits[:, j, :]
                                token = u._sample_next_token(row[0], gen_history + emitted)
                                emitted.append(token)
                                if j < depth and token == drafts[j]:
                                    accepted += 1
                                    if stop_on_eos and token in eos:
                                        hit_eos = True
                                        break
                                    continue
                                hit_eos = stop_on_eos and token in eos
                                break
                        keep = accepted if hit_eos and accepted == len(emitted) else accepted+1
                        kept_hidden = hidden[:, :keep].detach()
                        if keep < len(inputs):
                            if self.mirror_spec is not None and depth:
                                rej_idx = min(accepted, len(inputs) - 1)
                                rej_lg = logits[:, rej_idx, :]
                                rej_h = hidden[:, keep:keep + 1, :] if keep < hidden.shape[1] else hidden[:, rej_idx:rej_idx + 1, :]
                                rej_y = logits[:, keep:keep + 1, :] if keep < logits.shape[1] else rej_lg.unsqueeze(1)
                                self.mirror_spec.record_verification(
                                    proposed=depth,
                                    accepted=accepted,
                                    position=cursor + accepted,
                                    drafts=drafts,
                                    verified_token=emitted[-1], evidence=evidence, terminal_match=hit_eos and accepted==len(emitted),
                                    reject_row_logits=rej_lg,
                                    reject_hidden=rej_h,
                                    reject_out=rej_y,
                                )
                                self.mirror_spec.q1_anchors_retained += 1
                            mtp_graph.rollback_to_accepted(keep - 1, len(inputs) - 1, cursor + keep)
                            self.counters["row_state_restores"] += 1
                            self.counters["rejected_tail_rows"] += len(inputs) - keep
                        else:
                            mtp_graph.commit_pos(cursor + keep)
                            if self.mirror_spec is not None and depth:
                                self.mirror_spec.record_verification(
                                    proposed=depth,
                                    accepted=accepted,
                                    position=cursor + accepted,
                                    drafts=drafts,
                                    verified_token=emitted[-1], evidence=evidence, terminal_match=hit_eos and accepted==len(emitted),
                                )
                        self.counters["cudagraph_verify_passes"] += 1
                    else:
                        # Tentative rows must not rewrite task maps or move a layer
                        # between devices before a rejection can restore its cache.
                        row_ctx = nullcontext() if (use_fast_batched and depth) else self.rowwise.execution(past, len(inputs))
                        if use_fast_batched and depth and fast_snap_mgr is not None:
                            fast_snap_mgr.begin_capture()
                        try:
                          with self._verification() if depth else nullcontext(), row_ctx:
                            self.rowwise.position = cursor
                            logits, past, hidden = self._run(inputs, past, cursor, all_logits=True, prefetch=remaining > 1)
                            if use_fast_batched and depth and fast_snap_mgr is not None:
                                fast_snap_mgr.end_capture()
                            route_trace = routes.finish_capture() if routes is not None and depth else None
                            if draft_qs is not None and depth > 0 and (anchor is None or anchor_observer_only):
                                emitted, accepted, hit_eos = verify_stochastic_speculative_rows(
                                    logits,
                                    drafts,
                                    draft_qs,
                                    gen_history=gen_history,
                                    sampling_cfg=sampling,
                                    eos=eos,
                                    stop_on_eos=stop_on_eos,
                                    rng=getattr(u, "_sampling_rng", None),
                                    relations=getattr(u, "_turn_relations", None), evidence=evidence,
                                )
                                draft_qs = None
                            else:
                                emitted, accepted, hit_eos = [], 0, False
                                for j in range(len(inputs)):
                                    row = logits[:, j, :]
                                    if anchor is not None and not anchor_observer_only:
                                        row = anchor.transform_logits(row, past, generated+len(emitted))
                                    token = u._sample_next_token(row[0], gen_history + emitted)
                                    emitted.append(token)
                                    if j < depth and token == drafts[j]:
                                        accepted += 1
                                        if stop_on_eos and token in eos:
                                            hit_eos = True
                                            break
                                        continue
                                    hit_eos = stop_on_eos and token in eos
                                    break
                            keep = accepted if hit_eos and accepted == len(emitted) else accepted+1
                            kept_hidden = hidden[:, :keep].detach() if hidden is not None else None
                            if keep < len(inputs):
                                if self.mirror_spec is not None and depth:
                                    rej_idx = min(accepted, len(inputs) - 1)
                                    rej_lg = logits[:, rej_idx, :]
                                    rej_h = hidden[:, keep:keep + 1, :] if (hidden is not None and keep < hidden.shape[1]) else (
                                        hidden[:, rej_idx:rej_idx + 1, :] if hidden is not None else None
                                    )
                                    rej_y = logits[:, keep:keep + 1, :] if keep < logits.shape[1] else rej_lg.unsqueeze(1)
                                    self.mirror_spec.record_verification(
                                        proposed=depth,
                                        accepted=accepted,
                                        position=cursor + accepted,
                                        drafts=drafts,
                                        verified_token=emitted[-1], evidence=evidence, terminal_match=hit_eos and accepted==len(emitted),
                                        reject_row_logits=rej_lg,
                                        reject_hidden=rej_h,
                                        reject_out=rej_y,
                                    )
                                    # Rejected forward already seeded fresh (x_last, y_last) anchors in Q1 trunk layers
                                    self.mirror_spec.q1_anchors_retained += 1
                                if use_fast_batched and depth and fast_snap_mgr is not None and fast_snap_mgr.rollback_to_accepted(past, keep - 1, len(inputs) - 1):
                                    self.counters["row_state_restores"] += 1
                                elif not self._crop_append_only(past, cursor+keep):
                                    if self.rowwise.restore(past, keep):
                                        self.counters["row_state_restores"] += 1
                                    else:
                                        restore_cache_snapshot(past, snapshot)
                                        with _auxiliary_forwards(u):
                                            _, past, kept_hidden = self._run(inputs[:keep], past, cursor)
                                        self.counters["replay_forwards"] += 1
                                        passes += 1
                                self.counters["rejected_tail_rows"] += len(inputs)-keep
                            elif self.mirror_spec is not None and depth:
                                self.mirror_spec.record_verification(
                                    proposed=depth,
                                    accepted=accepted,
                                    position=cursor + accepted,
                                    drafts=drafts,
                                    verified_token=emitted[-1], evidence=evidence, terminal_match=hit_eos and accepted==len(emitted),
                                )
                        finally:
                            if use_fast_batched and fast_snap_mgr is not None:
                                fast_snap_mgr.end_capture()
                        if routes is not None and depth:
                            routes.commit_capture(route_trace, keep)
                    if history is not None:
                        history.commit(keep)
                    if anchor_observer_only:
                        # Tentative rejected rows are not observations of the
                        # committed answer. The passive archive never changes p.
                        anchor.transform_logits(logits[:, :len(emitted), :], past, generated)
                    gate.record_forward(len(inputs), time.perf_counter()-t_forward)
                    if depth:
                        judged = accepted if hit_eos and accepted == len(emitted) else min(depth, accepted+1)
                        gate.record_result(gate_src, judged, accepted, probs)
                        if net is not None and not hit_eos and draft_req == depth:
                            elapsed_ms = (time.perf_counter()-t_draft)*1000
                            if width and source == gate.SRC_MTP:
                                net.close_planes(full_head, width, depth, elapsed_ms, len(emitted))
                            net.verified(profile if source == gate.SRC_MTP else source,
                                         depth, accepted, judged, elapsed_ms, evidence, probs)
                        self.counters["verified_batches"] += 1
                        self.counters["drafts_proposed"] += depth
                        self.counters["drafts_accepted"] += accepted
                        src_q1 = getattr(gate, "SRC_Q1", 2)
                        if source == gate.SRC_MTP:
                            self.counters["native_batches"] += 1
                        elif source == src_q1:
                            self.counters["q1_batches"] += 1
                        else:
                            self.counters["lookup_batches"] += 1
                    if native_ready:
                        # The next token for the final committed hidden state is
                        # either the mismatch/bonus or the terminal accepted EOS.
                        next_tokens = inputs[1:keep]+[emitted[-1]]
                        self.native.commit(kept_hidden, next_tokens, update_shortlist=compaction_store is None)
                        native_rows += keep
                    if anchor is not None:
                        anchor.on_step_committed(past, len(emitted))
                    cursor += keep
                    passes += 1
                    generated += len(emitted)
                    all_ids.extend(emitted)
                    gen_history.extend(emitted)
                    picked = emitted[-1]
                    if pause is not None:
                        pause.commit(past, cursor)
                    yield {"kind": "tokens", "new_ids": emitted}
                finally:
                    decode_kv_reads = kv_reads.finish()
                    graph_session.close()
                u._sync_compute()
                decode_s = time.perf_counter()-started
                metrics = gate.summary()
                metrics.update({key: self.counters[key]-before[key] for key in self.counters})
                if getattr(u, "graph_attention", "sdpa") == "tiled":
                    metrics["cudagraph_windows"] = list(graph_session.events)
                q1_used = (self.counters.get("q1_batches", 0) - before.get("q1_batches", 0)) > 0
                src_name = "native_mtp" if native_ready else ("q1_skeleton" if (self.mode == "q1" or q1_used) else "prompt_lookup")
                metrics.update(source=src_name, native_head_rows=native_rows)
                if self.mirror_spec is not None:
                    metrics["mirror_spec"] = self.mirror_spec.stats()
                yield {"kind": "final_state", "all_ids": all_ids, "past": past, "last_fed_h": None,
                       "consumed_tokens": cursor, "prefill_ms": prefill_ms, "decode_s": decode_s,
                       "decode_tokens": generated-1, "backbone_passes": passes, "spec_gate": metrics,
                       "decode_kv_reads": decode_kv_reads,
                       "kv_offloaded": bool(getattr(past, "is_quintessentia_offloaded", False)),
                       "kv_gpu_layers": int(getattr(past, "gpu_kv_layer_count", 0)),
                       "kv_offloaded_layers": int(getattr(past, "offloaded_kv_layer_count", 0)),
                       "kv_promoted_layers": int(getattr(past, "promoted_layers_count", 0))}
        finally:
            eng._step_cancel_check = None
            self.capturing, self.hidden = False, None
            routes = getattr(eng, "route_exclusion", None)
            if routes is not None:
                routes.cancel_capture()

    def stats(self):
        src_name = "native_mtp" if self.native else ("q1_skeleton" if (self.mode == "q1" or self.counters.get("q1_batches", 0) > 0) else "prompt_lookup")
        out = dict(self.counters, enabled=self.mode != "off", source=src_name,
                   mirror_mode=self.mirror_mode,
                   batching_supported=self.rowwise.supported,
                   native_head_bytes=self.native.weight_bytes if self.native else 0,
                   q1_draft_supported=bool(self.q1_drafter and self.q1_drafter.supported),
                   state_budget_bytes=self.state_budget_bytes, snapshot_peak_bytes=self.snapshot_peak_bytes,
                   native_head_error=self.native_error)
        out['cudagraph_windows'] = list(getattr(self,'graph_window_events',()))
        if self.mirror_spec is not None:
            out["mirror_spec"] = self.mirror_spec.stats()
        return out

    def reset(self):
        if self.native is not None:
            self.native.reset()
        if self.mirror_spec is not None:
            self.mirror_spec.reset()

    def close(self):
        if getattr(self, "rowwise", None) is not None:
            self.rowwise.close()
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        if self.native is not None:
            self.native.close()
            self.native = None
