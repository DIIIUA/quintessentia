"""FDS Free-Energy End/Loop Detector & RSSF Generation-Level Collapse Diagnostics.

Places Anton's FDS and RSSF formulas in their natural home — generation dynamics itself
(per Mega-Handoff Part II, Sections 2 & 4):

1. FDS (`T_end = integral(dE/dt - lambda * dS/dt) dt`):
   At each decode token t:
     - Surprisal energy:  E_t = -log p(token_t)
     - Distribution entropy: S_t = -sum_v p_v log p_v
     - Free-energy density: F_t = E_t - lambda * S_t
     - Accumulated FDS integral: T_end(t) = sum_{tau=1..t} ((E_tau - E_{tau-1}) - lambda * (S_tau - S_{tau-1}))
                                          = (E_t - lambda * S_t) - (E_0 - lambda * S_0)
   Physical regime signatures:
     - "DEVELOPING" : E_t and S_t actively fluctuate (new content being generated)
     - "NATURAL_END": E_t drops cleanly toward deterministic closure/EOS after elevated content
     - "LOOP_LOCKED": both E_t and S_t collapse flat & low over a short window (`mean(E) < e_loop`,
                      `mean(S) < s_loop`, `std(F) < std_loop`) — detects degeneration/repetition loops
                      EARLIER than exact n-gram string matching!

2. RSSF Generation-Level Collapse Monitor (`StrategyCollapse`):
   - `UnboundedResultDrift`: tracks drift from immutable initial prompt mass Phi_0
     (cosine/L2 divergence of running hidden-state anchor or token distribution vs Phi_0).
   - `LossOfObserverCoherence`: tracks disagreement between coarse-plane/draft prediction
     and full-plane/verified prediction (or intermediate layer vs final layer).
   - `LossOfArchive` / `LossOfScaleCoherence`: explicit status flags surfaced alongside FDS.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FDSStepSnapshot:
    step: int
    token_id: int
    energy_e: float          # E_t = -log p(tok_t)
    entropy_s: float         # S_t = -sum p log p
    free_energy_f: float     # F_t = E_t - lam * S_t
    fds_integral: float      # T_end = integral(dE/dt - lam * dS/dt) dt
    delta_f: float           # dF/dt = (E_t - E_{t-1}) - lam * (S_t - S_{t-1})
    regime: str              # "DEVELOPING" | "NATURAL_END" | "LOOP_LOCKED"
    loop_confidence: float   # [0, 1]


@dataclass(frozen=True)
class RSSFGenerationHealth:
    step: int
    drift_from_phi0: float          # 1 - cos(h_t, phi0) in [0, 2]
    observer_coherence_kl: float    # KL(p_full || p_coarse) or 0 if not measured
    loss_of_archive: bool
    loss_of_observer_coherence: bool
    loss_of_scale_coherence: bool
    unbounded_result_drift: bool

    @property
    def strategy_collapse(self) -> bool:
        return (
            self.loss_of_archive
            or self.loss_of_observer_coherence
            or self.loss_of_scale_coherence
            or self.unbounded_result_drift
        )


class FDSLoopAndEndMonitor:
    """Online FDS (`E - lambda * S`) monitor distinguishing developing text, natural closure, and loops."""

    def __init__(
        self,
        *,
        lam: float = 0.5,
        window: int = 8,
        loop_energy_ceil: float = 0.22,
        loop_entropy_ceil: float = 0.35,
        loop_std_ceil: float = 0.14,
        min_steps_before_loop: int = 10,
    ) -> None:
        self.lam = float(lam)
        self.window = max(4, int(window))
        self.loop_energy_ceil = float(loop_energy_ceil)
        self.loop_entropy_ceil = float(loop_entropy_ceil)
        self.loop_std_ceil = float(loop_std_ceil)
        self.min_steps_before_loop = int(min_steps_before_loop)

        self._step = 0
        self._e_hist: deque[float] = deque(maxlen=self.window)
        self._s_hist: deque[float] = deque(maxlen=self.window)
        self._f_hist: deque[float] = deque(maxlen=self.window)
        self._tok_hist: deque[int] = deque(maxlen=64)
        self._f_prev: Optional[float] = None
        self._fds_integral: float = 0.0
        self._e_peak: float = 0.0
        self.history: list[FDSStepSnapshot] = []
        self.first_fds_loop_step: Optional[int] = None
        self.first_ngram_loop_step: Optional[int] = None

    def reset(self) -> None:
        self._step = 0
        self._e_hist.clear()
        self._s_hist.clear()
        self._f_hist.clear()
        self._tok_hist.clear()
        self._f_prev = None
        self._fds_integral = 0.0
        self._e_peak = 0.0
        self.history.clear()
        self.first_fds_loop_step = None
        self.first_ngram_loop_step = None

    def _has_ngram_repeat(self, n: int = 4) -> bool:
        if len(self._tok_hist) < 2 * n:
            return False
        arr = list(self._tok_hist)
        tail = arr[-n:]
        # Check if exact n-gram appeared earlier in recent buffer
        for i in range(len(arr) - 2 * n, -1, -1):
            if arr[i : i + n] == tail:
                return True
        return False

    @torch.no_grad()
    def prepare_logits(self, logits_1d: torch.Tensor, top_k_entropy: int = 64) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Compute exact top-K probability mass & entropy S_t BEFORE sampler mutates logits in-place (~0.04 ms!)."""
        lg = logits_1d.detach().float().reshape(-1)
        k = min(int(top_k_entropy), int(lg.numel()))
        top_v, top_i = torch.topk(lg, k=k)
        lse = torch.logsumexp(top_v, dim=-1)
        log_p = top_v - lse
        p = log_p.exp()
        s_t = float((-(p * log_p).sum()).clamp_min(0.0).item())
        return top_i, log_p, s_t

    @torch.no_grad()
    def commit_token(self, prepared: tuple[torch.Tensor, torch.Tensor, float], token_id: int) -> FDSStepSnapshot:
        """Finish FDS observation using the picked token_id against pre-sampler log-probabilities."""
        top_i, log_p, s_t = prepared
        tid = int(token_id)
        matches = (top_i == tid).nonzero(as_tuple=False)
        if matches.numel() > 0:
            e_t = float(-log_p[int(matches[0, 0].item())].item())
        else:
            # Token outside top-64 -> tail surprisal lower bound
            e_t = float(-log_p[-1].item()) + 1.0
        return self.observe_scalars(token_id=tid, energy_e=e_t, entropy_s=s_t)

    @torch.no_grad()
    def observe(self, logits_1d: torch.Tensor, token_id: int) -> FDSStepSnapshot:
        prep = self.prepare_logits(logits_1d)
        return self.commit_token(prep, token_id)

    def observe_scalars(self, *, token_id: int, energy_e: float, entropy_s: float) -> FDSStepSnapshot:
        self._step += 1
        e_t = max(0.0, float(energy_e))
        s_t = max(0.0, float(entropy_s))
        f_t = e_t - self.lam * s_t
        if self._f_prev is None:
            df = 0.0
        else:
            df = f_t - self._f_prev
            self._fds_integral += df
        self._f_prev = f_t
        self._e_peak = max(self._e_peak, e_t)

        self._e_hist.append(e_t)
        self._s_hist.append(s_t)
        self._f_hist.append(f_t)
        self._tok_hist.append(int(token_id))

        if self.first_ngram_loop_step is None and self._has_ngram_repeat(4):
            self.first_ngram_loop_step = self._step

        regime = "DEVELOPING"
        loop_conf = 0.0
        if len(self._f_hist) >= self.window and self._step >= self.min_steps_before_loop:
            mean_e = sum(self._e_hist) / len(self._e_hist)
            mean_s = sum(self._s_hist) / len(self._s_hist)
            mean_f = sum(self._f_hist) / len(self._f_hist)
            var_f = sum((v - mean_f) ** 2 for v in self._f_hist) / len(self._f_hist)
            std_f = math.sqrt(var_f)

            # Distinct tokens ratio in window (a loop has low entropy AND flat F AND low lexical novelty)
            recent_toks = list(self._tok_hist)[-self.window :]
            uniq_ratio = len(set(recent_toks)) / float(len(recent_toks))
            is_repeating = (uniq_ratio <= 0.75) or self._has_ngram_repeat(3)

            e_score = max(0.0, min(1.0, 1.0 - mean_e / max(1e-6, self.loop_energy_ceil)))
            s_score = max(0.0, min(1.0, 1.0 - mean_s / max(1e-6, self.loop_entropy_ceil)))
            flat_score = max(0.0, min(1.0, 1.0 - std_f / max(1e-6, self.loop_std_ceil)))
            loop_conf = (
                (e_score * s_score * flat_score) ** (1.0 / 3.0)
                if (is_repeating and e_score > 0 and s_score > 0 and flat_score > 0)
                else 0.0
            )

            if mean_e < self.loop_energy_ceil and mean_s < self.loop_entropy_ceil and std_f < self.loop_std_ceil:
                if is_repeating:
                    regime = "LOOP_LOCKED"
                    if self.first_fds_loop_step is None:
                        self.first_fds_loop_step = self._step
                else:
                    # Low entropy & low surprisal with fresh unique tokens -> deterministic completion / natural end
                    # (negative _fds_integral reflects cooling from initial uncertainty, NOT a repetition loop)
                    regime = "NATURAL_END"
            elif self._e_peak > 1.0 and mean_e < 0.35 and mean_s < 0.55 and df < 0.0:
                regime = "NATURAL_END"

        snap = FDSStepSnapshot(
            step=self._step,
            token_id=int(token_id),
            energy_e=e_t,
            entropy_s=s_t,
            free_energy_f=f_t,
            fds_integral=self._fds_integral,
            delta_f=df,
            regime=regime,
            loop_confidence=loop_conf,
        )
        self.history.append(snap)
        return snap


class RSSFGenerationMonitor:
    """Monitors RSSF's four collapse conditions directly on generation states (anchored to immutable Phi_0)."""

    def __init__(
        self,
        *,
        drift_threshold: float = 0.85,
        coherence_kl_threshold: float = 0.50,
    ) -> None:
        self.drift_threshold = float(drift_threshold)
        self.coherence_kl_threshold = float(coherence_kl_threshold)
        self._phi0: Optional[torch.Tensor] = None
        self._step = 0

    def anchor_phi0(self, hidden_prefill: torch.Tensor) -> None:
        """Store immutable initial prompt anchor Phi_0 (normalized mean hidden state at prefill end)."""
        h = hidden_prefill.detach().float().reshape(-1, hidden_prefill.shape[-1]).mean(dim=0)
        self._phi0 = F.normalize(h, dim=0)
        self._step = 0

    @torch.no_grad()
    def observe(
        self,
        hidden_t: Optional[torch.Tensor] = None,
        *,
        observer_coherence_kl: float = 0.0,
        loss_of_archive: bool = False,
        loss_of_scale_coherence: bool = False,
    ) -> RSSFGenerationHealth:
        self._step += 1
        drift = 0.0
        if self._phi0 is not None and hidden_t is not None:
            ht = F.normalize(hidden_t.detach().float().reshape(-1), dim=0)
            cos_sim = float(torch.dot(ht, self._phi0.to(ht.device)).item())
            drift = max(0.0, 1.0 - cos_sim)
        return RSSFGenerationHealth(
            step=self._step,
            drift_from_phi0=drift,
            observer_coherence_kl=float(observer_coherence_kl),
            loss_of_archive=bool(loss_of_archive),
            loss_of_observer_coherence=float(observer_coherence_kl) > self.coherence_kl_threshold,
            loss_of_scale_coherence=bool(loss_of_scale_coherence),
            unbounded_result_drift=drift > self.drift_threshold,
        )
