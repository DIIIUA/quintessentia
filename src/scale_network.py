"""Per-turn exchange of held-out comparisons. No weights, ids or logits cross domains."""
from __future__ import annotations

from collections import Counter, deque
from itertools import zip_longest
import math
from src.mirror_contacts import directed_contact, RoleFrame, centered_mirror_step
from src.scale_decision import compare_scales


class ScaleNetwork:
    """A peer offers a forecasting method, never a value in another unit.

    Every candidate is sealed before the next measurement. The next sample
    compares all of them, including a declined proposal. Evidence is balanced
    per signal rather than per tick so a fast stream cannot outvote all peers.
    """
    def __init__(self, mode):
        self.mode = mode
        self.nodes = {}
        self.gains = Counter()
        self.counts = Counter()
        # Each signal has one contribution per ordered pair, regardless
        # of sample frequency. No model-side history enters this network.
        self.transfer_totals = Counter()
        self.actuators = Counter()
        self.links = Counter()
        self.last = {}
        self.costs = {}
        self.survival = {}
        self.defer = Counter()
        self.backends = Counter()
        self.last_verification = {}
        self.last_depth = {}
        self.service_per_token = None
        self.positions = {}
        self.contact_counts = Counter()
        self.last_seam = {}
        self.profiles = Counter()
        self.plane_cost = {}
        self.skipped = Counter()
        self._path_start = self._anchor_rows = 0
        self._first_group = True

    def begin_paths(self, tracker, anchor):
        """Snapshot counters, not tensors. A cached prefix is not new evidence."""
        self._path_start = getattr(tracker, "updates", 0)
        self._anchor_rows = getattr(getattr(anchor, "telemetry", None), "total_rows_scored", 0)

    def committed_paths(self, tracker, anchor):
        """M6 compares consecutive checkpoints on one support in fresh prefill.

        M8 observes the last verified row of a group. Never force lazy refresh
        from a speculative forward, never send a token or logit to a peer.
        """
        if self.mode == "off":
            return
        if self._first_group:
            self._first_group = False
            if (getattr(tracker, "mirror_mode", False)
                    and tracker.updates > self._path_start):
                evidence = tracker.probability_path_evidence or {}
                lp = evidence.get("checkpoint_log_probs")
                if lp is not None and lp.ndim == 2 and len(lp) > 1 and lp.shape[1]:
                    changes = lp.detach().float().exp().diff(dim=0).abs().sum(-1) / 2
                    for change in changes.tolist():
                        if math.isfinite(change):
                            self.observe("prefill_path_tv", change)
                        else:
                            self.reset("prefill_path_tv")
        if not getattr(anchor, "observer_only", False):
            return
        rows = getattr(getattr(anchor, "telemetry", None), "total_rows_scored", 0)
        if rows <= self._anchor_rows:
            return
        self._anchor_rows = rows
        fresh = (getattr(anchor, "mirror_probability_evidence", None) or {}).get("fresh_probability")
        if fresh is not None and fresh.numel():
            change = float(fresh.detach().float().norm())
            if math.isfinite(change):
                self.observe("anchor_residual_norm", change)
                return
        self.reset("anchor_residual_norm")

    def draft_planes(self, full, depth, *, fixed_draw_order=False):
        """Only the speculative head may vary. Never change the verifier.

        Try the available prefixes from full to shallow, then compare time
        per emitted token at equal requested depth. Revisit stale alternatives.
        """
        if self.mode != "active" or fixed_draw_order or not depth:
            return full
        widths = range(full,0,-1)
        for k in widths:
            if (k,depth) not in self.plane_cost:
                return k
        stale = [k for k in widths if self.skipped[k,depth] >= self.profiles[k,depth]]
        if stale:
            return max(stale,key=lambda k:self.skipped[k,depth]-self.profiles[k,depth])
        return min(widths,key=lambda k:self.plane_cost[k,depth])

    def close_planes(self, full, width, depth, ms, tokens):
        if self.mode == "off" or not tokens or not ms > 0:
            return
        cost = ms/tokens
        predicted = self.observe(f"draft_ms_per_token/{width}/{depth}", cost)
        self.profiles[width,depth] += 1
        self.plane_cost[width,depth] = predicted if predicted > 0 else cost
        for k in range(full,0,-1):
            self.skipped[k,depth] = 0 if k==width else self.skipped[k,depth]+1

    def _transition(self, key, mass, verdict):
        """Compare one source and draft slot across successive verifications.

        Coordinates are (accept, reject), with no cross-slot or token ids.
        A persistence forecast for both right roles is frozen at each close.
        Its previous *forecast* becomes the expectation for the left roles.
        """
        mass = min(1., max(0., mass))
        behavior = (mass, 1.-mass)
        outcome = (float(verdict), float(not verdict))
        old = self.positions.get(key)
        self.positions[key] = (behavior, outcome, old[:2] if old else (None,None))
        if old is None:
            return {}
        b, o, (eb, eo) = old
        center = self.survival[key]
        step = centered_mirror_step((center,1.-center), RoleFrame((o,b,behavior,outcome)),
                                    expected=RoleFrame((eo,eb,b,o)))
        matrix = step.role_contacts.matrix
        self.contact_counts["complete" if eb is not None else "partial"] += 1
        # Keep the component orthogonal to the previous behavior direction.
        # Test its continuation against the next verified outcome.
        seam = matrix[2][2]
        back = step.horizontal()["outcome"]["reverse"][0]
        self.last_seam = dict(state=step.state, alpha=seam.alpha,
                              residual=seam.residual, outcome_reverse=back.alpha,
                              outcome_error=outcome[0]-center)
        return {"seam": min(1., max(0., mass + seam.residual[0]))}

    def verified(self, source, depth, accepted, judged, elapsed_ms, rows, confidences=()):
        """Only a visited prefix is evidence. Cost includes unused draft work."""
        if self.mode == "off" or not depth:
            return
        for i in range(judged):
            facts = rows[i] if rows else None
            candidate = None
            if facts:
                self.backends[facts["backend"]] += 1
                self.last_verification = dict(facts, slot=i, source=source)
                # p and q are already known at verification. Only a *later*
                # test of this slot may credit their overlap as predictive.
                candidate = {"overlap": facts["overlap"], "conditional": facts["accept_prob"]}
                candidate.update(self._transition((source,i), facts["overlap"], i < accepted))
            elif i < len(confidences) and confidences[i] is not None:
                # Greedy has no acceptance lottery. Confidence in the draft
                # is only a candidate forecast of the next argmax agreement.
                q = confidences[i]
                candidate = {"greedy_confidence": q}
                candidate.update(self._transition((source,i), q, i < accepted))
                self.backends["greedy"] += 1
            forecast = self.observe(f"accept/{source}/{i}", int(i < accepted), candidates=candidate)
            self.survival[source,i] = min(1., max(0., forecast))
        if elapsed_ms > 0:
            self.costs[source,depth] = self.observe(f"cost_ms/{source}/{depth}", elapsed_ms)
            self.defer[source,depth] = 0

    def draft_limit(self, source, ceiling, *, fixed_draw_order=False):
        """Price a longer proposal against observed work per delivered token."""
        if self.mode == "off" or ceiling < 2 or not self.service_per_token:
            return ceiling
        survival = 1.
        best = 1
        best_score = None
        gain = 0.
        for k in range(1, ceiling+1):
            cost = self.costs.get((source,k))
            prob = self.survival.get((source,k-1))
            if cost is None or cost <= 0 or prob is None:
                return ceiling
            survival *= prob
            gain += survival
            score = gain * self.service_per_token - cost
            if best_score is None or score >= best_score:
                best, best_score = k, score
        self.last_depth = dict(source=source, ceiling=ceiling, best=best,
                               service_ms_per_token=self.service_per_token)
        if best < ceiling:
            # Revisit a declined depth after as many opportunities as there
            # were observations. A bad first measurement cannot freeze it.
            if self.defer[source,ceiling] >= len(self.nodes[f"cost_ms/{source}/{ceiling}"].history):
                self.actuators["depth_reprobe"] += 1
                return ceiling
            self.defer[source,ceiling] += 1
        if fixed_draw_order:
            self.actuators["depth_held_for_seed"] += int(best < ceiling)
            return ceiling
        return self.limit("draft_depth", ceiling, best)

    def reset(self, name):
        node = self.nodes.pop(name, None)
        if node:
            node.detach_transfers(self)
            for rule, gain in node.gain.items():
                self.gains[rule] -= gain
                self.counts[rule] -= 1

    def observe(self, name, value, **kwargs):
        if self.mode == "off":
            return value
        node = self.nodes.get(name)
        if node is None:
            node = self.nodes[name] = Signal()
        return node.observe(self, name, float(value), **kwargs)

    def limit(self, name, ceiling, proposed):
        # No forecast is allowed to raise a physical ceiling.
        bounded = min(ceiling, proposed)
        if bounded < ceiling:
            self.actuators[name + "_proposed"] += 1
            if self.mode == "active":
                self.actuators[name + "_applied"] += 1
                return bounded
        return ceiling

    def stats(self):
        return dict(mode=self.mode, signals={k: v.stats() for k, v in self.nodes.items()},
                    actuators=dict(self.actuators), transfers=dict(self.links),
                    last_transfer=dict(self.last), verification_backends=dict(self.backends),
                    last_verification=self.last_verification, last_depth=self.last_depth,
                    role_frames=dict(self.contact_counts), last_seam=self.last_seam,
                    draft_planes={f"{k}/{n}":count for (k,n),count in self.profiles.items()})


class Signal:
    def __init__(self):
        self.history = deque(maxlen=32)
        self.loss = deque(maxlen=32)
        self.gain = {}
        self.pending = {}
        self.choice = self.local = "last"
        self.peer = None
        self.trials = deque(maxlen=32)
        self.assessments = deque(maxlen=self.trials.maxlen)
        self.contribution = {}
        self.sealed = None
        self.review_changes = 0
        self.changed_at = Counter()
        self.observed_at = Counter()
        self.last_change = None
        self.contact = None
        self.samples = self.comparisons = self.revisions = 0
        self.error = None

    def detach_transfers(self, net):
        for key, score in self.contribution.items():
            net.transfer_totals[key] -= score
            if not net.transfer_totals[key]:
                del net.transfer_totals[key]
        self.contribution.clear()

    def _score_transfer(self, net, observed):
        # Re-evaluate the readings sealed when this proposal was issued.
        # Another signal may already have changed since then.
        pair, history, peers, fallback = self.sealed
        _, evidence, _ = compare_scales(observed, history, peers, fallback=fallback)
        while len(evidence) > 1 and not evidence[-1]:
            evidence.pop()
        self.observed_at.update(i+1 for i, v in enumerate(evidence) if v)
        self.trials.append((*pair, observed))
        self.assessments.append((pair, evidence))
        self.detach_transfers(net)
        grouped = {}
        for key, row in self.assessments:
            grouped.setdefault(key, []).append(row)
        for key, rows in grouped.items():
            for i, column in enumerate(zip_longest(*rows, fillvalue=0.)):
                # Each source reports the direction of its measured
                # preference once. Local scores retain the error magnitude.
                total = math.fsum(column)
                if total:
                    self.contribution[key, i] = 1 if total > 0 else -1
        net.transfer_totals.update(self.contribution)

    def _choose_transfer(self, net, best):
        pair = self.local, best
        rows = [row for key, row in self.assessments if key == pair]
        # A new distinction can grow one level beyond a reading already
        # available outside. Do not pad the empirical history with fake votes.
        keys = net.transfer_totals.keys() | self.contribution.keys()
        available = max((i+1 for key, i in keys if key == pair and
                         net.transfer_totals[key, i] != self.contribution.get((key, i), 0)), default=0)
        totals = [math.fsum(column) for column in zip_longest(*rows, fillvalue=0.)]
        history = tuple(totals + [0.] * max(0, available+1-len(totals)))
        peers = tuple(net.transfer_totals[pair, i] - self.contribution.get((pair, i), 0)
                      for i in range(len(history)))
        fallback = not rows and best not in self.gain and best != "last"
        self.sealed = pair, history, peers, fallback
        decision, _, pairs = compare_scales(0., history, peers, fallback=fallback)
        self.review_changes += int(decision != pairs[min(1, len(pairs)-1)][2])
        previous = pairs[0][0]
        for i, (_, _, action) in enumerate(pairs):
            if action != previous:
                self.changed_at[i+1] += 1
            previous = action
        return decision

    def observe(self, net, name, value, *, candidates=None):
        if not math.isfinite(value):
            raise ValueError("non-finite observation")
        old = self.pending
        if old:
            error = {r: abs(value - p) for r,p in old.items()}
            self.error = value - old[self.choice]
            # Compare candidates with persistence on exactly the same target.
            row = {}
            for r, e in error.items():
                if r == "last" or old[r] == old["last"]:
                    continue
                row[r] = (error["last"] - e) / (error["last"] + e)
            self.loss.append(row)
            if self.peer is not None:
                a, b = error[self.local], error[self.peer]
                if a+b:
                    self._score_transfer(net, (a-b)/(a+b))
                    self.comparisons += 1
                    net.links[name + "_judged"] += 1
            for r in sorted(self.gain.keys() | row.keys()):
                terms = [x[r] for x in self.loss if r in x]
                if r in self.gain:
                    net.gains[r] -= self.gain.pop(r)
                    net.counts[r] -= 1
                if terms:
                    self.gain[r] = math.fsum(terms)/len(terms)
                    net.gains[r] += self.gain[r]
                    net.counts[r] += 1

        prev = self.history
        options = {"last": value}
        if prev:
            options["continue_change"] = value + (value-prev[-1])
        if len(prev) >= 2:
            # Two ticks of ONE signal make a direction identifiable even
            # when every individual scalar projection has zero residual.
            c = directed_contact((prev[-2], prev[-1]), (prev[-1], value))
            self.contact = (c.alpha, c.residual, c.cosine, c.norm_ratio)
            options["transport"] = c.alpha * value + c.residual[1]
        prev.append(value)
        options["archive"] = math.fsum(prev)/len(prev)
        if candidates:
            options.update(candidates)
        self.pending = {r:p for r,p in options.items() if math.isfinite(p)}
        self.local = max(self.pending, key=lambda r: self.gain.get(r, 0.))
        self.peer = None
        self.sealed = None
        # The donor may prefer persistence itself. Its reference score is
        # zero, so it can win against a negative measured improvement.
        external = {"last": 0.}
        donors = {}
        for r in self.pending:
            n = net.counts[r] - int(r in self.gain)
            if n > 0:
                external[r] = (net.gains[r] - self.gain.get(r, 0.))/n
                donors[r] = n
        pick = self.local
        best = max(external,key=external.get)
        if (self.local in external and external[best] > external[self.local]
                and self.pending[best] != self.pending[self.local]):
            # Even an initially opposed transfer must be testable. Keep its
            # forecast for a paired comparison without enacting it blindly.
            self.peer = best
            net.links[name + "_offered"] += 1
            if self._choose_transfer(net, best):
                pick = best
                net.links[name + "_used"] += 1
                net.last = dict(target=name, rule=best, local=self.local,
                                contributors=donors.get(best,donors.get(self.local)),
                                trials=sum(a==self.local and b==best for a,b,_ in self.trials))
            else:
                net.links[name + "_vetoed"] += 1
        if pick != self.choice:
            self.last_change = dict(previous=self.choice, current=pick, transferred=pick != self.local)
        self.revisions += int(pick != self.choice)
        self.choice = pick
        self.samples += 1
        return self.pending[pick]

    def stats(self):
        return dict(samples=self.samples, local=self.local, chosen=self.choice,
                    peer=self.peer, paired=self.comparisons, revisions=self.revisions,
                    review_changed_choices=self.review_changes,
                    hierarchy=dict(evidence=dict(self.observed_at), changes=dict(self.changed_at)),
                    error=self.error, contact=self.contact, forecast=self.pending.get(self.choice))
