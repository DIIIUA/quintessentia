"""Causal feedback for the execution environment. Never supplies tokens, weights or router decisions.

For each scale: record a forecast before demand, score it only on a later
observation, revise the rule, then constrain the action by physical limits.
No disk, background threads, device synchronizations or retained model tensors.
"""
from __future__ import annotations

import math
import time
from array import array
from collections import Counter, deque
from hashlib import blake2b
from typing import Mapping

from src.observation_field import ObservationField
from src.mirror_contacts import RoleFrame, centered_mirror_step, directed_contact
from src.scale_network import ScaleNetwork

MODES = ("off", "shadow", "active")


class RuleHistory:
    """Compare candidate rules against the same facts, including the rules not chosen.

    Bounded paired losses, in the units of this scale only. A new rule must
    outperform the incumbent on shared observations, not on its training example.
    """

    def __init__(self, initial: str):
        self.choice = initial
        self.changes = 0
        self.losses = deque(maxlen=32)
        self.last_change = None

    def score(self, losses: Mapping[str, float]) -> None:
        if not losses:
            return
        self.losses.append(dict(losses))
        old = self.choice
        if old not in losses:
            old = next(iter(losses))
        gains = {}
        for key in losses:
            paired = [row[old] - row[key] for row in self.losses if key in row and old in row]
            gains[key] = math.fsum(paired) / len(paired)
        best = max(gains, key=gains.get)
        self.choice = best if gains[best] > 0 else old
        if self.choice != old:
            self.changes += 1
            self.last_change = dict(previous=old, current=self.choice, mean_advantage=gains[best],
                                    paired_samples=sum(old in r and best in r for r in self.losses))


class ProcessForecast:
    """Forecast a measured signal and learn which continuation fits its trajectory."""

    def __init__(self, name: str, network=None):
        self.name = name
        self.network = network
        if network is not None:
            network.reset(name)
        self.rules = RuleHistory("last")
        self.history = deque(maxlen=32)
        self.field = ObservationField()
        self.pending = {}
        self.last_error = None
        self._innovation = None

    def observe(self, value: float, *, outcome: Mapping[str, float] | None = None) -> float:
        if not math.isfinite(value):
            raise ValueError("a measured finite value is required")
        old = self.pending
        if old:
            self.last_error = value - old[self.rules.choice]
            self.rules.score({rule: abs(value - x) for rule, x in old.items()})
        # The residual of persistence generates a candidate slope. Once born,
        # evaluate it on subsequent transitions (including a return to rest).
        if self.history and (value != self.history[-1] or self._innovation is not None):
            self._innovation = value - self.history[-1]
        self.history.append(value)
        self.pending = {"last": value, "archive": math.fsum(self.history) / len(self.history)}
        if self._innovation is not None:
            self.pending["continue_change"] = value + self._innovation
        prediction = self.pending[self.rules.choice]
        action = self.rules.choice
        if self.network is not None and self.network.mode != "off":
            prediction = self.network.observe(self.name, value)
            node = self.network.nodes[self.name]
            self.last_error, action = node.error, node.choice
        self.field.observe({self.name: value}, outcome or {}, Prediction={self.name: prediction},
                           action=action)
        return prediction

    def stats(self):
        node = self.network.nodes.get(self.name) if self.network else None
        return dict(steps=self.field.total_steps, rule=node.choice if node else self.rules.choice,
                    revisions=node.revisions if node else self.rules.changes,
                    last_change=node.last_change if node else self.rules.last_change,
                    next_candidates=dict(node.pending if node else self.pending),
                    error=self.last_error, state=self.field.latest.relation_state if self.field.latest else "UNKNOWN")


class PrefillFeedback:
    """Learn signed net drain per actually processed token, never raise a safety ceiling."""

    def __init__(self, mode: str, network=None):
        self.network = network
        self.mode = mode
        self.signal = ProcessForecast("net_bytes_per_token", self.network)
        self.previous = None
        self.last = {}
        self.proposals = self.applied = self.recoveries = 0
        self.sensor_gaps = 0
        self.residency_changes = 0

    def sensor_gap(self):
        self.sensor_gaps += 1
        self.previous = None
        self.signal = ProcessForecast("net_bytes_per_token", self.network)
        self.last = {}

    def advise(self, *, limit: int, remaining: int, available: int, reserve: int,
               sensor: str, stride: int = 1, resident_bytes: int | None = None) -> int:
        if self.mode == "off":
            return limit
        previous, self.previous = self.previous, (remaining, available, sensor, resident_bytes)
        if previous is None:
            return limit
        count = previous[0] - remaining
        # Lazy Q1 materialization is a change of baseline. These bytes remain
        # occupied, but loading them once cannot predict a per-token rate.
        changed = previous[3] != resident_bytes
        if count <= 0 or previous[2] != sensor or changed:
            self.residency_changes += int(changed)
            self.signal = ProcessForecast("net_bytes_per_token", self.network)
            self.last = {}
            return limit
        headroom = max(0, available - reserve)
        change = (previous[1] - available) / count
        forecast = self.signal.observe(change, outcome={"headroom_bytes": headroom})
        # Only extrapolate an observed ongoing drain. A release or stable
        # reading removes this optional limit immediately. The existing
        # physical / EC / KV caps remain authoritative even for that step.
        proposed = limit
        if change > 0 and forecast > 0 and headroom < forecast * min(remaining, limit * stride):
            proposed = min(limit, max(1, int(headroom / (forecast * stride))))
        applied = proposed if self.mode == "active" else limit
        self.proposals += int(proposed < limit)
        self.applied += int(applied < limit)
        self.recoveries += int(self.last.get("limited", False) and proposed == limit)
        self.last = dict(observed_tokens=count, measured_bytes_per_token=change,
                         projected_bytes_per_token=forecast, headroom_bytes=headroom,
                         ceiling=limit, proposed=proposed, actual_limit=applied,
                         limited=proposed < limit, sensor=sensor)
        return applied

    def stats(self):
        return dict(**self.signal.stats(), last=dict(self.last), proposed_limits=self.proposals,
                    residency_changes=self.residency_changes,
                    applied_limits=self.applied, releases=self.recoveries, sensor_gaps=self.sensor_gaps)


class Intervals:
    """Exact totals and bounded recent quantiles. Never interpolate within a burst."""

    def __init__(self):
        self.recent = deque(maxlen=1024)
        self.n = 0
        self.total = self.maximum = 0.0

    def add(self, ms):
        self.recent.append(ms)
        self.n += 1
        self.total += ms
        self.maximum = max(self.maximum, ms)

    def stats(self):
        ordered = sorted(self.recent)

        def q(p):
            return round(ordered[math.ceil(p * len(ordered)) - 1], 5) if ordered else None

        return dict(count=self.n, recent_count=len(ordered),
                    mean_ms=round(self.total / self.n, 5) if self.n else None,
                    max_ms=round(self.maximum, 5) if self.n else None,
                    p50_ms=q(.50), p95_ms=q(.95), p99_ms=q(.99))


class DeliveryClock:
    """Host-visible arrival groups or flushed SSE data. Exclude the first group's TTFT."""

    def __init__(self, *, forecast=True, network=None):
        self.network = network
        self.begin = time.perf_counter()
        self.last = None
        self.first_ms = None
        self.groups = self.tokens = self.multi = self.first_count = 0
        self.intervals = Intervals()
        self.service = Intervals()
        self.rate = ProcessForecast("service_ms_per_group", network) if forecast else None

    def arrive(self, tokens: int, *, now=None, service_ms=None):
        now = time.perf_counter() if now is None else now
        if self.last is None:
            self.first_count = tokens
            self.first_ms = (now - self.begin) * 1000
        else:
            self.intervals.add((now - self.last) * 1000)
            if service_ms is not None:
                self.service.add(service_ms)
                if self.rate is not None:
                    self.rate.observe(service_ms, outcome={"group_tokens": tokens})
                    if self.network is not None and tokens > 0:
                        ms = self.network.observe("service_ms_per_token", service_ms/tokens)
                        self.network.service_per_token = ms if ms > 0 else None
        self.last = now
        self.tokens += tokens
        self.groups += 1
        self.multi += int(tokens > 1)

    def measure(self, iterator):
        # Start the clock anew *after* the HTTP consumer asks for more.
        iterator = iter(iterator)
        while True:
            before = time.perf_counter()
            try:
                event = next(iterator)
            except StopIteration:
                return
            now = time.perf_counter()
            if event["kind"] == "tokens" and event["new_ids"]:
                self.arrive(len(event["new_ids"]), now=now, service_ms=(now - before) * 1000)
            yield event

    def stats(self):
        elapsed = self.intervals.total
        return dict(groups=self.groups, tokens=self.tokens, multi_token_groups=self.multi,
                    first_group_ms=self.first_ms, arrival=self.intervals.stats(),
                    service=self.service.stats(), service_forecast=self.rate.stats() if self.rate else None,
                    wall_decode_tok_s=(self.tokens-self.first_count)*1000/elapsed if elapsed else None,
                    per_token_intervals_observable=bool(self.groups > 1 and self.multi == 0))

class ForecastGrid:
    """One turn, many layers. Share comparative errors, never routes or expert IDs.

    A layer contributes its latest paired observations. A hint is eligible only
    before the target has a local comparison. Equal or missing evidence leaves
    the original map in charge. No extra predictions, requests, or wider lists.
    """

    def __init__(self):
        self.by_layer = {}
        self.gain = Counter()
        self.reports = 0
        self.hints = 0

    def observe(self, layer, choices, losses):
        baseline = choices["map"]
        local = self.by_layer.setdefault(layer, {})
        for rule, ids in choices.items():
            if len(ids) != len(baseline) or set(ids) == set(baseline):
                continue
            gain = losses["map"] - losses[rule]
            self.gain[rule] += gain - local.get(rule, 0)
            local[rule] = gain
            self.reports += 1

    def advise(self, layer, choices):
        if self.by_layer.get(layer) or len(choices) < 2:
            return "map"
        baseline = choices["map"]
        best, advantage = "map", 0
        for rule, ids in choices.items():
            if (self.gain[rule] > advantage and len(ids) == len(baseline)
                    and set(ids) != set(baseline)):
                best, advantage = rule, self.gain[rule]
        if best != "map":
            self.hints += 1
        return best

    def stats(self):
        return dict(paired_reports=self.reports, gain_vs_map=dict(self.gain),
                    contributing_layers=sum(bool(v) for v in self.by_layer.values()),
                    proposals_with_hint=self.hints)


class RouteTopology:
    """One turn of router observations. Only the order of speculative reads can change.

    Seal forecasts at the first planning query, before the next observation.
    Compare equal-width predictions of router mass. Cold misses, arrival time
    and the legal transfer width remain the separate RegionForecast's job.
    """

    def __init__(self, mode, network=None):
        self.network = network
        self.mode = mode
        self.grid = ForecastGrid()
        self.local = {}
        self.selector = RuleHistory("transfer")
        self.pending = {}
        self.previous = {}
        self.continuation = {}
        self.seams = {}
        self._contact_inputs = {}
        self.counts = Counter()

    def plan(self, layer, ranked, tail, width):
        if self.mode == "off" or not ranked or width <= 0:
            return ranked
        frozen = self.pending.get(layer)
        if frozen is not None:
            return frozen[0] if self.mode == "active" else ranked

        valid = set(ranked)
        width = min(width, len(ranked))
        choices = {"map": tuple(ranked[:width])}
        # The original map, its last row, measured demand, and a possible
        # continuation are distinct hypotheses. Never average their weights.
        for name, scores in (("tail", tail), ("last", self.previous.get(layer)),
                             ("continue", self.continuation.get(layer))):
            if scores:
                ids = sorted((e for e, w in scores.items() if w > 0 and e in valid),
                             key=lambda e: (-scores[e], e))
                if ids:
                    choices[name] = tuple(dict.fromkeys((*ids, *ranked)))[:width]
        local = self.local.setdefault(layer, RuleHistory("map")).choice
        if local not in choices:
            local = "map"
        hint = self.grid.advise(layer, choices)
        # A second comparison tests whether transferring the grid's advice
        # itself works. It cannot override contrary paired local evidence.
        sources = {"local": local, "transfer": hint if hint != "map" else local}
        rule = sources[self.selector.choice]
        front = choices[rule]
        moved = front != choices["map"]
        proposal = tuple(dict.fromkeys((*front, *ranked))) if moved else ranked
        self.pending[layer] = proposal, choices, sources, rule
        self.counts["plans"] += 1
        self.counts["different"] += int(moved)
        self.counts["applied_rankings"] += int(moved and self.mode == "active")
        return proposal if self.mode == "active" else ranked

    def observe(self, layer, actual, tail):
        plan = self.pending.pop(layer, None)
        if not actual or not any(actual.values()):
            self.counts["unknown"] += 1
            self.previous.pop(layer, None)
            self.continuation.pop(layer, None)
            self.seams.pop(layer, None)
            self._contact_inputs.pop(layer, None)
            return
        if plan is not None:
            _, choices, sources, rule = plan
            losses = {name: math.fsum(w for e, w in actual.items() if e not in ids)
                      for name, ids in choices.items()}
            self.grid.observe(layer, choices, losses)
            if self.network is not None:
                self.network.observe(f"route_miss/{layer}", losses[rule]/math.fsum(actual.values()))
            self.local[layer].score(losses)
            if choices[sources["local"]] != choices[sources["transfer"]]:
                self.selector.score({name: losses[key] for name, key in sources.items()})
                self.counts["transfer_comparisons"] += 1
            self.counts["compared"] += 1
            self.counts["missed_mass_map"] += losses["map"]
            self.counts["missed_mass_proposal"] += losses[rule]
        previous = self.previous.get(layer)
        if previous is None and tail:
            mass = math.fsum(tail.values())
            if mass:
                previous = {e: w / mass for e, w in tail.items()}
        self.previous[layer] = dict(actual)
        if not previous:
            self.counts["unanchored"] += 1
            return
        # These dictionaries are snapshots owned by this turn. The new
        # demand was scored above even if the exact same contact recurs.
        pair = previous, self.previous[layer]
        if self._contact_inputs.get(layer) == pair:
            self.counts["reused_contacts"] += 1
            return
        self._contact_inputs[layer] = pair
        support = tuple(dict.fromkeys((*previous, *actual)))
        contact = directed_contact([previous.get(e, 0.) for e in support],
                                   [actual.get(e, 0.) for e in support])
        self.seams[layer] = dict(alpha=contact.alpha, cosine=contact.cosine,
                                norm_ratio=contact.norm_ratio, residual_norm=contact.residual_norm)
        # Transport the measured change ONE step forward as a testable
        # ordering hypothesis. alpha * previous + r only recovers the present.
        # Signed scores are priorities, never probabilities or routing weights.
        self.continuation[layer] = {e: contact.alpha * actual.get(e, 0.) + r
                                    for e, r in zip(support, contact.residual)}
        self.counts["contacts"] += 1

    def stats(self):
        return dict(totals=dict(self.counts), grid=self.grid.stats(),
                    selector=self.selector.choice, revisions=self.selector.changes,
                    sealed=len(self.pending), last_contacts=dict(self.seams),
                    rules={li: h.choice for li, h in self.local.items()})


class DeliveryContacts:
    """Time-local 4 x 4 frame, in the expert coordinates of ONE layer.

    Center = actual submission. Behavior = available raw expert payloads.
    Outcome = payloads used. Delivery aims at the submission, consumption is
    predicted only by persistence of an observed demand. No synthetic identity
    on the first frame and no inference of readiness from availability.
    """

    def __init__(self):
        self.history = None
        self.last = None
        self.next_priority = ()
        self.unused = frozenset()
        self.states = Counter()
        self._inputs = None
        self.reused = 0

    def close(self, submitted, expected_use, available, used, failed):
        if failed or not submitted or available is None:
            self.history = None
            self._inputs = self.last = None
            self.next_priority, self.unused = (), frozenset()
            self.states["SPLIT" if failed else "UNKNOWN"] += 1
            return
        previous = self.history or (None, None, None, None)
        facts = (previous[0], previous[1], frozenset(available), frozenset(used))
        goals = (previous[2], previous[3], frozenset(submitted), expected_use)
        self.history = (facts[3], facts[2], goals[3], goals[2])
        # Include ordered IDs, both sides of the seam, and every expectation.
        # Same cardinality or the same direction alone cannot justify reuse.
        signature = tuple(submitted), facts, goals
        if signature == self._inputs:
            self.states[self.last.state] += 1
            self.reused += 1
            return
        self._inputs = signature
        self.next_priority, self.unused = (), frozenset()
        support = sorted(set().union(*(s for s in (*facts, *goals) if s is not None)))

        def vector(ids):
            return None if ids is None else tuple(float(e in ids) for e in support)

        frame = centered_mirror_step(
            vector(submitted), RoleFrame(tuple(map(vector, facts))),
            expected=RoleFrame(tuple(map(vector, goals))))
        self.last = frame
        self.states[frame.state] += 1
        seam = frame.role_contacts.matrix[3][3]
        if frame.state == "TENSION" and seam is not None:
            # Only an observed new use can become a candidate. The original
            # controller compares it at equal capacity on a later demand.
            new_use = {e for e, r in zip(support, seam.residual)
                       if r > 0 and e in used and e not in expected_use}
            self.next_priority = tuple(e for e in submitted if e in new_use)
        if frame.state == "TENSION":
            # Reverse reading of the outcome into the original submission.
            # Only physically available but unconsumed IDs count as waste.
            back = frame.horizontal()["outcome"]["reverse"][0]
            self.unused = frozenset(e for e, r in zip(support, back.residual)
                                    if r > 0 and e in facts[2] and e not in used)

    def stats(self):
        step = self.last
        return dict(states=dict(self.states), reused=self.reused, next_priorities=len(self.next_priority),
                    defer_candidates=len(self.unused),
                    contacts=sum(c is not None for row in step.role_contacts.matrix for c in row)
                    if step else 0,
                    readings=sum(c is not None for c in step.readings) if step else 0)


class RegionForecast:
    """One layer's raw-byte requests. Never called to select an expert for math."""

    def __init__(self, mode: str, *, grid=None, layer=None, network=None):
        self.network = network
        self.mode = mode
        self.grid, self.layer = grid, layer
        self.rules = RuleHistory("map")
        self.last_demand = ()
        self.uncovered = ()
        self.contact = DeliveryContacts()
        self.expected_use = None
        self.pending = None
        self.field = ObservationField()
        self.totals = Counter()
        self.width = None
        self.early = False
        self.probe_only = False
        self.last = {}

    def propose(self, ranked, capacity):
        if not ranked or capacity <= 0:
            return (), {}
        width = min(capacity, self.width if self.width is not None else capacity)
        valid = set(ranked)
        candidates = {"map": tuple(ranked[:width])}
        for key, extra in (("repeat_demand", self.last_demand), ("repair_uncovered", self.uncovered),
                           ("new_use", self.contact.next_priority)):
            if extra:
                candidates[key] = tuple(dict.fromkeys(e for e in (*extra, *ranked) if e in valid))[:width]
        if self.contact.unused:
            # Keep every ID eligible. Test a stable partition at the same
            # width before it is ever allowed to change a physical request.
            candidates["defer_unused"] = tuple(sorted(ranked, key=self.contact.unused.__contains__)[:width])
        rule = self.rules.choice
        if self.grid is not None and rule == "map" and self.mode == "active":
            rule = self.grid.advise(self.layer, candidates)
        chosen = candidates.get(rule, candidates["map"])
        ids = chosen if self.mode == "active" else tuple(ranked[:capacity])
        return ids, candidates

    def issued(self, ids, candidates, when, *, early):
        self.expected_use = (frozenset(ids).intersection(self.last_demand)
                             if self.field.total_steps else None)
        self.pending = (tuple(ids), dict(candidates), when, early)
        self.totals["submitted"] += len(ids)

    def probe(self, candidates, when):
        # Re-evaluate after an entirely wasted read. Keep the hypotheses
        # live and compare against the router without using a DMA slot.
        self.issued((), candidates, when, early=False)
        self.totals["probes"] += 1

    def feedback(self, demand, delivered, *, ready, demand_time, wait_ms, failed=False,
                 submitted_bytes=None, host_ready_time=None, available=None):
        if self.pending is None:
            return
        ids, choices, start, early = self.pending
        self.pending = None
        wanted, arrived = set(demand), set(delivered)
        hit = wanted.intersection(ids)
        used = hit & arrived
        self.contact.close(ids, self.expected_use, available, used, failed)
        on_time = len(used) if ready is True else 0
        pending = len(used) if ready is False else 0
        unknown = len(used) if ready is None else 0
        self.totals.update(demanded=len(wanted), matched=len(hit), delivered=len(used),
                           on_time=on_time, not_ready=pending, readiness_unknown=unknown,
                           unused=len(set(ids)-wanted), wait_ms=wait_ms, failures=int(failed))
        if submitted_bytes is not None:
            self.totals["submitted_bytes"] += submitted_bytes
        # Only demand is observed for ALL alternative lists. Their latency
        # is unknown and must never be booked as saved time.
        losses = {k: len(wanted.difference(v)) for k, v in choices.items()}
        if self.grid is not None:
            self.grid.observe(self.layer, choices, losses)
        self.rules.score(losses)
        self.last_demand = tuple(dict.fromkeys(demand))
        # Use the baseline's residual so the new rule can be assessed again
        # on the next step, including when it overtook the baseline.
        self.uncovered = tuple(e for e in self.last_demand if e not in choices["map"])
        if not ids:
            useful = bool(wanted.intersection(choices.get(self.rules.choice, choices["map"])))
            self.probe_only = not useful
            self.totals["probe_recoveries"] += int(useful)
        elif not failed:
            self.probe_only = not used
            self.width = max(1, len(used) + int(bool(wanted - used)))
            if self.network is not None:
                # Predict actual cold demand, including misses outside our list.
                cold = self.network.observe(f"cold_demand/{self.layer}", len(wanted))
                self.width = self.network.limit("raw_width", self.width, max(1, math.ceil(cold)))
            if pending:
                self.early = True
            elif not used:
                self.early = False
        else:
            self.early, self.width, self.probe_only = False, 1, True
        self.last = dict(issued=list(ids), demanded=list(self.last_demand), matched=len(hit),
                         consumed=len(used), on_time=on_time, not_ready=pending, late_unknown=unknown,
                         demand_after_issue_ms=(demand_time-start)*1000, host_wait_ms=wait_ms,
                         host_result_ms=(host_ready_time-start)*1000 if host_ready_time is not None else None,
                         early=early, failed=failed, comparison_misses=losses)
        # Closure at demand. Choices above were sealed before this observation.
        self.field.observe({"cold_count": len(wanted), "issued_count": len(ids)},
                           {"used":len(used), "on_time":on_time, "host_wait_ms":wait_ms},
                           action="early" if early else "boundary")

    def stats(self):
        return dict(steps=self.field.total_steps, next_rule=self.rules.choice,
                    delivery_contacts=self.contact.stats(),
                    revisions=self.rules.changes, last_change=self.rules.last_change,
                    next_early=self.early, next_width=self.width, next_probe=self.probe_only,
                    totals=dict(self.totals),
                    last=dict(self.last))


class HostQueueFeedback:
    """Adapt lead time within the existing disk queue. Invoked under the loader's lock.

    One tick means the next layer actually asked for work, not elapsed wall time.
    A completed read observed a full tick early can be deferred next time. A
    read still running at consumption needs more lead. Neither implies that
    the router used its bytes or that the corresponding GPU work was timely.
    """

    def __init__(self, mode):
        self.mode = mode
        self.tick = 0
        self.lead = {}
        self.pending = {}
        self.totals = Counter()

    def advance(self, futures, available):
        self.tick += 1
        for key, (distance, ready_tick) in list(self.pending.items()):
            future = futures.get(key)
            if key not in available and future is None:
                self.retire(key)
            elif ready_tick is None and (key in available or future.done()):
                self.pending[key] = (distance, self.tick)

    def allows(self, layer, distance):
        return self.mode != "active" or distance <= self.lead.get(layer, distance)

    def issued(self, key, distance):
        self.pending[key] = (distance, None)
        self.totals["submitted"] += 1

    def retire(self, key):
        if self.pending.pop(key, None) is not None:
            self.totals["expired"] += 1

    def at_demand(self, key):
        issued = self.pending.pop(key, None)
        if issued is None:
            return None
        distance, ready_tick = issued
        return (key[0], distance, ready_tick is not None and ready_tick < self.tick)

    def settle(self, ticket, ready, success):
        if ticket is None:
            return
        if not success:
            self.totals["failed"] += 1
            return
        layer, distance, spare_tick = ticket
        self.totals["ready" if ready else "late"] += 1
        if not ready:
            proposed = min(3, distance + 1)
        elif spare_tick:
            proposed = max(1, distance - 1)
        else:
            return
        before = self.lead.get(layer, 3)
        if proposed != before:
            self.lead[layer] = proposed
            self.totals["earlier" if proposed > before else "later"] += 1

    def stats(self):
        return dict(ticks=self.tick, outstanding=len(self.pending), totals=dict(self.totals),
                    proposed_lead=dict(self.lead), control=self.mode == "active")


class PromptEvidence:
    """Copy only scalar router observations, bound to a confirmed, complete KV prefix."""

    def __init__(self):
        self.body = {}
        self.tail = {}
        self.reused = 0

    @staticmethod
    def _digest(ids):
        return blake2b(array("q", ids), digest_size=16).digest()

    def snapshot(self, ids):
        if not self.body or not ids:
            return None
        return (len(ids), self._digest(ids),
                tuple((i, tuple(b.items()), tuple(self.tail[i].items())) for i, b in self.body.items()))

    def restore(self, snapshot, ids, cached_len):
        if snapshot is None:
            return
        size, digest, maps = snapshot
        if cached_len < size or self._digest(ids[:size]) != digest:
            return
        self.reused = size
        for layer, body, tail in maps:
            self.body[layer], self.tail[layer] = dict(body), dict(tail)

    def append(self, layer, body, tail):
        total = self.body.setdefault(layer, {})
        for e, value in body.items():
            total[e] = total.get(e, 0.) + value
        self.tail[layer] = dict(tail)
        return total


class ExecutionFeedback:
    """Short-lived owner of independent scale-local archives. No model data."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(f"execution_feedback must be one of {MODES}")
        self.mode = mode
        self.network = ScaleNetwork(mode)
        self.prefill = PrefillFeedback(mode, self.network)
        self.host = HostQueueFeedback(mode)
        self.decode = DeliveryClock(forecast=mode != "off", network=self.network)
        self.prompt = PromptEvidence()
        self.prefilling = True
        self.prefill_final = True
        self.routes = RouteTopology(mode, self.network)
        self.grid = ForecastGrid()
        self.layers = {}
        self.stream = ProcessForecast("host_wait_ms", self.network)
        self.stream_window = None
        self.stream_changes = 0

    def finish_prefill(self):
        # The first visible group may be delayed by verification or buffering.
        self.prefilling = False

    def region(self, layer):
        if layer not in self.layers:
            self.layers[layer] = RegionForecast(self.mode, grid=self.grid, layer=layer, network=self.network)
        return self.layers[layer]

    def streamed(self, *, io_ms, compute_ms, wait_ms, was_ready):
        if self.mode == "off" or io_ms <= 0 or compute_ms <= 0:
            return
        predicted = self.stream.observe(wait_ms, outcome={"host_service_ms": io_ms,
                                                          "host_forward_ms": compute_ms})
        # How many consumer intervals must be available before the next
        # delivery? The physical dispatcher and free slabs still set the cap.
        if not was_ready:
            self.stream_window = max(1, math.ceil((compute_ms + max(0., predicted)) / compute_ms))
        elif self.stream_window is not None:
            self.stream_window = max(1, math.ceil(io_ms / compute_ms))

    def constrain_window(self, limit):
        if self.mode != "active" or self.stream_window is None:
            return limit
        width = min(limit, self.stream_window)
        self.stream_changes += int(width != limit)
        return width

    def stats(self):
        return dict(mode=self.mode, prefill=self.prefill.stats(), decode=self.decode.stats(),
                    host_queue=self.host.stats(), forecast_grid=self.grid.stats(),
                    route_topology=self.routes.stats(), scale_network=self.network.stats(),
                    prompt_map_layers=len(self.prompt.body), prior_prompt_tokens=self.prompt.reused,
                    streamed_layers=dict(**self.stream.stats(), proposed_window=self.stream_window,
                                         adjusted_windows=self.stream_changes),
                    raw_regions={i: r.stats() for i,r in self.layers.items() if r.totals})
