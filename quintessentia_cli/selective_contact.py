"""Request-local checks on a still open prediction.

A check can request one reading at the actual subject or return a missing
condition. It never supplies a target ID, a logit bias or a fixed verdict.
Only a prediction produced by the model on the fork may be returned.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import re

import torch


def fork_prefix(past, room=None):
    """Share only append-by-replacement KV. Isolate all mutable state.

    DynamicLayer.update uses cat, while linear state may be updated in place.
    Offloaded, preallocated, static and sliding caches have other alias rules.
    An unsupported layout declines the probe, never replays a prompt.
    """
    from transformers import cache_utils as cu

    if type(past) is not cu.DynamicCache or getattr(past, "offloading", False):
        return None
    linear = getattr(cu, "LinearAttentionLayer", None)
    if not past.layers or any(type(x) not in (cu.DynamicLayer, linear) for x in past.layers):
        return None
    memo = {}
    def cost(x):
        if isinstance(x, torch.Tensor):
            return 0 if id(x) in memo else x.nbytes
        if isinstance(x, dict):
            return sum(cost(t) for t in x.values())
        if isinstance(x, (tuple, list)):
            return sum(cost(t) for t in x)
        return 0
    for layer in past.layers:
        if type(layer) is cu.DynamicLayer:
            for t in (layer.keys, layer.values):
                if not isinstance(t, torch.Tensor):
                    return None
                memo[id(t)] = t
    if room is not None:
        # A later append must materialize the concatenated KV once.
        tensors = {id(t): t for layer in past.layers if type(layer) is cu.DynamicLayer
                   for t in (layer.keys, layer.values)}
        required = sum(cost(vars(x)) for x in past.layers) + sum(t.nbytes for t in tensors.values())
        if required > room:
            return None
    try:
        return copy.deepcopy(past, memo)
    except (TypeError, NotImplementedError, torch.OutOfMemoryError):
        return None


@dataclass(frozen=True)
class Property:
    """A finite attribute, its actual source, and directed reversible steps."""
    domain: tuple[str, str]
    source: str
    path: tuple[tuple[str, str, bool], ...]
    subject: str

    def compatible(self, proposed):
        # Read the required initial value backwards from the proposed outcome.
        # A local step with the same orientation can still change the subject.
        if proposed not in self.domain:
            return None
        required = proposed
        for _, _, reverse in reversed(self.path):
            if reverse:
                required = self.domain[1] if required == self.domain[0] else self.domain[0]
        return required == self.source


def property_question(text):
    """Deliberately closed grammar. No inference of unstated binary domains."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    if len(lines) < 4:
        return None
    header = re.fullmatch(r"Every ([a-z]+) is either ([a-z]+) or ([a-z]+)\.", lines[0])
    if not header or header[2] == header[3]:
        return None
    noun, a, b = header.groups()
    query = re.fullmatch(r"What ([a-z]+) is " + noun + r" ([A-Za-z0-9]+)\? "
                         r"(?:Reply with just the \1\.|Work it out silently\. Answer in one word\.)", lines[-1])
    if not query:
        return None
    key, target = query.groups()
    declarations = {}
    for row in lines[1:-1]:
        atom = re.fullmatch(noun.capitalize()+r" ([A-Za-z0-9]+) is ("+a+"|"+b+r")\.", row)
        link = re.fullmatch(noun.capitalize()+r" ([A-Za-z0-9]+) shows the "
                            r"(same "+key+" as|opposite "+key+" to) "+noun+r" ([A-Za-z0-9]+)\.", row)
        if not (atom or link) or (atom or link)[1] in declarations:
            return None
        if atom:
            declarations[atom[1]] = atom[2]
        else:
            declarations[link[1]] = (link[3], link[2].startswith("opposite "))
    # No dangling origins or inconsistent cycles elsewhere in the same
    # declared system. Check the whole graph once, including isolated limbs.
    resolved = set()
    for name in declarations:
        node, visiting = name, set()
        while node not in resolved:
            if node not in declarations or node in visiting:
                return None
            visiting.add(node)
            if isinstance(declarations[node], str):
                break
            node = declarations[node][0]
        resolved.update(visiting)
    node, seen, path = target, set(), []
    while node in declarations and node not in seen:
        seen.add(node)
        edge = declarations[node]
        if isinstance(edge, str):
            if not path:
                return None
            return Property((a,b), edge, tuple(reversed(path)), f"{noun.capitalize()} {target} is")
        previous, reverse = edge
        path.append((previous, node, reverse))
        node = previous
    return None


@dataclass(frozen=True)
class Assignment:
    """A value can be real but come from the wrong speaker or position."""
    allowed: str
    other: frozenset[str]
    subject: str

    def compatible(self, proposed):
        if proposed == self.allowed:
            return True
        return False if proposed in self.other else None


def assignment_question(messages):
    from .source_relation import resolve, pieces, _ASK, _FIELD, _EN, _RU
    from .conditional_read import presentation
    if len(messages)<3 or presentation(messages) != "plain":
        return None
    relation = resolve(messages)
    if relation.state != "resolved" or not relation.excluded:
        return None
    # Extra conditions, untracked prose, or echoes with uncertain authority
    # leave the native step. Only the query and key are returned, no values.
    prompt = messages[-1]["content"]
    clauses = [text for _,text in pieces(prompt,len(messages)-1)]
    if (len(clauses)<2 or not _ASK.fullmatch(clauses[-1])
            or any(not (_EN.fullmatch(s) or _RU.fullmatch(s)) for s in clauses[:-1])):
        return None
    if any(not all(_FIELD.fullmatch(x.strip()) for x in re.split(r"[;\n]",m["content"]))
           for m in messages[1:-1]):
        return None
    values = {}
    for addr in relation.records:
        item = _FIELD.fullmatch(messages[addr.row]["content"][addr.start:addr.stop])
        if item is None:
            return None
        value = item[2].strip()
        if not value.isalpha() or value.casefold()!=value:
            return None
        values[addr] = value
    chosen = values[relation.admissible[0]]
    key = _ASK.fullmatch(clauses[-1])[1]
    return Assignment(chosen, frozenset(values.values())-{chosen}, prompt+"\n"+key+"=")


def _word(tokenizer, token):
    if token in getattr(tokenizer, "all_special_ids", ()):
        return ""
    try:
        return tokenizer.decode([token], skip_special_tokens=False,
                                clean_up_tokenization_spaces=False).strip().casefold()
    except (ValueError, TypeError, AttributeError, UnicodeError):
        return ""


class Contact:
    """One prompt owner, one provisional proposal at a time, no cross-turn state."""
    def __init__(self, tokenizer, length, max_length):
        self.tokenizer, self.length, self.max_length = tokenizer, length, max_length
        self.kind = self.reason = "native"
        self.frozen = self.request = self.prop = None
        self.observer = self.room = None
        self.extra = 0
        self.check, self.header = [], []
        self.stats = dict(mode="develop", path="selective", sampler_override=False,
                          decision="native_or_verified_branch", modifies_logits=False,
                          history=dict(operator="selective_contact_v33"),
                          checks=0, conflicts=0, reads=0, positions=0, reused=0,
                          changes=0, prompt_replays=0, events=[])

    def stop(self, reason):
        self.reason, self.frozen = reason, None

    def plan(self, messages, labels):
        from .event_paths import encode
        if labels:
            from .question_probe import QuestionFrontier
            from .review_evidence import EvidenceSections, declared_task
            from .revisit_read import operands
            task = declared_task(messages, labels)
            if not task:
                return
            parts = operands(self.tokenizer, messages[-1]["content"], task,
                             self.max_length - self.length)
            if not parts:
                return
            self.question, self.links = parts
            self.extra = len(self.question) + sum(len(x) for _, x in self.links)
            self.frontier = QuestionFrontier(task)
            if self.frontier.order is None:
                return
            self.request = EvidenceSections(self.tokenizer, labels, task)
            self.kind = "order"
        elif messages and all(isinstance(m,dict) and isinstance(m.get("content"),str)
                              and set(m)=={"role","content"} for m in messages):
            if len(messages)==1 and messages[0]["role"]=="user":
                prop = property_question(messages[0]["content"])
            else:
                prop = assignment_question(messages)
            if prop is None:
                return
            if isinstance(prop,Assignment):
                values = prop.other | {prop.allowed}
                if any(len(encode(self.tokenizer,s,1))!=1 for s in values):
                    return
                if any(a!=b and a.startswith(b) for a in values for b in values):
                    return
            self.reference = encode(self.tokenizer, prop.subject, self.max_length-self.length)
            if not self.reference:
                return
            self.prop = prop
            self.kind = "source" if isinstance(prop,Assignment) else "subject"
            self.extra = len(self.reference)
        self.reason = "armed" if self.kind != "native" else "native"

    def report(self):
        return dict(self.stats, kind=self.kind, status=self.reason,
                    sampler_override=bool(self.stats["changes"]))

    def budget(self, total, per_layer, n_layers, recurrent, layer_sizes):
        size, _ = layer_sizes(total+self.extra, per_layer)
        if self.room < (size*n_layers + recurrent)*(2 if self.request is not None else 1):
            self.stop("insufficient_budget")

    def prepare(self, runtime, past, start):
        if self.reason != "armed":
            return
        inner = getattr(runtime.engine.model, "model", None)
        if past is not None or start or callable(getattr(inner, "_setup_cache", None)):
            self.stop("managed_cache")
        elif runtime.engine.device.type == "cuda" and self.room is None:
            self.stop("unknown_budget")

    def close(self):
        self.frozen = self.request = self.prop = self.observer = None
        self.check.clear()
        self.header.clear()

    def reflect(self, runtime, forward, start):
        """Attach only to actual eager passes, never private probes or graph warmups."""
        from src.develop_state import DevelopState
        model = runtime.engine.model
        dev = DevelopState(model)
        dev.enable_history(max(runtime.prefill_chunk_tokens,1),runtime.engine.device)
        history = dev.history
        history.observe_only = True
        history.observer = self.observer
        history.cursor = start
        self.observer.bind(history.layers, runtime.engine.device)

        def record(tokens, **kwargs):
            # No persistent hooks, also on cancel. Keep just the ordered
            # measurement state between committed primary forwards.
            try:
                dev.install()
                result = forward(tokens, **kwargs)
                history.commit(tokens.shape[-1])
                return result
            finally:
                for handle in dev.handles:
                    handle.remove()
                dev.handles.clear()
                dev._clear()
        return record

    def _copy(self, runtime, past):
        device = runtime.engine.device
        room = None
        if device.type == "cuda":
            room = self.room
            if room is None or room < 0:
                return None
            # The placement planner already protected the main cache, driver
            # and workspace. CUDA free alone omits reusable PyTorch blocks,
            # especially after MTP capture. Never expand the admitted budget.
            from .runtime_config import _query_physical_avail_vram
            available, _ = _query_physical_avail_vram(device, runtime.plan)
            if not available:
                return None
            room = min(room, available)
        try:
            return fork_prefix(past, room)
        except torch.OutOfMemoryError:
            return None

    def _read(self, runtime, branch, suffix, cause, native):
        """Only new positions, in native chunk widths. Never mutate the main cache."""
        try:
            return self._suffix(runtime, branch, suffix, cause, native)
        except torch.OutOfMemoryError:
            # A budget is an estimate. Never retry a rejected branch or
            # replay the prompt. Do not mask cancellation or kernel errors.
            if getattr(runtime.engine, "_failed", False):
                raise
            self.stop("private_oom")
            return native

    def _suffix(self, runtime, branch, suffix, cause, native):
        from .thought_buffer import _auxiliary_forwards
        cap = min(runtime.prefill_chunk_tokens, runtime._kv_chunk_cap)
        if (not suffix or cap < 1 or self.length+len(suffix)>self.max_length
                or branch is None or branch.get_seq_length() != self.length):
            self.stop("unavailable")
            return native
        self.stats["reads"] += 1
        self.stats["reused"] += self.length
        event = dict(cause=cause, positions=len(suffix), different=False, accepted=False)
        self.stats["events"].append(event)
        with _auxiliary_forwards(runtime):
            for start in range(0, len(suffix), cap):
                end = min(start+cap, len(suffix))
                y, branch = runtime.engine._forward_step(
                    torch.tensor([suffix[start:end]], dtype=torch.long), past_key_values=branch,
                    cache_position=torch.arange(self.length+start, self.length+end),
                    prefill=True, prefill_end=end == len(suffix), prefetch_next=False)
                self.stats["positions"] += end-start
                if branch is None or branch.get_seq_length() != self.length+end:
                    self.stop("lost_boundary")
                    return native
        # Plain greedy only. Preserve the entire new prediction, no scoring
        # against a key, no search through the runner-up IDs.
        choice = int(y[0].argmax().item())
        event["different"] = choice != native
        return choice

    def begin(self, runtime, past, native):
        if self.reason != "armed":
            return native
        if self.prop is None:
            self.frozen = self._copy(runtime, past)
            if self.frozen is None:
                self.stop("unsupported_cache_or_budget")
            return native
        self.stats["checks"] += 1
        if self.prop.compatible(_word(self.tokenizer,native)) is not False:
            self.stop("no_proven_conflict")
            return native
        self.stats["conflicts"] += 1
        other = self._read(runtime, self._copy(runtime,past), self.reference, self.kind, native)
        if self.reason == "armed":
            self.stop("reviewed")
        if self.prop.compatible(_word(self.tokenizer,other)) is not True:
            return native
        self.stats["events"][-1]["accepted"] = True
        self.stats["changes"] += int(other != native)
        return other

    def step(self, runtime, previous, native):
        from .revisit_read import cited_clauses
        if self.frozen is None:
            return native
        req = self.request
        if req.line == 1:
            self.check.append(previous)
        elif req.line == 2:
            self.header.append(previous)
        if not req.advance(previous):
            self.stop(req.reason or "closed")
            return native
        if req.deciding:
            # Reopen only if the next word still repeats a refuted claim.
            self.stats["checks"] += 1
            verdict = {"yes":True, "да":True, "no":False, "нет":False}
            if not req.assessment.reopen or verdict.get(_word(self.tokenizer,native)) is not req.proposal:
                self.stop("resolved_or_unknown")
                return native
            condition = cited_clauses(self.links,req.assessment)
            if condition is None:
                self.stop("unknown_origin")
                return native
            suffix = tuple(self.check)+condition+self.question+tuple(self.header)
            cause = req.assessment.state
        elif req.line == 1 and req.in_body:
            self.stats["checks"] += 1
            state = self.frontier.forecast(req, native)
            if state is None:
                return native
            condition = self._conditions(state)
            if not condition:
                return native
            suffix = condition+tuple(self.check)
            cause = state.state
        else:
            return native
        self.stats["conflicts"] += 1
        branch = self.frozen if req.deciding else self._copy(runtime,self.frozen)
        other = self._read(runtime,branch,suffix,cause,native)
        if self.reason != "armed":
            return native
        if req.deciding:
            self.stop("reviewed")
            if verdict.get(_word(self.tokenizer,other)) is None:
                return native
        else:
            try:
                proposed = self.tokenizer.decode(req.ids+[other],skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False)
            except (TypeError, ValueError, AttributeError, UnicodeError):
                return native
            if (not proposed.startswith(req.text) or not proposed[len(req.text):].strip()
                    or self.frontier.read(proposed[len(req.labels[1]):]).state != "open"
                    or self.frontier.forecast(req, other) is not None):
                return native
        self.stats["events"][-1]["accepted"] = True
        self.stats["changes"] += int(native != other)
        return other

    def _conditions(self, issue):
        """Through the question, link the prerequisites of both participants.

        Read back from the still open outcome. Discard already-consumed
        participants, then present each necessary source once, in its own
        original order. No inferred order is written into the prompt.
        """
        from .review_evidence import Assessment
        from .revisit_read import cited_clauses
        req = self.request
        q = req.task.query
        bound = set(p.strip() for p in req.text[len(req.labels[1]):].split(",")[:-1])
        targets = {q.subject, q.other} - bound - {None}
        links = {}
        for fact in self.frontier.facts:
            if fact.before in bound or fact.after in bound:
                continue
            links.setdefault(fact.after, []).append((fact.before, fact.origin))
            if q.position == "last":
                links.setdefault(fact.before, []).append((fact.after, fact.origin))
        todo = list(targets)
        used = set()
        while todo:
            for other, origin in links.get(todo.pop(), ()):
                used.add(origin)
                if other not in targets:
                    targets.add(other)
                    todo.append(other)
        evidence = Assessment(issue.state, issue.exclusions+(tuple(used),))
        clauses = cited_clauses(self.links, evidence)
        if clauses is None:
            return ()
        return clauses + (self.question if issue.state == "lost_probe" else ())
