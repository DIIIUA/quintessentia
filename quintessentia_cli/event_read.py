"""Read a declared order at its own event and return to the full question.

The text adapter requires a complete roster and fully parsed declarations.
It never supplies an answer, a candidate token or a modified user instruction.
"""
from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass

from .conditional_read import ConditionalRead
from .event_relation import Fact, Query, evaluate
from .source_relation import Address

_NAME = r"[\w-]+"
_ROSTER = re.compile(
    r"(?:Participants|Участники)\s*:\s*(.+)|"
    r"(В одном забеге|В каждом из двух забегов) участвовали только (.+)", re.I)
_RACES = {"первом":"1", "втором":"2"}
_SCOPE = re.compile(r"(?:In (?:round |group )?|В (?:группе |раунде )?|Во )("+_NAME+r")(?: забеге)?(?:,)? (.+)", re.I)
_EDGE = re.compile(r"("+_NAME+r") (before|after|(?:finished |came )?(?:before|after)|"
                   r"раньше|позже|опередил[аи]?) ("+_NAME+r")", re.I)
_FORMAT = re.compile(r"(?:Answer in one word|Ответь одним словом|Дай только ответ одним словом)"
                     r"(?:: (.+))?", re.I)


@dataclass(frozen=True)
class Task:
    people: tuple
    facts: tuple
    query: Query
    spans: tuple


def _question(s):
    m = re.fullmatch(r"Who (?:must be|is definitely|is) (first|last) in (?:round |group )?("+_NAME+r")", s, re.I)
    if m:
        return Query(m[2], m[1].lower())
    m = re.fullmatch(r"Кто (?:точно )?занял (первое|последнее) место в (?:(?:группе|раунде) )?("+_NAME+r")(?: забеге)?", s, re.I)
    if m:
        return Query(m[2], "first" if m[1].lower()=="первое" else "last")
    m = re.fullmatch(r"(Must|Can) ("+_NAME+r") be (first|last|before "+_NAME+r") in (?:round |group )?("+_NAME+r")", s, re.I)
    if m:
        parts = m[3].split()
        return Query(m[4], parts[0].lower(), m[2], parts[1] if len(parts)>1 else None, m[1].lower())
    m = re.fullmatch(r"(Обязательно ли|Может ли) ("+_NAME+r") (?:быть )?(первым|последним|первый|последний) в (?:(?:группе|раунде) )?("+_NAME+r")(?: забеге)?", s, re.I)
    if m:
        return Query(m[4], "first" if m[3].lower().startswith("перв") else "last", m[2],
                     modality="must" if m[1].lower().startswith("обяз") else "can")
    return None


def _participant(form, people, accusative):
    if not accusative:
        return form if form in people else None
    # A spelling shared by two possible participants is not a unique address.
    matches = []
    for p in people:
        stem = p[:-1] if p[-1] in "аяйь" else p
        ending = {"а":"у", "я":"ю", "й":"я", "ь":"я"}.get(p[-1], "а")
        if form in (p, stem+ending):
            matches.append(p)
    return matches[0] if len(matches)==1 else None


def parse(text, *, bare_question=False):
    """Single user turn, disjoint labelled orders, distinct places, one short answer."""
    if (len(text)>8192 or text.count("?")!=1 or re.search(r"[;!«»<>\x60]", text)):
        return None
    before, suffix = text.split("?")
    fmt = _FORMAT.fullmatch(suffix.strip().removesuffix("."))
    parts = list(re.finditer(r"[^.]+", before))
    if ((bool(suffix.strip()) if bare_question else not fmt)
            or len(parts)<4 or len(parts)>131 or ".." in before or
            before.rstrip().endswith(".")):
        return None
    head = _ROSTER.fullmatch(parts[0][0].strip())
    question = _question(parts[-1][0].strip())
    if not head or not question or parts[1][0].strip().casefold() not in ("no ties", "места разные"):
        return None
    people = tuple(re.split(r"\s*,\s*|\s+(?:и|and)\s+", head[1] or head[3]))
    if (not 2 <= len(people) <= 32 or len({p.casefold() for p in people})!=len(people)
            or not all(re.fullmatch(_NAME, p) for p in people)
            or any(p is not None and p not in people for p in (question.subject, question.other))
            or (question.other and question.other==question.subject)):
        return None
    if fmt and fmt[1]:
        choices = re.split(r"\s*,\s*|\s+(?:или|or)\s+",fmt[1])
        if question.subject is not None or tuple(choices[:-1]) != people or choices[-1].lower() not in ("unknown","неизвестно"):
            return None
    races = bool(head[2])
    single = races and head[2].lower()=="в одном забеге"
    # A group and a round with the same printed label are not one event.
    # Reject mixed namespaces and ambiguous spellings before comparing IDs.
    def space(line):
        m = re.search(r"(?:^| )(?:in|в|во) (round|group|раунде|группе) ", line, re.I)
        return m[1].casefold() if m else ""
    domain = space(parts[-1][0])
    if races and domain:
        return None
    def event(label):
        return _RACES.get(label.casefold()) if races else label
    target = event(question.event)
    if not target or (single and target!="1"):
        return None
    q = Query(target,question.position,question.subject,question.other,question.modality)
    facts, spans = [], []
    for part in parts[2:-1]:
        line = part[0].strip()
        statement = re.sub(r"^(?:Again|Повторяю),\s+","",line,flags=re.I)
        label = "1" if single else None
        edge = _EDGE.fullmatch(statement) if single else None
        if edge is None:
            hit = _SCOPE.fullmatch(statement)
            if not hit or space(statement)!=domain:
                return None
            label = event(hit[1])
            edge = _EDGE.fullmatch(hit[2])
        if not label or not edge or (single and label!="1"):
            return None
        verb = edge[2].lower()
        a = _participant(edge[1],people,False)
        b = _participant(edge[3],people,verb.startswith("опередил"))
        if not a or not b:
            return None
        if verb.endswith(("after","позже")):
            a,b = b,a
        start = part.start()+len(part[0])-len(part[0].lstrip())
        spans.append(Address(0,start,start+len(line)))
        facts.append(Fact(len(facts),label,a,b))
    events = {f.event for f in facts}
    if target not in events or len({e.casefold() for e in events})!=len(events):
        return None
    return Task(people,tuple(facts),q,tuple(spans))


class Word:
    """Stop at the boundary of the requested first word, whatever the model chose."""
    def __init__(self, tokenizer, stop):
        self.tokenizer, self.stop = tokenizer, stop
        self.ids = []

    def advance(self, token):
        self.ids.append(token)
        if len(self.ids)>self.stop:
            return False
        try:
            word = self.tokenizer.decode(self.ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        except (TypeError,ValueError,UnicodeError,AttributeError):
            return False
        return isinstance(word,str) and re.fullmatch(r"[\w-]*\ufffd?",word.lstrip(" ")) is not None

    def stats(self):
        return dict(committed_inputs=len(self.ids),boundary="one_word")


class EventRead(ConditionalRead):
    def boundary(self, primary):
        return self.request.stop if primary.scope is None else None


def private_chunks(total, cap, split=None):
    """Keep all real positions in order, with an optional causal boundary."""
    if cap < 1 or total < 1 or (split is not None and not 0 < split < total):
        raise ValueError("Invalid private prefill span")
    start = 0
    for end in ((total,) if split is None else (split, total)):
        while start < end:
            stop = min(start+cap, end)
            yield start, stop
            start = stop


class PathRead(EventRead):
    """Only the private cache sees the order witnesses, after sealing the user span."""

    def __init__(self, request, ranges, ids, count):
        super().__init__(request, ranges)
        self.path_ids = ids
        self.extra_tokens = len(ids)
        self.paths = count
        self.chunk = 0
        self.path_used = False
        self.contact = None
        self.contact_calls = self.contact_skips = 0
        self.contact_blocks = 0
        self.contact_used = False
        self.endpoint = None
        self.endpoint_count = 0
        self.adjacent = False
        self.review_pairs = None
        self.common_review = False
        self.observation_scope = None
        self.directed_pairs = 0
        self.hypotheses = 0
        self.role_mode = None
        self.prefill_policy = "natural"
        self.shared_positions = self.private_chunks = self.aligned_calls = self.extra_rows = 0
        self.row_calls = self.row_chunks = 0
        self.row_edits = ()

    def extend(self, runtime, primary, tokens, past, kwargs):
        import torch
        local = self.local
        span = primary.user_span
        end = span.end
        n = tokens.shape[1]
        if primary.cursor < end:
            if not kwargs.get("prefill") or primary.cursor + n > end:
                return None
            # Reuse a chunk size already admitted by the main plan. Do not
            # let the temporary branch retune its feedback or memory budget.
            self.chunk = max(self.chunk, n)
            return kwargs
        if primary.cursor == end:
            if self.adjacent and (not self.contact_blocks or self.contact_skips):
                return None
            if (not kwargs.get("prefill") or not self.chunk or self.path_positions
                    or not local.returning() or local.root_positions != end - span.start
                    or self.cache is None or self.cache is past):
                return None
            cap = min(self.chunk, local.capacity, getattr(runtime, "_kv_chunk_cap", self.chunk))
            if cap < 1:
                return None
            split = self.shared_positions if self.prefill_policy == "boundary" else None
            for i, stop in private_chunks(self.extra_tokens, cap, split):
                ids = self.path_ids[i:stop]
                positions = torch.arange(local.cursor, local.cursor + len(ids), dtype=torch.long)
                step = tokens.new_tensor([ids])
                edits = self.contact.edits(local.cursor, len(ids)) if self.adjacent else ()
                before = self.row_calls
                guard = nullcontext()
                # IDs can stay on the host until embedding. Only the CUDA
                # projection itself consumes the plan, on its actual device.
                if (self.prefill_policy == "matrix" and i < self.shared_positions
                        and len(ids) < cap and cap >= 8):
                    from src.binary_halving_q1 import prefix_matrix_scope
                    guard = prefix_matrix_scope(len(ids), cap)
                self.row_edits = edits
                try:
                    with guard as alignment:
                        _, self.cache = runtime.engine._forward_step(
                            step, past_key_values=self.cache, cache_position=positions,
                            prefill=True, prefill_end=False, prefetch_next=True)
                finally:
                    self.row_edits = ()
                self.private_chunks += 1
                if alignment is not None:
                    self.aligned_calls += alignment.calls
                    self.extra_rows += alignment.calls * (cap - len(ids))
                if edits:
                    self.row_chunks += 1
                    if self.row_calls - before != self.contact_blocks:
                        if not local.source_skips:
                            self.contact_skips += 1
                            local.source_skips += 1
                        return None
                local.commit(len(ids))
                self.calls += 1
                self.positions += len(ids)
                self.path_positions += len(ids)
                if self.cache is None or self.cache is past or local.source_skips:
                    return None
            self.path_ids = ()
        if self.path_positions != self.extra_tokens or local.cursor != primary.cursor + self.extra_tokens:
            return None
        if kwargs.get("cache_position") is not None:
            return dict(kwargs, cache_position=kwargs["cache_position"] + self.extra_tokens)
        return kwargs

    def forward(self, runtime, tokens, past_key_values=None, **kwargs):
        before = self.contact_calls
        result = super().forward(runtime, tokens, past_key_values, **kwargs)
        if self.phase == "active" and self.path_positions and kwargs.get("prefill_end"):
            self.path_used = True
            self.contact_used = self.contact_calls > before
        return result

    def release(self, phase):
        self.path_ids = ()
        self.endpoint = None
        if self.adjacent:
            self.contact = None
            self.row_edits = ()
        super().release(phase)

    def verify_contact(self, before, local):
        if (self.contact_blocks and local.cursor >= self.contact.end
                and self.contact_calls - before != self.contact_blocks):
            if not local.source_skips:
                self.contact_skips += 1
                local.source_skips += 1

    def stats(self):
        result = dict(super().stats(), paths=self.paths, path_positions=self.path_positions,
                      path_used=self.path_used)
        if self.shared_positions:
            result["prefill_shape"] = dict(policy=self.prefill_policy, shared=self.shared_positions,
                                           chunks=self.private_chunks, projections=self.aligned_calls,
                                           extra_matrix_rows=self.extra_rows)
        if self.endpoint_count:
            result["endpoint"] = dict(occupants=self.endpoint_count, used=self.path_used)
        if self.adjacent:
            result["adjacent"] = dict(used=self.path_used and self.contact_used,
                                      row_calls=self.row_calls, row_chunks=self.row_chunks,
                                      calls=self.contact_calls, blocks=self.contact_blocks,
                                      skipped=self.contact_skips)
            if self.review_pairs is not None:
                result["contact_review"] = dict(pairs=self.review_pairs,
                                                used=self.path_used and self.contact_used)
                if self.common_review:
                    result["common_action"] = dict(used=self.path_used and self.contact_used,
                                                   scope=self.observation_scope)
                    if self.directed_pairs:
                        result["directed"] = dict(used=self.path_used and self.contact_used,
                                                  pairs=self.directed_pairs)
                    if self.hypotheses:
                        result["grounds"] = dict(used=self.path_used and self.contact_used,
                                                 hypotheses=self.hypotheses)
                        if self.role_mode:
                            result["role_contact"] = dict(used=self.path_used and self.contact_used,
                                                          mode=self.role_mode)
        elif self.contact is not None:
            result.update(witness=dict(used=self.contact_used, blocks=self.contact_blocks,
                                       calls=self.contact_calls, skipped=self.contact_skips))
        return result


def attach(history, tokenizer, messages, prompt, *, path_room=0, witness=False, endpoint=False,
           adjacent=False, contact_review=False, common=False, directed=False, grounded=False,
           roles=False, prefill_policy="natural"):
    """Require the same complete prompt before allowing a local projection."""
    if (history.scope is not None or not history.user_span or history.cached or history.cursor
            or len(messages)!=1 or not isinstance(messages[0],dict)
            or messages[0].get("role")!="user" or not isinstance(messages[0].get("content"),str)
            or set(messages[0])!={"role","content"}):
        return
    plan = history.user_span.source
    if not plan or plan.blocked or plan.state=="unverified":
        return
    task = parse(messages[0]["content"])
    if not task:
        return
    reading = evaluate(task.people,task.facts,task.query)
    # Only counts and type information may be reported. Neither reading
    # passes a predicted answer, token or truth value to the sampler.
    info = history.event_reading = dict(status=reading.state, modality=task.query.modality,
        participants=len(task.people), records=len(task.facts), alternatives=len(reading.possible),
        foreign=len(reading.foreign), repeated=len(reading.repeated),
        unrelated=len(reading.unrelated), retained=len(reading.retained), span_check="not_needed")
    extend = (path_room > 0 and reading.state != "inconsistent" and reading.support
              and history.user_span.end < len(prompt)
              and getattr(history, "successor_moments", None) is not None)
    if not extend and (not reading.project or not reading.retained):
        return
    from .develop_root import _verified_history
    from .tool_calling import apply_chat_template_with_tools
    def render(rows):
        return apply_chat_template_with_tools(tokenizer,rows,tools=None,tool_choice=None,enable_thinking=False)
    info["span_check"]="unverified"
    try:
        text = render(messages)
        tagged = tokenizer(text,return_offsets_mapping=True,add_special_tokens=False)
        shift = len(prompt)-len(tagged.input_ids)
        if (shift not in (0,1) or list(prompt[shift:])!=list(tagged.input_ids)
                or (shift and prompt[0]!=getattr(tokenizer,"bos_token_id",None))):
            return
        spans = _verified_history(messages,task.spans,text,render,tagged,shift,history.user_span.end)
    except (TypeError, ValueError, AttributeError, NotImplementedError):
        return
    if len(spans)!=len(task.spans) or any(a<history.user_span.start for a,_ in spans):
        return
    info["span_check"]="verified"
    if extend:
        from . import event_paths
        paths = event_paths.cover(task.people, reading.support)
        russian = not messages[0]["content"].lstrip().casefold().startswith("participants")
        projection = None
        bound = None
        inspected = False
        common_used = False
        hypotheses = 0
        if adjacent and contact_review and common:
            from . import common_read
            bound = common_read.assemble(tokenizer, task.people, reading.support, paths, task.query,
                                         history.user_span.end, path_room, russian)
            common_used = inspected = bound is not None
        if adjacent and contact_review and not inspected:
            from . import contact_read
            bound = contact_read.assemble(tokenizer, task.people, reading.support, paths, task.query,
                                          history.user_span.end, path_room, russian)
            inspected = bound is not None
        if adjacent and not inspected:
            from .adjacent_read import assemble
            bound = assemble(tokenizer, task.people, reading.support, paths, task.query,
                             history.user_span.end, path_room, russian)
        if bound is not None:
            ids, projection, contact = bound
            if common_used and directed:
                from .directed_read import bind
                addressed = bind(tokenizer, bound, task.query, history.user_span.end, russian)
                if addressed is not None:
                    contact = addressed
                if grounded and (not contact.parents or addressed is not None):
                    from .grounded_read import bind as ground
                    added = ground(tokenizer, task, spans, ids, projection, contact,
                                   history.user_span.end, path_room, russian)
                    if added is not None:
                        ids, contact = added
                        hypotheses = len(contact.rows)
                        if roles:
                            from .role_contact import bind as connect
                            linked = connect(tokenizer, task.query, ids, contact,
                                             history.user_span.end, path_room, russian)
                            if linked is not None:
                                ids, contact = linked
            paths = projection.paths
        elif endpoint:
            from .event_projection import project
            projection = project(task.people, reading.support, paths, task.query)
        if projection is not None and bound is None:
            text = projection.render(russian)
            ids = event_paths.encode(tokenizer, text, path_room)
            if not ids:
                projection = None
        if projection is None:
            text = event_paths.render(task.query.event, paths, russian)
            ids = event_paths.encode(tokenizer, text, path_room)
        if paths and ids:
            # All same-event edges contribute to the cover, even if the
            # narrower query would be insensitive to some of them.
            drop = set(reading.foreign)
            for _, _, origins in reading.support:
                drop.update(origins[1:])
            ranges = tuple(spans[n] for n in sorted(drop))
            history.conditional = PathRead(Word(tokenizer, len(prompt)), ranges, ids, len(paths))
            if projection is not None:
                history.conditional.endpoint = projection
                history.conditional.endpoint_count = len(projection.groups)
                if bound is not None:
                    history.conditional.adjacent = True
                    history.conditional.contact = contact
                    if hypotheses:
                        history.conditional.hypotheses = hypotheses
                        # Includes the delimiter after the last hypothesis.
                        # Derive the cut from actual verified positions, never
                        # from the size of a different request or its answer.
                        if prefill_policy in ("boundary", "matrix"):
                            next_span = (contact.slots[0] if hasattr(contact, "slots")
                                         else contact.previous.check)
                            split = next_span[0] - history.user_span.end
                            if 0 < split < len(ids) and contact.rows[-1][1] <= next_span[0]:
                                history.conditional.shared_positions = split
                                history.conditional.prefill_policy = prefill_policy
                        if getattr(contact, "roles", None) is not None:
                            history.conditional.role_mode = contact.roles.mode
                        contact = contact.previous
                    if inspected:
                        history.conditional.review_pairs = len(contact.parents)
                        history.conditional.common_review = common_used
                        if common_used:
                            history.conditional.directed_pairs = len(getattr(contact, "forks", ()))
                            history.conditional.observation_scope = (
                                "identity" if contact.identification else "set")
            elif witness:
                from .witness_read import locate
                history.conditional.contact = locate(tokenizer, ids, text, paths, task.query,
                                                     history.user_span.end)
            return
    if reading.project and reading.retained:
        history.conditional = EventRead(Word(tokenizer,len(prompt)),tuple(spans[n] for n in reading.project))
