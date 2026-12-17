"""Locate user evidence in the actual prompt, independent of role-looking text."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import groupby
import re

from .dialogue_scope import Dialogue, resolve_dialogue
from .paused_turn import request_digest
from .source_relation import SourcePlan, resolve, scope_relation
from .tool_calling import apply_chat_template_with_tools, normalize_messages


@dataclass(frozen=True)
class UserSpan:
    start: int
    end: int
    identity: bytes = field(repr=False)
    dialogue: Dialogue | None = field(default=None, repr=False, compare=False)
    inherited: tuple[tuple[int, int], ...] = field(default=(), compare=False)
    source: SourcePlan | None = field(default=None, repr=False, compare=False)

    def addressed_ranges(self):
        """Restrict only the extra constraint, after verifying all sources.

        Every active premise stays in the dialogue for a different future
        question. Without an exact key there is no narrower reading here.
        """
        scope = self.dialogue
        if scope is None or scope.addressed is None:
            return self.inherited
        if len(self.inherited) != len(scope.inherited):
            return ()
        return tuple(bounds for src, bounds in zip(scope.inherited, self.inherited)
                     if src == scope.addressed)


def _verified_history(rows, sources, text, render, tagged, shift, start, roles=("user",)):
    """One auxiliary render for all earlier user clauses, never a text search.

    A template may move, omit, quote, duplicate or transform earlier turns.
    Require exact reconstruction, prompt alignment and whole token coverage.
    """
    marker = "__quint_prior_"
    while marker in text:
        marker += "_"
    marked = list(rows)
    intervals = []
    for index, pieces in groupby(sources, key=lambda s: s.row):
        raw = rows[index]["content"]
        if rows[index]["role"] not in roles:
            return ()
        body = raw.strip()
        trim = len(raw) - len(raw.lstrip())
        intervals.append((body, [(s.start-trim, s.stop-trim) for s in pieces]))
        marked[index] = dict(rows[index], content=f"{marker}{len(intervals)}__")
    preview = render(marked)
    cursor = delta = count = 0
    ranges = []
    for hit in re.finditer(re.escape(marker) + r"(\d+)__", preview):
        if count >= len(intervals) or hit[1] != str(count+1):
            return ()
        body, pieces = intervals[count]
        base = hit.start() + delta
        if preview[cursor:hit.start()] != text[cursor+delta:base] or not text.startswith(body, base):
            return ()
        ranges.extend((base+a, base+b) for a, b in pieces)
        delta += len(body) - len(hit[0])
        cursor, count = hit.end(), count+1
    if count != len(intervals) or preview[cursor:] != text[cursor+delta:]:
        return ()
    positions = []
    offsets = tagged.offset_mapping
    p = 0
    for lo, hi in ranges:
        while p < len(offsets) and offsets[p][1] <= lo:
            p += 1
        first = p
        covered = lo
        while p < len(offsets) and offsets[p][0] < hi:
            a, b = offsets[p]
            if (not a < b <= hi or text[covered:a].strip() or
                    (a < lo and text[a:lo].strip())):
                return ()
            covered = max(b, covered)
            p += 1
        if first == p or covered != hi or p+shift > start:
            return ()
        positions.append((first+shift, p+shift))
    return tuple(positions)


def locate_user(tokenizer, messages, ids, *, thinking, tools, choice, cached=0, previous=None,
                dialogue=True, linked=False, scoped=False):
    """Use the last user turn, including when the latest incoming role is tool.

    Only complete tokens of the actual content vote. The marker is confined
    to an auxiliary template render. No IDs of that render enter inference.
    An exact cached prefix can contain assistant reasoning omitted by the
    client's template. In that case use the verified original coordinates.
    """
    rows = normalize_messages(messages, parse_tool_args_as_dict=False)
    i = next((j for j in reversed(range(len(rows))) if rows[j]["role"] == "user"), None)
    if i is None or not rows[i]["content"].strip():
        return None
    identity = request_digest(rows[:i+1], thinking, tools, choice)
    scope = None
    if dialogue and all(isinstance(m, dict) and m.get("role") for m in messages):
        scope = resolve_dialogue(rows, i)
    if (previous is not None and previous.identity == identity
            and 0 <= previous.start < previous.end <= cached <= len(ids)):
        # The user prefix is unchanged. Later tool and assistant records can
        # change the provenance counts but cannot revise an earlier premise.
        return replace(previous, dialogue=scope, inherited=previous.inherited if scope else (),
                       source=previous.source if linked and scope and i == len(rows)-1 else None)

    def render(items):
        return apply_chat_template_with_tools(tokenizer, items, tools=tools,
                                              tool_choice=choice, enable_thinking=thinking)
    text = render(rows)
    marker = "__quint_user_span__"
    while marker in text:
        marker += "_"
    marked = list(rows)
    marked[i] = dict(rows[i], content=marker)
    try:
        preview = render(marked)
        if preview.count(marker) != 1:
            return None
        left, right = preview.split(marker)
        if not text.startswith(left) or not text.endswith(right):
            return None
        lo, hi = len(left), len(text)-len(right)
        if lo >= hi or text[lo:hi].strip() != rows[i]["content"].strip():
            return None
        tagged = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        tokens = tagged.input_ids
        positions = [p for p,(a,b) in enumerate(tagged.offset_mapping) if lo <= a < b <= hi]
    except (TypeError, ValueError, AttributeError, NotImplementedError):
        return None
    if not positions or len(positions) != positions[-1]-positions[0]+1:
        return None
    # Match through the generation prompt. Old KV may have a different
    # length, and the full render can add BOS or EOS. Never search for a
    # substring that could also occur in an assistant or tool message.
    end = len(ids)
    if ids and tokens and ids[-1] != tokens[-1] and ids[-1] == getattr(tokenizer, "eos_token_id", None):
        end -= 1
    shift = end - len(tokens)
    start, stop = positions[0]+shift, positions[-1]+shift+1
    if not 0 <= start < stop <= end or ids[start:end] != tokens[positions[0]:]:
        return None
    inherited = ()
    if scope and scope.inherited:
        try:
            aligned = shift >= 0 and ids[shift:end] == tokens
            if aligned:
                inherited = _verified_history(rows, scope.inherited, text, render, tagged,
                                              shift, start)
            elif (previous is not None and 0 <= previous.start < previous.end <= cached <= start
                  and previous.identity == request_digest(
                      rows[:scope.inherited[-1].row+1], thinking, tools, choice)):
                # A cached reply can retain reasoning omitted by the client.
                # Anchor the older evidence independently from the *start*
                # through the verified older turn, with no substring search.
                bos = getattr(tokenizer, "bos_token_id", None)
                lead = int(bool(ids and ids[0] == bos and tokens[0] != bos))
                if ids[lead:previous.end] == tokens[:previous.end-lead]:
                    inherited = _verified_history(rows, scope.inherited, text, render, tagged,
                                                  lead, previous.end)
        except (TypeError, ValueError, AttributeError, NotImplementedError):
            # The current user was verified independently, and keeps priority.
            pass
    source = None
    if linked and dialogue:
        source = SourcePlan("unverified")
        # The current message and every premise must belong to the same
        # complete token rendering. Never search the prompt for field text.
        if (not tools and i == len(rows)-1 and messages == rows and 0 <= shift <= 1
                and (not shift or ids[0] == getattr(tokenizer, "bos_token_id", None))
                and ids[shift:end] == tokens):
            relation, echoes = scope_relation(rows) if scoped else (resolve(rows), ())
            source = SourcePlan(relation.state, records=len(relation.records),
                                admissible=len(relation.admissible), selectors=relation.rules)
            if relation.excluded:
                prior = sorted(set(relation.records + echoes + tuple(
                    a for a in relation.requirement if a.row != i)))
                try:
                    bounds = _verified_history(rows, prior, text, render, tagged, shift, start,
                                               roles=("system", "user", "assistant"))
                except (TypeError, ValueError, AttributeError, NotImplementedError):
                    bounds = ()
                if len(bounds) == len(prior):
                    lookup = dict(zip(prior, bounds))
                    # An earlier answer may be read as dialogue context. It
                    # is neither another assignment nor a key to suppress.
                    source = replace(source, stop=end, echoes=len(echoes),
                                     blocked=tuple(lookup[a] for a in relation.excluded))
                else:
                    source = replace(source, state="unverified")
    return UserSpan(start, stop, identity, scope, inherited, source)
