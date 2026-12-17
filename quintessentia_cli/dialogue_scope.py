"""Provenance of a follow-up, reconstructed only from the supplied chat.

Addresses are (normalised message, start, stop) in characters. No assertions
of truth, prompt edits, case-specific answers or global conversation state.
The small RU/EN grammar deliberately leaves unrecognised links open.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True, order=True)
class Source:
    row: int
    start: int
    stop: int


@dataclass(frozen=True)
class _Premise:
    source: Source
    value: str
    since: int  # first occurrence of this still-active version


@dataclass(frozen=True)
class Dialogue:
    turn: int
    link: str
    inherited: tuple[Source, ...]
    introduced: tuple[Source, ...]
    withdrawn: tuple[Source, ...]
    hypotheses: tuple[int, ...]
    review: tuple[int, ...]
    observations: tuple[int, ...]
    requests: tuple[Source, ...]
    unresolved: int
    # An exact field question identifies one source without revoking other
    # premises. Keep the physical address, never the value or a model answer.
    addressed: Source | None = None

    def counts(self):
        return dict(link=self.link, inherited=len(self.inherited), introduced=len(self.introduced),
                    withdrawn=len(self.withdrawn), hypotheses=len(self.hypotheses),
                    review=len(self.review), observations=len(self.observations),
                    requests=len(self.requests), unresolved=self.unresolved)


_RESET = re.compile(r"(?i)^(?:новая (?:независимая )?(?:задача|тема)|другая тема|начни заново|"
                    r"new (?:independent )?(?:task|topic)|start over)(?:[.!:,\s]|$)")
_LINK = re.compile(r"(?i)^(?:при тех же условиях|по той же задаче|уточнение|продолжи|"
                   r"при прежних условиях|а (?:кто из них|что с этим|какой из них)|"
                   r"under the same conditions|same (?:task|conditions)|clarification|"
                   r"continue|what about (?:that|them)|and which of them)\b")
_RELATIVE = re.compile(r"(?i)^(?:а (?:кто )?(?:перв|последн|следующ|предыдущ|втор)(?:ый|ой|ая|яя|ое|ее|ий|ым|им|ые|ие)|"
                       r"(?:and |what about )(?:who (?:was |is )?|the )?(?:first|last|next|previous))\s*\?")
_REVIEW = re.compile(r"(?i)^(?:почему ты|откуда ты|обоснуй свой|проверь свой|"
                     r"why did you|how did you|check your)\b")
_EDIT = re.compile(r"(?i)^(?:нет\b|поправка|исправ\w*|я (?:ошиб\w*|перепутал\w*)|"
                   r"отмени|забудь|удали|замени|вместо|не .+,\s*а |"
                   r"correction|actually|forget|remove|replace|ignore|instead)\b")
_DELETE = re.compile(r"(?i)^(?:отмени|удали|забудь|forget|remove)\s+(.+)$")
_REPLACE = re.compile(r'(?i)(?:замени «([^«»]+)» на «([^«»]+)»|replace "([^"]+)" with "([^"]+)")')
_CLARIFY = re.compile(r"(?i)^(уточнение|clarification|поправка|correction)[:,]\s*")
_FIELD = re.compile(r"([\w-]+(?: [\w-]+)*)\s*[:=]\s*([^:=]+)$")
_ASK_FIELD = re.compile(r"(?i)(?:какой|какая|какое|какие|чему равно|what is|what's)\s+"
                        r"(?:the )?([\w-]+(?: [\w-]+)*)\?")
_REQUEST = re.compile(r"(?i)^(?:ответь|дай|покажи|найди|напиши|скажи|объясни|"
                      r"answer|give|show|find|write|tell|explain|return)\b")
_UNCERTAIN = re.compile(r"(?i)\b(?:если|допустим|предполож\w*|возможно|вероятно|"
                        r"наверное|кажется|гипотеза|if|maybe|possibly|probably|"
                        r"suppose|assume|might|hypothesis|perhaps)\b")
# Do not interpret quoted speakers, logs, or embedded instructions as fields.
_EMBEDDED = re.compile(r'(?i)["«»“”\x60]|(?:^|\s)(?:assistant|system|user|tool|ассистент|пользователь)\s*:|<\|')
_PIECE = re.compile(r"[^;!?\n]+?(?:[;!?\n]|\.(?=\s|$)|$)")


def _pieces(text, row):
    for hit in _PIECE.finditer(text):
        raw = hit[0]
        body = raw.strip().rstrip(".;\n").rstrip()
        if body:
            start = hit.start() + len(raw) - len(raw.lstrip())
            yield Source(row, start, start + len(body)), body


def resolve_dialogue(rows, turn):
    """Only user sources can cross a turn as additional numerical evidence.

    For opaque assistant text we know a possible dependency on the branch
    it answered, not which particular sentence it used. Reopen that entire
    answer on a revision. Nothing here changes the model's attention mask.
    """
    if not 0 <= turn < len(rows) or rows[turn]["role"] != "user":
        raise ValueError("Expected the address of the current user turn")
    active = {}  # field or exact statement -> local _Premise
    hypotheses, review, observations = [], set(), []
    branch = 0
    previous = False
    for i, row in enumerate(rows):
        role = row["role"]
        if role == "assistant":
            hypotheses.append(i)
            continue
        if role == "tool":
            observations.append(i)
            continue
        if role != "user":
            if previous and i < turn:
                active.clear()
                branch = i
            continue
        if i > turn:
            raise ValueError("Expected the last user turn")

        text = row["content"].strip()
        withdrawn, requests, pending = [], [], {}
        unresolved = 0
        correction = False
        reset, inspect = _RESET.match(text), _REVIEW.match(text)
        follow = _LINK.match(text) or _RELATIVE.match(text)
        field_question = _ASK_FIELD.fullmatch(text)
        if field_question and ("field", field_question[1]) in active:
            follow = True
        edit = False
        # Keep ambiguity local to this branch. No fuzzy matching of edits.
        embedded = _EMBEDDED.search(text)
        for src, body in _pieces(row["content"], i):
            if _RESET.match(body) and not reset:
                unresolved += 1
                continue
            label = _CLARIFY.match(body)
            if label:
                correction |= label[1].casefold() in ("поправка", "correction")
                src = Source(i, src.start+label.end(), src.stop)
                body = body[label.end():]
            if body.casefold() in ("поправка", "correction"):
                correction = True
                requests.append(src)
                continue
            replace = _REPLACE.fullmatch(body)
            if replace:
                k = 1 if replace[1] else 3
                old, new = ("text", replace[k]), replace[k+1]
                if (old not in active or old in pending or _UNCERTAIN.search(new)
                        or _EMBEDDED.search(new) or _REQUEST.match(new)
                        or any(c in new for c in "?!:=")):
                    unresolved += 1
                    continue
                edit = True
                pending[old] = (src, None)
                changed = Source(i, src.start+replace.start(k+1), src.start+replace.end(k+1))
                pending[("text", new)] = (changed, new)
                continue
            if "?" in body or _REQUEST.match(body) or _REVIEW.match(body):
                requests.append(src)
                continue
            if _RESET.fullmatch(body) or _LINK.fullmatch(body):
                requests.append(src)
                continue
            if embedded or _UNCERTAIN.search(body) or _RESET.match(body):
                unresolved += 1
                continue
            remove = _DELETE.fullmatch(body)
            if remove:
                name = remove[1].strip()
                keys = [k for k in (("field", name), ("text", name)) if k in active]
                if len(keys) != 1:
                    unresolved += 1
                else:
                    edit = True
                    pending[keys[0]] = (src, None)
                continue
            if _EDIT.match(body):
                unresolved += 1
                continue
            field = _FIELD.fullmatch(body)
            if field:
                key, value = ("field", field[1]), field[2].strip()
                edit |= key in active
            elif (("?" in text or follow) and " " in body and
                  not any(c in body for c in ":=!") and not _LINK.match(body)):
                key, value = ("text", body), body
            else:
                unresolved += 1
                continue
            if key in pending and pending[key][1] != value:
                unresolved += 1
            pending[key] = (src, value)

        if correction and not edit:
            unresolved += 1
        if reset:
            link = "reset"
        elif not previous:
            link = "initial"
        elif unresolved or not (follow or inspect or edit):
            link = "unknown"
        else:
            link = "revision" if edit else "review" if inspect else "continuation"
        if link in ("reset", "unknown"):
            active.clear()
            branch = i
        if inspect:
            review.update(h for h in hypotheses if h > branch)
        if unresolved:
            # An unparsed correction can invalidate any premise. Do not
            # bring them back by chaining a later, less ambiguous question.
            active.clear()
            pending.clear()
        for key, (src, value) in pending.items():
            old = active.pop(key, None)
            since = i
            if old is not None:
                if old.value == value:
                    since = old.since
                else:
                    withdrawn.append(old.source)
                    review.update(h for h in hypotheses if h > old.since)
            if value is not None:
                active[key] = _Premise(src, value, since)
        previous = True
        if i == turn:
            inherited = tuple(sorted(p.source for p in active.values() if p.source.row < turn))
            introduced = tuple(sorted(p.source for p in active.values() if p.source.row == turn))
            last = (link, inherited, introduced, tuple(sorted(withdrawn)), tuple(requests), unresolved)

    link, inherited, introduced, withdrawn, requests, unresolved = last
    addressed = None
    if field_question and link == "continuation":
        premise = active.get(("field", field_question[1]))
        if premise is not None and premise.source in inherited:
            addressed = premise.source
    return Dialogue(turn, link, inherited, introduced, withdrawn, tuple(hypotheses),
                    tuple(sorted(review)), tuple(observations), requests, unresolved, addressed)
