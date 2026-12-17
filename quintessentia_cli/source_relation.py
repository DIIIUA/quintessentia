"""A finite relation over speaker, source address and temporal order.

This layer knows nothing about logits or vocabulary IDs. The grammar is a
conservative adapter for *literal* questions about named, structured fields.
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True, order=True)
class Address:
    row: int
    start: int
    stop: int


@dataclass(frozen=True)
class Relation:
    state: str
    records: tuple[Address, ...] = ()
    admissible: tuple[Address, ...] = ()
    rules: tuple[str, ...] = ()
    requirement: tuple[Address, ...] = ()

    @property
    def excluded(self):
        if self.state != "resolved":
            return ()
        keep = set(self.admissible)
        return tuple(a for a in self.records if a not in keep)


@dataclass(frozen=True)
class SourcePlan:
    """Token coordinates only. No literal values, field names or selected tokens."""
    state: str
    stop: int = 0
    blocked: tuple[tuple[int, int], ...] = ()
    records: int = 0
    admissible: int = 0
    selectors: tuple[str, ...] = ()
    echoes: int = 0


def solve(records, rules):
    """Project joint witnesses, never a product of independent marginals.

    A compound selector 'first user record' orders the user's records.
    Separate directives 'first record' and 'user record' must both hold
    for the same occurrence. One is not a rewrite of the other.
    """
    if not rules:
        return Relation("no_requirement")
    ordered = sorted(records)
    all_sources = tuple(a for a, _, _ in ordered)
    if len(set(all_sources)) != len(all_sources):
        raise ValueError("Duplicate source address")
    keep = set(all_sources)
    selectors = []
    for _, speaker, position in rules:
        if speaker not in (None, "user", "assistant") or position not in (None, "first", "last"):
            raise ValueError("Unknown selector")
        if not speaker and not position:
            return Relation("no_requirement")
        selectors.append(" ".join(s for s in (position, speaker) if s))
        addresses = [a for a, role, _ in ordered if speaker is None or role == speaker]
        if position:
            addresses = addresses[:1] if position == "first" else addresses[-1:]
        keep.intersection_update(addresses)
    values = {v for a, _, v in ordered if a in keep}
    if not keep:
        state = "empty" if ordered else "missing"
    elif len(values) != 1:
        state = "ambiguous"
    elif len({v for _, _, v in ordered}) == 1:
        state = "agreement"
    else:
        state = "resolved"
    return Relation(state, all_sources, tuple(a for a in all_sources if a in keep),
                    tuple(selectors), tuple(a for a, _, _ in rules))


_KEY = r"[\w-]+(?: [\w-]+)*"
_ASK = re.compile(r"(?i)(?:какой|какая|какое|какие|чему равно|what is|what's)\s+(?:the )?("+_KEY+r")\?")
_RU = re.compile(r"(?i)(?:используй|учитывай|возьми|бери)(?: (?:значение|значения|данные))? "
                 r"только (?:из )?(?:(первую|первой|последнюю|последней) )?"
                 r"(?:запись|записи|сообщение|сообщения)(?: (пользователя|ассистента))?(?: со значением)?")
_EN = re.compile(r"(?i)(?:use|read|consult) only (?:the )?(?:(first|last) )?"
                 r"(?:(user|assistant)(?:'s)? )?(?:record|entry|message)(?: with a value)?")
_FIELD=re.compile(r"("+_KEY+r")\s*[:=]\s*([^;:=!?\n]+)")
_UNSAFE=re.compile(r'(?i)[«»“”"\x60]|<\||(?:\b(?:assistant|system|user|tool|ассистент|пользователь)\s*:)|'
                   r'\b(?:if|unless|maybe|suppose|probably|hypothesis|example|new task|forget|ignore|not|instead|delete|'
                   r'если|допустим|гипотеза|возможно|пример|новая задача|отмени|забудь|вместо|исправь|поправка|не)\b')
_WORDS={"первую":"first","первой":"first","последнюю":"last","последней":"last",
        "пользователя":"user","ассистента":"assistant"}


def pieces(text,row):
    for m in re.finditer(r"[^;.!?\n]+[?]?",text):
        s=m[0].strip()
        if s:
            lo=m.start()+len(m[0])-len(m[0].lstrip())
            yield Address(row,lo,lo+len(s)),s

def resolve(rows):
    """Experimental literal field grammar. Never infer a command from history.

    A role qualifies a past record, not the authority of an instruction.
    Only one direct question and atomic, same-key assignments are supported.
    Refuse quotes, partial matches, role markup, tool calls and revisions.
    """
    if not rows or any(not isinstance(row, dict) or not isinstance(row.get("content"), str)
                       or row.get("role") not in ("user", "assistant", "system")
                       or set(row) - {"role", "content"} for row in rows):
        return Relation("outside_scope")
    if rows[-1]["role"] != "user":
        return Relation("no_question")
    last = len(rows) - 1
    terms, fields, questions = [], [], []
    for i, row in enumerate(rows):
        role, text = row["role"], row["content"]
        if ((role == "system" and i) or _UNSAFE.search(text)
                or re.search(r"(?i)[<>[\]{}\\/#]|\b(?:discard|cancel|except|retract|previously|perhaps|quote|"
                             r"исключи|отзываю|цитата|вместо|отмена|неверно|предположим|удали|игнорируй|кроме)\b", text)):
            return Relation("outside_scope")
        control = role == "system" or i == last
        if control and (":" in text or "=" in text):
            return Relation("mixed_query")
        if not control and (":" in text or "=" in text):
            # Entire record must parse. A decimal, a multiline quoted value
            # or an additional clause must not become a different value.
            seen = set()
            for part in re.finditer(r"[^;\n]+", text):
                clause = part[0].strip()
                m = _FIELD.fullmatch(clause)
                if not m or not re.fullmatch(_KEY, m[2].strip()) or m[1] in seen:
                    return Relation("uncertain_record")
                seen.add(m[1])
                lo = part.start() + len(part[0]) - len(part[0].lstrip())
                fields.append((m[1], Address(i, lo, lo+len(clause)), role, m[2].strip()))
            continue
        for addr, clause in pieces(text, i):
            directive = _RU.fullmatch(clause) or _EN.fullmatch(clause)
            if control and directive:
                position, speaker = (v.casefold() if v else None for v in directive.groups())
                terms.append((addr, _WORDS.get(speaker, speaker), _WORDS.get(position, position)))
            elif i == last and (m := _ASK.fullmatch(clause)):
                questions.append(m[1])
            elif ("?" in clause or directive or re.search(
                    r"(?i)\b(?:используй|учитывай|возьми|бери|use|read|consult|first|last|latest|earliest|"
                    r"перв\w*|последн\w*|ассистент\w*|пользовател\w*|assistant|user)\b", clause)):
                return Relation("unparsed_requirement")
    if len(questions) != 1 or rows[-1]["content"].count("?") != 1:
        return Relation("no_question")
    key = questions[0]
    if any(name != key and name.casefold() == key.casefold() for name, *_ in fields):
        return Relation("ambiguous_key")
    return solve([(a, role, v) for k, a, role, v in fields if k == key], terms)

def scope_relation(rows):
    """Project away only complete, already answered local enquiries.

    Preserve absolute row numbers. The network still sees the entire history.
    A bare answer to an earlier question is not a fresh assignment. Its value
    may be an echo of *either* source, including a previous model error.
    """
    direct = resolve(rows)
    if direct.state != "unparsed_requirement" or len(rows) < 4:
        return direct, ()
    if any(set(r) != {"role", "content"} or not isinstance(r["content"], str) for r in rows):
        return direct, ()

    def inquiry(index):
        if rows[index]["role"] != "user":
            return None
        result = list(pieces(rows[index]["content"], index))
        if len(result) != 2:
            return None
        (_, directive), (_, question) = result
        if not (_RU.fullmatch(directive) or _EN.fullmatch(directive)):
            return None
        ask = _ASK.fullmatch(question)
        return ask[1] if ask else None

    key = inquiry(len(rows) - 1)
    if key is None:
        return direct, ()
    view = list(rows)
    echoes = []
    # Only an uninterrupted series of literal lookups can be contracted.
    # Consume it once, without recursively trusting older answers.
    i = len(rows)-3
    while i >= 0 and inquiry(i) is not None:
        i -= 2
    first = i + 2
    if first == len(rows)-1:
        return direct, ()
    if first < 1:
        return direct, ()
    # Independent chronological membership. Never compare with the single
    # value selected by an earlier directive.
    values = {}
    for j in range(first):
        if rows[j]["role"] not in ("user", "assistant"):
            continue
        for part in re.split(r"[;\n]", rows[j]["content"]):
            field = _FIELD.fullmatch(part.strip())
            if field:
                values.setdefault(field[1], set()).add(field[2].strip())
    for j in range(first, len(rows)-1, 2):
        old_key = inquiry(j)
        raw = rows[j+1]["content"]
        if (rows[j+1]["role"] != "assistant" or not raw.strip()
                or raw.strip() not in values.get(old_key, ())):
            return direct, ()
        if old_key == key:
            echoes.append(Address(j+1, len(raw)-len(raw.lstrip()), len(raw.rstrip())))
        view[j] = dict(rows[j], content="")
        view[j+1] = dict(rows[j+1], content="")
    return resolve(view), tuple(echoes)
