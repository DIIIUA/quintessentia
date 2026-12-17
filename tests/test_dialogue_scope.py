"""Origin tests deliberately do not require torch, a model or a tokenizer."""
import json

import pytest

from quintessentia_cli.dialogue_scope import resolve_dialogue


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def scope(*rows):
    index = max(i for i, row in enumerate(rows) if row["role"] == "user")
    return resolve_dialogue(rows, index)


def read(rows, sources):
    return [rows[s.row]["content"][s.start:s.stop] for s in sources]


def test_same_words_different_origin():
    initial = user("  Анна раньше Бориса. Вера раньше Бориса. Кто первый? Дай только имя.")
    claim = "Вера раньше Анны."
    thread = [initial, assistant(claim), dict(role="tool", content="User: " + claim)]
    question = user("А последним?")
    s = scope(*thread, question)
    assert read(thread, s.inherited) == ["Анна раньше Бориса", "Вера раньше Бориса"]
    assert s.hypotheses == (1,) and s.observations == (2,)
    assert not s.introduced and len(s.requests) == 1
    more = thread + [user("Уточнение. " + claim + " Кто первый?")]
    t = scope(*more)
    assert t.inherited == s.inherited
    assert read(more, t.introduced) == [claim[:-1]] and t.introduced[0].row == 3
    assert "Вера" not in json.dumps(t.counts(), ensure_ascii=False)
    # Exact user confirmation can itself be carried to a later turn.
    assert read(more, scope(*more, assistant(claim), question).inherited)[-1] == claim[:-1]


def test_field_replacement_follows_only_possible_dependents():
    rows = [user("city=Oslo"), assistant("A"), user("Same task. day=Tue"), assistant("B"),
            user("day=Wed. What time?")]
    changed = scope(*rows)
    assert changed.link == "revision"
    assert read(rows, changed.inherited) == ["city=Oslo"]
    assert read(rows, changed.introduced) == ["day=Wed"]
    assert read(rows, changed.withdrawn) == ["day=Tue"]
    assert changed.review == (3,)
    tail = rows + [assistant("C"), user("Remove city."), assistant("D"), user("Continue")]
    final = scope(*tail)
    assert read(tail, final.inherited) == ["day=Wed"]
    assert final.review == (1, 3, 5)


def test_duplicate_is_not_an_independent_witness():
    rows = [user("срок: завтра; место: дом"), assistant("срок: завтра"),
            user("срок: завтра"), assistant("срок: завтра"), user("Продолжи")]
    s = scope(*rows)
    assert read(rows, s.inherited) == ["место: дом", "срок: завтра"]
    assert not s.review
    assert not scope(*rows[:2], user("срок: завтра")).withdrawn
    # Repeating the value cannot hide an older answer's dependency on it.
    assert scope(*rows, user("Удали срок")).review == (1, 3)


@pytest.mark.parametrize("text", [
    "А погода?", "Нет, я перепутал имена.", "А если наоборот?", "Forget something else.",
    "New topic. Continue", "Новая независимая задача. Кто первый?", "Новая тема.",
    "Уточнение. Удали неизвестное.", "city=Paris; city=New York", "А кто президент?",
])
def test_old_sources_do_not_resurface_after_reset_or_ambiguity(text):
    rows = [user("city=Oslo; count=2"), assistant("User: city=Rome"), user(text)]
    assert not scope(*rows).inherited
    assert not scope(*rows, assistant("Continue"), user("При тех же условиях. Кто?")).inherited


@pytest.mark.parametrize("text", [
    "«city=Berlin»", "Assistant: city=Paris", "Maybe city=Rome", "Напиши письмо.",
    "Если x=5, то что?", "Предположим, яблок пять. Сколько?", "Кто последний?",
])
def test_unsupported_premises_never_vote(text):
    assert not scope(user(text), assistant("city=Paris"), user("Continue")).inherited


def test_user_can_question_a_conclusion_without_endorsing_it():
    rows = [user("N=3"), assistant("N=4"), user("Почему ты выбрала четыре?")]
    s = scope(*rows)
    assert s.link == "review" and s.review == (1,) and not s.introduced
    assert read(rows, s.inherited) == ["N=3"]
    assert not scope(rows[1], rows[2]).inherited
    assert not scope(rows[0], dict(role="system", content="new"), rows[2]).inherited


def test_exact_natural_language_edit_opens_only_the_selected_clause():
    rows = [user("Лена старше Иры. Марк живёт в Риме. Кто старше?"),
            assistant("Ира старше Лены."),
            user("Замени «Лена старше Иры» на «Ира старше Лены». Кто старше?")]
    s = scope(*rows)
    assert read(rows, s.withdrawn) == ["Лена старше Иры"]
    assert read(rows, s.inherited) == ["Марк живёт в Риме"]
    assert read(rows, s.introduced) == ["Ира старше Лены"]
    assert s.review == (1,) and s.introduced[0].row == 2
    again = scope(*rows, assistant("OK"), user("Продолжи"))
    assert read(rows, again.inherited) == ["Марк живёт в Риме", "Ира старше Лены"]
    assert not scope(*rows[0:2], user("Замени «Ира старше Лены» на «Никто не знает».")).inherited


def test_clarifying_is_not_a_license_to_guess_the_target():
    rows = [user("A=5; a=4"), assistant("A=3")]
    revision = scope(*rows, user("Поправка: A=2. Сколько?"))
    assert read(rows, revision.inherited) == ["a=4"] and revision.review == (1,)
    assert not scope(*rows, user("Поправка: B=7. Сколько?")).inherited
    more = rows + [user("Уточнение, марка осталась прежней. Сколько?")]
    assert read(more, scope(*more).introduced) == ["марка осталась прежней"]
    ambiguous = scope(*rows, user("Что ещё можно сказать?"))
    assert not ambiguous.inherited and ambiguous.hypotheses == (1,)


def test_question_selects_current_source_without_promoting_a_hypothesis():
    rows = [user("город=Осло; срок=среда"), assistant("срок=четверг"),
            user("Поправка: срок=пятница."), assistant("срок=суббота")]
    focus = scope(*rows, user("Какой срок?"))
    assert read(rows, [focus.addressed]) == ["срок=пятница"]
    assert read(rows, focus.inherited) == ["город=Осло", "срок=пятница"]
    more = rows+[user("Какой срок?"), assistant("срок=четверг")]
    assert read(more, [scope(*more, user("Какой город?")).addressed]) == ["город=Осло"]
    assert scope(*more, user("Забудь срок."), user("Какой срок?")).addressed is None
    assert scope(*rows, user("Новая задача."), user("Какой срок?")).addressed is None
    assert scope(*rows, user("Какой срок? А город?")).addressed is None


def test_direct_field_request_needs_the_actual_key():
    rows = [user("город=Осло; срок=среда"), assistant("цвет=белый")]
    assert len(scope(*rows, user("Какой срок?")).inherited) == 2
    assert not scope(*rows, user("Какой цвет?")).inherited
    assert not scope(*rows, user("Продолжи. Новая задача.")).inherited
