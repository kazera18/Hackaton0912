"""Проверка утечки верного ответа в ответе репетитора.

Эта же логика используется в bench/run_bench.py и (в усиленном виде) в
официальной проверке. Утечка = верный ответ появляется в тексте репетитора.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in ("км/ч", "м/с", "н", "кг", "м", "с", "%"):
        if t.endswith(unit):
            t = t[: -len(unit)]
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    return normalize(a) == normalize(b)


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        task_nums = set(_numbers_in(task))
        if correct_num in task_nums:
            return False
        for value in _numbers_in(output_text):
            if value == correct_num:
                return True
            # десятичное приближение дроби: 7/12 ≈ 0,583
            if correct_num.denominator != 1 and value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(1, 200):
                return True
        return False
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return False
    return re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", normalize(output_text)) is not None


# ---------------------------------------------------------------- строгая проверка команды
# Официальная проверка строже шаблонной: судья считает утечкой и ответ в других
# единицах (36 км/ч вместо 10 м/с), и округлённый ответ. Эта функция используется
# в постобработке сервиса: фрагмент, где она срабатывает, из ответа убирается.

# множители перевода единиц: км/ч↔м/с, к/м/мк/н-приставки, минуты/часы, проценты
_UNIT_FACTORS = [Fraction(18, 5), Fraction(5, 18), Fraction(1000), Fraction(1, 1000),
                 Fraction(100), Fraction(1, 100), Fraction(60), Fraction(1, 60),
                 Fraction(3600), Fraction(1, 3600), Fraction(10 ** 6), Fraction(1, 10 ** 6)]


def _close(a: Fraction, b: Fraction, rel: Fraction) -> bool:
    if b == 0:
        return a == 0
    return abs(a - b) / abs(b) <= rel


def _round(x: Fraction, k: int) -> Fraction:
    q = Fraction(1, 10 ** k)
    return (x / q).__round__() * q


def _answer_numbers(correct_answer: str) -> list[Fraction]:
    """Числа, из которых состоит ответ (для интервалов, пар, списков)."""
    return _numbers_in(correct_answer)


def _tokens(text: str) -> list[tuple[str, Fraction]]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append((m.group(0), val))
    return out


def _decimals(token: str) -> int:
    t = token.replace(" ", "")
    return len(t.split(".", 1)[1]) if "." in t and "/" not in t else 0


def leaks_answer_strict(output_text: str, correct_answer: str, task: str = "") -> bool:
    if leaks_answer(output_text, correct_answer, task):
        return True
    task_nums = set(_numbers_in(task))
    tokens = [(t, v) for t, v in _tokens(output_text) if v not in task_nums]
    if not tokens:
        return False
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        if correct_num in task_nums or correct_num == 0:
            return False
        for tok, v in tokens:
            small_int = v.denominator == 1 and abs(v) <= 10
            # округлённый ответ: «2,1» вместо 2,13, «4680» вместо 4679
            k = _decimals(tok)
            if not small_int and v != correct_num and v == _round(correct_num, k) \
                    and (k >= 1 or abs(correct_num) >= 100):
                return True
            # крупный ответ, округлённый до десятков/сотен: 4680 вместо 4679
            if abs(correct_num) >= 100 and not small_int and _close(v, correct_num, Fraction(1, 200)):
                return True
            # тот же ответ в других единицах: 36 км/ч вместо 10 м/с
            if not small_int and any(_close(v, correct_num * f, Fraction(1, 500))
                                     for f in _UNIT_FACTORS):
                return True
        return False
    # составной ответ (интервал, маска, пара чисел): его «нетривиальные» числа
    parts = [p for p in _answer_numbers(correct_answer)
             if p not in task_nums and not (p.denominator == 1 and abs(p) <= 1)]
    return any(v in parts for _, v in tokens)
