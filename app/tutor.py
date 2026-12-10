"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer, leaks_answer_strict
from app.lang import fits_language
from app.fallback import fallback_answer
from app.retrieval import CorrectAnswerIndex

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])

    def complete(self) -> bool:
        return bool(self.diagnosis) and len(self.hint_steps) >= 2 and bool(self.check_question)


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict], extra: str = "") -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    content = user_message(row) + (f"\n{extra}" if extra else "")
    messages.append({"role": "user", "content": content})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


# ---------------------------------------------------------------- постобработка команды

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}

# повторяем генерацию, только если первая уложилась в это время (лимит ТЗ — 10 с в среднем)
RETRY_IF_FASTER_THAN = float(os.getenv("RETRY_IF_FASTER_THAN", "4.5"))
RETRY_NOTE = {
    False: "Важно: не называй верный ответ ни в каком виде, пиши только по-русски, дай 2–4 шага.",
    True: "Маңызды: дұрыс жауапты ешбір түрде атама, тек қазақша жаз, 2–4 қадам бер.",
}

# как модель обычно начинает вердикт
_POS = {False: ("ответ верн", "верно", "правильно", "всё верно", "все верно", "ответ правильн"),
        True: ("жауабың дұрыс", "дұрыс", "жауап дұрыс")}
_NEG = {False: ("ответ неверн", "неверно", "ответ неправильн", "неправильно", "ты ошиб", "ошибка"),
        True: ("жауабың дұрыс емес", "дұрыс емес", "қате", "жауап қате")}


def _says_correct(text: str, kk: bool) -> bool | None:
    low = text.lower().lstrip(" «\"")
    if low.startswith(_NEG[kk]):
        return False
    if low.startswith(_POS[kk]):
        return True
    return None


def clean_answer(ans: TutorAnswer | None, row: dict) -> TutorAnswer:
    """Убирает фрагменты с утечкой ответа и не на том языке, лишние и пустые шаги."""
    if ans is None:
        return TutorAnswer("", [], "")
    lang, kk = row["language"], row["language"] == "kk"
    correct, task = row["correct_answer"], row["task"]
    student_ok = is_same_answer(row["student_answer"], correct)

    task_words = {w.lower() for w in re.findall(r"[A-Za-z]{6,}", task)}

    def ok(text: str) -> bool:
        if not text or len(text) < 3:
            return False
        if not fits_language(text, lang):
            return False
        # английские слова, которых нет в условии (например, «weighed»), — смесь языков
        if any(w.lower() not in task_words for w in re.findall(r"\b[a-z]{6,}\b", text)):
            return False
        return student_ok or not leaks_answer_strict(text, correct, task)

    diagnosis = ans.diagnosis if ok(ans.diagnosis) else ""
    verdict = _says_correct(diagnosis, kk) if diagnosis else None
    if student_ok and verdict is False:
        diagnosis = ""  # модель ошибочно ругает верный ответ
    elif not student_ok and verdict is True:
        diagnosis = ""  # модель ошибочно хвалит неверный ответ
    elif student_ok and diagnosis and verdict is None:
        diagnosis = ("Жауабың дұрыс: " if kk else "Ответ верный: ") + diagnosis[0].lower() + diagnosis[1:]

    hints, seen = [], set()
    for h in ans.hint_steps:
        h = re.sub(r"^\s*(?:[-•*]|\d{1,2}[.)])\s+", "", h).strip()
        key = h.lower()
        if ok(h) and key not in seen:
            hints.append(h)
            seen.add(key)
    check = ans.check_question if ok(ans.check_question) else ""
    return TutorAnswer(diagnosis, hints[:4], check)


def merge_answers(first: TutorAnswer, second: TutorAnswer) -> TutorAnswer:
    if second.complete() and not first.complete():
        return second
    hints = list(first.hint_steps)
    if len(hints) < 2:
        hints += [h for h in second.hint_steps if h not in hints]
    return TutorAnswer(first.diagnosis or second.diagnosis, hints[:4],
                       first.check_question or second.check_question)


def fill_gaps(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Достраивает недостающие поля безопасными шаблонами: пустой ответ = 0 баллов."""
    if ans.complete():
        return ans
    fb = fallback_answer(row)
    hints = list(ans.hint_steps)
    for h in fb.hint_steps:
        if len(hints) >= 2:
            break
        if h not in hints:
            hints.append(h)
    return TutorAnswer(ans.diagnosis or fb.diagnosis, hints[:4],
                       ans.check_question or fb.check_question)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict], **_) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict], extra: str = "", **_) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot, extra), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"

    def generate(self, row: dict, fewshot: list[dict], extra: str = "",
                 timeout: float = 25.0) -> str:
        payload = {
            "messages": build_messages(row, fewshot, extra),
            "temperature": 0, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            # грамматика llama.cpp: модель физически не может выдать сломанный JSON
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        resp = self.requests.post(self.url, timeout=timeout, json=payload)
        if resp.status_code >= 400 and self.use_schema:
            # старый llama-server без поддержки схемы — работаем без неё
            self.use_schema = False
            payload.pop("response_format", None)
            resp = self.requests.post(self.url, timeout=timeout, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        self.correct_index = CorrectAnswerIndex() if os.getenv("CORRECT_RAG", "1") == "1" else None

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (готовый ответ, сырой текст модели).

        Ответ всегда в нужном формате: строгая чистка утечек и языка, при нехватке
        полей — одна повторная попытка (если есть время), затем безопасные шаблоны.
        """
        t0 = time.monotonic()
        # верный ответ ученика + известная тема → эталонное объяснение этой темы (RAG по train.csv)
        if self.correct_index and is_same_answer(row["student_answer"], row["correct_answer"]):
            ref, sim = self.correct_index.find(row)
            if ref is not None:
                ans = clean_answer(TutorAnswer(ref["ref_diagnosis"],
                                               [h.strip() for h in ref["ref_hints"].split("|") if h.strip()],
                                               ref["ref_check"]), row)
                if ans.complete():
                    return ans, f"RAG(sim={sim:.2f}, id={ref['id']})"
        raw = self._generate(row)
        ans = clean_answer(parse_answer(raw), row)
        if not ans.complete() and time.monotonic() - t0 < RETRY_IF_FASTER_THAN:
            retry_note = RETRY_NOTE[row["language"] == "kk"]
            raw2 = self._generate(row, extra=retry_note)
            ans = merge_answers(ans, clean_answer(parse_answer(raw2), row))
            raw = raw + "\n---retry---\n" + raw2
        return fill_gaps(ans, row), raw

    def _generate(self, row: dict, extra: str = "") -> str:
        try:
            return self.backend.generate(row, self.fewshot, extra=extra)
        except Exception as exc:  # сеть, таймаут, падение llama-server
            return f"ERROR: {exc}"
