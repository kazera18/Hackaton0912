"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.fallback import fallback_answer
from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()
DEMO_HTML = (Path(__file__).parent / "static" / "demo.html").read_text(encoding="utf-8")


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/demo", response_class=HTMLResponse)
def demo():
    """Страница для живого демо: http://localhost:8000/demo (тот же сервис, без внешних запросов)."""
    return DEMO_HTML


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    row = req.model_dump()
    try:
        parsed, _ = tutor.answer(row)
    except Exception:  # сервис не должен падать: пустой ответ = 0 баллов
        parsed = fallback_answer(row)
    return parsed.to_dict()
