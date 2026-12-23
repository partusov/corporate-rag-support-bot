"""Grounded RAG answer engine with strict source citations and anti-hallucination escalation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.chunker import load_knowledge_base
from src.retriever import BM25Retriever, RetrieverProtocol

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


@dataclass(frozen=True)
class BotResponse:
    query: str
    answered: bool
    escalated_to_human: bool
    answer: str
    citations: list[str]
    top_score: float


class SupportBotEngine:
    """Answers strictly from retrieved knowledge-base chunks or escalates to a human operator."""

    def __init__(
        self,
        retriever: RetrieverProtocol | None = None,
        kb_dir: Path | str = DEFAULT_KB_DIR,
        min_score: float = 1.6,
        min_matched_terms: int = 1,
    ) -> None:
        if retriever is None:
            chunks = load_knowledge_base(kb_dir)
            retriever = BM25Retriever(chunks)
        self.retriever = retriever
        self.min_score = min_score
        self.min_matched_terms = min_matched_terms

    def answer(self, query: str) -> BotResponse:
        cleaned = query.strip()
        if not cleaned:
            return BotResponse(
                query=query,
                answered=False,
                escalated_to_human=True,
                answer="Пустой запрос. Пожалуйста, уточните вопрос или напишите оператору поддержки.",
                citations=[],
                top_score=0.0,
            )

        hits = self.retriever.search(cleaned, top_k=2)
        if not hits:
            return self._escalate(cleaned, top_score=0.0)

        best = hits[0]
        if best.score < self.min_score or best.matched_terms < self.min_matched_terms:
            return self._escalate(cleaned, top_score=best.score)

        citation = f"[source: {best.chunk.source} | {best.chunk.section}]"
        answer_text = f"{best.chunk.text}\n\nИсточник: {citation}"
        return BotResponse(
            query=cleaned,
            answered=True,
            escalated_to_human=False,
            answer=answer_text,
            citations=[citation],
            top_score=best.score,
        )

    @staticmethod
    def _escalate(query: str, top_score: float) -> BotResponse:
        return BotResponse(
            query=query,
            answered=False,
            escalated_to_human=True,
            answer=(
                "Не нашёл подтверждённого ответа в корпоративной базе знаний. "
                "Чтобы избежать неточной информации, передаю ваш запрос оператору поддержки."
            ),
            citations=[],
            top_score=top_score,
        )


def main() -> None:
    engine = SupportBotEngine()
    for q in [
        "За сколько дней нужно подавать заявление на отпуск?",
        "Какие суточные действуют в командировке?",
        "Какой курс биткоина будет завтра?",
    ]:
        resp = engine.answer(q)
        print(f"Q: {q}")
        print(f"Answered: {resp.answered} | Escalated: {resp.escalated_to_human} | Score: {resp.top_score}")
        print(resp.answer)
        print("-" * 60)


if __name__ == "__main__":
    main()
