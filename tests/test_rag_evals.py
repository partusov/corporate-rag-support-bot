"""Automated evaluation suite for Corporate RAG Support Bot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.bot_engine import SupportBotEngine
from src.chunker import load_knowledge_base

ROOT = Path(__file__).resolve().parent.parent
EVAL_CASES = json.loads((ROOT / "evals" / "rag_eval_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.fixture(scope="module")
def engine() -> SupportBotEngine:
    return SupportBotEngine(kb_dir=ROOT / "knowledge_base")


def test_knowledge_base_chunking() -> None:
    chunks = load_knowledge_base(ROOT / "knowledge_base")
    assert len(chunks) == 8
    assert all(c.source.endswith(".md") and c.section and c.text for c in chunks)


@pytest.mark.parametrize("case", EVAL_CASES, ids=[c["id"] for c in EVAL_CASES])
def test_rag_eval_case(engine: SupportBotEngine, case: dict) -> None:
    resp = engine.answer(case["query"])
    assert resp.answered is case["expect_answered"]
    assert resp.escalated_to_human is case["expect_escalated"]
    assert case["expected_substring"].lower() in resp.answer.lower()

    if case["expected_source"]:
        assert len(resp.citations) >= 1
        assert case["expected_source"] in resp.citations[0]
        assert "[source:" in resp.answer
    else:
        assert resp.citations == []
