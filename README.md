# Corporate RAG Support Bot

Production-ready template for a **corporate Telegram support bot on RAG** with:
- Markdown knowledge-base chunking with document & section metadata
- Local BM25 retrieval with relevance threshold (`min_score`) + extension interface for vector embeddings
- **Strict source citations** (`[source: file | section]`)
- **Anti-hallucination guardrails** & automatic escalation to a human operator when confidence is below threshold
- Automated RAG evaluation suite (`pytest`, zero API keys required)

---

## Architecture

```mermaid
flowchart LR
  User[Employee in Telegram] --> TG[Telegram Handler<br/>TELEGRAM_BOT_TOKEN]
  TG --> Engine[SupportBotEngine]
  KB[(Knowledge Base<br/>Markdown Docs)] --> Chunk[Markdown Chunker]
  Chunk --> Ret[BM25 Retriever<br/>+ Vector Extension Point]
  Engine --> Ret
  Ret --> Gate{Score >= min_score?}
  Gate -->|Yes| Ans[Grounded Answer +<br/>Source Citation]
  Gate -->|No / Out-of-domain| Esc[Escalate to Human Operator<br/>No Hallucination]
```

---

## Project Structure

```text
corporate-rag-support-bot/
├── knowledge_base/              # Sample anonymized corporate policies (Markdown)
│   ├── it_access.md
│   ├── business_trips.md
│   ├── vacations.md
│   └── it_support.md
├── src/
│   ├── chunker.py               # Heading-based Markdown chunker with metadata
│   ├── retriever.py             # BM25 retriever with threshold & vector extension interface
│   ├── bot_engine.py            # Grounded answer generator + anti-hallucination escalation
│   └── telegram_handler.py      # Telegram Bot API integration (env-only token)
├── evals/
│   └── rag_eval_cases.json      # In-domain + out-of-domain anti-hallucination eval cases
├── tests/
│   └── test_rag_evals.py        # Automated pytest suite
└── requirements.txt
```

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run RAG + anti-hallucination evals locally
pytest -v

# Run CLI demo
python3 -m src.bot_engine
```

To connect to Telegram, export `TELEGRAM_BOT_TOKEN` in your environment and run `python3 -m src.telegram_handler`.

---

## Author

[Artem Partusov](https://github.com/partusov) · AI Product Manager & Head of AI Transformation
