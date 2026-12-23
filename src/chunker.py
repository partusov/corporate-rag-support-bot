"""Markdown knowledge-base chunker preserving document and section metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    section: str
    text: str


def chunk_markdown(content: str, source: str) -> list[DocumentChunk]:
    """Split a Markdown document by level-2 headings (## ) into retrievable chunks."""
    chunks: list[DocumentChunk] = []
    current_section = "Общие положения"
    buffer: list[str] = []

    def flush(idx: int) -> None:
        body = "\n".join(buffer).strip()
        if body:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}#{idx}",
                    source=source,
                    section=current_section,
                    text=body,
                )
            )

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            flush(len(chunks) + 1)
            current_section = stripped[3:].strip()
            buffer = []
        elif stripped.startswith("# "):
            continue
        else:
            buffer.append(line)

    flush(len(chunks) + 1)
    return chunks


def load_knowledge_base(kb_dir: Path | str) -> list[DocumentChunk]:
    """Load and chunk all Markdown files in a knowledge-base directory."""
    kb_path = Path(kb_dir)
    all_chunks: list[DocumentChunk] = []
    for md_file in sorted(kb_path.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(content, source=md_file.name))
    return all_chunks
