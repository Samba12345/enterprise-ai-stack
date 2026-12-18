"""L4 Document Parsing & Chunking (IBM Docling with zero-dependency Markdown/text fallback)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParsedChunk:
    """Chunk produced by Docling or Markdown/text fallback."""

    doc_id: str
    chunk_index: int
    title: str
    content: str


def _docling_extract_markdown(file_path: Path) -> str | None:
    """Attempt parsing via IBM Docling when installed."""
    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        return str(result.document.export_to_markdown())
    except Exception:
        return None


def chunk_markdown(
    *,
    doc_id: str,
    title: str,
    text: str,
    max_chars: int = 480,
    overlap_chars: int = 60,
) -> list[ParsedChunk]:
    """Split Markdown or plain text cleanly by headings/paragraphs into bounded chunks."""
    sections = re.split(r"\n(?=#{1,3}\s+)", text.strip())
    chunks: list[ParsedChunk] = []
    idx = 0

    for section in sections:
        clean = section.strip()
        if not clean:
            continue
        if len(clean) <= max_chars:
            chunks.append(ParsedChunk(doc_id=doc_id, chunk_index=idx, title=title, content=clean))
            idx += 1
            continue

        start = 0
        while start < len(clean):
            end = min(len(clean), start + max_chars)
            piece = clean[start:end].strip()
            if piece:
                chunks.append(
                    ParsedChunk(doc_id=doc_id, chunk_index=idx, title=title, content=piece)
                )
                idx += 1
            if end >= len(clean):
                break
            start = max(start + 1, end - overlap_chars)

    return chunks


def parse_document(
    *,
    doc_id: str,
    title: str,
    content: str | None = None,
    file_path: str | Path | None = None,
    max_chars: int = 480,
) -> list[ParsedChunk]:
    """Parse raw text or file via IBM Docling (with deterministic Markdown/text fallback)."""
    raw_text = content or ""
    if file_path is not None:
        path = Path(file_path)
        docling_md = _docling_extract_markdown(path)
        raw_text = docling_md if docling_md is not None else path.read_text(encoding="utf-8")

    return chunk_markdown(doc_id=doc_id, title=title, text=raw_text, max_chars=max_chars)
