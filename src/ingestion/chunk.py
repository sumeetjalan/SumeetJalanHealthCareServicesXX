"""Step 2: entity-aware semantic chunking (500 tokens / 50 overlap).

- Splits on section headers first so headers are preserved on every chunk.
- Tables (consecutive lines starting with '|') are atomic blocks and are never
  split mid-table, so dosage tables stay with their adjacent warnings.
- Overlap is applied at token level between consecutive chunks of a section.
"""
from __future__ import annotations

import re
from functools import lru_cache

import tiktoken

from src.config import settings
from src.ingestion.models import Chunk

HEADER_RE = re.compile(r"^(#{1,4}\s+.+|[A-Z][A-Z0-9 /&\-]{4,}:?)$")


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding(settings.tiktoken_encoding)


def count_tokens(text: str) -> int:
    return len(_enc().encode(text))


def _sections(text: str) -> list[tuple[str, str]]:
    """Return [(header, body)] preserving header text."""
    out: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        if HEADER_RE.match(line.strip()):
            out.append((line.strip().lstrip("# ").strip(), []))
        else:
            out[-1][1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in out if "\n".join(b).strip()]


def _blocks(body: str) -> list[str]:
    """Paragraph blocks; consecutive table rows form a single atomic block."""
    blocks, cur, in_table = [], [], False
    for line in body.splitlines():
        is_tbl = line.lstrip().startswith("|")
        if (not line.strip()) or (is_tbl != in_table and cur):
            if cur:
                blocks.append("\n".join(cur))
                cur = []
        if line.strip():
            cur.append(line)
            in_table = is_tbl
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def chunk_document(doc_id: str, text: str, size: int | None = None,
                   overlap: int | None = None) -> list[Chunk]:
    size = size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    enc = _enc()
    chunks: list[Chunk] = []

    def emit(section: str, body: str):
        header = f"[{section}] " if section else ""
        full = header + body
        chunks.append(Chunk(
            chunk_id=f"{doc_id}#c{len(chunks):03d}", doc_id=doc_id, section=section,
            text=full, token_count=len(enc.encode(full)),
        ))

    for section, body in _sections(text):
        budget = size - len(enc.encode(f"[{section}] "))
        cur: list[str] = []
        cur_tok = 0
        for block in _blocks(body):
            bt = len(enc.encode(block))
            if bt > budget:  # oversized block: hard split on tokens (tables kept whole if <= budget)
                if cur:
                    emit(section, "\n\n".join(cur)); cur, cur_tok = [], 0
                ids = enc.encode(block)
                step = max(1, budget - overlap)
                for i in range(0, len(ids), step):
                    emit(section, enc.decode(ids[i:i + budget]))
                    if i + budget >= len(ids):
                        break
                continue
            if cur_tok + bt > budget and cur:
                prev = "\n\n".join(cur)
                emit(section, prev)
                # token-level overlap tail carried into next chunk
                tail = enc.decode(enc.encode(prev)[-overlap:]) if overlap else ""
                cur, cur_tok = ([tail] if tail else []), (overlap if tail else 0)
            cur.append(block)
            cur_tok += bt
        if cur:
            emit(section, "\n\n".join(cur))
    return chunks
