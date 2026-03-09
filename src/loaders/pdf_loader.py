from pathlib import Path
import fitz  # PyMuPDF

import tiktoken

from src.config import settings

_enc = tiktoken.get_encoding("cl100k_base")


def _chunk_text(text: str, source: str, page: int) -> list[dict]:
    tokens = _enc.encode(text)
    chunks = []
    chunk_id = 0
    start = 0
    size = settings.chunk_size
    overlap = settings.chunk_overlap

    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunk_text = _enc.decode(tokens[start:end]).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "source": source,
                "file_type": "pdf",
                "chunk_id": chunk_id,
                "page": page,
                "image_path": None,
            })
            chunk_id += 1
        if end == len(tokens):
            break
        start += size - overlap

    return chunks


def load(file_path: str) -> list[dict]:
    path = Path(file_path)
    doc = fitz.open(str(path))
    all_chunks = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        if text.strip():
            all_chunks.extend(_chunk_text(text, source=str(path), page=page_num))

    doc.close()
    return all_chunks
