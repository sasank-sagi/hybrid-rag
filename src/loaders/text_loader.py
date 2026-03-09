from pathlib import Path
import tiktoken

from src.config import settings

_enc = tiktoken.get_encoding("cl100k_base")


def _chunk_text(text: str, source: str, file_type: str) -> list[dict]:
    """Split text into overlapping token-based chunks."""
    tokens = _enc.encode(text)
    chunks = []
    chunk_id = 0
    start = 0
    size = settings.chunk_size
    overlap = settings.chunk_overlap

    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = _enc.decode(chunk_tokens).strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "source": source,
                "file_type": file_type,
                "chunk_id": chunk_id,
                "page": None,
                "image_path": None,
            })
            chunk_id += 1
        if end == len(tokens):
            break
        start += size - overlap

    return chunks


def load(file_path: str) -> list[dict]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    ext = path.suffix.lower().lstrip(".")
    return _chunk_text(text, source=str(path), file_type=ext or "text")
