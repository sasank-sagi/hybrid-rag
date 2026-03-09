from pathlib import Path
import docx
import tiktoken

from src.config import settings

_enc = tiktoken.get_encoding("cl100k_base")


def _chunk_text(text: str, source: str) -> list[dict]:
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
                "file_type": "docx",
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
    document = docx.Document(str(path))
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    return _chunk_text(text, source=str(path))
