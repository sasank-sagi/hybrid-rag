#!/usr/bin/env python3
"""
ingest.py — CLI to load, embed, and index documents into Qdrant.

Usage:
    python ingest.py --files doc.pdf report.docx image.png notes.txt
"""

import argparse
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import SparseEmbedder
from src.vectorstore.client import create_collection, get_client
from src.vectorstore.indexer import upsert_chunks

_SPARSE_VOCAB_PATH = "sparse_vocab.json"

_LOADERS = {
    ".txt": "text",
    ".md": "text",
    ".csv": "text",
    ".pdf": "pdf",
    ".docx": "docx",
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".gif": "image",
    ".webp": "image",
}


def _load_file(file_path: str) -> list[dict]:
    suffix = Path(file_path).suffix.lower()
    loader_type = _LOADERS.get(suffix)

    if loader_type == "text":
        from src.loaders.text_loader import load
    elif loader_type == "pdf":
        from src.loaders.pdf_loader import load
    elif loader_type == "docx":
        from src.loaders.docx_loader import load
    elif loader_type == "image":
        from src.loaders.image_loader import load
    else:
        logger.warning(f"Unsupported file type '{suffix}' for {file_path} — skipping.")
        return []

    logger.info(f"Loading {file_path} ...")
    return load(file_path)


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into hybrid RAG.")
    parser.add_argument("--files", nargs="+", required=True, help="File paths to ingest")
    args = parser.parse_args()

    # ── 1. Load all files into chunks ────────────────────────────────────────
    all_chunks: list[dict] = []
    for fp in args.files:
        chunks = _load_file(fp)
        logger.info(f"  → {len(chunks)} chunks from {fp}")
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.error("No chunks produced — nothing to index.")
        return

    logger.info(f"Total chunks: {len(all_chunks)}")

    # ── 2. Fit BM25 sparse embedder on full corpus ────────────────────────────
    logger.info("Fitting BM25 sparse embedder ...")
    sparse = SparseEmbedder()
    sparse.fit([c["text"] for c in all_chunks])
    sparse.save(_SPARSE_VOCAB_PATH)
    logger.info(f"Sparse vocab saved to {_SPARSE_VOCAB_PATH}")

    # ── 3. Dense embeddings (Voyage AI) ──────────────────────────────────────
    logger.info("Computing dense embeddings (Voyage AI) ...")
    dense = DenseEmbedder()
    texts = [c["text"] for c in all_chunks]
    dense_vecs = dense.embed_documents(texts)
    logger.info(f"Dense embeddings: {len(dense_vecs)} vectors of dim {len(dense_vecs[0])}")

    # ── 4. Sparse embeddings ──────────────────────────────────────────────────
    logger.info("Computing sparse embeddings (BM25) ...")
    sparse_vecs = [sparse.embed_document(c["text"]) for c in tqdm(all_chunks)]

    # ── 5. Connect to Qdrant and create collection ────────────────────────────
    logger.info("Connecting to Qdrant ...")
    client = get_client()
    create_collection(client)

    # ── 6. Upsert into Qdrant ─────────────────────────────────────────────────
    logger.info("Upserting points into Qdrant ...")
    upsert_chunks(client, all_chunks, dense_vecs, sparse_vecs)

    logger.success(f"Done! {len(all_chunks)} chunks indexed successfully.")


if __name__ == "__main__":
    main()
