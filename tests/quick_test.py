#!/usr/bin/env python3
"""End-to-end query test — run after ingest."""

import time
from src.retrieval.searcher import HybridSearcher
from src.generation.rag import RAGPipeline

queries = [
    "How does RRF fusion work?",
    "What is BM25 and when does it perform better than semantic search?",
    "What are the setup requirements?",
]

searcher = HybridSearcher()
rag = RAGPipeline()

for i, q in enumerate(queries):
    if i > 0:
        time.sleep(21)  # Voyage AI free tier: 3 RPM — wait between queries
    print(f"\n{'='*60}")
    print(f"Q: {q}")
    results = searcher.search(q)
    output = rag.answer(q, results)
    print(f"A: {output['answer']}")
    print(f"   [{len(results)} chunks retrieved]")
