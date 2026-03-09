#!/usr/bin/env python3
"""
check_keys.py — Validate API keys and service connectivity.

Run before ingesting documents:
    python check_keys.py
"""

import sys


def _ok(msg: str):
    print(f"  \033[32m✓\033[0m {msg}")


def _fail(msg: str):
    print(f"  \033[31m✗\033[0m {msg}")


def check_env():
    print("\n[1] Environment / .env")
    try:
        from src.config import settings
        _ok(f"ANTHROPIC_API_KEY loaded ({settings.anthropic_api_key[:12]}...)")
        _ok(f"VOYAGE_API_KEY loaded ({settings.voyage_api_key[:8]}...)")
        _ok(f"Qdrant: {settings.qdrant_host}:{settings.qdrant_port}")
        return settings
    except Exception as e:
        _fail(f"Failed to load settings: {e}")
        _fail("Did you run:  cp .env.example .env  and fill in your keys?")
        sys.exit(1)


def check_anthropic(settings):
    print("\n[2] Anthropic API (Claude)")
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        resp = client.messages.create(
            model=settings.claude_model,
            max_tokens=16,
            messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        )
        reply = resp.content[0].text.strip()
        _ok(f"Claude responded: '{reply}'  (model: {settings.claude_model})")
    except Exception as e:
        _fail(f"Anthropic API error: {e}")


def check_voyage(settings):
    print("\n[3] Voyage AI (embeddings)")
    try:
        import voyageai
        client = voyageai.Client(api_key=settings.voyage_api_key)
        result = client.embed(["test"], model="voyage-3", input_type="query")
        dim = len(result.embeddings[0])
        _ok(f"Voyage AI returned embedding of dim {dim} (expected 1024)")
        if dim != 1024:
            _fail(f"Unexpected dimension {dim} — check model name")
    except Exception as e:
        _fail(f"Voyage AI error: {e}")


def check_qdrant(settings):
    print("\n[4] Qdrant (vector DB)")
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        info = client.get_collections()
        collections = [c.name for c in info.collections]
        _ok(f"Qdrant reachable — existing collections: {collections or '(none)'}")
    except Exception as e:
        _fail(f"Qdrant error: {e}")
        _fail("Is Qdrant running?  Try:  docker compose up -d")


if __name__ == "__main__":
    print("=== Hybrid RAG — API Key & Service Check ===")
    settings = check_env()
    check_anthropic(settings)
    check_voyage(settings)
    check_qdrant(settings)
    print("\nDone.\n")
