from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    SparseVectorParams,
    VectorParams,
)

from src.config import settings


def get_client() -> QdrantClient:
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        check_compatibility=False,
    )


def create_collection(client: QdrantClient, name: str | None = None) -> None:
    """Create the hybrid collection if it doesn't already exist."""
    collection_name = name or settings.qdrant_collection_name

    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        logger.info(f"Collection '{collection_name}' already exists — skipping creation.")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(size=1024, distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams()
        },
    )
    logger.info(f"Created collection '{collection_name}' with dense (1024-dim) + sparse vectors.")
