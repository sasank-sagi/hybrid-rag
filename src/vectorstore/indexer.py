import uuid

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector

from src.config import settings

_BATCH_SIZE = 100


def upsert_chunks(
    client: QdrantClient,
    chunks: list[dict],
    dense_vecs: list[list[float]],
    sparse_vecs: list[SparseVector],
    collection_name: str | None = None,
) -> None:
    """Build PointStructs and upsert in batches."""
    name = collection_name or settings.qdrant_collection_name

    points = []
    for chunk, dense, sparse in zip(chunks, dense_vecs, sparse_vecs):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector={
                "dense": dense,
                "sparse": sparse,
            },
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "file_type": chunk["file_type"],
                "chunk_id": chunk["chunk_id"],
                "page": chunk.get("page"),
                "image_path": chunk.get("image_path"),
            },
        )
        points.append(point)

    total = len(points)
    for i in range(0, total, _BATCH_SIZE):
        batch = points[i : i + _BATCH_SIZE]
        client.upsert(collection_name=name, points=batch)
        logger.info(f"Upserted {min(i + _BATCH_SIZE, total)}/{total} points")
