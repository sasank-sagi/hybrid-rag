from qdrant_client import QdrantClient
from qdrant_client.models import (
    Fusion,
    FusionQuery,
    Prefetch,
    SparseVector,
)

from src.config import settings
from src.embeddings.dense import DenseEmbedder
from src.embeddings.sparse import SparseEmbedder
from src.vectorstore.client import get_client


class HybridSearcher:
    """
    Hybrid retrieval using Qdrant's native RRF fusion.

    Pipeline:
      1. Dense embed query with Voyage AI (query input_type)
      2. Sparse embed query with BM25 IDF weights
      3. Prefetch top_k*4 candidates from each vector space
      4. Fuse with RRF → return top_k results
    """

    def __init__(self, sparse_vocab_path: str = "sparse_vocab.json"):
        self._client: QdrantClient = get_client()
        self._dense = DenseEmbedder()
        self._sparse = SparseEmbedder()
        self._sparse.load(sparse_vocab_path)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or settings.top_k
        prefetch_limit = k * 4

        dense_vec: list[float] = self._dense.embed_query(query)
        sparse_vec: SparseVector = self._sparse.embed_query(query)

        results = self._client.query_points(
            collection_name=settings.qdrant_collection_name,
            prefetch=[
                Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=prefetch_limit,
                ),
                Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=k,
            with_payload=True,
        )

        hits = []
        for point in results.points:
            payload = point.payload or {}
            hits.append({
                "score": point.score,
                "text": payload.get("text", ""),
                "source": payload.get("source", ""),
                "file_type": payload.get("file_type", ""),
                "page": payload.get("page"),
                "image_path": payload.get("image_path"),
                "chunk_id": payload.get("chunk_id"),
            })

        return hits
