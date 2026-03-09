import voyageai

from src.config import settings

# Voyage AI batch limit
_BATCH_SIZE = 128


class DenseEmbedder:
    """Wraps Voyage AI voyage-3 for asymmetric dense embeddings."""

    def __init__(self):
        self._client = voyageai.Client(api_key=settings.voyage_api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts. Returns list of 1024-dim vectors."""
        all_embeddings = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            result = self._client.embed(batch, model="voyage-3", input_type="document")
            all_embeddings.extend(result.embeddings)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        result = self._client.embed([text], model="voyage-3", input_type="query")
        return result.embeddings[0]
