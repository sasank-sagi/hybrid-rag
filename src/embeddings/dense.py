import time

import voyageai
from loguru import logger
from tqdm import tqdm

from src.config import settings

# Free tier: 3 RPM / 10K TPM.
# At 512 tokens/chunk, 10K TPM ≈ 19 chunks/min.
# Batch of 8 + 21-second pause keeps us safely under both limits.
# With a paid account you can raise _BATCH_SIZE to 128 and remove the sleep.
_BATCH_SIZE = 8
_RATE_LIMIT_SLEEP = 21  # seconds between batches (free tier: 3 RPM)


class DenseEmbedder:
    """Wraps Voyage AI voyage-3 for asymmetric dense embeddings."""

    def __init__(self):
        self._client = voyageai.Client(api_key=settings.voyage_api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts. Returns list of 1024-dim vectors."""
        all_embeddings = []
        batches = [texts[i : i + _BATCH_SIZE] for i in range(0, len(texts), _BATCH_SIZE)]
        n = len(batches)

        for idx, batch in enumerate(tqdm(batches, desc="Dense embedding")):
            result = self._client.embed(batch, model="voyage-3", input_type="document")
            all_embeddings.extend(result.embeddings)

            # Rate-limit pause between batches (skip after last batch)
            if idx < n - 1:
                logger.debug(f"Rate-limit pause {_RATE_LIMIT_SLEEP}s ({idx+1}/{n} batches done)")
                time.sleep(_RATE_LIMIT_SLEEP)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        result = self._client.embed([text], model="voyage-3", input_type="query")
        return result.embeddings[0]
