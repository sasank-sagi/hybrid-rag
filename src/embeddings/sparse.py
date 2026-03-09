import json
import math
from pathlib import Path

from rank_bm25 import BM25Okapi
from qdrant_client.models import SparseVector


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class SparseEmbedder:
    """BM25-based sparse embedder producing Qdrant SparseVectors."""

    def __init__(self):
        self._bm25: BM25Okapi | None = None
        self._vocab: dict[str, int] = {}  # term -> index
        self._idf: dict[int, float] = {}  # index -> idf score

    def fit(self, corpus: list[str]) -> None:
        """Fit BM25 on a list of document strings."""
        tokenized = [_tokenize(doc) for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)

        # Build vocab from all unique terms
        all_terms = sorted({term for doc in tokenized for term in doc})
        self._vocab = {term: idx for idx, term in enumerate(all_terms)}

        # Extract IDF scores from fitted BM25
        n_docs = len(tokenized)
        for term, idx in self._vocab.items():
            df = sum(1 for doc in tokenized if term in doc)
            # Standard BM25 IDF formula
            self._idf[idx] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)

    def save(self, path: str) -> None:
        """Persist vocab and IDF scores to JSON."""
        data = {
            "vocab": self._vocab,
            "idf": {str(k): v for k, v in self._idf.items()},
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    def load(self, path: str) -> None:
        """Load vocab and IDF scores from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self._vocab = data["vocab"]
        self._idf = {int(k): v for k, v in data["idf"].items()}

    def embed_document(self, text: str) -> SparseVector:
        """
        Embed a document using TF weights (normalized term frequency).
        Only non-zero terms are included.
        """
        tokens = _tokenize(text)
        if not tokens:
            return SparseVector(indices=[], values=[])

        tf: dict[int, float] = {}
        for token in tokens:
            idx = self._vocab.get(token)
            if idx is not None:
                tf[idx] = tf.get(idx, 0.0) + 1.0

        # Normalize by document length
        doc_len = len(tokens)
        indices = sorted(tf.keys())
        values = [tf[i] / doc_len for i in indices]
        return SparseVector(indices=indices, values=values)

    def embed_query(self, text: str) -> SparseVector:
        """
        Embed a query using IDF weights.
        Only terms present in vocabulary are included.
        """
        tokens = _tokenize(text)
        seen: dict[int, float] = {}
        for token in tokens:
            idx = self._vocab.get(token)
            if idx is not None and idx not in seen:
                seen[idx] = self._idf.get(idx, 0.0)

        indices = sorted(seen.keys())
        values = [seen[i] for i in indices]
        return SparseVector(indices=indices, values=values)
