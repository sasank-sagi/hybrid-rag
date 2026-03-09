import anthropic

from src.config import settings

_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly based on the "
    "provided context. If the answer cannot be found in the context, say: "
    "'I could not find an answer in the provided documents.' "
    "Always cite which source(s) you used."
)


def _format_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results, start=1):
        source = r.get("source", "unknown")
        page = r.get("page")
        location = f"{source}" + (f" (page {page})" if page else "")
        parts.append(f"[{i}] Source: {location}\n{r['text']}")
    return "\n\n---\n\n".join(parts)


class RAGPipeline:
    def answer(self, query: str, results: list[dict]) -> dict:
        """
        Generate a grounded answer using retrieved context.

        Returns:
            {
                "answer": str,
                "sources": list[dict]  # each result with score/source/page
            }
        """
        context = _format_context(results)
        user_message = (
            f"Context:\n{context}\n\n"
            f"Question: {query}"
        )

        response = _client.messages.create(
            model=settings.claude_model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer_text = response.content[0].text

        sources = [
            {
                "source": r.get("source", ""),
                "page": r.get("page"),
                "file_type": r.get("file_type", ""),
                "image_path": r.get("image_path"),
                "score": r.get("score"),
                "text": r["text"][:300] + "..." if len(r["text"]) > 300 else r["text"],
            }
            for r in results
        ]

        return {"answer": answer_text, "sources": sources}
