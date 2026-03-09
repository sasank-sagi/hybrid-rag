import base64
from pathlib import Path

import anthropic

from src.config import settings

_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

_VISION_PROMPT = (
    "Describe this image in detail. Include all visible text, numbers, labels, "
    "table data, chart values, layout structure, and any other information present. "
    "Be thorough so the description can stand in for the image in a search system."
)

_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def load(file_path: str) -> list[dict]:
    path = Path(file_path)
    suffix = path.suffix.lower()
    media_type = _MEDIA_TYPES.get(suffix, "image/png")

    image_data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")

    response = _client.messages.create(
        model=settings.claude_model,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {"type": "text", "text": _VISION_PROMPT},
                ],
            }
        ],
    )

    description = response.content[0].text

    return [
        {
            "text": description,
            "source": str(path),
            "file_type": "image",
            "chunk_id": 0,
            "page": None,
            "image_path": str(path),
        }
    ]
