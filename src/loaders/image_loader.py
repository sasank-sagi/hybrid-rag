import base64
import io
from pathlib import Path

import anthropic
from PIL import Image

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

_MAX_BYTES = 4 * 1024 * 1024  # 4 MB — stay under Claude's 5 MB limit


def _prepare_image(path: Path) -> tuple[bytes, str]:
    """Return (image_bytes, media_type), resizing/compressing if over the limit."""
    raw = path.read_bytes()
    suffix = path.suffix.lower()
    media_type = _MEDIA_TYPES.get(suffix, "image/png")

    if len(raw) <= _MAX_BYTES:
        return raw, media_type

    # Resize down until under limit
    img = Image.open(path).convert("RGB")
    quality = 85
    scale = 0.9
    while True:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        if len(data) <= _MAX_BYTES:
            return data, "image/jpeg"
        # Shrink dimensions and try again
        w, h = img.size
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        quality = max(quality - 5, 40)


def load(file_path: str) -> list[dict]:
    path = Path(file_path)
    image_bytes, media_type = _prepare_image(path)
    image_data = base64.standard_b64encode(image_bytes).decode("utf-8")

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
