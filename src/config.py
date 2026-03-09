from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # API keys
    anthropic_api_key: str = Field(..., env="ANTHROPIC_API_KEY")
    voyage_api_key: str = Field(..., env="VOYAGE_API_KEY")

    # Qdrant
    qdrant_host: str = Field("localhost", env="QDRANT_HOST")
    qdrant_port: int = Field(6333, env="QDRANT_PORT")
    qdrant_collection_name: str = Field("hybrid_rag", env="QDRANT_COLLECTION_NAME")

    # Chunking
    chunk_size: int = Field(512, env="CHUNK_SIZE")
    chunk_overlap: int = Field(64, env="CHUNK_OVERLAP")

    # Retrieval
    top_k: int = Field(6, env="TOP_K")

    # Claude model
    claude_model: str = Field("claude-opus-4-6", env="CLAUDE_MODEL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
