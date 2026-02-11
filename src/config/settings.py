"""
Centralized application settings using pydantic-settings.

This module provides type-safe configuration management with:
- Environment variable loading
- Validation
- Default values
- Caching via lru_cache
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    """Find project root by searching up from current file location."""
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / ".env").exists() or (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return Path(__file__).resolve().parent.parent.parent


def _find_env_file() -> Path | None:
    """Find .env file by searching up from current file location."""
    root = _find_project_root()
    env_path = root / ".env"
    return env_path if env_path.exists() else None


# Computed at module load
PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    """Application settings loaded from environment variables.
    
    Attributes:
        app_name: Application name for logging and identification.
        debug: Enable debug mode for verbose logging.
        openai_api_key: OpenAI API key (stored securely).
        openai_model: Model name for LLM generation.
        openai_temperature: Temperature for LLM responses.
        openai_max_tokens: Maximum tokens for LLM responses.
        openai_timeout_seconds: Timeout for OpenAI API calls.
        chroma_collection_name: ChromaDB collection name.
        chroma_persist_dir: Persistence directory for ChromaDB.
        embedding_model_name: OpenAI embedding model name.
        retrieval_default_top_k: Default number of results to retrieve.
        retrieval_max_top_k: Maximum allowed top_k value.
    """
    
    model_config = SettingsConfigDict(
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Application
    app_name: str = Field(default="LLM RAG API", description="Application name")
    debug: bool = Field(default=False, description="Enable debug mode")
    
    # Data directories (computed from project root)
    @property
    def project_root(self) -> Path:
        """Get project root directory."""
        return PROJECT_ROOT
    
    @property
    def data_dir(self) -> Path:
        """Get data directory path."""
        return PROJECT_ROOT / "data"
    
    @property
    def raw_data_dir(self) -> Path:
        """Get raw data directory path."""
        return self.data_dir / "tech_books"
    
    @property
    def processed_data_dir(self) -> Path:
        """Get processed data directory path."""
        return self.data_dir / "processed"

    @property
    def uploaded_docs_dir(self) -> Path:
        """Get uploaded docs directory path."""
        return self.data_dir / "uploaded_docs"
    
    # OpenAI
    openai_api_key: SecretStr = Field(..., description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model")
    openai_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    openai_max_tokens: int = Field(default=800, ge=1, le=4096)
    openai_timeout_seconds: int = Field(default=30, ge=1)
    
    # ChromaDB
    chroma_collection_name: str = Field(default="tech_books")
    chroma_persist_dir: str | None = Field(default=None)
    
    @property
    def chroma_persist_path(self) -> Path:
        """Get ChromaDB persistence path."""
        if self.chroma_persist_dir:
            return Path(self.chroma_persist_dir)
        return self.data_dir / "chroma_db"
    
    # Embedding
    embedding_model_name: str = Field(default="text-embedding-3-small")
    
    # Retrieval
    retrieval_default_top_k: int = Field(default=5, ge=1)
    retrieval_max_top_k: int = Field(default=20, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings.
    
    Returns:
        Settings: Application settings instance.
    """
    return Settings()
