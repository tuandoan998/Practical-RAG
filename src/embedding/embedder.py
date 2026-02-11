"""
Embedding service for generating text embeddings via OpenAI.

This module provides embedding functionality with:
- Lazy client initialization
- Configurable model via Settings
"""
from typing import TYPE_CHECKING

from openai import OpenAI

from common.logger import get_logger

if TYPE_CHECKING:
    from config.settings import Settings

logger = get_logger(__name__)


class Embedder:
    """Service for generating text embeddings.
    
    Args:
        settings: Optional settings instance. Uses get_settings() if not provided.
        client: Optional OpenAI client for testing.
    """
    
    def __init__(
        self,
        settings: "Settings | None" = None,
        client: OpenAI | None = None,
    ) -> None:
        if settings is None:
            from config.settings import get_settings
            settings = get_settings()
        
        self._settings = settings
        self._client = client or OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
        )
        self._model = settings.embedding_model_name
        logger.debug("Embedder initialized", extra={"model": self._model})

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed.
            
        Returns:
            List of embedding vectors.
        """
        response = self._client.embeddings.create(
            model=self._model,
            input=texts,
        )
        return [item.embedding for item in response.data]
