# src/retrieval/retriever.py
"""
Retrieval service for semantic search over document chunks.

This module provides the core retrieval functionality using embeddings
and vector similarity search.
"""
from typing import Any, Dict, List, TYPE_CHECKING

from common.logger import get_logger
from embedding.embedder import Embedder
from retrieval.types import RetrievedChunk, RetrievalResult
from vector_store.chroma_store import ChromaVectorStore

if TYPE_CHECKING:
    from config.settings import Settings

logger = get_logger(__name__)


class RetrievalService:
    """Service for retrieving relevant document chunks.
    
    Args:
        settings: Application settings instance.
        embedder: Optional embedder instance for testing.
        vector_store: Optional vector store instance for testing.
    """
    
    def __init__(
        self,
        settings: "Settings",
        embedder: Embedder | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder or Embedder()
        self._vector_store = vector_store or ChromaVectorStore(
            settings.chroma_collection_name
        )
        logger.info(
            "RetrievalService initialized",
            extra={"collection": settings.chroma_collection_name},
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks for a query.
        
        Args:
            query: The search query.
            top_k: Number of results to return. Defaults to settings value.
            filters: Optional metadata filters.
            
        Returns:
            RetrievalResult containing matched chunks.
            
        Raises:
            ValueError: If top_k exceeds maximum allowed value.
        """
        if top_k is None:
            top_k = self._settings.retrieval_default_top_k
            
        if top_k > self._settings.retrieval_max_top_k:
            raise ValueError(
                f"top_k cannot exceed {self._settings.retrieval_max_top_k}"
            )

        logger.debug("Retrieving chunks", extra={"query": query[:50], "top_k": top_k})
        
        query_embedding = self._embedder.embed_texts([query])[0]

        raw_results = self._vector_store.search(
            query_embedding=query_embedding,
            k=top_k,
            filters=filters,
        )

        chunks = [
            RetrievedChunk(
                id=raw_results["ids"][0][i],
                text=raw_results["documents"][0][i],
                score=raw_results["distances"][0][i],
                metadata=raw_results["metadatas"][0][i],
            )
            for i in range(len(raw_results["ids"][0]))
        ]

        logger.debug("Retrieved chunks", extra={"count": len(chunks)})
        
        return RetrievalResult(
            query=query,
            chunks=chunks,
            embedding_model=self._settings.embedding_model_name,
        )

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents.

        Returns:
            List of document metadata dicts.
        """
        return self._vector_store.list_documents()

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics.

        Returns:
            Dict with collection stats.
        """
        return self._vector_store.get_collection_stats()

