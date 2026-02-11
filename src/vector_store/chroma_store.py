"""
ChromaDB vector store for semantic search.

This module provides ChromaDB integration with:
- Configurable persistence
- Collection management
- Similarity search
- Document listing
"""
from typing import Any, Dict, List, TYPE_CHECKING

import chromadb

from common.logger import get_logger

if TYPE_CHECKING:
    from config.settings import Settings

logger = get_logger(__name__)


class ChromaVectorStore:
    """ChromaDB vector store wrapper.
    
    Args:
        collection_name: Name of the collection to use.
        settings: Optional settings instance.
    """
    
    def __init__(
        self,
        collection_name: str,
        settings: "Settings | None" = None,
    ) -> None:
        if settings is None:
            from config.settings import get_settings
            settings = get_settings()
        
        persist_path = settings.chroma_persist_path
        persist_path.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=str(persist_path))
        self.collection = self.client.get_collection(collection_name)
        logger.debug(
            "ChromaVectorStore initialized",
            extra={"collection": collection_name, "path": str(persist_path)},
        )

    def search(
        self,
        query_embedding: list[float],
        k: int,
        filters: dict | None = None,
    ) -> dict:
        """Search for similar vectors.
        
        Args:
            query_embedding: Query vector.
            k: Number of results.
            filters: Optional metadata filters.
            
        Returns:
            ChromaDB query results.
        """
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filters,
        )

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all unique indexed documents with chunk counts.

        Returns:
            List of dicts with keys: file_name, file_hash, chunk_count.
        """
        results = self.collection.get(include=["metadatas"])
        metadatas: List[Dict[str, Any]] = results.get("metadatas", [])

        doc_map: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if meta is None:
                continue
            file_name = meta.get("file_name", "unknown")
            if file_name not in doc_map:
                doc_map[file_name] = {
                    "file_name": file_name,
                    "file_hash": meta.get("file_hash"),
                    "chunk_count": 0,
                }
            doc_map[file_name]["chunk_count"] += 1

        documents = sorted(doc_map.values(), key=lambda d: d["file_name"])
        logger.debug("Listed documents", extra={"count": len(documents)})
        return documents

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics.

        Returns:
            Dict with total_chunks and collection_name.
        """
        return {
            "collection_name": self.collection.name,
            "total_chunks": self.collection.count(),
        }
