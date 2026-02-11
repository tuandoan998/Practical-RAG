"""
Vector indexer for embedding and storing document chunks.

This module provides indexing functionality with:
- Batch embedding generation
- ChromaDB storage
- Metadata handling
"""
from pathlib import Path
from typing import TYPE_CHECKING

import chromadb

from common.logger import get_logger
from common.schema import DocumentChunk
from embedding.embedder import Embedder

if TYPE_CHECKING:
    from config.settings import Settings

logger = get_logger(__name__)


class VectorIndexer:
    """Indexer for embedding and storing document chunks.
    
    Args:
        collection_name: Name of the ChromaDB collection.
        settings: Optional settings instance.
    """
    
    def __init__(
        self,
        collection_name: str = "tech_books",
        settings: "Settings | None" = None,
    ) -> None:
        if settings is None:
            from config.settings import get_settings
            settings = get_settings()
        
        self._settings = settings
        
        # Create persistence directory
        persist_path = settings.chroma_persist_path
        persist_path.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=str(persist_path))
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embedder = Embedder(settings=settings)
        
        logger.info(
            "VectorIndexer initialized",
            extra={"collection": collection_name},
        )

    def _clean_metadata(self, metadata: dict) -> dict:
        """Remove None values from metadata.
        
        ChromaDB only accepts primitive types.
        
        Args:
            metadata: Raw metadata dictionary.
            
        Returns:
            Cleaned metadata dictionary.
        """
        return {k: v for k, v in metadata.items() if v is not None}

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Index document chunks.
        
        Args:
            chunks: List of document chunks to index.
        """
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        clean_metadatas = [self._clean_metadata(c.metadata) for c in chunks]

        self.collection.add(
            ids=[c.id for c in chunks],
            documents=texts,
            metadatas=clean_metadatas,
            embeddings=embeddings,
        )
        logger.info("Indexed chunks", extra={"count": len(chunks)})

    def similarity_search(self, query: str, k: int = 5) -> dict:
        """Search for similar chunks.
        
        Args:
            query: Search query.
            k: Number of results.
            
        Returns:
            ChromaDB query results.
        """
        query_embedding = self.embedder.embed_texts([query])[0]
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
        )

    def list_indexed_files(self) -> list[dict]:
        """List all indexed files with metadata.
        
        Returns:
            List of unique documents with aggregated metadata.
        """
        result = self.collection.get(include=["metadatas"])
        
        if not result["ids"]:
            return []
        
        # Aggregate by document_id
        files_map: dict[str, dict] = {}
        for metadata in result["metadatas"]:
            doc_id = metadata.get("document_id", "unknown")
            if doc_id not in files_map:
                files_map[doc_id] = {
                    "document_id": doc_id,
                    "filename": metadata.get("filename"),
                    "chunk_count": 0,
                }
            files_map[doc_id]["chunk_count"] += 1
        
        return list(files_map.values())

    def delete_file(self, document_id: str) -> int:
        """Delete all chunks for a document.
        
        Args:
            document_id: The document ID to delete.
            
        Returns:
            Number of chunks deleted.
        """
        # Get existing chunks to count them
        existing = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        count = len(existing["ids"])
        
        if count > 0:
            self.collection.delete(where={"document_id": document_id})
            logger.info(
                "Deleted document chunks",
                extra={"document_id": document_id, "count": count},
            )
        
        return count

    def file_exists(self, file_hash: str) -> str | None:
        """Check if a file with the given hash already exists.
        
        Args:
            file_hash: SHA256 hash of the file content.
            
        Returns:
            document_id if file exists, None otherwise.
        """
        result = self.collection.get(
            where={"file_hash": file_hash},
            limit=1,
            include=["metadatas"],
        )
        
        if result["ids"]:
            return result["metadatas"][0].get("document_id")
        return None
