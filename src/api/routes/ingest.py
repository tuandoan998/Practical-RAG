"""
Ingestion endpoint for document processing.

This module provides:
1. File upload endpoint for various document formats
2. Automatic document parsing using Docling
3. Chunking and indexing into vector store
4. File listing and deletion
5. Duplicate detection
"""
import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.deps import VectorIndexerDep
from api.schemas.ingest import IndexedFile, IngestResponse
from common.logger import get_logger
from common.schema import DocumentChunk
from ingestion.ingestor import DoclingIngestor

logger = get_logger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])

# Initialize ingestor (stateless, can be module-level)
ingestor = DoclingIngestor()

SUPPORTED_FORMATS = {".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".doc", ".ppt", ".xls"}


def _calculate_file_hash(content: bytes) -> str:
    """Calculate SHA256 hash of file content."""
    return hashlib.sha256(content).hexdigest()


@router.get("/files", response_model=List[IndexedFile])
def list_indexed_files(indexer: VectorIndexerDep) -> List[IndexedFile]:
    """List all indexed files.
    
    Returns:
        List of indexed files with metadata.
    """
    files = indexer.list_indexed_files()
    return [IndexedFile(**f) for f in files]


@router.delete("/files/{document_id}")
def delete_file(document_id: str, indexer: VectorIndexerDep) -> dict:
    """Delete an indexed file and all its chunks.
    
    Args:
        document_id: The document ID to delete.
        indexer: Injected vector indexer.
        
    Returns:
        Deletion status with chunk count.
        
    Raises:
        HTTPException: If document not found.
    """
    count = indexer.delete_file(document_id)
    
    if count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found"
        )
    
    return {
        "status": "DELETED",
        "document_id": document_id,
        "chunks_deleted": count
    }


@router.post("/", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    indexer: VectorIndexerDep = None,
) -> IngestResponse:
    """Ingest a document file.
    
    Supports: PDF, DOCX, PPTX, XLSX, TXT
    
    Args:
        file: Uploaded document file.
        indexer: Injected vector indexer (singleton).
        
    Returns:
        Ingestion status with chunk count.
        
    Raises:
        HTTPException: On processing errors or duplicate file.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    # Validate file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_ext}. Supported: {', '.join(SUPPORTED_FORMATS)}"
        )
    
    try:
        # Read file content
        content = await file.read()
        
        # Calculate hash for duplicate detection
        file_hash = _calculate_file_hash(content)
        
        # Check for duplicates
        existing_doc_id = indexer.file_exists(file_hash)
        if existing_doc_id:
            logger.info(
                "Duplicate file detected",
                extra={"uploaded_file": file.filename, "existing_id": existing_doc_id}
            )
            raise HTTPException(
                status_code=409,
                detail=f"File already indexed as '{existing_doc_id}'"
            )
        
        logger.info("Processing file upload", extra={"uploaded_file": file.filename})
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            # Use Docling to parse and chunk the document
            raw_chunks = ingestor.parse_document(tmp_path)
            
            # Use file hash as document_id (content-addressable)
            document_id = file_hash
            
            # Convert to DocumentChunk schema
            chunks = [
                DocumentChunk(
                    id=f"{document_id}_{chunk_data['metadata'].get('chunk_id', i)}_{uuid.uuid4().hex[:8]}",
                    text=chunk_data["text"],
                    metadata={
                        **chunk_data["metadata"],  # Unpack first so we can overwrite/ensure our keys
                        "document_id": document_id,
                        "filename": file.filename,
                        "file_hash": file_hash,
                    }
                )
                for i, chunk_data in enumerate(raw_chunks)
            ]
            
            # Index chunks into vector store
            indexer.index_chunks(chunks)
            
            logger.info(
                "Document ingested successfully",
                extra={
                    "uploaded_file": file.filename,
                    "chunks": len(chunks),
                    "document_id": document_id
                }
            )
            
            return IngestResponse(
                status="SUCCESS",
                filename=file.filename,
                chunks_indexed=len(chunks),
                document_id=document_id
            )
        
        finally:
            # Clean up temporary file
            Path(tmp_path).unlink(missing_ok=True)

    except HTTPException:
        raise
    except ValueError as e:
        logger.warning("Validation error during ingestion", extra={"error": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}") from e

