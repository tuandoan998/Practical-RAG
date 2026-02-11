"""Schemas for ingestion API endpoints."""
from typing import Optional

from pydantic import BaseModel, field_validator


class IngestResponse(BaseModel):
    """Response from document ingestion."""
    
    status: str
    filename: str
    chunks_indexed: int
    document_id: str
    
    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        """Ensure status is uppercase."""
        return v.upper()


class IndexedFile(BaseModel):
    """Indexed file metadata."""
    
    document_id: str
    filename: Optional[str] = None
    chunk_count: int

