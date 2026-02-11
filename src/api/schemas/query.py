from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request for query endpoints."""
    
    question: str = Field(..., min_length=5)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    """Response with LLM-generated answer."""
    
    answer: str
    model: str
    tokens_used: int


class RetrievedChunkResponse(BaseModel):
    """A single retrieved chunk."""
    
    id: str
    text: str
    score: float
    metadata: Dict


class RetrievalResponse(BaseModel):
    """Response with retrieved chunks (no LLM)."""
    
    query: str
    chunks: List[RetrievedChunkResponse]
    embedding_model: str

