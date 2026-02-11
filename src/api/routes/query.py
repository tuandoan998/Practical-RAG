"""
Query endpoint for RAG-based question answering.

This module provides:
1. Full Q&A endpoint (retrieval + LLM)
2. Retrieval-only endpoint (no LLM)
"""
from fastapi import APIRouter, HTTPException

from api.deps import LLMServiceDep, RetrieverDep
from api.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrievalResponse,
    RetrievedChunkResponse,
)
from common.logger import get_logger
from llm.types import LLMContextChunk, LLMRequest

logger = get_logger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/chat", response_model=QueryResponse)
def query_llm(
    payload: QueryRequest,
    retriever: RetrieverDep,
    llm: LLMServiceDep,
) -> QueryResponse:
    """Answer a question using RAG.
    
    Args:
        payload: Query request with question and optional top_k.
        retriever: Injected retrieval service.
        llm: Injected LLM service.
        
    Returns:
        QueryResponse with generated answer.
        
    Raises:
        HTTPException: On processing errors.
    """
    try:
        logger.info("Processing query", extra={"question": payload.question[:50]})
        
        retrieval_result = retriever.retrieve(
            query=payload.question,
            top_k=payload.top_k,
        )

        context = [
            LLMContextChunk(
                id=c.id,
                text=c.text,
                metadata=c.metadata,
            )
            for c in retrieval_result.chunks
        ]

        response = llm.generate(
            LLMRequest(
                query=payload.question,
                context=context,
            )
        )

        logger.info("Query processed", extra={"tokens_used": response.tokens_used})
        
        return QueryResponse(
            answer=response.answer,
            model=response.model,
            tokens_used=response.tokens_used,
        )

    except ValueError as e:
        logger.warning("Validation error", extra={"error": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Query processing failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/retrieve", response_model=RetrievalResponse)
def retrieve_chunks(
    payload: QueryRequest,
    retriever: RetrieverDep,
) -> RetrievalResponse:
    """Retrieve relevant chunks without calling the LLM.
    
    Useful for debugging and inspecting the retrieval pipeline.
    
    Args:
        payload: Query request with question and optional top_k.
        retriever: Injected retrieval service.
        
    Returns:
        RetrievalResponse with matched chunks.
        
    Raises:
        HTTPException: On processing errors.
    """
    try:
        logger.info("Retrieving chunks", extra={"question": payload.question[:50]})
        
        retrieval_result = retriever.retrieve(
            query=payload.question,
            top_k=payload.top_k,
        )

        chunks = [
            RetrievedChunkResponse(
                id=c.id,
                text=c.text,
                score=c.score,
                metadata=c.metadata,
            )
            for c in retrieval_result.chunks
        ]

        logger.info("Chunks retrieved", extra={"count": len(chunks)})
        
        return RetrievalResponse(
            query=payload.question,
            chunks=chunks,
            embedding_model=retrieval_result.embedding_model,
        )

    except ValueError as e:
        logger.warning("Validation error", extra={"error": str(e)})
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

