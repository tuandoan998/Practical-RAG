"""
FastAPI dependency injection providers.

This module provides factory functions for injecting services into route handlers.
All dependencies are properly typed and use the centralized Settings.
"""
from typing import Annotated

from fastapi import Depends

from config.settings import Settings, get_settings
from embedding.indexer import VectorIndexer
from llm.service import LLMService
from retrieval.retriever import RetrievalService


SettingsDep = Annotated[Settings, Depends(get_settings)]

# Cached service instances (singleton pattern)
_retrieval_service: RetrievalService | None = None
_llm_service: LLMService | None = None
_vector_indexer: VectorIndexer | None = None


def get_retriever(settings: SettingsDep) -> RetrievalService:
    """Get RetrievalService dependency.
    
    Args:
        settings: Injected application settings.
        
    Returns:
        RetrievalService instance.
    """
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = RetrievalService(settings=settings)
    return _retrieval_service


def get_llm_service(settings: SettingsDep) -> LLMService:
    """Get LLMService dependency.
    
    Args:
        settings: Injected application settings.
        
    Returns:
        LLMService instance.
    """
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService(settings=settings)
    return _llm_service


def get_vector_indexer(settings: SettingsDep) -> VectorIndexer:
    """Get VectorIndexer dependency.
    
    Args:
        settings: Injected application settings.
        
    Returns:
        VectorIndexer instance.
    """
    global _vector_indexer
    if _vector_indexer is None:
        _vector_indexer = VectorIndexer(settings=settings)
    return _vector_indexer


# Type aliases for route handlers
RetrieverDep = Annotated[RetrievalService, Depends(get_retriever)]
LLMServiceDep = Annotated[LLMService, Depends(get_llm_service)]
VectorIndexerDep = Annotated[VectorIndexer, Depends(get_vector_indexer)]
