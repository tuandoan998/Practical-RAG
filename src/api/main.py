"""
FastAPI application entry point.

This module creates and configures the FastAPI application with:
- Lifespan management for startup/shutdown
- Router registration
- Logging setup
- Global exception handlers
"""
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from api.errors.handlers import register_exception_handlers
from api.routes import health, ingest, query
from common.logger import get_logger, setup_logging
from config.settings import get_settings


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan manager.
    
    Handles startup and shutdown events.
    
    Args:
        app: FastAPI application instance.
        
    Yields:
        None
    """
    # Startup
    setup_logging()
    settings = get_settings()
    logger.info(
        "Application starting",
        extra={"app_name": settings.app_name, "debug": settings.debug},
    )
    
    yield
    
    # Shutdown
    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Create and configure FastAPI application.
    
    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()
    
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan,
    )

    # Register exception handlers
    register_exception_handlers(app)
    
    # Register routers
    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(query.router)

    return app


app = create_app()
