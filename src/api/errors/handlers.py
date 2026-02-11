"""
Global exception handlers for FastAPI.

This module provides centralized error handling with:
- Consistent error response format
- Logging of all errors
- Mapping of internal errors to HTTP status codes
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from common.logger import get_logger

logger = get_logger(__name__)


class APIError(Exception):
    """Base API error with status code and message."""
    
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_code: str = "INTERNAL_ERROR",
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)


class NotFoundError(APIError):
    """Resource not found error."""
    
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(message, status_code=404, error_code="NOT_FOUND")


class ValidationAPIError(APIError):
    """Validation error."""
    
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400, error_code="VALIDATION_ERROR")


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers.
    
    Args:
        app: FastAPI application instance.
    """
    
    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        logger.warning(
            "API error",
            extra={
                "error_code": exc.error_code,
                "status_code": exc.status_code,
                "message": exc.message,
                "path": str(request.url),
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                }
            },
        )

    @app.exception_handler(ValidationError)
    async def validation_error_handler(
        request: Request, exc: ValidationError
    ) -> JSONResponse:
        logger.warning("Validation error", extra={"errors": exc.errors()})
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": exc.errors(),
                }
            },
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", extra={"path": str(request.url)})
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred",
                }
            },
        )
