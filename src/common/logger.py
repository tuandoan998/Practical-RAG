"""
Structured logging configuration.

This module provides production-grade logging with:
- JSON structured output for log aggregation
- Request ID correlation
- Configurable log levels
"""
import logging
import sys
from typing import Any

from config.settings import get_settings


class StructuredFormatter(logging.Formatter):
    """JSON-like structured log formatter."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured output.
        
        Args:
            record: Log record to format.
            
        Returns:
            Formatted log string.
        """
        log_data: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
            
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id
            
        # Format as key=value pairs for readability in dev, JSON in prod
        settings = get_settings()
        if settings.debug:
            return f"[{log_data['timestamp']}] {log_data['level']:8} | {log_data['logger']} | {log_data['message']}"
        
        import json
        return json.dumps(log_data)


def setup_logging() -> None:
    """Configure application logging.
    
    Sets up structured logging with appropriate handlers and formatters.
    """
    settings = get_settings()
    level = logging.DEBUG if settings.debug else logging.INFO
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler with structured formatter
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(console_handler)
    
    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance.
    
    Args:
        name: Logger name, typically __name__.
        
    Returns:
        Configured logger instance.
    """
    return logging.getLogger(name)
