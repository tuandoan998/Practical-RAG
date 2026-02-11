"""
Pytest configuration and fixtures.

Provides fixtures for:
- FastAPI test client
- Mocked services
- Settings override
"""
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings, get_settings


@pytest.fixture
def mock_settings() -> Settings:
    """Create mock settings for testing."""
    return Settings(
        openai_api_key="sk-test-key",  # type: ignore[arg-type]
        debug=True,
    )


@pytest.fixture
def app(mock_settings: Settings) -> Generator:
    """Create test application with overridden settings."""
    from api.main import create_app
    
    def get_test_settings() -> Settings:
        return mock_settings
    
    with patch("config.settings.get_settings", get_test_settings):
        test_app = create_app()
        yield test_app


@pytest.fixture
def client(app) -> Generator[TestClient, None, None]:
    """Create test client."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def mock_retriever() -> MagicMock:
    """Create mocked retrieval service."""
    return MagicMock()


@pytest.fixture
def mock_llm_service() -> MagicMock:
    """Create mocked LLM service."""
    return MagicMock()
