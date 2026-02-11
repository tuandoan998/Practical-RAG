"""Tests for ingestion endpoint."""
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.deps import get_vector_indexer
from ingestion.ingestor import DoclingIngestor


@pytest.fixture
def mock_indexer():
    """Create a mock VectorIndexer."""
    indexer = MagicMock()
    indexer.index_chunks.return_value = None
    indexer.file_exists.return_value = None
    return indexer


@pytest.fixture
def override_deps(app, mock_indexer):
    """Override FastAPI dependencies."""
    app.dependency_overrides[get_vector_indexer] = lambda: mock_indexer
    yield
    app.dependency_overrides.clear()


import hashlib

# ... imports ...

def test_ingest_pdf_file(client: TestClient, override_deps, mock_indexer):
    """Test ingesting a PDF file."""
    # Mock the ingestor global variable in the route module
    with patch("api.routes.ingest.ingestor") as mock_ingestor:
        # Create a fake PDF file
        file_content = b"%PDF-1.4 fake pdf content"
        expected_hash = hashlib.sha256(file_content).hexdigest()
        
        # Setup mock responses
        mock_ingestor.parse_document.return_value = [
            {
                "text": "Sample chunk text",
                "metadata": {
                    "chunk_id": 0,
                    # Even if Docling returns a hash, our logic should handle it
                    "file_hash": "wrong_hash_from_docling", 
                    "page_num": 1
                }
            }
        ]
        
        files = {
            "file": ("test.pdf", BytesIO(file_content), "application/pdf")
        }
        
        # Make request
        response = client.post("/ingest/", files=files)
        
        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "SUCCESS"
        assert data["filename"] == "test.pdf"
        assert data["chunks_indexed"] == 1
        # Document ID should now be the file hash
        assert data["document_id"] == expected_hash
        
        # Verify ingestor was called
        mock_ingestor.parse_document.assert_called_once()
        
        # Verify indexer was called
        mock_indexer.index_chunks.assert_called_once()
        # Verify the correct hash was passed to indexer logic (implicit in successful index)


def test_ingest_unsupported_format(client: TestClient):
    """Test rejection of unsupported file formats."""
    file_content = b"fake content"
    files = {
        "file": ("test.mp4", BytesIO(file_content), "video/mp4")
    }
    
    response = client.post("/ingest/", files=files)
    
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_ingest_duplicate_file(client: TestClient, override_deps, mock_indexer):
    """Test duplicate file detection."""
    # Simulate file exists
    mock_indexer.file_exists.return_value = "existing_doc_id"
        
    file_content = b"duplicate content"
    files = {
        "file": ("duplicate.pdf", BytesIO(file_content), "application/pdf")
    }
    
    response = client.post("/ingest/", files=files)
    
    assert response.status_code == 409
    assert "File already indexed" in response.json()["detail"]
