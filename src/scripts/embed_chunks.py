# scripts/embed_chunks.py
from dotenv import load_dotenv
load_dotenv()  # Must be called BEFORE importing modules that use OpenAI

import json
from common.schema import DocumentChunk
from embedding.indexer import VectorIndexer


def load_chunks(path: str):
    """Load chunks from JSON and generate IDs from file_hash + chunk_id."""
    with open(path, "r") as f:
        raw = json.load(f)
    
    chunks = []
    for item in raw:
        metadata = item["metadata"]
        # Generate unique ID from file_hash and chunk_id
        chunk_id = f"{metadata.get('file_hash', 'unknown')}_{metadata.get('chunk_id', 0)}"
        chunks.append(
            DocumentChunk(
                id=chunk_id,
                text=item["text"],
                metadata=metadata
            )
        )
    return chunks


if __name__ == "__main__":
    chunks = load_chunks("../data/processed/chunks.json")
    indexer = VectorIndexer()
    indexer.index_chunks(chunks)
    print(f"✅ Embedded and indexed {len(chunks)} chunks")
