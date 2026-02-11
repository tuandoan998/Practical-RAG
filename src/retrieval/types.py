from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: Dict

@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    embedding_model: str
