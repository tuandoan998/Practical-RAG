from dataclasses import dataclass
from typing import List, Dict

@dataclass
class LLMContextChunk:
    id: str
    text: str
    metadata: Dict

@dataclass
class LLMRequest:
    query: str
    context: List[LLMContextChunk]

@dataclass
class LLMResponse:
    answer: str
    model: str
    tokens_used: int
