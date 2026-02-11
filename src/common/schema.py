from dataclasses import dataclass
from typing import Dict


@dataclass
class DocumentChunk:
    id: str
    text: str
    metadata: Dict
