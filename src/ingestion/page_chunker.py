"""
Reference: /path/to/env/lib/python3.11/site-packages/docling_core/transforms/chunker/page_chunker.py
"""

from __future__ import annotations

import warnings
from typing import Any, Iterator, Optional, Union

from pydantic import ConfigDict, Field
from typing_extensions import override

from docling_core.transforms.chunker import BaseChunker, DocChunk, DocMeta
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingSerializerProvider,
)
from docling_core.types import DoclingDocument as DLDocument
from docling_core.transforms.serializer.base import BaseDocSerializer

from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer

try:
    import semchunk
except ImportError:
    raise RuntimeError(
        "Extra required by module: 'chunking'. Install with: "
        "`pip install 'docling-core[chunking]'`"
    )


def _get_default_tokenizer():
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )

    return HuggingFaceTokenizer.from_pretrained(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


class PageChunker(BaseChunker):
    r"""Chunker implementation that yields one chunk per page,
    with optional token-based splitting if a page exceeds max_tokens."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    serializer_provider: ChunkingSerializerProvider = ChunkingSerializerProvider()
    tokenizer: BaseTokenizer = Field(default_factory=_get_default_tokenizer)

    @property
    def max_tokens(self) -> int:
        """Get maximum number of tokens allowed."""
        return self.tokenizer.get_max_tokens()

    def _count_tokens(self, text: Optional[Union[str, list[str]]]) -> int:
        if text is None:
            return 0
        elif isinstance(text, list):
            return sum(self._count_tokens(t) for t in text)
        return self.tokenizer.count_tokens(text=text)

    def _split_long_chunk(
        self, doc_chunk: DocChunk, doc_serializer: BaseDocSerializer
    ) -> list[DocChunk]:
        """Split a chunk into smaller ones if it exceeds max_tokens."""
        total_tokens = self._count_tokens(doc_chunk.text)
        if total_tokens <= self.max_tokens:
            return [doc_chunk]

        # Account for metadata (headings/captions)
        available_length = self.max_tokens
        if doc_chunk.meta.headings or doc_chunk.meta.captions:
            ser_txt = doc_serializer.serialize(
                pages=None, items=doc_chunk.meta.doc_items
            ).text
            overhead = self.tokenizer.count_tokens(text=ser_txt) - self._count_tokens(
                doc_chunk.text
            )
            available_length = self.max_tokens - max(0, overhead)

        if available_length <= 0:
            warnings.warn(
                f"Metadata too long for chunk {doc_chunk.meta.origin}, ignoring headings/captions."
            )
            new_meta = DocMeta(
                doc_items=doc_chunk.meta.doc_items,
                headings=None,
                captions=None,
                origin=doc_chunk.meta.origin,
            )
            return self._split_long_chunk(
                DocChunk(text=doc_chunk.text, meta=new_meta), doc_serializer
            )

        sem_chunker = semchunk.chunkerify(
            self.tokenizer.get_tokenizer(), chunk_size=available_length
        )
        segments = sem_chunker.chunk(doc_chunk.text)
        return [DocChunk(text=s, meta=doc_chunk.meta) for s in segments]

    @override
    def chunk(
        self,
        dl_doc: DLDocument,
        **kwargs: Any,
    ) -> Iterator[DocChunk]:
        """Chunk the provided document by page, respecting max_tokens per chunk."""
        my_doc_ser = self.serializer_provider.get_serializer(doc=dl_doc)

        if dl_doc.pages:
            for page_no in sorted(dl_doc.pages.keys()):
                ser_res = my_doc_ser.serialize(pages={page_no})
                if not ser_res.text:
                    continue
                base_chunk = DocChunk(
                    text=ser_res.text,
                    meta=DocMeta(
                        doc_items=ser_res.get_unique_doc_items(),
                        headings=None,
                        captions=None,
                        origin=dl_doc.origin,
                    ),
                )
                for chunk in self._split_long_chunk(base_chunk, my_doc_ser):
                    yield chunk
        else:
            ser_res = my_doc_ser.serialize()
            if ser_res.text:
                base_chunk = DocChunk(
                    text=ser_res.text,
                    meta=DocMeta(
                        doc_items=ser_res.get_unique_doc_items(),
                        headings=None,
                        captions=None,
                        origin=dl_doc.origin,
                    ),
                )
                for chunk in self._split_long_chunk(base_chunk, my_doc_ser):
                    yield chunk
