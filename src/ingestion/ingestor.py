"""
RAG Ingestor using Docling

Features:
- Parse multiple document formats (pdf, docx, pptx, xlsx, txt) using Docling (via LangChain DoclingLoader or Docling Python API)
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from docling.chunking import HybridChunker
from docling_core.types.doc.labels import DocItemLabel
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PaginatedPipelineOptions,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
    WordFormatOption,
    PowerpointFormatOption,
    ExcelFormatOption,
)
from .page_chunker import PageChunker
from .serializers import (
    DictPresentationTableSerializerProvider,
    ImgPlaceholderSerializerProvider,
)


class DoclingIngestor:
    def __init__(
        self,
        config: Dict[str, Any] = {},
    ):
        max_tokens_per_chunk = 512  # config["max_tokens_per_chunk"]
        self._init_document_converter()
        self.chunker = HybridChunker(
            serializer_provider=ImgPlaceholderSerializerProvider(),
            max_tokens=max_tokens_per_chunk,
        )
        self.xlsx_chunker = HybridChunker(
            serializer_provider=DictPresentationTableSerializerProvider(),
            max_tokens=max_tokens_per_chunk,
        )
        self.pptx_chunker = PageChunker(
            serializer_provider=ImgPlaceholderSerializerProvider(),
            max_tokens=max_tokens_per_chunk,
        )

    def chunk(self, docling_doc, doc_ext: str):
        chunks = []  # List of dictionaries {text, metadata}

        # Chunking and processing chunks
        if doc_ext in [".pptx", ".ppt"]:
            chunk_iter = self.pptx_chunker.chunk(dl_doc=docling_doc)
        elif doc_ext in [".xlsx", ".xls"]:
            chunk_iter = self.xlsx_chunker.chunk(dl_doc=docling_doc)
        else:
            chunk_iter = self.chunker.chunk(dl_doc=docling_doc)
        for i, chunk in enumerate(chunk_iter):
            enriched_text = self.chunker.contextualize(chunk=chunk)
            chunk_meta = self._extract_chunk_metadata(chunk)
            item = {
                "text": enriched_text,
                "metadata": {**chunk_meta, "chunk_id": i},
            }
            chunks.append(item)

        return chunks

    def parse_document(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Parse and chunk a document file.

        Args:
            file_path (str): Path to the document file to be processed.
        Returns:
            List[Dict[str, Any]]: list of chunks with fields: text, metadata (contain image_paths)
        """
        doc_ext = Path(file_path).suffix.lower()

        # Load and convert document with Docling
        docling_doc = self.doc_converter.convert(file_path).document

        # Chunk the document
        chunks = self.chunk(docling_doc, doc_ext)

        return chunks

    def _init_document_converter(self, images_scale: float = 2.0) -> None:
        pdf_pipeline_options = PdfPipelineOptions(
            images_scale=images_scale,
            generate_page_images=True,
            generate_picture_images=True,
        )
        pipeline_options = PaginatedPipelineOptions(
            images_scale=images_scale,
            generate_page_images=True,
            generate_picture_images=True,
        )
        self.doc_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_pipeline_options),
                InputFormat.PPTX: PowerpointFormatOption(
                    pipeline_options=pipeline_options
                ),
                InputFormat.DOCX: WordFormatOption(pipeline_options=pipeline_options),
                InputFormat.XLSX: ExcelFormatOption(pipeline_options=pipeline_options),
            }
        )

    def _extract_chunk_metadata(self, chunk) -> Dict[str, Any]:
        """Extract essential metadata from a chunk"""
        metadata = {
            "headings": None,
            "page_num": None,
            "content_type": None,
            "file_name": None,
            "file_hash": None,
        }

        if hasattr(chunk, "meta"):
            # Extract headings
            if hasattr(chunk.meta, "headings") and chunk.meta.headings:
                metadata["headings"] = json.dumps(chunk.meta.headings)

            # Extract page information and content type
            if hasattr(chunk.meta, "doc_items"):
                for item in chunk.meta.doc_items:
                    if hasattr(item, "label"):
                        metadata["content_type"] = str(item.label)

                    if hasattr(item, "prov") and item.prov:
                        for prov in item.prov:
                            if hasattr(prov, "page_no"):
                                metadata["page_num"] = prov.page_no

            # Extract filename/binary_hash from origin
            if hasattr(chunk.meta.origin, "filename") and chunk.meta.origin.filename:
                metadata["file_name"] = chunk.meta.origin.filename
            if (
                hasattr(chunk.meta.origin, "binary_hash")
                and chunk.meta.origin.binary_hash
            ):
                metadata["file_hash"] = str(chunk.meta.origin.binary_hash)

        return metadata
