"""
Streamlit UI for the LLM RAG System.

Provides two tabs:
- **Ingest**: Browse / upload / index documents.
- **Chat**: Ask questions with cited sources and relevance scores.
"""
import hashlib
import sys
import tempfile
import uuid
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the `src/` directory is on sys.path so that internal imports work
# when running via `streamlit run src/streamlit_app.py` from the project root.
# ---------------------------------------------------------------------------
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st

from common.schema import DocumentChunk
from config.settings import get_settings
from embedding.indexer import VectorIndexer
from ingestion.ingestor import DoclingIngestor
from llm.service import LLMService
from llm.types import LLMContextChunk, LLMRequest
from retrieval.retriever import RetrievalService


# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ── Service initialisation (cached across reruns) ───────────────────────────

@st.cache_resource(show_spinner="Loading services …")
def _init_services() -> tuple[RetrievalService, LLMService, VectorIndexer]:
    """Initialise retrieval, LLM, and indexer services once."""
    settings = get_settings()
    retrieval_service = RetrievalService(settings=settings)
    llm_service = LLMService(settings=settings)
    vector_indexer = VectorIndexer(
        collection_name=settings.chroma_collection_name,
        settings=settings,
    )
    UPLOADED_DOCS_DIR = settings.uploaded_docs_dir
    UPLOADED_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    return retrieval_service, llm_service, vector_indexer, UPLOADED_DOCS_DIR


@st.cache_resource(show_spinner="Loading document parser …")
def _init_ingestor() -> DoclingIngestor:
    """Initialise the Docling ingestor once (heavy init)."""
    return DoclingIngestor()


try:
    retrieval_service, llm_service, vector_indexer, UPLOADED_DOCS_DIR = _init_services()
    services_ok = True
except Exception as exc:
    services_ok = False
    st.error(f"⚠️ Failed to initialise services: {exc}")

SUPPORTED_FORMATS = [".pdf", ".docx", ".pptx", ".xlsx", ".doc", ".ppt", ".xls"]


# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* Source card */
    .source-card {
        background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        border-left: 4px solid #7c3aed;
    }
    .source-card .source-title {
        color: #a78bfa;
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 0.25rem;
    }
    .source-card .source-score {
        color: #22d3ee;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .source-card .source-text {
        color: #cbd5e1;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-top: 0.5rem;
    }

    /* Stats metric cards */
    .metric-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(124, 58, 237, 0.3);
    }
    .metric-card h3 {
        color: #a78bfa;
        font-size: 2rem;
        margin: 0;
    }
    .metric-card p {
        color: #94a3b8;
        font-size: 0.85rem;
        margin: 0.25rem 0 0 0;
    }

    /* Document table */
    .doc-table {
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper: render cited sources ─────────────────────────────────────────

def _render_sources(
    sources: list[dict],
    show_full: bool = False,
) -> None:
    """Render cited source chunks in styled cards inside an expander.

    Args:
        sources: List of source dicts from retrieval.
        show_full: Whether to show the full chunk text.
    """
    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, 1):
            score = src.get("score", 0)
            # ChromaDB returns L2 distance; convert to a rough similarity %
            similarity_pct = max(0.0, (1 - score) * 100)

            file_name = src.get("file_name", "unknown")
            page = src.get("page_num")
            headings = src.get("headings", "")

            location_parts = [f"**{file_name}**"]
            if page:
                location_parts.append(f"p.{page}")
            if headings:
                location_parts.append(str(headings))

            st.markdown(
                f"""<div class="source-card">
                    <div class="source-title">[{idx}] {file_name}</div>
                    <div class="source-score">
                        Relevance: {similarity_pct:.1f}%
                        &nbsp;·&nbsp; Distance: {score:.4f}
                    </div>
                </div>""",
                unsafe_allow_html=True,
            )

            if show_full:
                st.markdown(
                    f"<div class='source-card'>"
                    f"<div class='source-text'>{src.get('text', '')}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("# 📚 RAG Document Q&A")
st.markdown(
    "<p style='color:#94a3b8; margin-top:-0.5rem;'>"
    "Semantic search and LLM‑powered answers over your document library."
    "</p>",
    unsafe_allow_html=True,
)

# ── Tabs ─────────────────────────────────────────────────────────────────────

tab_ingest, tab_chat = st.tabs(["📂 Documents", "💬 Chat"])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: INGEST — indexed documents overview
# ═══════════════════════════════════════════════════════════════════════════

with tab_ingest:
    if not services_ok:
        st.warning("Services not available. Check configuration.")
        st.stop()

    st.subheader("Indexed Documents")

    # ── Collection stats ────────────────────────────────────────────────
    try:
        stats = retrieval_service.get_collection_stats()
        documents = retrieval_service.list_documents()
    except Exception as exc:
        st.error(f"Failed to load document list: {exc}")
        st.stop()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""<div class="metric-card">
                <h3>{stats['total_chunks']:,}</h3>
                <p>Total Chunks</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="metric-card">
                <h3>{len(documents)}</h3>
                <p>Documents</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""<div class="metric-card">
                <h3>{stats['collection_name']}</h3>
                <p>Collection</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Document table ──────────────────────────────────────────────────
    if documents:
        st.dataframe(
            documents,
            width='stretch',
            column_config={
                "file_name": st.column_config.TextColumn(
                    "📄 File Name", width="large"
                ),
                "file_hash": st.column_config.TextColumn(
                    "🔑 Hash", width="medium"
                ),
                "chunk_count": st.column_config.NumberColumn(
                    "📊 Chunks", format="%d", width="small"
                ),
            },
            hide_index=True,
        )
    else:
        st.info(
            "No documents indexed yet. Upload files below or run the "
            "ingestion pipeline:\n\n"
            "```bash\ncd src && python -m scripts.ingest_books\n```"
        )

    st.markdown("---")

    # ── File upload & indexing ──────────────────────────────────────────
    st.subheader("📤 Upload & Index Documents")
    st.caption(
        f"Supported formats: {', '.join(f.lstrip('.').upper() for f in SUPPORTED_FORMATS)}"
    )

    uploaded_files = st.file_uploader(
        "Choose files to ingest",
        type=[ext.lstrip(".") for ext in SUPPORTED_FORMATS],
        accept_multiple_files=True,
        key="doc_uploader",
    )

    if uploaded_files and st.button(
        "🚀 Index uploaded files", type="primary", width='stretch'
    ):
        ingestor = _init_ingestor()
        progress = st.progress(0, text="Preparing …")
        results: list[dict] = []

        for file_idx, uploaded_file in enumerate(uploaded_files):
            file_label = uploaded_file.name
            progress.progress(
                file_idx / len(uploaded_files),
                text=f"Processing **{file_label}** ({file_idx + 1}/{len(uploaded_files)}) …",
            )

            try:
                content = uploaded_file.read()
                file_hash = hashlib.sha256(content).hexdigest()

                # Duplicate check
                existing = vector_indexer.file_exists(file_hash)
                if existing:
                    results.append(
                        {"file": file_label, "status": "⚠️ Duplicate", "chunks": 0}
                    )
                    continue

                file_ext = Path(file_label).suffix.lower()

                # Save to UPLOADED_DOCS_DIR for Docling
                file_path = UPLOADED_DOCS_DIR / file_label
                with open(file_path, "wb") as f:
                    f.write(content)

                try:
                    raw_chunks = ingestor.parse_document(file_path)
                    document_id = file_hash

                    chunks = [
                        DocumentChunk(
                            id=(
                                f"{document_id}"
                                f"_{chunk_data['metadata'].get('chunk_id', i)}"
                                f"_{uuid.uuid4().hex[:8]}"
                            ),
                            text=chunk_data["text"],
                            metadata={
                                **chunk_data["metadata"],
                                "document_id": document_id,
                                "filename": file_label,
                                "file_hash": file_hash,
                            },
                        )
                        for i, chunk_data in enumerate(raw_chunks)
                    ]

                    vector_indexer.index_chunks(chunks)
                    results.append(
                        {"file": file_label, "status": "✅ Indexed", "chunks": len(chunks)}
                    )
                finally:
                    # Path(file_path).unlink(missing_ok=True)
                    pass

            except Exception as exc:
                results.append(
                    {"file": file_label, "status": f"❌ {exc}", "chunks": 0}
                )

        progress.progress(1.0, text="Done!")

        # Show results summary
        st.markdown("#### Ingestion Results")
        st.dataframe(
            results,
            width='stretch',
            column_config={
                "file": st.column_config.TextColumn("📄 File"),
                "status": st.column_config.TextColumn("Status"),
                "chunks": st.column_config.NumberColumn("Chunks", format="%d"),
            },
            hide_index=True,
        )

        # Bust the retrieval service cache so new docs appear
        _init_services.clear()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: CHAT — conversational Q&A with citations
# ═══════════════════════════════════════════════════════════════════════════

with tab_chat:
    if not services_ok:
        st.warning("Services not available. Check configuration.")
        st.stop()

    # ── Sidebar controls ────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Chat Settings")
        top_k = st.slider(
            "Number of sources to retrieve",
            min_value=1,
            max_value=20,
            value=5,
            help="How many document chunks to fetch for context.",
        )
        show_full_context = st.toggle(
            "Show full chunk text",
            value=False,
            help="Display the complete text of each retrieved chunk.",
        )

    # ── Chat history ────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"], show_full_context)

    # ── User input ──────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about your documents …"):
        # Append & display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("Searching documents …"):
                try:
                    retrieval_result = retrieval_service.retrieve(
                        query=prompt, top_k=top_k
                    )

                    context = [
                        LLMContextChunk(
                            id=c.id,
                            text=c.text,
                            metadata=c.metadata,
                        )
                        for c in retrieval_result.chunks
                    ]

                    response = llm_service.generate(
                        LLMRequest(query=prompt, context=context)
                    )

                    answer = response.answer
                    sources = [
                        {
                            "file_name": c.metadata.get("file_name", "unknown"),
                            "page_num": c.metadata.get("page_num"),
                            "headings": c.metadata.get("headings"),
                            "score": c.score,
                            "text": c.text,
                        }
                        for c in retrieval_result.chunks
                    ]

                except Exception as exc:
                    answer = f"❌ Error: {exc}"
                    sources = []

            st.markdown(answer)

            if sources:
                _render_sources(sources, show_full_context)

        # Persist to history
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
