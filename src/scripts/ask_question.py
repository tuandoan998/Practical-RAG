# scripts/ask_question.py
from dotenv import load_dotenv
load_dotenv()

from retrieval.retriever import RetrievalService
from llm.service import LLMService
from llm.types import LLMRequest, LLMContextChunk

if __name__ == "__main__":
    retriever = RetrievalService(
        collection_name="tech_books",
        embedding_model_name="text-embedding-3-large"
    )
    llm = LLMService()

    retrieved = retriever.retrieve(
        query="Explain attention mechanism in transformers",
        top_k=5
    )

    context = [
        LLMContextChunk(
            id=c.id,
            text=c.text,
            metadata=c.metadata
        )
        for c in retrieved.chunks
    ]

    response = llm.generate(
        LLMRequest(
            query=retrieved.query,
            context=context
        )
    )

    print(response.answer)
