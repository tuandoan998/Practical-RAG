# scripts/test_retrieval.py
from dotenv import load_dotenv
load_dotenv()
from retrieval.retriever import RetrievalService

if __name__ == "__main__":
    retriever = RetrievalService(
        collection_name="tech_books",
        embedding_model_name="text-embedding-3-small"
    )

    result = retriever.retrieve(
        query="Explain attention mechanism in transformers",
        top_k=5
    )

    for c in result.chunks:
        print(f"\nScore: {c.score:.4f}")
        print(c.metadata)
        print(c.text[:300])
