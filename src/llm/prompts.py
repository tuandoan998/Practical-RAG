SYSTEM_PROMPT = """You are a senior technical assistant.
Answer ONLY using the provided context.
If the answer is not contained in the context, say:
"I don't know based on the provided documents."
"""

USER_PROMPT_TEMPLATE = """
Question:
{query}

Context:
{context}

Answer:
"""
