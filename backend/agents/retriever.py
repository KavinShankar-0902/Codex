"""
Retriever agent.
Wraps vector-store queries; keeps this file thin since retrieval logic
(embedding, ANN search) lives in core/vectorstore.py.
"""

from core.vectorstore import query as vector_query


def retrieve(project_name: str, search_query: str, top_k: int = 8) -> list[dict]:
    hits = vector_query(project_name, search_query, top_k=top_k)
    # Sort by similarity (lower distance = closer)
    hits.sort(key=lambda h: h["distance"] if h["distance"] is not None else 1.0)
    return hits
