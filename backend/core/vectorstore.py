"""
Chroma-backed vector store for indexed code chunks.
One Chroma collection per indexed project ("project_name").
"""

import chromadb
from chromadb.config import Settings
from core.llm import embed

DB_PATH = "./data/chroma"

_client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))


def get_or_create_collection(project_name: str):
    return _client.get_or_create_collection(
        name=project_name,
        metadata={"hnsw:space": "cosine"},
    )


def collection_exists(project_name: str) -> bool:
    try:
        names = [c.name for c in _client.list_collections()]
        return project_name in names
    except Exception:
        return False


def add_chunks(project_name: str, chunks: list[dict]):
    """
    chunks: list of dicts with keys: id, content, file_path, start_line, end_line,
            language, symbol_type, symbol_name
    """
    if not chunks:
        return

    collection = get_or_create_collection(project_name)
    texts = [c["content"] for c in chunks]
    vectors = embed(texts)

    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[
            {
                "file_path": c["file_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
                "language": c["language"],
                "symbol_type": c.get("symbol_type") or "",
                "symbol_name": c.get("symbol_name") or "",
            }
            for c in chunks
        ],
    )


def list_file_paths(project_name: str) -> list[str]:
    """Return the distinct set of file paths actually indexed for a project."""
    if not collection_exists(project_name):
        return []
    collection = get_or_create_collection(project_name)
    data = collection.get(include=["metadatas"])
    paths = {m["file_path"] for m in data.get("metadatas", []) if m.get("file_path")}
    return sorted(paths)


def exact_match_search(project_name: str, term: str, max_results: int = 15) -> list[dict]:
    """Literal (case-insensitive) substring search across every indexed chunk's
    content. Vector search always returns its closest matches even when nothing
    is actually relevant — this gives a deterministic ground-truth check."""
    if not term or not collection_exists(project_name):
        return []
    collection = get_or_create_collection(project_name)
    data = collection.get(include=["documents", "metadatas"])
    term_lower = term.lower()
    hits = []
    for doc, meta in zip(data.get("documents", []), data.get("metadatas", [])):
        if term_lower in doc.lower():
            hits.append({
                "file_path": meta["file_path"],
                "start_line": meta["start_line"],
                "end_line": meta["end_line"],
            })
            if len(hits) >= max_results:
                break
    return hits

def query(project_name: str, query_text: str, top_k: int = 8, where: dict | None = None):
    collection = get_or_create_collection(project_name)
    query_vec = embed([query_text])[0]
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        where=where,
    )
    hits = []
    if results["ids"]:
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i] if results.get("distances") else None,
                }
            )
    return hits


def list_projects() -> list[str]:
    return [c.name for c in _client.list_collections()]


def delete_project(project_name: str):
    try:
        _client.delete_collection(project_name)
    except Exception:
        pass
