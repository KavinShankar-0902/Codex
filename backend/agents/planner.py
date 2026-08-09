"""
Planner agent.

Looks at the user's question and decides:
 - what kind of question it is (architecture / explain-symbol / find-usage / bug / refactor / general)
 - what to actually search for in the vector store (the retrieval query can differ
   from the raw question, e.g. pulling out a function name)
"""

import json
from core.llm import chat

PLANNER_SYSTEM = """You are the Planner agent in a multi-agent code-understanding system.
Given a user's question about a codebase, output ONLY a JSON object (no prose, no markdown fences) with:
  "intent": one of ["architecture", "explain_symbol", "find_usage", "bug", "refactor", "general"]
  "search_query": the best short text query to run against a code-embedding vector search
  "top_k": an integer, how many chunks to retrieve (5-12; use more for "architecture")

Example output:
{"intent": "explain_symbol", "search_query": "authenticate_user function", "top_k": 6}
"""


def plan(question: str) -> dict:
    raw = chat(PLANNER_SYSTEM, question, temperature=0.0)
    try:
        cleaned = raw.strip().strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        data = json.loads(cleaned)
        data.setdefault("intent", "general")
        data.setdefault("search_query", question)
        data.setdefault("top_k", 8)
        return data
    except Exception:
        # Fall back to a safe default plan if the model didn't return clean JSON
        return {"intent": "general", "search_query": question, "top_k": 8}
