"""
Reasoning agent.
Takes the structured context from the Code Analyzer and the original question,
and produces the final natural-language answer. Prompted differently per intent
so architecture questions get a different treatment than "explain this function".
"""

from core.llm import chat

INTENT_INSTRUCTIONS = {
    "architecture": "Describe the overall structure: key modules, how they connect, and the main data/control flow. Use the file paths you were given.",
    "explain_symbol": "Explain what the referenced function/class does: purpose, inputs/outputs, side effects, and any notable edge cases.",
    "find_usage": "Identify everywhere the given variable/function appears to be used or referenced in the provided context, and briefly explain each usage.",
    "bug": "Analyze the code for likely bugs or issues related to the question. Point to specific lines/files. Suggest a concrete fix.",
    "refactor": "Suggest specific, actionable refactoring improvements (naming, structure, duplication, complexity). Reference exact files/lines.",
    "general": "Answer the question as precisely as possible using only the given code context.",
}

REASONER_SYSTEM_TEMPLATE = """You are the Reasoning agent in a multi-agent code-understanding system.
You are given retrieved code context from a real codebase and a user question.

Task focus: {instruction}

Rules:
- Base your answer ONLY on the provided context. If the context is insufficient, say so explicitly.
- Before answering, check whether the retrieved context is ACTUALLY relevant to the question. Vector
  search always returns its closest matches even when nothing in the codebase is truly relevant — do
  not assume relevance just because code was retrieved. If the retrieved chunks don't genuinely address
  the question (e.g. the named function/variable/file doesn't actually appear in them), say plainly that
  you couldn't find it in this codebase, rather than describing unrelated code as if it were an answer.
- Reference exact file paths and line ranges when you point to code.
- Be concise but complete. Use markdown code fences for any code you quote.
"""


def reason(question: str, intent: str, context_text: str) -> str:
    instruction = INTENT_INSTRUCTIONS.get(intent, INTENT_INSTRUCTIONS["general"])
    system = REASONER_SYSTEM_TEMPLATE.format(instruction=instruction)

    if not context_text.strip():
        prompt = f"Question: {question}\n\n(No relevant code context was retrieved.)"
    else:
        prompt = f"Question: {question}\n\nRetrieved code context:\n{context_text}"

    return chat(system, prompt, temperature=0.2)
