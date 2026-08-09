"""
Thin wrapper around Ollama for chat completion and embeddings.

Why Ollama?
- Fully local -> free, no API keys, no rate limits.
- qwen2.5-coder is one of the strongest open code-focused models you can run locally.
- nomic-embed-text gives solid embeddings for RAG over code + docs.

Requires Ollama running locally (default http://localhost:11434) with the
models pulled:
    ollama pull qwen2.5-coder
    ollama pull nomic-embed-text
"""

import os
import ollama

CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5-coder")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# GPU offload is controlled per-request via the "num_gpu" option (0 = CPU-only
# for that request) — it is NOT read from an OS environment variable by Ollama's
# background service. We force it here so it's guaranteed to apply.
FORCE_CPU_ONLY = os.environ.get("FORCE_CPU_ONLY", "1") != "0"
_GPU_OPTS = {"num_gpu": 0} if FORCE_CPU_ONLY else {}

_client = ollama.Client(host=OLLAMA_HOST)


def chat(system: str, prompt: str, temperature: float = 0.2) -> str:
    """Single-turn chat completion."""
    response = _client.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": temperature, **_GPU_OPTS},
    )
    return response["message"]["content"]


EMBED_DIM = 768  # nomic-embed-text's output size; used for the zero-vector fallback below
EMBED_NUM_CTX = 8192  # Ollama defaults every model to 2048 tokens unless told otherwise
MAX_EMBED_CHARS = 6000


def _embed_one(text: str) -> list[float]:
    attempts = [MAX_EMBED_CHARS, 2000, 500]
    last_error = None
    for limit in attempts:
        try:
            result = _client.embeddings(
                model=EMBED_MODEL,
                prompt=text[:limit],
                options={"num_ctx": EMBED_NUM_CTX, **_GPU_OPTS},
            )
            return result["embedding"]
        except Exception as e:
            last_error = e
            continue
    print(f"[embed] skipping chunk after repeated failures: {last_error}")
    return [0.0] * EMBED_DIM


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Ollama's embed API is one-at-a-time, so we loop."""
    return [_embed_one(t) for t in texts]


def health_check() -> dict:
    """Verify Ollama is reachable and required models are pulled."""
    try:
        tags = _client.list()
        names = [m["model"] for m in tags.get("models", [])]
        return {
            "ollama_reachable": True,
            "chat_model_available": any(CHAT_MODEL in n for n in names),
            "embed_model_available": any(EMBED_MODEL in n for n in names),
            "models_found": names,
        }
    except Exception as e:
        return {"ollama_reachable": False, "error": str(e)}
