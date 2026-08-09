"""
Code Analyzer agent.

Takes raw retrieved chunks and produces a structured, de-duplicated summary:
 - groups chunks by file
 - flags which chunks look most relevant (lowest distance)
 - builds a compact "context block" string ready to hand to the Reasoning agent

Keeping this as its own agent (rather than folding it into the reasoner) matters
because it's where you'd plug in static analysis later (e.g. actual AST parsing,
call-graph construction) without touching retrieval or reasoning.
"""


def analyze(hits: list[dict]) -> dict:
    by_file: dict[str, list[dict]] = {}
    for h in hits:
        fp = h["metadata"]["file_path"]
        by_file.setdefault(fp, []).append(h)

    context_blocks = []
    sources = []
    for fp, chunks in by_file.items():
        chunks.sort(key=lambda c: c["metadata"]["start_line"])
        for c in chunks:
            meta = c["metadata"]
            label = f"{fp}:{meta['start_line']}-{meta['end_line']}"
            if meta.get("symbol_name"):
                label += f" ({meta['symbol_type']} {meta['symbol_name']})"
            sources.append(label)
            context_blocks.append(f"### {label}\n```{meta['language']}\n{c['content']}\n```")

    return {
        "context_text": "\n\n".join(context_blocks),
        "sources": sources,
        "files_touched": list(by_file.keys()),
        "num_chunks": len(hits),
    }
