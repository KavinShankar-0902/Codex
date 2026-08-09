import os
import shutil
import json
import zipfile
import tempfile
import re
import difflib

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse


from models.schemas import (
    IndexRepoRequest, AskRequest, ExplainRequest, FindUsagesRequest,
    FindSimilarRequest, GenerateDocsRequest,
)
from core.indexer import clone_repo, index_project, REPO_ROOT, _remove_dir
from core.vectorstore import (
    list_projects, delete_project, query as vector_query,
    list_file_paths, exact_match_search,
)
from core.graph import run_pipeline, run_pipeline_stream
from core.llm import health_check, chat
from agents.code_analyzer import analyze

app = FastAPI(title="AI Software Engineer Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_project_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]", "-", name).strip("-")
    return name or "project"


# ---------------------------------------------------------------- health ---
@app.get("/api/health")
def api_health():
    return health_check()


# ------------------------------------------------------------- indexing ---
@app.post("/api/index/clone")
def index_from_clone(req: IndexRepoRequest):
    if not req.repo_url:
        raise HTTPException(400, "repo_url is required")
    project_name = _safe_project_name(req.project_name or req.repo_url.rstrip("/").split("/")[-1])
    try:
        root = clone_repo(req.repo_url, project_name, branch=req.branch or "main")
    except Exception as e:
        raise HTTPException(400, f"Failed to clone repo: {e}")
    stats = index_project(project_name, root)
    return stats


@app.post("/api/index/upload")
async def index_from_upload(project_name: str = Form(...), file: UploadFile = File(...)):
    project_name = _safe_project_name(project_name)
    dest_dir = os.path.join(REPO_ROOT, project_name)
    _remove_dir(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        with zipfile.ZipFile(tmp_path, "r") as zf:
            zf.extractall(dest_dir)
    except zipfile.BadZipFile:
        raise HTTPException(400, "Uploaded file is not a valid .zip archive")
    finally:
        os.remove(tmp_path)

    stats = index_project(project_name, dest_dir)
    return stats


@app.get("/api/projects")
def get_projects():
    return {"projects": list_projects()}


@app.delete("/api/projects/{project_name}")
def remove_project(project_name: str):
    delete_project(project_name)
    dest_dir = os.path.join(REPO_ROOT, project_name)
    _remove_dir(dest_dir)
    return {"status": "deleted", "project_name": project_name}

FILENAME_PATTERN = re.compile(r"[\w\-/\\]+\.\w{1,10}\b")
BACKTICK_PATTERN = re.compile(r"`([^`]+)`")


def _extract_candidates(question: str) -> list[str]:
    candidates = set(BACKTICK_PATTERN.findall(question))
    candidates.update(FILENAME_PATTERN.findall(question))
    return [c.strip("`") for c in candidates if len(c.strip("`")) > 2]


def _ground_candidates(project_name: str, question: str) -> str:
    candidates = _extract_candidates(question)
    if not candidates:
        return question

    known_paths = list_file_paths(project_name)
    notes = []
    for term in candidates:
        path_hits = [
            p for p in known_paths
            if p.lower() == term.lower() or p.lower().endswith("/" + term.lower()) or p.lower().endswith(term.lower())
        ]
        if path_hits:
            notes.append(f"CONFIRMED: `{term}` matches indexed file(s): {', '.join(path_hits)}. It DOES exist in this codebase.")
            continue

        content_hits = exact_match_search(project_name, term, max_results=3)
        if content_hits:
            locs = ", ".join(f"{h['file_path']}:{h['start_line']}" for h in content_hits)
            notes.append(f"CONFIRMED: the exact text '{term}' appears at: {locs}.")
            continue

        suggestions = difflib.get_close_matches(term, known_paths, n=2, cutoff=0.5)
        if suggestions:
            notes.append(
                f"NOTE: '{term}' has no exact match, but similar indexed files exist: "
                f"{', '.join(suggestions)}. These are likely what's being referred to — check them "
                f"before concluding nothing relevant exists."
            )
        else:
            notes.append(f"WARNING: '{term}' was not found anywhere in the indexed codebase (checked file paths and content literally).")

    return question + "\n\n" + "\n".join(notes)

# -------------------------------------------------------- core Q&A path ---
@app.post("/api/ask")
def ask(req: AskRequest):
    """Runs the full Planner -> Retriever -> Code Analyzer -> Reasoning pipeline."""
    result = run_pipeline(req.project_name, req.question)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "trace": result.get("trace", []),
    }

def _ndjson_stream(generator):
    for event in generator:
        yield json.dumps(event) + "\n"


@app.post("/api/ask/stream")
def ask_stream(req: AskRequest):
    grounded_question = _ground_candidates(req.project_name, req.question)
    return StreamingResponse(
        _ndjson_stream(run_pipeline_stream(req.project_name, grounded_question)),
        media_type="application/x-ndjson",
    )

# ----------------------------------------------------------- convenience ---
def _resolve_grounding(project_name: str, term: str) -> tuple[bool, str]:
    """Check whether `term` refers to something real — file PATHS first (a
    filename like 'monitor.py' won't usually appear inside its own file's
    content), then literal content, then close-match suggestions."""
    known_paths = list_file_paths(project_name)

    path_hits = [
        p for p in known_paths
        if p.lower() == term.lower()
        or p.lower().endswith("/" + term.lower())
        or p.lower().endswith(term.lower())
    ]
    if path_hits:
        return True, f"CONFIRMED: `{term}` matches indexed file(s): {', '.join(path_hits)}. It DOES exist in this codebase."

    content_hits = exact_match_search(project_name, term)
    if content_hits:
        locations = ", ".join(f"{h['file_path']}:{h['start_line']}" for h in content_hits[:5])
        return True, f"CONFIRMED: the exact text '{term}' literally appears in the codebase at: {locations}."

    suggestions = difflib.get_close_matches(term, known_paths, n=3, cutoff=0.5)
    if suggestions:
        return False, (
            f"WARNING: '{term}' was not found exactly (checked file paths and content literally), "
            f"but similar indexed files exist: {', '.join(suggestions)}. Mention these as likely "
            f"candidates rather than just saying nothing was found."
        )
    return False, (
        f"WARNING: '{term}' was NOT found anywhere in the indexed codebase — checked as a literal "
        f"file path AND as literal text content, not just semantically. The code chunks below are only "
        f"the closest semantic matches and may be UNRELATED. If none of them are genuinely about "
        f"'{term}', you MUST say clearly that it doesn't exist in this project, rather than describing "
        f"unrelated code as if it answers the question."
    )


@app.post("/api/explain")
def explain(req: ExplainRequest):
    found, grounding = _resolve_grounding(req.project_name, req.symbol)
    question = (
        f"Explain what `{req.symbol}` does, including its purpose, parameters, return value, "
        f"and any side effects.\n\n{grounding}"
    )
    result = run_pipeline(req.project_name, question)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "exact_match_found": found,
    }

@app.post("/api/explain/stream")
def explain_stream(req: ExplainRequest):
    found, grounding = _resolve_grounding(req.project_name, req.symbol)
    question = (
        f"Explain what `{req.symbol}` does, including its purpose, parameters, return value, "
        f"and any side effects.\n\n{grounding}"
    )
    return StreamingResponse(
        _ndjson_stream(run_pipeline_stream(req.project_name, question)),
        media_type="application/x-ndjson",
    )

@app.post("/api/find-usages")
def find_usages(req: FindUsagesRequest):
    found, grounding = _resolve_grounding(req.project_name, req.variable)
    question = (
        f"Find every place `{req.variable}` is defined, assigned, or used, and explain each "
        f"usage.\n\n{grounding}"
    )
    result = run_pipeline(req.project_name, question)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "exact_match_found": found,
    }

@app.post("/api/find-usages/stream")
def find_usages_stream(req: FindUsagesRequest):
    found, grounding = _resolve_grounding(req.project_name, req.variable)
    question = (
        f"Find every place `{req.variable}` is defined, assigned, or used, and explain each "
        f"usage.\n\n{grounding}"
    )
    return StreamingResponse(
        _ndjson_stream(run_pipeline_stream(req.project_name, question)),
        media_type="application/x-ndjson",
    )

@app.post("/api/find-similar")
def find_similar(req: FindSimilarRequest):
    hits = vector_query(req.project_name, req.code_snippet, top_k=req.top_k)
    return {
        "matches": [
            {
                "file_path": h["metadata"]["file_path"],
                "lines": f"{h['metadata']['start_line']}-{h['metadata']['end_line']}",
                "similarity": round(1 - h["distance"], 4) if h["distance"] is not None else None,
                "content": h["content"],
            }
            for h in hits
        ]
    }


@app.post("/api/generate-docs")
def generate_docs(req: GenerateDocsRequest):
    target_path = None

    if req.target:
        known_paths = list_file_paths(req.project_name)
        target_lower = req.target.lower().replace("\\", "/")
        exact = [
            p for p in known_paths
            if p.lower().replace("\\", "/") == target_lower
            or p.lower().replace("\\", "/").endswith("/" + target_lower)
        ]
        if not exact:
            suggestions = difflib.get_close_matches(req.target, known_paths, n=3, cutoff=0.4)
            if suggestions:
                msg = (
                    f"No file matching `{req.target}` was found in the indexed project. "
                    f"Did you mean: {', '.join(suggestions)}?"
                )
            else:
                msg = (
                    f"No file matching `{req.target}` was found in the indexed project, and no close "
                    f"matches were found either. Check the exact path (e.g. `folder/file.py`) — you can "
                    f"see all indexed files via GET /api/projects/{req.project_name}/files."
                )
            return {"documentation": msg, "sources": []}

        target_path = exact[0]
        search_query = target_path
        top_k = 15
    else:
        search_query = "project overview main entry points core modules"
        top_k = 20

    hits = vector_query(req.project_name, search_query, top_k=top_k)
    analysis = analyze(hits)

    system = (
        "You are a technical writer generating clear, structured Markdown documentation "
        "for a codebase, based only on the provided code context. If the provided context "
        "does not actually cover what was asked, say so explicitly instead of inventing content."
    )
    scope = f"the file `{target_path}`" if target_path else "the overall project"
    prompt = f"Generate Markdown documentation for {scope}.\n\nCode context:\n{analysis['context_text']}"
    docs = chat(system, prompt, temperature=0.2)
    return {"documentation": docs, "sources": analysis["sources"]}


@app.get("/api/projects/{project_name}/files")
def get_project_files(project_name: str):
    return {"files": list_file_paths(project_name)}


# ------------------------------------------------------- frontend static ---
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
