# Codebase Intelligence — AI Software Engineer Assistant

A multi-agent RAG system that indexes a codebase and answers architecture questions,
explains functions/classes, traces variable usages, finds similar code, generates
documentation, and compares branches — all running on **free, local, unlimited**
open-source models via [Ollama](https://ollama.com).

## Architecture

```
Planner → Retriever → Code Analyzer → Reasoning → Response
```

- **Planner** — classifies the question's intent and decides what to search for.
- **Retriever** — vector search over the code embeddings (Chroma).
- **Code Analyzer** — groups/structures the retrieved chunks into clean context.
- **Reasoning** — synthesizes the final answer, prompted differently per intent.
- **Response** — returned to the FastAPI client along with cited sources and an
  agent trace.

Orchestrated with **LangGraph** (`backend/core/graph.py`).

### Stack
| Layer | Choice | Why |
|---|---|---|
| LLM | Ollama `qwen2.5-coder` | Free, local, no rate limits, strong at code |
| Embeddings | Ollama `nomic-embed-text` | Free, local, good general+code embeddings |
| Vector store | Chroma (persistent, local) | Simple, no server to run |
| Orchestration | LangGraph | Explicit multi-agent state graph |
| Backend | FastAPI | Simple, async, auto docs at `/docs` |
| Frontend | Vanilla HTML/CSS/JS | No build step, easy to run anywhere |

## Setup (Windows)

### 1. Install Ollama
1. Go to **https://ollama.com/download/windows** and download `OllamaSetup.exe`.
2. Run it — it installs like any normal Windows app and starts Ollama running
   quietly in the background (check your system tray, bottom-right of the
   taskbar, for the llama icon).
3. Ollama now listens at `http://localhost:11434` for as long as it's running.
   It launches automatically on startup after this, so you generally won't
   need to think about it again.

### 2. Pull the two models this project uses
Open **PowerShell** (Start menu → type `PowerShell` → Enter) and run:
```powershell
ollama pull qwen2.5-coder
ollama pull nomic-embed-text
```
This downloads ~5-9GB total the first time — grab a coffee. You'll see a
progress bar for each.

> Low on disk space or a lighter machine? Use the smaller variant instead:
> `ollama pull qwen2.5-coder:1.5b`, then before step 4 run
> `$env:OLLAMA_CHAT_MODEL="qwen2.5-coder:1.5b"` in the same PowerShell window.

### 3. Install Python
If you don't already have Python 3.10+ installed:
1. Go to **https://www.python.org/downloads/windows/** and download the latest installer.
2. Run it — **important:** on the first setup screen, check the box **"Add python.exe to PATH"** at the bottom before clicking Install.
3. Verify it worked — close and reopen PowerShell, then run:
   ```powershell
   python --version
   ```

### 4. Set up the project
Unzip the project you downloaded, then in PowerShell:
```powershell
cd path\to\ai-code-assistant\backend

# create a virtual environment
python -m venv .venv

# activate it (do this every time you open a new terminal for this project)
.venv\Scripts\Activate.ps1
```

> If you get an error like *"running scripts is disabled on this system"*, run
> this once (PowerShell as Administrator), then retry the activate command:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

With the venv active (you'll see `(.venv)` at the start of the prompt):
```powershell
pip install -r requirements.txt
```

### 5. Run the backend (serves the frontend too)
```powershell
uvicorn main:app --reload --port 8000
```
Leave this terminal window open — it's your running server. You should see
`Uvicorn running on http://127.0.0.1:8000`.

Open **http://localhost:8000** in your browser — the whole app (frontend + API)
is served from this one process.

### Each time you come back to work on this
You only need to redo steps 1–3 once. Every new session, just:
```powershell
cd path\to\ai-code-assistant\backend
.venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8000
```
(Ollama should already be running in the background — check the tray icon.)

## Using it

1. In the sidebar, clone a public GitHub repo by URL (or upload a `.zip`) and
   click **Clone & Index** / **Upload & Index**. Indexing chunks the codebase
   at function/class boundaries and embeds every chunk into Chroma.
2. Select the project from the sidebar list.
3. Use the tabs across the top:
   - **Ask** — free-form chat about the codebase.
   - **Explain** — explain a specific function/class/file.
   - **Find Usages** — trace where a variable/function is used.
   - **Find Similar** — paste a snippet, find similar code elsewhere.
   - **Generate Docs** — generate Markdown docs for a file or the whole project.
   - **Compare Branches** — clones two branches of a repo and summarizes the
     meaningful differences.

The pipeline bar above the chat lights up each agent (Planner → Retriever →
Code Analyzer → Reasoning → Response) as a request moves through the system.

## API

FastAPI auto-generates interactive docs at **http://localhost:8000/docs**.

Key endpoints:
- `POST /api/index/clone` — clone + index a GitHub repo
- `POST /api/index/upload` — upload + index a `.zip`
- `GET  /api/projects` — list indexed projects
- `POST /api/ask` — run the full agent pipeline
- `POST /api/explain`
- `POST /api/find-usages`
- `POST /api/find-similar`
- `POST /api/generate-docs`
- `POST /api/compare-branches`
- `GET  /api/health` — checks Ollama connectivity + required models

## Project layout

```
ai-code-assistant/
├── backend/
│   ├── main.py                # FastAPI app + all routes
│   ├── agents/
│   │   ├── planner.py         # intent classification + search planning
│   │   ├── retriever.py       # vector search wrapper
│   │   ├── code_analyzer.py   # structures retrieved chunks
│   │   └── reasoner.py        # final answer synthesis
│   ├── core/
│   │   ├── llm.py             # Ollama chat + embeddings client
│   │   ├── vectorstore.py     # Chroma wrapper
│   │   ├── indexer.py         # repo cloning + code chunking
│   │   └── graph.py           # LangGraph pipeline definition
│   ├── models/schemas.py      # Pydantic request/response models
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
└── data/                      # created at runtime: cloned repos + chroma db
```

## Extending it

- **Better chunking**: swap the regex-based chunker in `indexer.py` for
  `tree-sitter` per-language parsers for exact AST-aware boundaries.
- **Call-graph analysis**: the Code Analyzer agent is the natural place to add
  real static analysis (e.g. building an import/call graph) instead of just
  grouping chunks by file.
- **Streaming answers**: Ollama supports streaming; swap `chat()` in `llm.py`
  for a streaming call and use a `StreamingResponse` in FastAPI + `EventSource`
  on the frontend.
- **Swap providers**: `core/llm.py` is the only file that talks to the model —
  point it at OpenAI/Anthropic/any provider by changing `chat()` and `embed()`,
  everything else (agents, graph, routes) stays the same.
