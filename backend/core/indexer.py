"""
Indexing pipeline:
  1. Clone (or read an already-uploaded) repo.
  2. Walk source files, skip noise (node_modules, .git, binaries...).
  3. Chunk each file at function/class boundaries (regex-based, lightweight —
     no tree-sitter dependency required).
  4. Embed chunks and store them in Chroma under a project-named collection.
"""

import os
import re
import shutil
import hashlib
import stat
from pathlib import Path
from git import Repo

from core.vectorstore import add_chunks

REPO_ROOT = "./data/repos"

LANGUAGE_BY_EXT = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".java": "java", ".go": "go", ".rb": "ruby", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".php": "php", ".swift": "swift", ".kt": "kotlin", ".md": "markdown",
}

IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".next", "target", ".idea", ".vscode", "vendor", "coverage",
}

MAX_FILE_SIZE_BYTES = 500_000  # skip huge generated/binary-ish files

# Regex patterns that mark the start of a "definition" per language family.
DEF_PATTERNS = {
    "python": re.compile(r"^\s*(def|class)\s+\w+"),
    "javascript": re.compile(r"^\s*(export\s+)?(default\s+)?(async\s+)?function\s+\w+|^\s*(export\s+)?class\s+\w+|^\s*const\s+\w+\s*=\s*(async\s*)?\(.*\)\s*=>"),
    "typescript": re.compile(r"^\s*(export\s+)?(default\s+)?(async\s+)?function\s+\w+|^\s*(export\s+)?class\s+\w+|^\s*(export\s+)?interface\s+\w+"),
    "java": re.compile(r"^\s*(public|private|protected|static|\s)+[\w<>\[\]]+\s+\w+\s*\([^;]*\)\s*\{?$|^\s*(public|private|protected)?\s*class\s+\w+"),
    "go": re.compile(r"^\s*func\s+(\(\w+\s+\*?\w+\)\s+)?\w+"),
    "ruby": re.compile(r"^\s*(def|class|module)\s+\w+"),
    "rust": re.compile(r"^\s*(pub\s+)?(async\s+)?fn\s+\w+|^\s*(pub\s+)?struct\s+\w+|^\s*(pub\s+)?enum\s+\w+"),
}


def _chunk_id(project_name: str, file_path: str, start_line: int) -> str:
    raw = f"{project_name}:{file_path}:{start_line}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _force_remove_readonly(func, path, exc_info):
    """Git marks internal files (.git/objects/pack/*.idx, *.pack) read-only,
    which raises PermissionError on plain rmtree on Windows. Clear the
    read-only flag and retry."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _remove_dir(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, onerror=_force_remove_readonly)


def clone_repo(repo_url: str, project_name: str, branch: str = "main") -> str:
    dest = os.path.join(REPO_ROOT, project_name)
    _remove_dir(dest)
    os.makedirs(REPO_ROOT, exist_ok=True)
    Repo.clone_from(repo_url, dest, branch=branch, depth=1)
    return dest

def _iter_source_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fname in filenames:
            ext = Path(fname).suffix
            if ext in LANGUAGE_BY_EXT:
                full = os.path.join(dirpath, fname)
                try:
                    if os.path.getsize(full) <= MAX_FILE_SIZE_BYTES:
                        yield full
                except OSError:
                    continue


def _extract_symbol_name(line: str) -> str | None:
    m = re.search(r"(def|class|function|fn|func|struct|enum|interface|module)\s+(\w+)", line)
    return m.group(2) if m else None


MAX_CHUNK_CHARS = 3000


def _split_oversized(start: int, end: int, content: str, symbol_type: str, symbol_name):
    if len(content) <= MAX_CHUNK_CHARS:
        return [(start, end, content, symbol_type, symbol_name)]

    lines = content.splitlines()
    if not lines:
        return [(start, end, content[:MAX_CHUNK_CHARS], symbol_type, symbol_name)]

    pieces = []
    buf_lines, buf_len, buf_start_offset = [], 0, 0
    for offset, line in enumerate(lines):
        if buf_len + len(line) + 1 > MAX_CHUNK_CHARS and buf_lines:
            piece_text = "\n".join(buf_lines)
            pieces.append((start + buf_start_offset, start + offset - 1, piece_text, symbol_type, symbol_name))
            buf_lines, buf_len, buf_start_offset = [], 0, offset
        buf_lines.append(line)
        buf_len += len(line) + 1
    if buf_lines:
        piece_text = "\n".join(buf_lines)
        pieces.append((start + buf_start_offset, end, piece_text, symbol_type, symbol_name))

    final = []
    for s, e, text, st, sn in pieces:
        if len(text) > MAX_CHUNK_CHARS * 1.5:
            for i in range(0, len(text), MAX_CHUNK_CHARS):
                final.append((s, e, text[i:i + MAX_CHUNK_CHARS], st, sn))
        else:
            final.append((s, e, text, st, sn))
    return final

def _chunk_file(path: str, language: str) -> list[dict]:
    """Split a file into chunks at definition boundaries; fall back to fixed windows."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except Exception:
        return []

    pattern = DEF_PATTERNS.get(language)
    chunks = []

    if pattern:
        boundaries = [i for i, line in enumerate(lines) if pattern.match(line)]
        if boundaries:
            boundaries.append(len(lines))
            # Leading chunk (imports/module-level code before first definition)
            if boundaries[0] > 0:
                content = "".join(lines[0:boundaries[0]]).strip()
                if content:
                    chunks.append((0, boundaries[0] - 1, content, "module", None))
            for i in range(len(boundaries) - 1):
                start, end = boundaries[i], boundaries[i + 1]
                content = "".join(lines[start:end]).strip()
                if content:
                    symbol_name = _extract_symbol_name(lines[start])
                    symbol_type = "class" if re.search(r"\bclass\b", lines[start]) else "function"
                    chunks.append((start, end - 1, content, symbol_type, symbol_name))
            return chunks

    # Fallback: fixed-size line windows (e.g. markdown, or no boundaries matched)
    if not chunks:
        window, overlap = 60, 10
        i = 0
        while i < len(lines):
            end = min(i + window, len(lines))
            content = "".join(lines[i:end]).strip()
            if content:
                chunks.append((i, end - 1, content, "block", None))
            i += window - overlap

    final_chunks = []
    for start, end, content, symbol_type, symbol_name in chunks:
        final_chunks.extend(_split_oversized(start, end, content, symbol_type, symbol_name))
    return final_chunks


def index_project(project_name: str, root_dir: str) -> dict:
    """Walk root_dir, chunk every source file, embed, and store in Chroma."""
    all_chunks = []
    files_indexed = 0

    for file_path in _iter_source_files(root_dir):
        rel_path = os.path.relpath(file_path, root_dir)
        language = LANGUAGE_BY_EXT[Path(file_path).suffix]
        file_chunks = _chunk_file(file_path, language)
        if not file_chunks:
            continue
        files_indexed += 1
        for start, end, content, symbol_type, symbol_name in file_chunks:
            all_chunks.append({
                "id": _chunk_id(project_name, rel_path, start),
                "file_path": rel_path,
                "start_line": start + 1,
                "end_line": end + 1,
                "content": content,
                "language": language,
                "symbol_type": symbol_type,
                "symbol_name": symbol_name,
            })

    # Batch embed/upsert to keep memory + request sizes reasonable
    BATCH = 50
    for i in range(0, len(all_chunks), BATCH):
        add_chunks(project_name, all_chunks[i:i + BATCH])

    return {
        "project_name": project_name,
        "files_indexed": files_indexed,
        "chunks_indexed": len(all_chunks),
    }
