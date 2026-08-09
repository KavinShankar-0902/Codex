from pydantic import BaseModel
from typing import Optional, List


class IndexRepoRequest(BaseModel):
    repo_url: Optional[str] = None       # e.g. https://github.com/user/repo
    branch: Optional[str] = "main"
    project_name: Optional[str] = None   # used as the Chroma collection name


class AskRequest(BaseModel):
    project_name: str
    question: str


class ExplainRequest(BaseModel):
    project_name: str
    symbol: str                          # function/class name, or a file path


class FindUsagesRequest(BaseModel):
    project_name: str
    variable: str


class FindSimilarRequest(BaseModel):
    project_name: str
    code_snippet: str
    top_k: int = 5

class GenerateDocsRequest(BaseModel):
    project_name: str
    target: Optional[str] = None         # file path; omit for whole-project docs


class CodeChunk(BaseModel):
    id: str
    file_path: str
    start_line: int
    end_line: int
    content: str
    language: str
    symbol_type: Optional[str] = None    # "function" | "class" | "module" | ...
    symbol_name: Optional[str] = None


class AgentTrace(BaseModel):
    agent: str
    detail: str


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    trace: List[AgentTrace]
