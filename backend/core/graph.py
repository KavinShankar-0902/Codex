"""
LangGraph multi-agent workflow wiring the five stages together:

    Planner -> Retriever -> Code Analyzer -> Reasoning -> Response

Each node reads/writes a shared TypedDict state. This is the orchestration
layer the FastAPI routes call into.
"""

from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from agents.planner import plan
from agents.retriever import retrieve
from agents.code_analyzer import analyze
from agents.reasoner import reason


class GraphState(TypedDict, total=False):
    project_name: str
    question: str
    intent: str
    search_query: str
    top_k: int
    hits: List[dict]
    context_text: str
    sources: List[str]
    answer: str
    trace: List[dict]


def _node_plan(state: GraphState) -> GraphState:
    result = plan(state["question"])
    state["intent"] = result["intent"]
    state["search_query"] = result["search_query"]
    state["top_k"] = result["top_k"]
    state.setdefault("trace", []).append({
        "agent": "planner",
        "detail": f"intent={result['intent']} search_query='{result['search_query']}' top_k={result['top_k']}",
    })
    return state


def _node_retrieve(state: GraphState) -> GraphState:
    hits = retrieve(state["project_name"], state["search_query"], state["top_k"])
    state["hits"] = hits
    state.setdefault("trace", []).append({
        "agent": "retriever",
        "detail": f"retrieved {len(hits)} chunks",
    })
    return state


def _node_analyze(state: GraphState) -> GraphState:
    analysis = analyze(state["hits"])
    state["context_text"] = analysis["context_text"]
    state["sources"] = analysis["sources"]
    state.setdefault("trace", []).append({
        "agent": "code_analyzer",
        "detail": f"analyzed {analysis['num_chunks']} chunks across {len(analysis['files_touched'])} files",
    })
    return state


def _node_reason(state: GraphState) -> GraphState:
    answer = reason(state["question"], state["intent"], state["context_text"])
    state["answer"] = answer
    state.setdefault("trace", []).append({
        "agent": "reasoning",
        "detail": "synthesized final answer",
    })
    return state


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("plan", _node_plan)
    graph.add_node("retrieve", _node_retrieve)
    graph.add_node("analyze", _node_analyze)
    graph.add_node("reason", _node_reason)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "analyze")
    graph.add_edge("analyze", "reason")
    graph.add_edge("reason", END)

    return graph.compile()


_compiled_graph = None


_compiled_graph = None

_AGENT_LABELS = {
    "plan": "planner",
    "retrieve": "retriever",
    "analyze": "code_analyzer",
    "reason": "reasoning",
}


def run_pipeline(project_name: str, question: str) -> GraphState:
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()

    initial_state: GraphState = {
        "project_name": project_name,
        "question": question,
        "trace": [],
    }
    return _compiled_graph.invoke(initial_state)


def run_pipeline_stream(project_name: str, question: str):
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()

    initial_state: GraphState = {
        "project_name": project_name,
        "question": question,
        "trace": [],
    }

    final_state: dict = {}
    for step in _compiled_graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_state in step.items():
            final_state = node_state
            agent_label = _AGENT_LABELS.get(node_name)
            if agent_label:
                yield {"event": "stage", "agent": agent_label}

    yield {
        "event": "done",
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("sources", []),
        "trace": final_state.get("trace", []),
    }
