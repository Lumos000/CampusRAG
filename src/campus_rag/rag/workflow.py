from __future__ import annotations

from typing import Any
from time import perf_counter
from functools import wraps

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph

from campus_rag.types import AnswerResult, CalculationResult, Evidence, QueryPlan


class RAGState(TypedDict, total=False):
    question: str
    periods: list[str]
    evidence: list[Evidence]
    lookup_measure: str
    schema: list[dict]
    allowed_ids: list[int]
    facts: dict[str, Any]
    context: str
    attempt: int
    error: str
    previous: Any
    syntax_repair: str | None
    query_plan: QueryPlan
    diagnostic: dict[str, Any]
    result: AnswerResult
    next: str
    lookup_prepared: bool
    numeric_prepared: bool
    table_difference: tuple[Evidence, QueryPlan, CalculationResult] | None


def observed_node(service, name, node):
    @wraps(node)
    def run(state: RAGState):
        start = perf_counter()
        entry = {'name': name}
        service.last_diagnostics['nodes'].append(entry)
        try:
            update = node(state)
            entry['next'] = update.get('next', END)
            return update
        except Exception as exc:
            entry['error'] = type(exc).__name__
            raise
        finally:
            entry['seconds'] = perf_counter() - start
    return run


def build_workflow(service):
    """Compile the offline workflow; domain operations remain on the service."""
    graph = StateGraph(RAGState)
    for name in ('retrieve', 'route', 'check_evidence', 'text', 'prepare_numeric', 'plan', 'execute'):
        graph.add_node(name, observed_node(service, name, getattr(service, '_'+name+'_node')))
    graph.add_edge(START, 'retrieve')
    destinations = {
        'retrieve': ('route', 'check_evidence'),
        'route': ('text', 'prepare_numeric', 'check_evidence'),
        'check_evidence': ('text', 'prepare_numeric'),
        'prepare_numeric': ('plan',),
        'plan': ('plan', 'execute'),
        'execute': ('plan',),
    }
    for name, targets in destinations.items():
        graph.add_conditional_edges(name, lambda state: state['next'],
                                    {target: target for target in (*targets, END)})
    graph.add_edge('text', END)
    return graph.compile()
