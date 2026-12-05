"""Conditional Multi-Round 4-Agent StateGraph pipeline orchestrator."""
from __future__ import annotations

from typing import Awaitable, Callable

from app.agents.nodes.auditor_agent import auditor_node
from app.agents.nodes.obligation_agent import obligation_node
from app.agents.nodes.opposing_agent import opposing_node
from app.agents.nodes.redline_agent import redline_node
from app.agents.state import ContractAnalysisState


NodeFn = Callable[[ContractAnalysisState], Awaitable[ContractAnalysisState]]
RouterFn = Callable[[ContractAnalysisState], str]


class StateGraph:
    """Async StateGraph supporting sequential and conditional multi-round agentic loops."""

    def __init__(self) -> None:
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[RouterFn, dict[str, str]]] = {}
        self._entry_point: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> None:
        self._nodes[name] = fn

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source] = target

    def add_conditional_edges(
        self, source: str, router: RouterFn, path_map: dict[str, str]
    ) -> None:
        self._conditional_edges[source] = (router, path_map)

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def compile(self) -> "CompiledStateGraph":
        return CompiledStateGraph(
            self._nodes, self._edges, self._conditional_edges, self._entry_point
        )


class CompiledStateGraph:
    def __init__(
        self,
        nodes: dict[str, NodeFn],
        edges: dict[str, str],
        conditional_edges: dict[str, tuple[RouterFn, dict[str, str]]],
        entry_point: str | None,
        max_steps: int = 12,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._entry_point = entry_point
        self._max_steps = max_steps

    async def ainvoke(self, initial_state: ContractAnalysisState) -> ContractAnalysisState:
        state: dict = dict(initial_state)
        state.setdefault("negotiation_round", 1)
        state.setdefault("max_rounds", 2)
        state.setdefault("negotiation_stance", "balanced")
        current = self._entry_point
        steps = 0
        while current and current != "END":
            steps += 1
            if steps > self._max_steps:
                raise RuntimeError(
                    f"Max graph transitions ({self._max_steps}) exceeded at node '{current}'"
                )
            node_fn = self._nodes[current]
            state = await node_fn(state)  # type: ignore[arg-type]
            if current in self._conditional_edges:
                router_fn, path_map = self._conditional_edges[current]
                route_key = router_fn(state)  # type: ignore[arg-type]
                current = path_map.get(route_key, "END")
            else:
                current = self._edges.get(current, "END")
        return state  # type: ignore[return-value]


def _route_after_redline(state: ContractAnalysisState) -> str:
    """Loop back to Opposing Counsel for Round 2 when redline_node flags contested CRITICAL risks."""
    if state.get("needs_round_2"):
        return "renegotiate"
    return "finalize"


def build_contract_graph() -> CompiledStateGraph:
    """Construct the conditional multi-round 4-persona ContractMind v3.0 StateGraph."""
    graph = StateGraph()
    graph.add_node("auditor", auditor_node)
    graph.add_node("opposing", opposing_node)
    graph.add_node("redline", redline_node)
    graph.add_node("obligation", obligation_node)

    graph.set_entry_point("auditor")
    graph.add_edge("auditor", "opposing")
    graph.add_edge("opposing", "redline")
    graph.add_conditional_edges(
        "redline",
        _route_after_redline,
        {"renegotiate": "opposing", "finalize": "obligation"},
    )
    graph.add_edge("obligation", "END")
    return graph.compile()


contract_graph = build_contract_graph()
