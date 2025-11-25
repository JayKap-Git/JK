from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class ToolCallRecord:
    """Structured log for each tool invocation."""

    name: str
    args: Mapping[str, Any]
    duration_ms: float
    result_size: int


@dataclass
class GraphTraversalSession:
    """Keeps track of THINK/TOOL_CALL turns and efficiency penalties."""

    graph_id: str
    penalty_per_call: float = 0.01
    calls: List[ToolCallRecord] = field(default_factory=list)

    @property
    def total_penalty(self) -> float:
        return self.penalty_per_call * len(self.calls)

    def record(self, record: ToolCallRecord) -> None:
        self.calls.append(record)

    def stats(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "num_calls": len(self.calls),
            "penalty": self.total_penalty,
        }


class GraphTraversalTool:
    """
    NetworkX-backed traversal helper with a minimal API expected by the PDF spec.
    """

    def __init__(
        self,
        graph: nx.Graph,
        graph_id: str,
        penalty_per_call: float = 0.01,
    ) -> None:
        self.graph = graph
        self.graph_id = graph_id
        self.session = GraphTraversalSession(graph_id=graph_id, penalty_per_call=penalty_per_call)
        self._property_cache: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def get_neighbors(self, node_id: Any) -> List[Any]:
        """Return sorted neighbor list for deterministic training signals."""
        self._ensure_node(node_id)
        start = time.perf_counter()
        neighbors = sorted(self.graph.neighbors(node_id))
        self._log_call("get_neighbors", {"node_id": node_id}, start, len(neighbors))
        return neighbors

    def check_connectivity(self, node_a: Any, node_b: Any) -> bool:
        self._ensure_node(node_a)
        self._ensure_node(node_b)
        start = time.perf_counter()
        connected = nx.has_path(self.graph, node_a, node_b)
        self._log_call(
            "check_connectivity",
            {"node_a": node_a, "node_b": node_b},
            start,
            int(connected),
        )
        return connected

    def run_bfs(self, start_node: Any, depth: Optional[int] = None) -> Dict[Any, int]:
        """
        Run BFS up to `depth` hops. Returns {node: distance}.
        """
        self._ensure_node(start_node)
        start = time.perf_counter()
        tree: Dict[Any, int] = {start_node: 0}
        queue: List[Any] = [start_node]
        while queue:
            node = queue.pop(0)
            dist = tree[node]
            if depth is not None and dist >= depth:
                continue
            for neighbor in self.graph.neighbors(node):
                if neighbor in tree:
                    continue
                tree[neighbor] = dist + 1
                queue.append(neighbor)
        self._log_call("run_bfs", {"start_node": start_node, "depth": depth}, start, len(tree))
        return tree

    def get_property(self, property_name: str) -> Any:
        """
        Lightweight wrapper around common NetworkX graph statistics.
        """
        if property_name in self._property_cache:
            return self._property_cache[property_name]

        start = time.perf_counter()
        if property_name == "num_nodes":
            value = self.graph.number_of_nodes()
        elif property_name == "num_edges":
            value = self.graph.number_of_edges()
        elif property_name == "diameter":
            value = nx.diameter(self.graph)
        elif property_name == "components":
            value = [list(c) for c in nx.connected_components(self.graph)]
        else:
            raise ValueError(f"Unknown property: {property_name}")

        self._property_cache[property_name] = value
        result_size = len(value) if isinstance(value, Sequence) else 1
        self._log_call("get_property", {"property_name": property_name}, start, result_size)
        return value

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _ensure_node(self, node_id: Any) -> None:
        if node_id not in self.graph:
            raise KeyError(f"Node {node_id!r} not found in graph {self.graph_id}")

    def _log_call(self, name: str, args: Mapping[str, Any], start: float, result_size: int) -> None:
        duration_ms = (time.perf_counter() - start) * 1000
        record = ToolCallRecord(name=name, args=dict(args), duration_ms=duration_ms, result_size=result_size)
        self.session.record(record)
        logger.debug("%s (%s) -> %d items in %.2f ms", name, args, result_size, duration_ms)

    def reset_session(self) -> None:
        self.session = GraphTraversalSession(
            graph_id=self.graph_id,
            penalty_per_call=self.session.penalty_per_call,
        )
        self._property_cache.clear()

