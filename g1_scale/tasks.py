from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import networkx as nx

from .gtt import GraphTraversalTool


@dataclass
class TaskSample:
    instruction: str
    answer: Any
    metadata: Dict[str, Any]


def _pick_distant_nodes(graph: nx.Graph, min_hops: int = 3, max_attempts: int = 100) -> Tuple[Any, Any]:
    nodes = list(graph.nodes)
    for _ in range(max_attempts):
        source, target = random.sample(nodes, 2)
        try:
            length = nx.shortest_path_length(graph, source=source, target=target)
        except nx.NetworkXNoPath:
            continue
        if length >= min_hops:
            return source, target
    raise RuntimeError("Failed to find distant node pair")


def generate_shortest_path_sample(tool: GraphTraversalTool, min_hops: int = 3) -> TaskSample:
    graph = tool.graph
    source, target = _pick_distant_nodes(graph, min_hops=min_hops)
    path = nx.shortest_path(graph, source=source, target=target)
    instruction = (
        f"Find the shortest path in '{tool.graph_id}' between Node {source} and Node {target}. "
        "Use the GTT API efficiently."
    )
    return TaskSample(
        instruction=instruction,
        answer=path,
        metadata={
            "graph_id": tool.graph_id,
            "task_type": "shortest_path",
            "source": source,
            "target": target,
            "path_length": len(path) - 1,
        },
    )


def generate_diameter_sample(tool: GraphTraversalTool) -> TaskSample:
    diameter = tool.get_property("diameter")
    instruction = f"Estimate the diameter of graph '{tool.graph_id}' using strategic tool calls."
    return TaskSample(
        instruction=instruction,
        answer=diameter,
        metadata={
            "graph_id": tool.graph_id,
            "task_type": "diameter",
        },
    )


def generate_connected_components_sample(tool: GraphTraversalTool) -> TaskSample:
    components = tool.get_property("components")
    instruction = f"Report the connected components present in graph '{tool.graph_id}'."
    return TaskSample(
        instruction=instruction,
        answer=[sorted(component) for component in components],
        metadata={
            "graph_id": tool.graph_id,
            "task_type": "connected_components",
            "num_components": len(components),
        },
    )


TASK_GENERATORS = {
    "shortest_path": generate_shortest_path_sample,
    "diameter": generate_diameter_sample,
    "connected_components": generate_connected_components_sample,
}

