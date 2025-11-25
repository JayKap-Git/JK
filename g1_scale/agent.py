from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import networkx as nx

from .gtt import GraphTraversalTool
from .llm import LLMPlanner
from .tasks import TASK_GENERATORS, TaskSample
from .graphs import GraphRegistry, GraphDownloader


@dataclass
class AgentStep:
    kind: str  # THINK or TOOL
    content: str


@dataclass
class Trajectory:
    steps: List[AgentStep] = field(default_factory=list)

    def add(self, kind: str, content: str) -> None:
        self.steps.append(AgentStep(kind=kind, content=content))

    def to_text(self) -> str:
        return "\n".join(f"{step.kind}: {step.content}" for step in self.steps)


class ToolAugmentedAgent:
    """
    Minimal heuristic agent that alternates THINK / TOOL steps using the GTT API.
    """

    def __init__(
        self,
        tool: GraphTraversalTool,
        max_tool_calls: int = 128,
        planner: Optional[LLMPlanner] = None,
    ) -> None:
        self.tool = tool
        self.max_tool_calls = max_tool_calls
        self.planner = planner
        self.current_instruction: Optional[str] = None

    def solve(self, sample: TaskSample) -> Dict[str, Any]:
        self.tool.reset_session()
        self.current_instruction = sample.instruction
        trajectory = Trajectory()
        metadata = sample.metadata
        task_type = metadata["task_type"]
        self._add_think(trajectory, f"Task identified as {task_type}. Planning strategy.")

        if task_type == "shortest_path":
            answer = self._solve_shortest_path(metadata["source"], metadata["target"], trajectory)
        elif task_type == "diameter":
            answer = self._estimate_diameter(trajectory)
        elif task_type == "connected_components":
            answer = self._enumerate_components(trajectory)
        else:
            raise NotImplementedError(task_type)

        return {
            "prediction": answer,
            "trajectory": trajectory.to_text(),
            "penalty": self.tool.session.total_penalty,
            "tool_calls": len(self.tool.session.calls),
        }

    # ------------------------------------------------------------------
    def _solve_shortest_path(self, source: Any, target: Any, trajectory: Trajectory) -> List[Any]:
        parents: Dict[Any, Any] = {source: None}
        frontier = [source]
        while frontier:
            node = frontier.pop(0)
            self._add_think(trajectory, f"Expanding node {node} looking for {target}.")
            neighbors = self.tool.get_neighbors(node)
            trajectory.add("TOOL", f"get_neighbors({node}) -> {neighbors[:4]}{'...' if len(neighbors)>4 else ''}")
            for neighbor in neighbors:
                if neighbor in parents:
                    continue
                parents[neighbor] = node
                if neighbor == target:
                    self._add_think(trajectory, f"Target {target} reached, reconstructing path.")
                    return self._reconstruct_path(parents, target)
                frontier.append(neighbor)
        raise RuntimeError("Target not reachable")

    def _estimate_diameter(self, trajectory: Trajectory, probes: int = 5) -> int:
        nodes = list(self.tool.graph.nodes)
        best = 0
        for _ in range(min(probes, len(nodes))):
            start = random.choice(nodes)
            bfs_tree = self.tool.run_bfs(start_node=start)
            farthest = max(bfs_tree.values())
            trajectory.add("TOOL", f"run_bfs({start}) -> {len(bfs_tree)} nodes, farthest {farthest}")
            best = max(best, farthest)
        self._add_think(trajectory, f"Returning heuristic diameter estimate {best}.")
        return best

    def _enumerate_components(self, trajectory: Trajectory) -> List[List[Any]]:
        comps = self.tool.get_property("components")
        trajectory.add("TOOL", f"get_property(components) -> {len(comps)} components")
        return [sorted(component) for component in comps]

    @staticmethod
    def _reconstruct_path(parents: Dict[Any, Any], target: Any) -> List[Any]:
        path = []
        node = target
        while node is not None:
            path.append(node)
            node = parents[node]
        path.reverse()
        return path

    # ------------------------------------------------------------------
    def _add_think(self, trajectory: Trajectory, fallback: str, observation: Optional[str] = None) -> None:
        if not self.planner or not self.current_instruction:
            trajectory.add("THINK", fallback)
            return
        history = [f"{step.kind}: {step.content}" for step in trajectory.steps]
        try:
            thought = self.planner.generate_think_step(
                instruction=self.current_instruction,
                history=history,
                observation=observation or fallback,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            thought = f"{fallback} (planner error: {exc})"
        trajectory.add("THINK", thought)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _demo_graph(graph_id: str) -> nx.Graph:
    random.seed(13)
    graph = nx.erdos_renyi_graph(n=50, p=0.08, seed=42)
    mapping = {node: str(node) for node in graph.nodes}
    graph = nx.relabel_nodes(graph, mapping)
    graph.graph["graph_id"] = graph_id
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the tool-augmented agent demo.")
    parser.add_argument("--graph", default="demo-graph", help="Graph identifier.")
    parser.add_argument("--task", choices=list(TASK_GENERATORS.keys()), default="shortest_path")
    parser.add_argument(
        "--graph-source",
        choices=["demo", "download"],
        default="demo",
        help="Use a synthetic demo graph or download a real SNAP/NR graph.",
    )
    parser.add_argument("--llm-model", help="Optional Hugging Face model name for THINK steps.")
    parser.add_argument("--llm-device", default="cpu", help="Device for LLM execution (cpu, cuda, auto, ...).")
    args = parser.parse_args()

    if args.graph_source == "download":
        registry = GraphRegistry()
        downloader = GraphDownloader(registry)
        downloader.ensure_graph(args.graph)
        graph = registry.get(args.graph)
    else:
        graph = _demo_graph(args.graph)

    tool = GraphTraversalTool(graph=graph, graph_id=args.graph)

    sample = TASK_GENERATORS[args.task](tool)  # type: ignore[arg-type]

    planner = None
    if args.llm_model:
        planner = LLMPlanner.from_pretrained(model_name=args.llm_model, device=args.llm_device)

    agent = ToolAugmentedAgent(tool, planner=planner)
    result = agent.solve(sample)

    payload = {
        "instruction": sample.instruction,
        "target_answer": sample.answer,
        "agent_prediction": result["prediction"],
        "trajectory": result["trajectory"],
        "penalty": result["penalty"],
        "tool_calls": result["tool_calls"],
    }
    print(json.dumps(payload, indent=2, default=list))


if __name__ == "__main__":
    main()

