from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import gzip
import io
import shutil
import zipfile

import networkx as nx
import requests

DEFAULT_DATA_DIR = Path("data/graphs")

KNOWN_GRAPHS = {
    "ego-Facebook": {
        "dataset": "SNAP",
        "url": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
        "compression": "gz",
    },
    "ca-GrQc": {
        "dataset": "SNAP",
        "url": "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
        "compression": "gz",
    },
    "soc-advogato": {
        "dataset": "NetworkRepository",
        "url": "https://nrvis.com/download/data/soc/soc-advogato.zip",
        "compression": "zip",
    },
}


@dataclass
class GraphMetadata:
    graph_id: str
    dataset: str
    num_nodes: int
    num_edges: int
    path: Path

    def to_dict(self) -> Dict[str, str]:
        return {
            "graph_id": self.graph_id,
            "dataset": self.dataset,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "path": str(self.path),
        }


class GraphRegistry:
    """
    Lazy loader for SNAP / Network Repository graphs stored as edge lists.
    """

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, nx.Graph] = {}
        self._meta: Dict[str, GraphMetadata] = {}

    def register_edge_list(
        self,
        graph_id: str,
        dataset: str,
        edge_path: Path,
        directed: bool = False,
    ) -> GraphMetadata:
        graph = self._load_edge_list(edge_path, directed)
        self._cache[graph_id] = graph
        meta = GraphMetadata(
            graph_id=graph_id,
            dataset=dataset,
            num_nodes=graph.number_of_nodes(),
            num_edges=graph.number_of_edges(),
            path=edge_path,
        )
        self._meta[graph_id] = meta
        self._dump_meta()
        return meta

    def get(self, graph_id: str) -> nx.Graph:
        if graph_id not in self._cache:
            meta = self._load_meta().get(graph_id)
            if meta is None:
                raise KeyError(f"Graph {graph_id} not registered")
            graph = self._load_edge_list(meta.path, directed=False)
            self._cache[graph_id] = graph
            self._meta[graph_id] = meta
        return self._cache[graph_id]

    def metadata(self, graph_id: str) -> Optional[GraphMetadata]:
        if graph_id in self._meta:
            return self._meta[graph_id]
        return self._load_meta().get(graph_id)

    def list_graphs(self) -> Dict[str, GraphMetadata]:
        if not self._meta:
            self._meta = self._load_meta()
        return dict(self._meta)

    # ------------------------------------------------------------------
    def _load_edge_list(self, edge_path: Path, directed: bool) -> nx.Graph:
        if not edge_path.exists():
            raise FileNotFoundError(edge_path)
        loader = nx.read_edgelist if not directed else nx.read_edgelist  # simple placeholder
        graph = loader(edge_path)
        if not directed:
            graph = graph.to_undirected()
        return graph

    def _meta_file(self) -> Path:
        return self.data_dir / "registry.json"

    def _dump_meta(self) -> None:
        payload = {graph_id: meta.to_dict() for graph_id, meta in self._meta.items()}
        self._meta_file().write_text(json.dumps(payload, indent=2))

    def _load_meta(self) -> Dict[str, GraphMetadata]:
        path = self._meta_file()
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
        return {
            graph_id: GraphMetadata(
                graph_id=graph_id,
                dataset=meta["dataset"],
                num_nodes=meta["num_nodes"],
                num_edges=meta["num_edges"],
                path=Path(meta["path"]),
            )
            for graph_id, meta in data.items()
        }


class GraphDownloader:
    """
    Downloads well-known graphs from SNAP / Network Repository into the registry.
    """

    def __init__(self, registry: GraphRegistry, download_dir: Path = DEFAULT_DATA_DIR) -> None:
        self.registry = registry
        self.download_dir = download_dir
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def ensure_graph(self, graph_id: str) -> GraphMetadata:
        meta = self.registry.metadata(graph_id)
        if meta:
            return meta
        if graph_id not in KNOWN_GRAPHS:
            raise KeyError(f"Graph {graph_id} is not in the known dataset map.")
        info = KNOWN_GRAPHS[graph_id]
        edge_path = self.download_dir / f"{graph_id}.edgelist"
        if not edge_path.exists():
            self._download_edge_list(info["url"], edge_path, info.get("compression"))
        return self.registry.register_edge_list(
            graph_id=graph_id,
            dataset=info["dataset"],
            edge_path=edge_path,
            directed=False,
        )

    def _download_edge_list(self, url: str, dest: Path, compression: Optional[str]) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            if compression == "gz":
                with gzip.GzipFile(fileobj=response.raw) as gz, dest.open("wb") as out_file:
                    shutil.copyfileobj(gz, out_file)
            elif compression == "zip":
                buffer = io.BytesIO(response.content)
                with zipfile.ZipFile(buffer) as archive:
                    members = [name for name in archive.namelist() if name.endswith(".txt") or name.endswith(".edges")]
                    if not members:
                        raise ValueError("Zip archive did not contain a .txt/.edges file.")
                    member = members[0]
                    with archive.open(member) as src, dest.open("wb") as out_file:
                        shutil.copyfileobj(src, out_file)
            else:
                with dest.open("wb") as out_file:
                    shutil.copyfileobj(response.raw, out_file)

