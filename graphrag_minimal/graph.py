from collections import Counter, defaultdict
from dataclasses import dataclass, field
import random

from graphrag_minimal.extract import Extraction


@dataclass
class Graph:
    nodes: dict[str, str] = field(default_factory=dict)
    edges: dict[tuple[str, str], float] = field(default_factory=dict)
    adjacency: dict[str, dict[str, float]] = field(default_factory=dict)
    entity_chunks: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def add_edge(self, a: str, b: str, weight: float) -> None:
        if a == b:
            return
        key = (a, b) if a < b else (b, a)
        self.edges[key] = self.edges.get(key, 0.0) + weight
        self.adjacency.setdefault(a, {})[b] = self.adjacency.setdefault(a, {}).get(b, 0.0) + weight
        self.adjacency.setdefault(b, {})[a] = self.adjacency.setdefault(b, {}).get(a, 0.0) + weight

    def degree(self, node: str) -> float:
        return sum(self.adjacency.get(node, {}).values())

    def neighbours(self, node: str) -> dict[str, float]:
        return self.adjacency.get(node, {})

    def stats(self) -> dict[str, int]:
        return {"nodes": len(self.nodes), "edges": len(self.edges)}


def build_graph(extraction: Extraction, min_edge_weight: float = 2.0, max_nodes: int = 600) -> Graph:
    graph = Graph()
    ranked = sorted(extraction.entities.values(), key=lambda e: (-len(e.chunks), e.key))
    keep = {entity.key for entity in ranked[:max_nodes]}
    for key in keep:
        entity = extraction.entities[key]
        graph.nodes[key] = entity.name
        graph.entity_chunks[key] = entity.chunks
    for (a, b), weight in extraction.relations.items():
        if a in keep and b in keep and weight >= min_edge_weight:
            graph.add_edge(a, b, float(weight))
    return graph


def louvain(graph: Graph, seed: int = 7, resolution: float = 1.0, max_passes: int = 20) -> dict[str, int]:
    nodes = sorted(graph.nodes)
    if not nodes:
        return {}
    rng = random.Random(seed)
    community = {node: index for index, node in enumerate(nodes)}
    total_weight = sum(graph.edges.values()) or 1.0
    degrees = {node: graph.degree(node) for node in nodes}

    for _ in range(max_passes):
        moved = False
        order = nodes[:]
        rng.shuffle(order)
        for node in order:
            current = community[node]
            weights: Counter[int] = Counter()
            for neighbour, weight in graph.neighbours(node).items():
                weights[community[neighbour]] += weight
            del weights[current]
            best, best_gain = current, 0.0
            for candidate, weight in weights.items():
                gain = weight - resolution * degrees[node] * _community_degree(community, degrees, candidate) / (2.0 * total_weight)
                if gain > best_gain:
                    best, best_gain = candidate, gain
            if best != current:
                community[node] = best
                moved = True
        if not moved:
            break
    return _compact(community)


def _community_degree(community: dict[str, int], degrees: dict[str, float], target: int) -> float:
    return sum(degrees[node] for node, label in community.items() if label == target)


def _compact(labels: dict[str, int]) -> dict[str, int]:
    order = sorted(set(labels.values()))
    mapping = {old: new for new, old in enumerate(order)}
    return {node: mapping[label] for node, label in labels.items()}


def hierarchical_communities(graph: Graph, levels: int = 3, min_size: int = 4, seed: int = 7) -> list[dict]:
    tree: list[dict] = []
    frontier = [sorted(graph.nodes)]
    for level in range(levels):
        next_frontier: list[list[str]] = []
        for members in frontier:
            if len(members) < min_size:
                tree.append({"level": level, "members": members, "label": None})
                continue
            sub = _subgraph(graph, members)
            labels = louvain(sub, seed=seed + level)
            groups: dict[int, list[str]] = defaultdict(list)
            for node, label in labels.items():
                groups[label].append(node)
            if len(groups) <= 1:
                tree.append({"level": level, "members": members, "label": None})
                continue
            for label in sorted(groups):
                group = sorted(groups[label])
                tree.append({"level": level, "members": group, "label": label})
                if len(group) >= min_size:
                    next_frontier.append(group)
        if not next_frontier:
            break
        frontier = next_frontier
    return tree


def _subgraph(graph: Graph, members: list[str]) -> Graph:
    keep = set(members)
    sub = Graph()
    for node in members:
        sub.nodes[node] = graph.nodes.get(node, node)
        sub.entity_chunks[node] = graph.entity_chunks.get(node, ())
    for (a, b), weight in graph.edges.items():
        if a in keep and b in keep:
            sub.add_edge(a, b, weight)
    return sub
