import re

from graphrag_minimal.corpus import Chunk
from graphrag_minimal.extract import STOP, normalise
from graphrag_minimal.graph import Graph
from graphrag_minimal.summarize import SENTENCE_RE, Summary

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+-]{2,}")


def _terms(text: str) -> set[str]:
    return {normalise(token) for token in TOKEN_RE.findall(text) if token.lower() not in STOP}


def global_query(question: str, summaries: list[Summary], sentences: int = 8, size_power: float = 1.0) -> str:
    terms = _terms(question)
    if not terms:
        return ""
    partials: list[tuple[float, int, str]] = []
    for summary in summaries:
        weight = (1.0 + len(summary.entities)) ** size_power if size_power else 1.0
        for sentence in summary.sentences:
            overlap = len(terms & _terms(sentence))
            if overlap == 0:
                continue
            partials.append((overlap * weight / (1.0 + 0.01 * len(sentence)), summary.community_id, sentence))
    partials.sort(key=lambda row: (-row[0], row[1], row[2]))
    chosen: list[str] = []
    for _score, _community, sentence in partials:
        if sentence in chosen:
            continue
        chosen.append(sentence)
        if len(chosen) >= sentences:
            break
    return " ".join(chosen)


def match_entities(question: str, graph: Graph) -> list[str]:
    terms = _terms(question)
    hits = []
    for key, name in graph.nodes.items():
        name_terms = _terms(name)
        if not name_terms:
            continue
        if name_terms <= terms or key in terms:
            hits.append(key)
    hits.sort(key=lambda key: (-graph.degree(key), key))
    return hits


def local_query(question: str, graph: Graph, chunks: list[Chunk], sentences: int = 8, hops: int = 1) -> str:
    seeds = match_entities(question, graph)
    if not seeds:
        return ""
    distance: dict[str, int] = {node: 0 for node in seeds}
    frontier = set(seeds)
    for step in range(1, hops + 1):
        next_frontier = set()
        for node in frontier:
            for neighbour in graph.neighbours(node):
                if neighbour not in distance:
                    distance[neighbour] = step
                    next_frontier.add(neighbour)
        frontier = next_frontier
    visited = set(distance)
    terms = _terms(question)
    chunk_ids: set[int] = set()
    for node in visited:
        chunk_ids.update(graph.entity_chunks.get(node, ()))
    candidates: list[tuple[float, int, str]] = []
    for chunk_id in sorted(chunk_ids):
        for sentence in SENTENCE_RE.split(chunks[chunk_id].text):
            sentence = sentence.strip()
            if not (40 <= len(sentence) <= 400):
                continue
            sentence_terms = _terms(sentence)
            entity_hits = sum(1.0 / (1.0 + distance[node]) for node in visited & sentence_terms)
            if entity_hits == 0:
                continue
            overlap = len(terms & sentence_terms)
            candidates.append((entity_hits * 2.0 + overlap, chunk_id, sentence))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    chosen: list[str] = []
    for _score, _chunk, sentence in candidates:
        if sentence in chosen:
            continue
        chosen.append(sentence)
        if len(chosen) >= sentences:
            break
    return " ".join(chosen)
