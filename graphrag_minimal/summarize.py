from collections import Counter
from dataclasses import dataclass
import math
import re

from graphrag_minimal.corpus import Chunk
from graphrag_minimal.extract import STOP, normalise
from graphrag_minimal.graph import Graph

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Summary:
    community_id: int
    level: int
    entities: tuple[str, ...]
    chunks: tuple[int, ...]
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def sentence_pool(graph: Graph, members: list[str], chunks: list[Chunk]) -> tuple[list[str], tuple[int, ...]]:
    chunk_ids: set[int] = set()
    for key in members:
        chunk_ids.update(graph.entity_chunks.get(key, ()))
    ordered = tuple(sorted(chunk_ids))
    sentences: list[str] = []
    for chunk_id in ordered:
        for sentence in SENTENCE_RE.split(chunks[chunk_id].text):
            sentence = sentence.strip()
            if 40 <= len(sentence) <= 400:
                sentences.append(sentence)
    return sentences, ordered


def _idf(chunks: list[Chunk]) -> dict[str, float]:
    df: Counter[str] = Counter()
    for chunk in chunks:
        df.update({token for token in re.findall(r"[a-z]{3,}", chunk.text.lower()) if token not in STOP})
    total = max(1, len(chunks))
    return {token: math.log((total + 1) / (count + 1)) + 1.0 for token, count in df.items()}


def summarize_communities(
    graph: Graph,
    tree: list[dict],
    chunks: list[Chunk],
    top_sentences: int = 6,
    min_members: int = 3,
) -> list[Summary]:
    idf = _idf(chunks)
    summaries: list[Summary] = []
    seen: set[tuple[int, tuple[str, ...]]] = set()
    for index, community in enumerate(tree):
        members = community["members"]
        if len(members) < min_members:
            continue
        signature = (community["level"], tuple(members))
        if signature in seen:
            continue
        seen.add(signature)
        sentences, chunk_ids = sentence_pool(graph, members, chunks)
        if not sentences:
            continue
        member_keys = set(members)
        scored = []
        for sentence in sentences:
            tokens = {normalise(t) for t in re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", sentence)}
            coverage = len(tokens & member_keys)
            if coverage == 0:
                continue
            weight = sum(idf.get(token, 1.0) for token in tokens & member_keys)
            scored.append((coverage * 2.0 + weight, sentence))
        scored.sort(key=lambda row: (-row[0], row[1]))
        chosen: list[str] = []
        for _score, sentence in scored:
            if sentence in chosen:
                continue
            chosen.append(sentence)
            if len(chosen) >= top_sentences:
                break
        if not chosen:
            continue
        summaries.append(
            Summary(
                community_id=index,
                level=community["level"],
                entities=tuple(sorted(members)),
                chunks=chunk_ids,
                sentences=tuple(chosen),
            )
        )
    return summaries
