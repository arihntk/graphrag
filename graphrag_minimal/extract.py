from collections import Counter
from dataclasses import dataclass, field
import re

from graphrag_minimal.corpus import Chunk

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
PHRASE_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9+-]+(?:\s+(?:of|the|and)?\s*[A-Z][a-zA-Z0-9+-]+)*)\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
STOP = frozenset(
    "the a an and but or so if then this that these those we you they it he she his her their our its "
    "however therefore moreover furthermore thus also both each other such which who whom whose when where "
    "while although because since unless until within without across between during before after above below "
    "figure table section paper we our us they them their this that these those one two three four five "
    "in on at by for to of from with as is are was were be been being has have had do does did can could "
    "may might must will would should not no yes abstract introduction conclusion results discussion".split()
)
VERB_RE = re.compile(
    r"\b(?:is|are|was|were|uses?|used|using|builds?|built|extends?|improves?|improved|reduces?|"
    r"outperforms?|introduces?|proposes?|combines?|combine|stores?|retrieves?|retrieval|queries|"
    r"trains?|trained|evaluates?|supports?|requires?|contains?|includes?|links?|maps?)\b",
    re.I,
)
FULL_ACR_RE = re.compile(r"\b([A-Z][A-Za-z][A-Za-z\s]{2,60}?)\s*\(([A-Z]{2,8})s?\)")
TECH_TERMS = (
    "retrieval augmented generation", "knowledge graph", "vector database", "language model",
    "large language model", "reinforcement learning", "fine tuning", "chain of thought",
    "semantic search", "embedding", "hallucination", "summarization", "benchmark", "dataset",
    "agent memory", "episodic memory", "semantic memory", "context window", "prompt",
)


@dataclass(frozen=True)
class Entity:
    name: str
    key: str
    chunks: tuple[int, ...] = ()


@dataclass
class Extraction:
    entities: dict[str, Entity] = field(default_factory=dict)
    relations: Counter = field(default_factory=Counter)
    aliases: dict[str, str] = field(default_factory=dict)
    chunk_entities: dict[int, set[str]] = field(default_factory=dict)


def normalise(name: str) -> str:
    key = name.lower().strip(" .,;:")
    key = re.sub(r"^(the|a|an)\s+", "", key)
    if key.endswith("ies"):
        key = key[:-3] + "y"
    elif key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


def candidate_names(sentence: str) -> list[str]:
    names = [m.group(0).strip() for m in PHRASE_RE.finditer(sentence)]
    names += [m.group(0) for m in ACRONYM_RE.finditer(sentence)]
    low = sentence.lower()
    for term in TECH_TERMS:
        if term in low:
            names.append(term)
    out = []
    for name in names:
        if len(name) < 3 or name.lower() in STOP:
            continue
        if len(name.split()) > 4:
            continue
        if name.isupper() and len(name) < 2:
            continue
        out.append(name)
    return list(dict.fromkeys(out))


def extract(chunks: list[Chunk]) -> Extraction:
    result = Extraction()
    for chunk in chunks:
        found: set[str] = set()
        for sentence in SENTENCE_RE.split(chunk.text):
            names = candidate_names(sentence)
            for name in names:
                key = normalise(name)
                if len(key) < 3:
                    continue
                found.add(key)
                existing = result.entities.get(key)
                if existing is None:
                    result.entities[key] = Entity(name=name, key=key, chunks=(chunk.id,))
                elif chunk.id not in existing.chunks:
                    result.entities[key] = Entity(name=existing.name, key=key, chunks=tuple(sorted(existing.chunks + (chunk.id,))))
            spans = []
            for name in names:
                located = re.search(re.escape(name), sentence)
                if located:
                    spans.append((located.start(), located.end(), name))
            spans.sort()
            for i, (start_a, end_a, left) in enumerate(spans):
                for start_b, _end_b, right in spans[i + 1:]:
                    a, b = normalise(left), normalise(right)
                    if a == b:
                        continue
                    weight = 2.0 if VERB_RE.search(sentence[end_a:start_b]) else 1.0
                    pair = (a, b) if a < b else (b, a)
                    result.relations[pair] += weight
            for match in FULL_ACR_RE.finditer(sentence):
                full, acronym = normalise(match.group(1)), match.group(2).lower()
                if len(full) > 2:
                    result.aliases[full] = acronym
        result.chunk_entities[chunk.id] = found
    _merge_aliases(result)
    return result


def _merge_aliases(result: Extraction) -> None:
    mapping: dict[str, str] = {}
    for full, acronym in result.aliases.items():
        if acronym in result.entities and full in result.entities and acronym != full:
            mapping[acronym] = full
    if not mapping:
        return
    for acronym, full in mapping.items():
        short = result.entities.pop(acronym, None)
        target = result.entities[full]
        chunks = tuple(sorted(set(target.chunks) | set(short.chunks if short else ())))
        result.entities[full] = Entity(name=target.name, key=full, chunks=chunks)
    remapped: Counter = Counter()
    for (a, b), weight in result.relations.items():
        left, right = mapping.get(a, a), mapping.get(b, b)
        if left == right:
            continue
        pair = (left, right) if left < right else (right, left)
        remapped[pair] += weight
    result.relations = remapped
    for chunk_id, keys in result.chunk_entities.items():
        result.chunk_entities[chunk_id] = {mapping.get(key, key) for key in keys}
