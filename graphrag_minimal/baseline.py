import math
import re
from collections import Counter

from graphrag_minimal.corpus import Chunk
from graphrag_minimal.extract import STOP

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _terms(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z]{3,}", text.lower()) if token not in STOP]


def rank_chunks(question: str, chunks: list[Chunk], top_k: int = 5) -> list[Chunk]:
    docs = [_terms(chunk.text) for chunk in chunks]
    df: Counter[str] = Counter()
    for tokens in docs:
        df.update(set(tokens))
    total = max(1, len(chunks))
    query = _terms(question)
    if not query:
        return []
    scored = []
    for chunk, tokens in zip(chunks, docs):
        counts = Counter(tokens)
        length = math.sqrt(sum(value * value for value in counts.values())) or 1.0
        score = 0.0
        for term in set(query):
            if term in counts:
                idf = math.log((total + 1) / (df[term] + 1)) + 1.0
                score += (1.0 + math.log(counts[term])) * idf
        scored.append((score / length, chunk.id, chunk))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [chunk for score, _id, chunk in scored[:top_k] if score > 0.0]


def rank_chunks_bm25(question: str, chunks: list[Chunk], top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[Chunk]:
    docs = [_terms(chunk.text) for chunk in chunks]
    df: Counter[str] = Counter()
    for tokens in docs:
        df.update(set(tokens))
    total = max(1, len(chunks))
    average_length = sum(len(tokens) for tokens in docs) / total or 1.0
    query = _terms(question)
    if not query:
        return []
    scored = []
    for chunk, tokens in zip(chunks, docs):
        counts = Counter(tokens)
        length = len(tokens) or 1
        score = 0.0
        for term in set(query):
            if term not in counts:
                continue
            idf = math.log(1.0 + (total - df[term] + 0.5) / (df[term] + 0.5))
            denominator = counts[term] + k1 * (1.0 - b + b * length / average_length)
            score += idf * counts[term] * (k1 + 1.0) / denominator
        scored.append((score, chunk.id, chunk))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [chunk for score, _id, chunk in scored[:top_k] if score > 0.0]


def bm25_answer(question: str, chunks: list[Chunk], top_k: int = 5, sentences: int = 8) -> str:
    return _answer_from(question, rank_chunks_bm25(question, chunks, top_k), sentences)


def vector_rag_answer(question: str, chunks: list[Chunk], top_k: int = 5, sentences: int = 8) -> str:
    return _answer_from(question, rank_chunks(question, chunks, top_k), sentences)


def _answer_from(question: str, picked: list[Chunk], sentences: int = 8) -> str:
    query_terms = set(_terms(question))
    candidates: list[tuple[float, str]] = []
    for chunk in picked:
        for sentence in SENTENCE_RE.split(chunk.text):
            sentence = sentence.strip()
            if not (40 <= len(sentence) <= 400):
                continue
            terms = set(_terms(sentence))
            overlap = len(query_terms & terms)
            if overlap == 0:
                continue
            candidates.append((overlap, sentence))
    candidates.sort(key=lambda row: (-row[0], row[1]))
    chosen: list[str] = []
    for _score, sentence in candidates:
        if sentence in chosen:
            continue
        chosen.append(sentence)
        if len(chosen) >= sentences:
            break
    return " ".join(chosen)
