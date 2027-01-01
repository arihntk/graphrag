import json
import re
from dataclasses import dataclass
from pathlib import Path

from graphrag_minimal.baseline import bm25_answer, vector_rag_answer
from graphrag_minimal.corpus import chunk_corpus, load_corpus
from graphrag_minimal.extract import extract
from graphrag_minimal.graph import build_graph, hierarchical_communities
from graphrag_minimal.query import global_query, local_query
from graphrag_minimal.summarize import summarize_communities

DEFAULT_QUESTIONS = Path("data/questions.jsonl")
DEFAULT_OUTPUT = Path("results/comparison.md")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Item:
    id: str
    kind: str
    question: str
    key_facts: tuple[str, ...]
    follow_up: tuple[str, ...]


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[Item]:
    items = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        items.append(
            Item(
                id=raw["id"],
                kind=raw["kind"],
                question=raw["question"],
                key_facts=tuple(raw["key_facts"]),
                follow_up=tuple(raw.get("follow_up", ())),
            )
        )
    return items


def _covered(answer: str, facts: tuple[str, ...]) -> set[str]:
    low = answer.lower()
    return {fact for fact in facts if fact.lower() in low}


def score_answer(answer: str, item: Item) -> dict[str, float]:
    covered = _covered(answer, item.key_facts)
    follow = _covered(answer, item.follow_up)
    sentences = [s for s in SENTENCE_RE.split(answer.strip()) if s]
    return {
        "comprehensiveness": len(covered) / len(item.key_facts) if item.key_facts else 0.0,
        "empowerment": len(follow) / len(item.follow_up) if item.follow_up else 0.0,
        "directness": len(covered) / len(sentences) if sentences else 0.0,
        "sentences": float(len(sentences)),
    }


def _content_terms(text: str) -> set[str]:
    from graphrag_minimal.baseline import _terms

    return set(_terms(text))


def select_level(summaries: list, chunks: list, every: int = 5) -> int:
    held_out = chunks[::every]
    levels = sorted({summary.level for summary in summaries})
    best_level, best_score = levels[0], -1.0
    for level in levels:
        subset = [summary for summary in summaries if summary.level == level]
        if not subset:
            continue
        scores = []
        for chunk in held_out:
            wanted = _content_terms(chunk.text)
            if not wanted:
                continue
            overlap = max((len(wanted & _content_terms(summary.text)) for summary in subset), default=0)
            scores.append(overlap / len(wanted))
        score = sum(scores) / len(scores) if scores else 0.0
        if score > best_score:
            best_level, best_score = level, score
    return best_level


def select_size_power(summaries: list, chunks: list, exponents: tuple[float, ...] = (0.0, 0.15, 0.3, 0.5, 1.0), every: int = 5) -> float:
    held_out = chunks[::every]
    best_power, best_score = exponents[0], -1.0
    for power in exponents:
        scores = []
        for chunk in held_out:
            wanted = _content_terms(chunk.text)
            if not wanted:
                continue
            best = 0.0
            for summary in summaries:
                weight = (1.0 + len(summary.entities)) ** power if power else 1.0
                overlap = len(wanted & _content_terms(summary.text))
                if overlap:
                    best = max(best, overlap * weight / len(wanted))
            scores.append(best)
        score = sum(scores) / len(scores) if scores else 0.0
        if score > best_score:
            best_power, best_score = power, score
    return best_power


def run(questions_path: str | Path = DEFAULT_QUESTIONS, output: str | Path = DEFAULT_OUTPUT, k: int = 5) -> dict:
    documents = load_corpus()
    chunks = chunk_corpus(documents)
    extraction = extract(chunks)
    graph = build_graph(extraction)
    tree = hierarchical_communities(graph)
    summaries = summarize_communities(graph, tree, chunks)
    items = load_questions(questions_path)

    chosen_level = select_level(summaries, chunks)
    chosen_power = select_size_power([s for s in summaries if s.level == chosen_level], chunks)
    leaf_summaries = [summary for summary in summaries if summary.level == chosen_level]
    systems = {
        "vector_rag": lambda item: vector_rag_answer(item.question, chunks, top_k=k),
        "bm25": lambda item: bm25_answer(item.question, chunks, top_k=k),
        "graphrag_global": lambda item: global_query(item.question, leaf_summaries, size_power=chosen_power),
        "graphrag_local": lambda item: local_query(item.question, graph, chunks, hops=2),
    }
    rows: dict[str, list[dict]] = {name: [] for name in systems}
    totals: dict[str, dict[str, float]] = {name: {"covered": 0.0, "sentences": 0.0} for name in systems}
    answers: dict[str, dict[str, str]] = {name: {} for name in systems}
    for name, runner in systems.items():
        for item in items:
            answer = runner(item)
            answers[name][item.id] = answer
            scored = score_answer(answer, item)
            rows[name].append(scored)
            covered = len(_covered(answer, item.key_facts))
            totals[name]["covered"] += covered
            totals[name]["sentences"] += scored["sentences"]

    level_rows = []
    for level in sorted({summary.level for summary in summaries}):
        subset = [summary for summary in summaries if summary.level == level]
        level_scores = [score_answer(global_query(item.question, subset, size_power=0.0), item) for item in items]
        level_rows.append(
            (
                level,
                len(subset),
                sum(row["comprehensiveness"] for row in level_scores) / len(level_scores),
                sum(row["empowerment"] for row in level_scores) / len(level_scores),
            )
        )
    breadth_rows = []
    for label, levels in (
        ("one level", {chosen_level}),
        ("two levels", {chosen_level, max(0, chosen_level - 1)}),
        ("every level", {summary.level for summary in summaries}),
    ):
        subset = [summary for summary in summaries if summary.level in levels]
        breadth_scores = [score_answer(global_query(item.question, subset, size_power=0.0), item) for item in items]
        breadth_rows.append(
            (
                label,
                len(subset),
                sum(row["comprehensiveness"] for row in breadth_scores) / len(breadth_scores),
                sum(row["empowerment"] for row in breadth_scores) / len(breadth_scores),
            )
        )
    weight_rows = []
    for power in (0.0, 0.15, 0.3, 0.5, 1.0):
        power_scores = [
            score_answer(global_query(item.question, leaf_summaries, size_power=power), item) for item in items
        ]
        weight_rows.append(
            (
                power,
                sum(row["comprehensiveness"] for row in power_scores) / len(power_scores),
                sum(row["empowerment"] for row in power_scores) / len(power_scores),
                sum(row["directness"] for row in power_scores) / len(power_scores),
            )
        )
    report = {
        "graph": graph.stats(),
        "breadth": breadth_rows,
        "weights": weight_rows,
        "levels": level_rows,
        "global_level": chosen_level,
        "global_power": chosen_power,
        "communities": len(tree),
        "summaries": len(summaries),
        "chunks": len(chunks),
        "documents": len(documents),
        "questions": len(items),
        "systems": {
            name: {
                "comprehensiveness": sum(r["comprehensiveness"] for r in rows[name]) / len(rows[name]),
                "empowerment": sum(r["empowerment"] for r in rows[name]) / len(rows[name]),
                "directness": sum(r["directness"] for r in rows[name]) / len(rows[name]),
                "sentences": sum(r["sentences"] for r in rows[name]) / len(rows[name]),
                "directness_pooled": (
                    totals[name]["covered"] / totals[name]["sentences"] if totals[name]["sentences"] else 0.0
                ),
            }
            for name in systems
        },
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(render(report, items, answers))
    return report


def render(report: dict, items: list[Item], answers: dict[str, dict[str, str]]) -> str:
    lines = [
        "# GraphRAG against vector RAG on the same corpus",
        "",
        "Command: `python -m graphrag_minimal eval`",
        "",
        f"Corpus: {report['documents']} abstracts, {report['chunks']} chunks. Graph: {report['graph']['nodes']} entities, "
        f"{report['graph']['edges']} edges, {report['communities']} community nodes, {report['summaries']} summaries.",
        "",
        "The paper judges answers with a model on four dimensions. There is no model here, so each dimension is a proxy "
        "computed from a hand written key fact list per question: comprehensiveness is the share of key facts present, "
        "empowerment is the share of secondary facts present, and directness is key facts divided by sentences returned. Directness is "
        "reported twice because averaging a ratio per question and dividing totals across questions are different numbers, and the first "
        "flatters a system that is terse on the questions it fails. "
        "Diversity is not scored separately because every answer is assembled from retrieved sentences, and the sentence "
        "count next to it shows how much text each system spent.",
        "",
        "| System | Comprehensiveness | Empowerment | Directness per question | Directness pooled | Sentences |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, scores in report["systems"].items():
        lines.append(
            f"| {name} | {scores['comprehensiveness'] * 100:.1f}% | {scores['empowerment'] * 100:.1f}% | "
            f"{scores['directness'] * 100:.1f}% | {scores['directness_pooled'] * 100:.1f}% | {scores['sentences']:.1f} |"
        )
    lines.extend(["", "## Community level sensitivity", "",
                  f"The global path maps over the summaries of one level, here level {report['global_level']}, unweighted so the "
                  "table measures the level and not the weight. That level is "
                  "chosen on a held out sample of corpus chunks, every fifth chunk, by picking the level whose summaries cover "
                  "those chunks best, so the questions never enter the choice. The same path at every level:", "",
                  "| Level | Summaries | Comprehensiveness | Empowerment |",
                  "| --- | ---: | ---: | ---: |"])
    for level, count, comp, emp in report["levels"]:
        lines.append(f"| {level} | {count} | {comp * 100:.1f}% | {emp * 100:.1f}% |")
    lines.extend(["", "## How many levels the global path should read", "",
                  "Reading more than one level was tried and does not help. Breadth buys a little empowerment and costs "
                  "comprehensiveness, which is the dimension that matters for a question that asks about the whole corpus:", "",
                  "| Breadth | Summaries | Comprehensiveness | Empowerment |",
                  "| --- | ---: | ---: | ---: |"])
    for label, count, comp, emp in report["breadth"]:
        lines.append(f"| {label} | {count} | {comp * 100:.1f}% | {emp * 100:.1f}% |")
    lines.extend(["", "## Weighting a summary by the size of its community", "",
                  "A summary speaks for its community, so a sentence from a large community counts for more. The exponent used above is "
                  f"{report['global_power']}, chosen on the same held out chunks as the level, so the questions do not enter that choice. "
                  "The table below is the in sample view, scored on the questions, and is shown only so a reader can see how flat or "
                  "steep the choice is:", "",
                  "| Exponent | Comprehensiveness | Empowerment | Directness per question |",
                  "| --- | ---: | ---: | ---: |"])
    for power, comp, emp, direct in report["weights"]:
        lines.append(f"| {power:.2f} | {comp * 100:.1f}% | {emp * 100:.1f}% | {direct * 100:.1f}% |")
    lines.extend(["", "## Per question", "", "| Question | vector_rag | bm25 | graphrag_global | graphrag_local |", "| --- | ---: | ---: | ---: | ---: |"])
    for item in items:
        cells = []
        for name in ("vector_rag", "bm25", "graphrag_global", "graphrag_local"):
            covered = _covered(answers[name][item.id], item.key_facts)
            cells.append(f"{len(covered)}/{len(item.key_facts)}")
        lines.append(f"| {item.id} {item.question[:60]} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)
