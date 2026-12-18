import argparse
import sys

from graphrag_minimal.corpus import chunk_corpus, load_corpus
from graphrag_minimal.evaluate import run
from graphrag_minimal.extract import extract
from graphrag_minimal.graph import build_graph, hierarchical_communities
from graphrag_minimal.query import global_query, local_query
from graphrag_minimal.summarize import summarize_communities


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphrag_minimal")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="chunk, extract, build the graph and print its shape")
    for name in ("global", "local"):
        p = sub.add_parser(name, help=f"answer one question with the {name} path")
        p.add_argument("question")
    sub.add_parser("eval", help="run the comparison and write results/comparison.md")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.command == "eval":
        report = run()
        print(f"wrote results/comparison.md: {report['graph']} communities={report['communities']} summaries={report['summaries']}")
        for name, scores in report["systems"].items():
            print(f"  {name}: comp={scores['comprehensiveness']:.3f} emp={scores['empowerment']:.3f} dir={scores['directness']:.3f}")
        return 0

    chunks = chunk_corpus(load_corpus())
    extraction = extract(chunks)
    graph = build_graph(extraction)
    if args.command == "build":
        tree = hierarchical_communities(graph)
        summaries = summarize_communities(graph, tree, chunks)
        print(f"chunks={len(chunks)} entities={len(extraction.entities)} graph={graph.stats()} "
              f"communities={len(tree)} summaries={len(summaries)}")
        return 0

    tree = hierarchical_communities(graph)
    if args.command == "global":
        summaries = summarize_communities(graph, tree, chunks)
        print(global_query(args.question, summaries))
    else:
        print(local_query(args.question, graph, chunks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
