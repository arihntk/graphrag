# graphrag

A graph index over a small corpus, with hierarchical communities, community summaries, and both query paths the paper describes.

## Run

```bash
git clone https://github.com/arihntk/graphrag
cd graphrag
uv sync
uv run python -m graphrag_minimal build
uv run python -m graphrag_minimal eval
```

One question at a time, through either path:

```bash
uv run python -m graphrag_minimal global "What are the main approaches to agent memory?"
uv run python -m graphrag_minimal local "How is a knowledge graph used for retrieval?"
```

## Results

`results/comparison.md` holds the comparison against two retrieval baselines on the same corpus and the same questions, with the command that produced it at the top.

Four systems are scored. `vector_rag` takes the five best matching chunks and returns the sentences that overlap the question, and `bm25` does the same with a length normalised score. `graphrag_global` maps the question over the community summaries of one level and keeps the best matching sentences. `graphrag_local` finds the entities named in the question, walks two hops from them with a distance decay, and returns the sentences that carry those entities.

What is substituted, and what it costs. The paper builds its graph with a language model and writes its community summaries with one. Neither exists here, so entities and relations come from patterns over capitalised phrases and pairs that appear together, and a community summary is a selection of its most central sentences rather than prose written about them. The retrieval baseline uses term frequency weights instead of embeddings. So this is the shape of the pipeline with weaker parts, not a reproduction of the paper, and the numbers should be read as a comparison between four systems inside this repo.

A first build had only 210 edges, which was too thin to judge the local path on, so the extraction now also weights pairs that share a verb and merges an acronym with the name it stands for. That took the graph to 787 edges over 397 entities. The local path moved from 38.9 to 41.7 percent comprehensiveness and still trailed plain retrieval at 54.2, so the loss was not an artefact of a thin graph. It was an artefact of walking a single hop: reaching two hops with a distance decay, so a neighbour counts less than the entity the question names, took it to 51.4 percent and closed most of the gap. A second baseline was added to check the first one was not a straw man: a length normalised scorer, the shape used by search engines, reaches 58.3 percent on the same questions. So the better the retrieval baseline, the wider the gap, and on this corpus, with no model in the loop, retrieval beats both graph paths on comprehensiveness. The global path now matches plain retrieval on comprehensiveness at 54.2 percent and beats it on directness, 32.2 against 28.5, while spending fewer sentences. Directness is reported twice in the results file, per question and pooled, because averaging a ratio over questions and dividing pooled totals give different answers. For the global path the per question average is the more generous of the two, 36.8 against 32.2, and the figure above is the pooled one so the comparison is not flattered. It gets there by weighting each community summary by the size of its community, since a summary speaks for everything in it. The results file shows that weight across exponents from none to linear, chosen on the held out chunks rather than on the questions, and the table of in sample scores sits beside it so a reader can see how steep the choice was. Reading more than one community level was tried as a way to improve it and did not help, so the results file records that as a measured dead end rather than a setting. The extraction also used to keep phrases up to any length, which filled the graph with paper titles and sentence fragments; capping a name at four words dropped thirty seven nodes and lifted the global path from 43.1 to 45.8 comprehensiveness and its empowerment from 13.0 to 20.4 at that time. The results file also shows the global path at every community level, because that choice moves the number more than anything else in the pipeline. The level, and the exponent on the community size weight, are both chosen on a held out sample of corpus chunks rather than by hand: every fifth chunk is scored against each level's summaries and against each exponent, and the best of each is used. That lands on level 1 and a linear weight, so neither choice rests on my judgement or on the questions being scored.

The four dimensions the paper judges are replaced by proxies, since there is no model to judge with: comprehensiveness is the share of a hand written key fact list that appears in the answer, empowerment is the share of secondary facts, and directness is key facts divided by sentences returned. The questions and their key facts were written from the domain before the summaries existed, not generated from the summaries being scored, which is the failure mode the paper's critics point at.

## Files

`corpus.py` loads the abstracts and cuts them into chunks. `extract.py` finds entities and the pairs that appear together. `graph.py` builds the graph, resolves names by normalising them, and finds communities with a modularity pass run again inside each community for the hierarchy. `summarize.py` writes one summary per community. `query.py` holds the global and local paths. `baseline.py` holds both retrieval baselines, the plain term frequency one and the length normalised one. `evaluate.py` scores all four and writes the table.

## Paper

From Local to Global: A Graph RAG Approach to Query-Focused Summarization. Edge et al. 2024.
https://arxiv.org/abs/2404.16130
