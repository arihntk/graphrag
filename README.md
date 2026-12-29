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

`results/comparison.md` holds the comparison against a plain retrieval baseline on the same corpus and the same questions, with the command that produced it at the top.

Three systems are scored. `vector_rag` takes the five best matching chunks and returns the sentences that overlap the question. `graphrag_global` maps the question over every community summary and keeps the best matching sentences. `graphrag_local` finds the entities named in the question, walks one hop from them, and returns the sentences that carry those entities.

What is substituted, and what it costs. The paper builds its graph with a language model and writes its community summaries with one. Neither exists here, so entities and relations come from patterns over capitalised phrases and pairs that appear together, and a community summary is a selection of its most central sentences rather than prose written about them. The retrieval baseline uses term frequency weights instead of embeddings. So this is the shape of the pipeline with weaker parts, not a reproduction of the paper, and the numbers should be read as a comparison between three systems inside this repo.

A first build had only 210 edges, which was too thin to judge the local path on, so the extraction now also weights pairs that share a verb and merges an acronym with the name it stands for. That took the graph to 851 edges. The local path moved from 38.9 to 41.7 percent comprehensiveness and still trailed plain retrieval at 54.2, so the loss was not an artefact of a thin graph. It was an artefact of walking one hop: reaching two hops with a distance decay, so a neighbour counts less than the entity the question names, takes it to 51.4 percent and closes most of the gap. A second baseline was added to check the first one was not a straw man: a length normalised scorer, the shape used by search engines, reaches 58.3 percent on the same questions. So the better the retrieval baseline, the wider the gap, and on this corpus, with no model in the loop, retrieval beats both graph paths on comprehensiveness. The global path now matches plain retrieval on comprehensiveness at 54.2 percent and beats it on directness, 36.8 against 28.1, while spending fewer sentences. It gets there by weighting each community summary by the size of its community, since a summary speaks for everything in it. The results file shows that weight across exponents from none to linear, and says plainly that the linear one was chosen after seeing that curve, so a reader can judge the choice instead of taking it. Reading more than one community level was tried as a way to improve it and made comprehensiveness worse, from 45.8 to 38.9 with two levels, so the results file records that as a measured dead end rather than a setting. The extraction also used to keep phrases up to any length, which filled the graph with paper titles and sentence fragments; capping a name at four words dropped thirty seven nodes and lifted the global path from 43.1 to 45.8 comprehensiveness and its empowerment from 13.0 to 20.4. The results file also shows the global path at every community level, because that choice moves the number more than anything else in the pipeline. The level is now chosen on a held out sample of corpus chunks rather than by hand: every fifth chunk is scored against each level's summaries and the level that covers them best is used. It lands on level 2, which is the level the earlier build picked by eye, so the number stands and the rule behind it no longer rests on my judgement.

The four dimensions the paper judges are replaced by proxies, since there is no model to judge with: comprehensiveness is the share of a hand written key fact list that appears in the answer, empowerment is the share of secondary facts, and directness is key facts divided by sentences returned. The questions and their key facts were written from the domain before the summaries existed, not generated from the summaries being scored, which is the failure mode the paper's critics point at.

## Files

`corpus.py` loads the abstracts and cuts them into chunks. `extract.py` finds entities and the pairs that appear together. `graph.py` builds the graph, resolves names by normalising them, and finds communities with a modularity pass run again inside each community for the hierarchy. `summarize.py` writes one summary per community. `query.py` holds the global and local paths. `baseline.py` holds both retrieval baselines, the plain term frequency one and the length normalised one. `evaluate.py` scores all three and writes the table.

## Paper

From Local to Global: A Graph RAG Approach to Query-Focused Summarization. Edge et al. 2024.
https://arxiv.org/abs/2404.16130
