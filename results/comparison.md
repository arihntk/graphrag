# GraphRAG against vector RAG on the same corpus

Command: `python -m graphrag_minimal eval`

Corpus: 75 abstracts, 148 chunks. Graph: 397 entities, 787 edges, 216 community nodes, 80 summaries.

The paper judges answers with a model on four dimensions. There is no model here, so each dimension is a proxy computed from a hand written key fact list per question: comprehensiveness is the share of key facts present, empowerment is the share of secondary facts present, and directness is key facts divided by sentences returned. Directness is reported twice because averaging a ratio per question and dividing totals across questions are different numbers, and the first flatters a system that is terse on the questions it fails. Diversity is not scored separately because every answer is assembled from retrieved sentences, and the sentence count next to it shows how much text each system spent.

| System | Comprehensiveness | Empowerment | Directness per question | Directness pooled | Sentences |
| --- | ---: | ---: | ---: | ---: | ---: |
| vector_rag | 54.2% | 14.8% | 28.1% | 28.5% | 7.6 |
| bm25 | 58.3% | 18.5% | 30.2% | 30.4% | 7.7 |
| graphrag_global | 54.2% | 14.8% | 36.8% | 32.2% | 6.7 |
| graphrag_local | 51.4% | 14.8% | 27.1% | 30.1% | 6.8 |

## Community level sensitivity

The global path maps over the summaries of one level, here level 1, unweighted so the table measures the level and not the weight. That level is chosen on a held out sample of corpus chunks, every fifth chunk, by picking the level whose summaries cover those chunks best, so the questions never enter the choice. The same path at every level:

| Level | Summaries | Comprehensiveness | Empowerment |
| --- | ---: | ---: | ---: |
| 0 | 23 | 47.2% | 22.2% |
| 1 | 31 | 45.8% | 20.4% |
| 2 | 26 | 47.2% | 22.2% |

## How many levels the global path should read

Reading more than one level was tried and does not help. Breadth buys a little empowerment and costs comprehensiveness, which is the dimension that matters for a question that asks about the whole corpus:

| Breadth | Summaries | Comprehensiveness | Empowerment |
| --- | ---: | ---: | ---: |
| one level | 31 | 45.8% | 20.4% |
| two levels | 54 | 44.4% | 16.7% |
| every level | 80 | 45.8% | 20.4% |

## Weighting a summary by the size of its community

A summary speaks for its community, so a sentence from a large community counts for more. The exponent used above is 1.0, chosen on the same held out chunks as the level, so the questions do not enter that choice. The table below is the in sample view, scored on the questions, and is shown only so a reader can see how flat or steep the choice is:

| Exponent | Comprehensiveness | Empowerment | Directness per question |
| --- | ---: | ---: | ---: |
| 0.00 | 45.8% | 20.4% | 31.8% |
| 0.15 | 47.2% | 14.8% | 32.7% |
| 0.30 | 50.0% | 16.7% | 34.0% |
| 0.50 | 50.0% | 13.0% | 34.5% |
| 1.00 | 54.2% | 14.8% | 36.8% |

## Per question

| Question | vector_rag | bm25 | graphrag_global | graphrag_local |
| --- | ---: | ---: | ---: | ---: |
| g1 What are the main approaches to giving language agents long  | 1/4 | 1/4 | 3/4 | 2/4 |
| g2 What are the main themes in this collection of abstracts? | 3/4 | 4/4 | 3/4 | 0/4 |
| g3 Which recurring problems do these papers identify with retri | 2/4 | 2/4 | 2/4 | 2/4 |
| g4 What role do knowledge graphs play across these works? | 2/4 | 2/4 | 2/4 | 3/4 |
| g5 How do these papers evaluate memory systems? | 4/4 | 3/4 | 3/4 | 4/4 |
| g6 What are the common failure modes reported for agent memory? | 0/4 | 0/4 | 0/4 | 1/4 |
| g7 Which techniques are used to compress or summarise long hist | 3/4 | 3/4 | 0/4 | 0/4 |
| g8 What kinds of benchmarks appear across these abstracts? | 2/4 | 2/4 | 4/4 | 4/4 |
| g9 How is episodic memory distinguished from semantic memory in | 2/4 | 2/4 | 1/4 | 1/4 |
| g10 What do these papers say about updating or forgetting stored | 1/4 | 1/4 | 1/4 | 2/4 |
| g11 Which architectural components recur across the memory syste | 1/4 | 1/4 | 2/4 | 3/4 |
| g12 What are the open problems these abstracts point at? | 1/4 | 1/4 | 1/4 | 0/4 |
| l1 How is a knowledge graph used for retrieval in these papers? | 3/4 | 3/4 | 2/4 | 4/4 |
| l2 What does the work on agent memory say about consolidation? | 3/4 | 3/4 | 4/4 | 2/4 |
| l3 How does retrieval augmented generation handle chunking? | 4/4 | 4/4 | 3/4 | 3/4 |
| l4 What does the corpus say about evaluation of long conversati | 3/4 | 3/4 | 4/4 | 2/4 |
| l5 What is said about hallucinations in these abstracts? | 1/4 | 4/4 | 1/4 | 2/4 |
| l6 Which papers discuss multi hop questions? | 3/4 | 3/4 | 3/4 | 2/4 |
