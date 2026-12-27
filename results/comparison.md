# GraphRAG against vector RAG on the same corpus

Command: `python -m graphrag_minimal eval`

Corpus: 75 abstracts, 148 chunks. Graph: 434 entities, 851 edges, 228 community nodes, 95 summaries.

The paper judges answers with a model on four dimensions. There is no model here, so each dimension is a proxy computed from a hand written key fact list per question: comprehensiveness is the share of key facts present, empowerment is the share of secondary facts present, and directness is key facts divided by sentences returned. Diversity is not scored separately because every answer is assembled from retrieved sentences, and the sentence count next to it shows how much text each system spent.

| System | Comprehensiveness | Empowerment | Directness | Sentences |
| --- | ---: | ---: | ---: | ---: |
| vector_rag | 54.2% | 14.8% | 28.1% | 7.6 |
| bm25 | 58.3% | 18.5% | 30.2% | 7.7 |
| graphrag_global | 43.1% | 13.0% | 28.2% | 6.6 |
| graphrag_local | 51.4% | 14.8% | 27.1% | 6.8 |

## Community level sensitivity

The global path maps over the summaries of one level, here level 2. That level is chosen on a held out sample of corpus chunks, every fifth chunk, by picking the level whose summaries cover those chunks best, so the questions never enter the choice. The same path at every level:

| Level | Summaries | Comprehensiveness | Empowerment |
| --- | ---: | ---: | ---: |
| 0 | 22 | 34.7% | 22.2% |
| 1 | 39 | 41.7% | 14.8% |
| 2 | 34 | 43.1% | 13.0% |

## How many levels the global path should read

Reading more than one level was tried and does not help. Breadth buys a little empowerment and costs comprehensiveness, which is the dimension that matters for a question that asks about the whole corpus:

| Breadth | Summaries | Comprehensiveness | Empowerment |
| --- | ---: | ---: | ---: |
| one level | 34 | 43.1% | 13.0% |
| two levels | 73 | 38.9% | 16.7% |
| every level | 95 | 37.5% | 14.8% |

## Per question

| Question | vector_rag | bm25 | graphrag_global | graphrag_local |
| --- | ---: | ---: | ---: | ---: |
| g1 What are the main approaches to giving language agents long  | 1/4 | 1/4 | 2/4 | 2/4 |
| g2 What are the main themes in this collection of abstracts? | 3/4 | 4/4 | 2/4 | 0/4 |
| g3 Which recurring problems do these papers identify with retri | 2/4 | 2/4 | 2/4 | 2/4 |
| g4 What role do knowledge graphs play across these works? | 2/4 | 2/4 | 2/4 | 3/4 |
| g5 How do these papers evaluate memory systems? | 4/4 | 3/4 | 3/4 | 4/4 |
| g6 What are the common failure modes reported for agent memory? | 0/4 | 0/4 | 1/4 | 1/4 |
| g7 Which techniques are used to compress or summarise long hist | 3/4 | 3/4 | 0/4 | 0/4 |
| g8 What kinds of benchmarks appear across these abstracts? | 2/4 | 2/4 | 2/4 | 4/4 |
| g9 How is episodic memory distinguished from semantic memory in | 2/4 | 2/4 | 1/4 | 1/4 |
| g10 What do these papers say about updating or forgetting stored | 1/4 | 1/4 | 1/4 | 2/4 |
| g11 Which architectural components recur across the memory syste | 1/4 | 1/4 | 2/4 | 3/4 |
| g12 What are the open problems these abstracts point at? | 1/4 | 1/4 | 1/4 | 0/4 |
| l1 How is a knowledge graph used for retrieval in these papers? | 3/4 | 3/4 | 3/4 | 4/4 |
| l2 What does the work on agent memory say about consolidation? | 3/4 | 3/4 | 2/4 | 2/4 |
| l3 How does retrieval augmented generation handle chunking? | 4/4 | 4/4 | 2/4 | 3/4 |
| l4 What does the corpus say about evaluation of long conversati | 3/4 | 3/4 | 3/4 | 2/4 |
| l5 What is said about hallucinations in these abstracts? | 1/4 | 4/4 | 0/4 | 2/4 |
| l6 Which papers discuss multi hop questions? | 3/4 | 3/4 | 2/4 | 2/4 |
