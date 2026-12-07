# Semantic Search with Embeddings (vs TF-IDF)

Finding the right document when the query uses different words. A practice project comparing classic TF-IDF keyword search against dense sentence embeddings on the same small corpus.

## Overview

- **Task:** given a natural-language question, retrieve the most relevant note from a corpus of 24 machine-learning concept notes (included in `corpus.json`)
- **Method 1:** TF-IDF + cosine similarity (scikit-learn)
- **Method 2:** sentence embeddings + cosine similarity (`all-MiniLM-L6-v2`, runs on CPU, no API key)
- **Companion to:** `simple-rag-qa-flan-t5`, which used TF-IDF for retrieval - this repo shows what upgrading the retriever buys you

## Approach

1. Both methods index the same 24 notes (title + text).
2. Five demo queries are deliberately **paraphrased** - the target note shares few or no words with the query. A sixth query is an exact keyword (`tf-idf`).
3. Each method returns its top 3 notes per query, and we compare where the best note ranks.

## Results (real run)

| Query (paraphrased) | Best note | TF-IDF rank | Embedding rank |
|---|---|---|---|
| "my model gets 99 percent on data it has seen but does badly in production" | Overfitting | #1 | #1 |
| "how do I penalize complexity so my classifier generalises better" | Regularization | **#23** | **#1** |
| "find documents about the same topic even when the wording is different" | Word and sentence embeddings | **#18** | #3 |
| "only 2 percent of my samples are positive, what should I watch besides accuracy" | Class imbalance | #5 | #1 |
| "my loss jumps around and never settles during training" | Learning rate | #7 | #4 |

| Query (exact keyword) | Best note | TF-IDF rank | Embedding rank |
|---|---|---|---|
| "tf-idf" | TF-IDF | #1 | #1 |

**Average rank of the best note across the 5 paraphrased queries: TF-IDF 10.8, embeddings 2.0.**

The pattern: when the words don't overlap, keyword search misses badly (ranks 23 and 18) while embeddings still find the right note. When the query is an exact technical term, both are perfect - and TF-IDF is free, instant and needs no model.

## Run it

```bash
pip install -r requirements.txt
python search.py                 # runs the demo queries
python search.py "your own question"   # searches with your query
```

First run downloads the embedding model (~90 MB). Everything runs on CPU.

## Repo structure

```
corpus.json       # 24 short ML concept notes, the search corpus
search.py         # TF-IDF vs embedding search, side-by-side comparison
STUDY_NOTES.md    # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- 24 documents is a toy. At scale you need an approximate-nearest-neighbor index (FAISS, HNSW) instead of brute-force dot products.
- Embeddings retrieve *plausible* neighbors, not guaranteed intent. On the unstable-loss query they ranked Dropout above the intended Learning rate note - related, defensible, but not the target. Production systems add rerankers.
- The embedding model is English-centric and general-purpose; domain corpora (legal, medical) often need a fine-tuned model.
- Demo queries were chosen to include paraphrases, because that is the case the project is about. The exact-keyword row is there to keep the comparison honest.

## Model

`sentence-transformers/all-MiniLM-L6-v2` - 22M parameters, 384-dimensional embeddings, a standard lightweight choice for CPU semantic search.
