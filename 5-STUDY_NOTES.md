# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `search.py` and find the line that answers it.

1. **What is an embedding?**
   A dense vector that represents meaning. A model maps each sentence to a point in vector space so that sentences with similar meaning land close together, even when they share no words.

2. **Why cosine similarity instead of Euclidean distance?**
   Cosine measures angle, ignoring vector length, so a long document and a short one with the same meaning still score high. We call `normalize_embeddings=True`, which makes the dot product equal to cosine similarity - cheap and standard.

3. **Why does TF-IDF fail on paraphrases?**
   TF-IDF only counts exact token overlap. It knows nothing about synonyms or phrasing, and the default vectorizer does no stemming - "generalise" does not match "generalize", and "CNN" does not match "CNNs". That is why the Regularization note ranked #23 for a query about penalizing complexity.

4. **When is TF-IDF the right choice anyway?**
   Exact technical terms, error codes, IDs, names - anything the user will type verbatim. It is also free, instant, explainable, and needs no model download. Good search systems often run both and merge results (hybrid search).

5. **How does this connect to the RAG repo (`simple-rag-qa-flan-t5`)?**
   That repo retrieves with TF-IDF. Swapping the retriever for embedding search is the standard upgrade: better recall on paraphrased questions, same generator on top. Retrieval quality, not the LLM, is usually the bottleneck in RAG.

6. **What model makes the embeddings, and why this one?**
   `all-MiniLM-L6-v2`: 22M parameters, 384-dimensional vectors, fast on CPU. Bigger models score a few points higher on benchmarks but need a GPU to be practical.

7. **How does this scale to millions of documents?**
   Brute force compares the query against every document - O(N) per query. Approximate nearest-neighbor indexes (FAISS, HNSW) trade a little recall for orders-of-magnitude speed. Vector databases (Pinecone, Weaviate, pgvector) package this up.

8. **Why did embeddings rank Dropout above Learning rate for the unstable-loss query?**
   Embeddings capture "this text is about the same topic", not exact intent. Dropout and learning-rate notes are genuinely close in meaning space. Real systems add a reranker (a cross-encoder) on the top candidates to fix ordering.

9. **What is `normalize_embeddings=True` doing?**
   Scaling each vector to unit length. Then `embeddings @ query.T` computes cosine similarity directly, with no extra division.

10. **How would you evaluate a search system properly?**
    Build a set of queries with known-relevant documents, then measure recall@k (is the answer in the top k?), MRR (how high is the first relevant hit?) or nDCG (graded relevance). Averages over many queries, never one demo query.
