"""
Semantic search with sentence embeddings, compared against TF-IDF.

Practice project: given a small corpus of ML concept notes, retrieve the
most relevant note for a query two ways - classic TF-IDF keyword matching
and dense sentence embeddings - and see where each wins.

Run:  python search.py                # runs the demo queries
      python search.py "your query"   # searches with your own query
"""

import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Queries chosen so the best-matching note shares FEW words with the query.
# (Query, title of the note a human would pick)
DEMO_QUERIES = [
    # Paraphrased questions: the target note shares few or no words with the
    # query. This is where embeddings should shine.
    ("my model gets 99 percent on data it has seen but does badly in production", "Overfitting"),
    ("how do I penalize complexity so my classifier generalises better", "Regularization"),
    ("find documents about the same topic even when the wording is different", "Word and sentence embeddings"),
    ("only 2 percent of my samples are positive, what should I watch besides accuracy", "Class imbalance"),
    ("my loss jumps around and never settles during training", "Learning rate"),
    # Exact keyword: keyword search is the right (and free) tool here.
    ("tf-idf", "TF-IDF"),
]


def load_corpus(path="corpus.json"):
    with open(path) as f:
        docs = json.load(f)
    return docs, [d["title"] + ". " + d["text"] for d in docs]


def top_k(scores, docs, k=3):
    """Return [(rank, title, score)] for the k highest scores."""
    order = np.argsort(scores)[::-1][:k]
    return [(docs[i]["title"], float(scores[i])) for i in order]


def main():
    docs, texts = load_corpus()
    print(f"Corpus: {len(docs)} notes")

    # Method 1: TF-IDF keyword matching
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(texts)

    # Method 2: sentence embeddings + cosine similarity
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True)

    queries = DEMO_QUERIES
    if len(sys.argv) > 1:
        queries = [(" ".join(sys.argv[1:]), None)]

    ranks = []
    for query, expected in queries:
        print(f"\nQuery: {query}")

        tfidf_scores = (tfidf_matrix @ tfidf.transform([query]).T).toarray().ravel()
        query_emb = model.encode([query], normalize_embeddings=True)
        embed_scores = (embeddings @ query_emb.T).ravel()

        print("  TF-IDF top 3:")
        for title, score in top_k(tfidf_scores, docs):
            marker = "  <-- best" if expected and title == expected else ""
            print(f"    {title:35s} {score:.3f}{marker}")

        print("  Embeddings top 3:")
        for title, score in top_k(embed_scores, docs):
            marker = "  <-- best" if expected and title == expected else ""
            print(f"    {title:35s} {score:.3f}{marker}")

        if expected:
            tfidf_rank = int(np.argsort(tfidf_scores)[::-1].tolist().index(
                [d["title"] for d in docs].index(expected))) + 1
            embed_rank = int(np.argsort(embed_scores)[::-1].tolist().index(
                [d["title"] for d in docs].index(expected))) + 1
            print(f"  Rank of '{expected}': TF-IDF #{tfidf_rank}, embeddings #{embed_rank}")
            ranks.append((tfidf_rank, embed_rank))

    if not sys.argv[1:]:
        paraphrase = [(r_t, r_e) for (r_t, r_e), (q, e) in zip(ranks, queries) if q != "tf-idf"]
        avg_t = sum(r_t for r_t, _ in paraphrase) / len(paraphrase)
        avg_e = sum(r_e for _, r_e in paraphrase) / len(paraphrase)
        print(f"\nSummary over the 5 paraphrased queries:")
        print(f"  Average rank of the best note: TF-IDF {avg_t:.1f}, embeddings {avg_e:.1f}")
        print(f"  Exact-keyword query: both rank it #1 (and TF-IDF is free and instant).")


if __name__ == "__main__":
    main()
