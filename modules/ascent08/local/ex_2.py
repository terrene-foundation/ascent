# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 2: Bag of Words and TF-IDF
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement BoW, TF-IDF, and BM25 from scratch, then use them
#   to search Singapore Parliament speeches. Exercise 7 uses TF-IDF
#   vectors to train a classifier with TrainingPipeline.
#
# TASKS:
#   1. Build Bag-of-Words representation
#   2. Implement TF-IDF from formula
#   3. Implement BM25 scoring
#   4. Compare the search rankings of the three methods
#   5. See how TF-IDF vectors become features for a classifier
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import math
from collections import Counter

import polars as pl

from kailash_ml import DataExplorer

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
df = loader.load("ascent08", "sg_parliament_speeches.parquet")

explorer = DataExplorer()
summary = asyncio.run(explorer.profile(df))
print(f"=== Dataset: {df.height} speeches, columns: {df.columns} ===")
print(summary)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip non-alphanumeric, split on whitespace."""
    import re

    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


corpus = df.select("text").to_series().to_list()
tokenized_corpus = [tokenize(doc) for doc in corpus]
avg_len = sum(len(d) for d in tokenized_corpus) / len(tokenized_corpus)
print(f"Corpus: {len(corpus)} docs, avg {avg_len:.0f} tokens/doc")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Bag-of-Words representation
# ══════════════════════════════════════════════════════════════════════


def build_vocabulary(
    tokenized_docs: list[list[str]], max_vocab: int = 2000
) -> list[str]:
    """Build vocabulary from most common tokens across corpus."""
    # TODO: count tokens across all docs with Counter, then return top max_vocab words
    #       Hint: use Counter.update(doc) per document, then .most_common(max_vocab).
    #       Return only the words, without their counts.
    ____
    ____
    return ____


def bow_vectorize(tokens: list[str], vocab: list[str]) -> list[int]:
    """Convert token list to BoW vector using vocabulary."""
    # TODO: word_to_idx maps each word to its position: {w: i for i, w in enumerate(vocab)};
    #       vector is a list of len(vocab) zeros; then loop over tokens and add 1
    #       at the position of each token that is in word_to_idx
    word_to_idx = ____
    vector = ____
    ____
    return vector


vocab = build_vocabulary(tokenized_corpus, max_vocab=2000)
print(f"\nVocabulary: {len(vocab)}, top 10: {vocab[:10]}")
bow_vectors = [bow_vectorize(doc, vocab) for doc in tokenized_corpus]
print(f"BoW shape: ({len(bow_vectors)}, {len(bow_vectors[0])})")
# TODO: count the entries above 0 in all rows of bow_vectors, then print the
#       sparsity (share of zeros): 1 - nonzero / (rows * columns)
nonzero = ____
____


# ══════════════════════════════════════════════════════════════════════
# TASK 2: TF-IDF from formula
# ══════════════════════════════════════════════════════════════════════


def compute_tf(tokens: list[str], vocab: list[str]) -> list[float]:
    """Term frequency: count(t, d) / len(d)."""
    # TODO: build word_to_idx as in bow_vectorize; set tf to a list of
    #       len(vocab) zeros (0.0); then, below doc_len, add 1.0 / doc_len to
    #       tf[word_to_idx[token]] for each token that is in word_to_idx
    word_to_idx = ____
    tf = ____
    doc_len = len(tokens) if tokens else 1
    ____
    return tf


def compute_idf(tokenized_docs: list[list[str]], vocab: list[str]) -> list[float]:
    """Smoothed IDF: log((N+1)/(df+1)) + 1."""
    n_docs = len(tokenized_docs)
    # TODO: doc_freq starts as an empty Counter; loop over tokenized_docs and
    #       call doc_freq.update(set(doc)), so each document counts a word once
    doc_freq = ____
    ____
    # TODO: idf[w] = log((n_docs+1)/(doc_freq[w]+1)) + 1 for each w in vocab
    idf = ____
    return idf


def tfidf_vectorize(
    tokens: list[str], vocab: list[str], idf: list[float]
) -> list[float]:
    """TF-IDF = TF * IDF element-wise."""
    tf = compute_tf(tokens, vocab)
    # TODO: element-wise multiply tf and idf
    return ____


idf_values = compute_idf(tokenized_corpus, vocab)
tfidf_vectors = [tfidf_vectorize(doc, vocab, idf_values) for doc in tokenized_corpus]
print(f"\nTF-IDF shape: ({len(tfidf_vectors)}, {len(tfidf_vectors[0])})")
print(f"IDF range: [{min(idf_values):.2f}, {max(idf_values):.2f}]")
first_tfidf = tfidf_vectors[0]
top_idx = sorted(range(len(first_tfidf)), key=lambda i: first_tfidf[i], reverse=True)[
    :10
]
print(
    f"Top TF-IDF terms (doc 0): {[(vocab[i], f'{first_tfidf[i]:.3f}') for i in top_idx]}"
)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: BM25 scoring
# ══════════════════════════════════════════════════════════════════════


def bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    tokenized_docs: list[list[str]],
    vocab: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """BM25: sum of idf * ((tf*(k1+1)) / (tf + k1*(1-b+b*dl/avg_dl))) per query term."""
    n_docs = len(tokenized_docs)
    # TODO: avg_dl = average tokens per doc; dl = current doc length
    avg_dl = ____
    dl = ____
    # TODO: doc_freq = number of docs containing each token, counted as in
    #       compute_idf (an empty Counter, updated with set(doc) for each doc)
    doc_freq = ____
    ____

    score = 0.0
    doc_counts = Counter(doc_tokens)
    # TODO: loop over query_tokens; skip tokens that are not in vocab. For the others:
    #       df = doc_freq.get(token, 0) and tf = doc_counts.get(token, 0)
    #       idf = log((n_docs - df + 0.5)/(df + 0.5) + 1)
    #       tf_norm = (tf*(k1+1)) / (tf + k1*(1 - b + b*dl/avg_dl))
    #       then add idf * tf_norm to score
    ____
    ____
    ____
    ____
    ____
    ____
    return score


query = tokenize("fiscal policy growth Singapore")
print(f"\n--- BM25 for '{' '.join(query)}' ---")
bm25_scores = sorted(
    [
        (i, bm25_score(query, doc, tokenized_corpus, vocab))
        for i, doc in enumerate(tokenized_corpus)
    ],
    key=lambda x: x[1],
    reverse=True,
)
for rank, (idx, score) in enumerate(bm25_scores[:5]):
    print(f"  Rank {rank+1}: doc[{idx}] score={score:.3f} — {corpus[idx][:60]}...")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Compare the search rankings
# ══════════════════════════════════════════════════════════════════════


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity: dot(a,b) / (||a|| * ||b||)."""
    # TODO: compute dot product and both norms; guard against zero norms
    dot = ____
    na = ____
    nb = ____
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


query_bow = bow_vectorize(query, vocab)
query_tfidf = tfidf_vectorize(query, vocab, idf_values)

# TODO: bow_ranked: compare query_bow with every vector in bow_vectors.
#       tfidf_ranked: compare query_tfidf with every vector in tfidf_vectors.
#       Each is a list of (doc_idx, score) pairs, highest score first.
bow_ranked = ____
tfidf_ranked = ____

print(f"\n--- Retrieval Comparison ---")
print(f"{'Rank':<6} {'BoW':<14} {'TF-IDF':<14} {'BM25'}")
for rank in range(min(5, len(corpus))):
    b_idx, b_s = bow_ranked[rank]
    t_idx, t_s = tfidf_ranked[rank]
    bm_idx, bm_s = bm25_scores[rank]
    print(
        f"  {rank+1}: [{b_idx}]={b_s:.3f}  [{t_idx}]={t_s:.3f}  [{bm_idx}]={bm_s:.3f}"
    )

print("\nBoW: raw freq | TF-IDF: reweights rare terms | BM25: length-normalised")
print("There are no right answers to score against here, so this table shows how")
print("the rankings differ, not which one is best.")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: From TF-IDF vectors to a classifier
# ══════════════════════════════════════════════════════════════════════

# Nothing is trained in this exercise. A classifier needs one row per document
# and one column per vocabulary word, and tfidf_vectors already has that shape.
print(f"\n=== From TF-IDF to a Classifier ===")
print(f"Rows (documents): {len(tfidf_vectors)}")
print(f"Columns (features): {len(tfidf_vectors[0])}")
print(f"In Exercise 7 you will train a classifier on features like these:")
print(f"  TrainingPipeline.train() fits and scores the model")
print(f"  ModelRegistry keeps each trained version")

print("\n✓ Exercise 2 complete — BoW, TF-IDF and BM25 from scratch")
