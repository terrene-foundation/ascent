# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 3: Word Embeddings
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train Word2Vec skip-gram from scratch, explore word analogies,
#   and draw the embedding space with DimReductionEngine (t-SNE) and
#   ModelVisualizer.
#
# TASKS:
#   1. Build skip-gram training pairs from corpus
#   2. Implement Word2Vec training loop
#   3. Test word similarity and analogies
#   4. Draw the embeddings in 2D (t-SNE + ModelVisualizer)
#   5. Compare our training size with published GloVe figures
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import math
import random
import re
from collections import Counter

import polars as pl

from kailash_ml import DataExplorer, ModelVisualizer
from kailash_ml.engines.dim_reduction import DimReductionEngine

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()
random.seed(42)  # the same start for every run, so results can be compared


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
df = loader.load("ascent08", "sg_news_articles.parquet")

explorer = DataExplorer()
summary = asyncio.run(explorer.profile(df))
print(f"=== Dataset: {df.height} articles ===")
print(summary)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip non-alphanumeric, split."""
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


corpus_texts = df.select("text").to_series().to_list()
tokenized_corpus = [tokenize(t) for t in corpus_texts]
all_tokens = [tok for doc in tokenized_corpus for tok in doc]

word_counts = Counter(all_tokens)
vocab = [w for w, c in word_counts.most_common(3000) if c >= 2]
word_to_idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)

print(f"Vocabulary: {vocab_size} words, total tokens: {len(all_tokens):,}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Build skip-gram training pairs
# ══════════════════════════════════════════════════════════════════════


def build_skipgram_pairs(
    tokens: list[str], word_to_idx: dict[str, int], window: int = 2
) -> list[tuple[int, int]]:
    """Generate (center, context) index pairs within a sliding window."""
    # TODO: for each in-vocab token, emit (center_idx, context_idx) for all
    #       context positions j in [max(0, i-window), min(len, i+window+1)) where j != i
    pairs = []
    ____
    ____
    ____
    ____
    return pairs


# Build pairs from the first 50 articles only, to keep the exercise short
sample_tokens = [tok for doc in tokenized_corpus[:50] for tok in doc]
pairs = build_skipgram_pairs(sample_tokens, word_to_idx, window=2)
print(f"\nSkip-gram pairs: {len(pairs):,}")
print(f"Sample: {[(vocab[c], vocab[t]) for c, t in pairs[:5]]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Word2Vec training loop
# ══════════════════════════════════════════════════════════════════════

embedding_dim = 50

# TODO: Initialize W_center: vocab_size x embedding_dim, each entry random.gauss(0, 0.1)
W_center = ____
# TODO: Initialize W_context: vocab_size x embedding_dim, each entry random.gauss(0, 0.1)
W_context = ____


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def dot_product(a: list[float], b: list[float]) -> float:
    """Dot product of two vectors."""
    return sum(x * y for x, y in zip(a, b))


def train_skipgram(
    pairs: list[tuple[int, int]],
    W_center: list[list[float]],
    W_context: list[list[float]],
    epochs: int = 3,
    lr: float = 0.01,
    n_negative: int = 5,
    max_pairs: int = 20_000,
) -> list[float]:
    """Train skip-gram with negative sampling on max_pairs random pairs per epoch."""
    # Negative samples are words drawn at random. Common words are drawn more
    # often, but less than their count suggests: weight = count ** 0.75.
    # TODO: loop over pairs and count each center word in token_freq;
    #       freq_sum = sum of f ** 0.75 over token_freq;
    #       neg_probs = list of f ** 0.75 / freq_sum, one per word
    token_freq = [0] * vocab_size
    ____
    ____
    neg_probs = ____

    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        random.shuffle(pairs)
        for center, context in pairs[:max_pairs]:  # Limit for speed
            # The real pair should get a probability near 1.
            # TODO: score = dot_product(W_center[center], W_context[context]);
            #       prob = sigmoid(score); loss = -math.log(prob + 1e-10);
            #       grad = (prob - 1) * lr
            # TODO: center_orig = a copy of W_center[center]; then for each
            #       dimension d subtract grad * W_context[context][d] from
            #       W_center[center][d], and grad * center_orig[d] from
            #       W_context[context][d]
            score = ____
            prob = ____
            loss = ____
            grad = ____
            center_orig = ____
            ____

            # Random words should get a probability near 0.
            # TODO: repeat n_negative times:
            #   neg = random.choices(range(vocab_size), weights=neg_probs, k=1)[0]
            #   skip if neg == context
            #   compute score and prob for W_context[neg]
            #   loss += -math.log(1 - prob + 1e-10); grad = prob * lr
            #   update W_center[center] and W_context[neg] as above
            #   (copy W_center[center] again first)
            ____
            ____
            ____
            ____

            epoch_loss += loss
        avg_loss = epoch_loss / min(len(pairs), max_pairs)
        losses.append(avg_loss)
        print(f"  Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")
    return losses


print(f"\nTraining skip-gram dim={embedding_dim}...")
losses = train_skipgram(pairs, W_center, W_context, epochs=5, lr=0.05)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Word similarity and analogies
# ══════════════════════════════════════════════════════════════════════


def cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    # TODO: na and nb are the lengths of a and b: the square root of the sum of
    #       squares. Return dot_product(a, b) / (na * nb), or 0.0 if either is zero
    ____
    ____
    ____
    ____


def most_similar(word: str, top_k: int = 5) -> list[tuple[str, float]]:
    """Find the most similar words by cosine similarity."""
    if word not in word_to_idx:
        return []
    # TODO: get embedding at idx; compute (vocab[i], cosine_sim) for all i != idx;
    #       sort descending by similarity; return top_k
    ____
    ____
    ____


def analogy(a: str, b: str, c: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Solve a:b :: c:? via vector arithmetic (b - a + c)."""
    if any(w not in word_to_idx for w in [a, b, c]):
        return []
    # TODO: vec = emb(b) - emb(a) + emb(c), one dimension at a time, where
    #       emb(w) is W_center[word_to_idx[w]];
    #       make (word, cosine_sim(vec, W_center[i])) for all vocab words
    #       except a, b and c; sort by similarity, highest first; return top_k
    ____
    ____
    ____


for word in ["rose", "singapore", "economy", "policy"]:
    sim = most_similar(word, top_k=5)
    if sim:
        print(f"\nSimilar to '{word}': {sim}")

# Look at "rose" first. Its neighbours should be other words for change, such as
# "fell" and "recovered". Skip-gram puts words close together when they appear in
# the same places, so opposites end up near each other. Our text is small, so
# the neighbours of the other words are much less clear.

# Famous examples such as man:woman :: king:queen need a large and varied text.
# Those words are not in our news articles at all, so the second line shows
# what happens when a word is missing.
print(f"\n--- Word Analogies ---")
for a, b, c in [("rose", "fell", "expanded"), ("man", "woman", "king")]:
    result = analogy(a, b, c)
    if result:
        print(f"  {a}:{b} :: {c}:? -> {result}")
    else:
        print(f"  {a}:{b} :: {c}:? -> a word is missing from the vocabulary")
print("A good answer to the first one is 'contracted'.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Draw the embeddings in 2D (t-SNE + ModelVisualizer)
# ══════════════════════════════════════════════════════════════════════

top_words = vocab[:100]
top_embeddings = [W_center[word_to_idx[w]] for w in top_words]

# Each word has 50 numbers, too many to draw. t-SNE gives each word a point in
# 2D and tries to keep close neighbours close. Distances between far-apart
# groups in a t-SNE picture mean very little.
embedding_table = pl.DataFrame(
    {f"dim_{d}": [vec[d] for vec in top_embeddings] for d in range(embedding_dim)}
)
# TODO: call DimReductionEngine().reduce() on embedding_table with
#       algorithm="tsne", n_components=2 and seed=42
reduced = ____
points = pl.DataFrame(
    {
        "x": [p[0] for p in reduced.transformed],
        "y": [p[1] for p in reduced.transformed],
    }
)

# TODO: instantiate ModelVisualizer
viz = ____
# TODO: call viz.scatter() on points with x="x", y="y" and
#       title="The 100 most common words"
fig = ____
fig.update_traces(text=top_words, mode="markers+text", textposition="top center")
fig.write_html("ex3_word_embeddings.html")
print(f"\n=== t-SNE plot: {len(top_words)} words ===")
print("Open ex3_word_embeddings.html in a browser to see it")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Compare our training size with published GloVe figures
# ══════════════════════════════════════════════════════════════════════

# We do not load GloVe here (it is a large download). These are its published sizes.
pairs_per_epoch = min(len(pairs), 20_000)
print(f"\n--- Trained vs Pre-trained ---")
print(f"Ours: {vocab_size} words, {embedding_dim}D, {len(pairs):,} pairs")
print(
    f"  ({pairs_per_epoch:,} of them, drawn at random, in each of {len(losses)} epochs)"
)
print(f"GloVe-6B: 400K words, 50-300D, 6B tokens")
print(f"Pre-trained: a good start for general text, or when you have little text")
print(f"Custom-trained: useful for special terms, if you have enough text")

print("\n✓ Exercise 3 complete — Word2Vec skip-gram, analogies, t-SNE visualization")
