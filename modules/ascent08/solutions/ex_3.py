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


# ── Helpers ───────────────────────────────────────────────────────────


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric."""
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


corpus_texts = df.select("text").to_series().to_list()
tokenized_corpus = [tokenize(t) for t in corpus_texts]
all_tokens = [tok for doc in tokenized_corpus for tok in doc]

word_counts = Counter(all_tokens)
vocab = [w for w, c in word_counts.most_common(3000) if c >= 2]
word_to_idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)

print(f"Vocabulary: {vocab_size} words (min freq=2)")
print(f"Total tokens: {len(all_tokens):,}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Build skip-gram training pairs
# ══════════════════════════════════════════════════════════════════════


def build_skipgram_pairs(
    tokens: list[str], word_to_idx: dict[str, int], window: int = 2
) -> list[tuple[int, int]]:
    """Generate (center, context) index pairs within a window."""
    pairs = []
    for i, token in enumerate(tokens):
        if token not in word_to_idx:
            continue
        center_idx = word_to_idx[token]
        start = max(0, i - window)
        end = min(len(tokens), i + window + 1)
        for j in range(start, end):
            if j == i or tokens[j] not in word_to_idx:
                continue
            pairs.append((center_idx, word_to_idx[tokens[j]]))
    return pairs


# Build pairs from first 50 articles for speed
sample_tokens = [tok for doc in tokenized_corpus[:50] for tok in doc]
pairs = build_skipgram_pairs(sample_tokens, word_to_idx, window=2)
print(f"\nSkip-gram pairs: {len(pairs):,} from {len(sample_tokens):,} tokens")
print(f"Sample pairs: {[(vocab[c], vocab[t]) for c, t in pairs[:5]]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Word2Vec training loop
# ══════════════════════════════════════════════════════════════════════

embedding_dim = 50

# Initialize embeddings randomly
W_center = [
    [random.gauss(0, 0.1) for _ in range(embedding_dim)] for _ in range(vocab_size)
]
W_context = [
    [random.gauss(0, 0.1) for _ in range(embedding_dim)] for _ in range(vocab_size)
]


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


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
    losses = []
    # Negative samples are words drawn at random. Common words are drawn more
    # often, but less than their count suggests: weight = count ** 0.75.
    token_freq = [0] * vocab_size
    for c, t in pairs:
        token_freq[c] += 1
    freq_sum = sum(f**0.75 for f in token_freq)
    neg_probs = [(f**0.75) / freq_sum for f in token_freq]

    for epoch in range(epochs):
        epoch_loss = 0.0
        random.shuffle(pairs)
        for center, context in pairs[:max_pairs]:  # Limit for speed
            # Positive pair
            score = dot_product(W_center[center], W_context[context])
            prob = sigmoid(score)
            loss = -math.log(prob + 1e-10)
            grad = (prob - 1) * lr

            center_orig = W_center[center][:]  # Cache before update
            for d in range(embedding_dim):
                W_center[center][d] -= grad * W_context[context][d]
                W_context[context][d] -= grad * center_orig[d]

            # Negative samples
            for _ in range(n_negative):
                neg = random.choices(range(vocab_size), weights=neg_probs, k=1)[0]
                if neg == context:
                    continue
                score = dot_product(W_center[center], W_context[neg])
                prob = sigmoid(score)
                loss += -math.log(1 - prob + 1e-10)
                grad = prob * lr
                center_snap = W_center[center][:]  # Cache before update
                for d in range(embedding_dim):
                    W_center[center][d] -= grad * W_context[neg][d]
                    W_context[neg][d] -= grad * center_snap[d]

            epoch_loss += loss

        avg_loss = epoch_loss / min(len(pairs), max_pairs)
        losses.append(avg_loss)
        print(f"  Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

    return losses


print(f"\nTraining skip-gram (dim={embedding_dim})...")
losses = train_skipgram(pairs, W_center, W_context, epochs=5, lr=0.05)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Word similarity and analogies
# ══════════════════════════════════════════════════════════════════════


def cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def most_similar(word: str, top_k: int = 5) -> list[tuple[str, float]]:
    """Find the most similar words by cosine similarity."""
    if word not in word_to_idx:
        return []
    idx = word_to_idx[word]
    vec = W_center[idx]
    sims = []
    for i in range(vocab_size):
        if i == idx:
            continue
        sims.append((vocab[i], cosine_sim(vec, W_center[i])))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:top_k]


def analogy(a: str, b: str, c: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Solve a:b :: c:? via vector arithmetic (b - a + c)."""
    if any(w not in word_to_idx for w in [a, b, c]):
        return []
    vec = [
        W_center[word_to_idx[b]][d]
        - W_center[word_to_idx[a]][d]
        + W_center[word_to_idx[c]][d]
        for d in range(embedding_dim)
    ]
    exclude = {a, b, c}
    sims = []
    for i in range(vocab_size):
        if vocab[i] in exclude:
            continue
        sims.append((vocab[i], cosine_sim(vec, W_center[i])))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:top_k]


test_words = ["rose", "singapore", "economy", "policy"]
for word in test_words:
    similar = most_similar(word, top_k=5)
    if similar:
        print(f"\nMost similar to '{word}': {similar}")

# Look at "rose" first. Its neighbours should be other words for change, such as
# "fell" and "recovered". Skip-gram puts words close together when they appear in
# the same places, so opposites end up near each other. Our text is small, so
# the neighbours of the other words are much less clear.

# Famous examples such as man:woman :: king:queen need a large and varied text.
# Those words are not in our news articles at all, so the second line shows
# what happens when a word is missing.
print(f"\n--- Word Analogies ---")
analogy_tests = [("rose", "fell", "expanded"), ("man", "woman", "king")]
for a, b, c in analogy_tests:
    result = analogy(a, b, c)
    if result:
        print(f"  {a}:{b} :: {c}:? → {result}")
    else:
        print(f"  {a}:{b} :: {c}:? → a word is missing from the vocabulary")
print("A good answer to the first one is 'contracted'.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Draw the embeddings in 2D (t-SNE + ModelVisualizer)
# ══════════════════════════════════════════════════════════════════════

# Select top words for visualization
top_words = vocab[:100]
top_embeddings = [W_center[word_to_idx[w]] for w in top_words]

# Each word has 50 numbers, too many to draw. t-SNE gives each word a point in
# 2D and tries to keep close neighbours close. Distances between far-apart
# groups in a t-SNE picture mean very little.
embedding_table = pl.DataFrame(
    {f"dim_{d}": [vec[d] for vec in top_embeddings] for d in range(embedding_dim)}
)
reduced = DimReductionEngine().reduce(
    embedding_table, algorithm="tsne", n_components=2, seed=42
)
points = pl.DataFrame(
    {
        "x": [p[0] for p in reduced.transformed],
        "y": [p[1] for p in reduced.transformed],
    }
)

viz = ModelVisualizer()
fig = viz.scatter(points, x="x", y="y", title="The 100 most common words")
fig.update_traces(text=top_words, mode="markers+text", textposition="top center")
fig.write_html("ex3_word_embeddings.html")
print(f"\n=== t-SNE plot: {len(top_words)} words ===")
print("Open ex3_word_embeddings.html in a browser to see it")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Compare our training size with published GloVe figures
# ══════════════════════════════════════════════════════════════════════

# We do not load GloVe here (it is a large download). These are its published sizes.
pairs_per_epoch = min(len(pairs), 20_000)
print(f"\n--- Trained vs Pre-trained Comparison ---")
print(f"Our model: {vocab_size} words, {embedding_dim}D, {len(pairs):,} pairs")
print(
    f"  ({pairs_per_epoch:,} of them, drawn at random, in each of {len(losses)} epochs)"
)
print(f"GloVe-6B:  400K words, 50/100/200/300D, trained on 6B tokens")
print(f"\nKey differences:")
print(
    f"  1. Text used: ours {len(sample_tokens):,} tokens vs GloVe 6B (Wikipedia + news)"
)
print(f"  2. Vocabulary: ours {vocab_size} vs GloVe 400K")
print(f"  3. Training: our skip-gram vs GloVe co-occurrence matrix factorization")
print(f"  4. More text usually gives clearer word relationships")
print(f"\nWhen to use each:")
print(f"  Pre-trained: general text, or when you have little text of your own")
print(f"  Custom-trained: special terms, if you have enough text")

print(
    "\n✓ Exercise 3 complete — Word2Vec skip-gram training, analogies, t-SNE visualization"
)
