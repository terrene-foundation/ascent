# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 1: Text Preprocessing Pipeline
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a complete NLP preprocessing pipeline — tokenization
#   (word/BPE), stemming, lemmatization, n-grams, and text normalization
#   on Singapore news articles using kailash-ml DataExplorer.
#
# TASKS:
#   1. Implement word-level tokenization with normalization
#   2. Implement BPE tokenization step-by-step
#   3. Compare stemming vs lemmatization
#   4. Extract n-grams and analyze frequencies
#   5. Build full preprocessing pipeline function
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter

import polars as pl

from kailash_ml import DataExplorer, PreprocessingPipeline

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
df = loader.load("ascent08", "sg_news_articles.parquet")

explorer = DataExplorer()
summary = asyncio.run(explorer.profile(df))
print(f"=== Dataset: {df.height} articles, columns: {df.columns} ===")
print(summary)


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Word-level tokenization with normalization
# ══════════════════════════════════════════════════════════════════════


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    # TODO: Lowercase the text
    text = ____
    # TODO: Replace non-alphanumeric characters with spaces (regex r"[^a-z0-9\s]")
    text = ____
    # TODO: Collapse whitespace runs to single space and strip
    text = ____
    return text


def word_tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens."""
    # TODO: normalize then split on whitespace
    return ____


sample_texts = df.select("text").head(5).to_series().to_list()
for i, text in enumerate(sample_texts):
    tokens = word_tokenize(text)
    print(f"\nArticle {i+1}: {len(tokens)} tokens — first 10: {tokens[:10]}")

print("\n--- Word tokenization complete ---")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: BPE tokenization step-by-step
# ══════════════════════════════════════════════════════════════════════


def get_pair_freqs(vocab: dict[str, int]) -> Counter:
    """Count adjacent symbol pairs across the vocabulary."""
    # Each key of vocab is a word written as symbols with spaces between them,
    # such as "t h e </w>". Its value is how often the word occurs.
    # TODO: loop over vocab.items(); split the word into symbols with .split();
    #       for each neighbouring pair, add freq:
    #       pairs[(symbols[j], symbols[j + 1])] += freq
    pairs = Counter()
    ____
    ____
    ____
    return pairs


def merge_pair(pair: tuple[str, str], vocab: dict[str, int]) -> dict[str, int]:
    """Merge the most frequent pair everywhere in the vocabulary."""
    # TODO: set replacement = "".join(pair). Build a dict called new_vocab in
    #       which every word has the pair joined and keeps its freq.
    # Do not use word.replace(): with the pair ("h", "e") it would also change
    # "th e", where "h" is only the end of the symbol "th". This pattern matches
    # whole symbols only:
    #   pattern = re.compile(r"(?<!\S)" + re.escape(" ".join(pair)) + r"(?!\S)")
    #   new_word = pattern.sub(replacement, word)
    new_vocab = {}
    replacement = ____
    pattern = ____
    ____
    return new_vocab


corpus_words: Counter = Counter()
# TODO: loop over sample_texts and over word_tokenize(text); for each word w,
#       add 1 to corpus_words[" ".join(list(w)) + " </w>"]
#       (letters with spaces between them, then an end-of-word marker)
____
____

print(f"\nInitial BPE vocab: {len(corpus_words)} word forms")

num_merges, merges_log, bpe_vocab = 10, [], dict(corpus_words)
for step in range(num_merges):
    pairs = get_pair_freqs(bpe_vocab)
    if not pairs:
        break
    # TODO: best_pair = the first entry of pairs.most_common(1).
    #       It is a tuple: (the pair, how often it occurs).
    best_pair = ____
    # TODO: call merge_pair with the pair itself, best_pair[0], and bpe_vocab
    bpe_vocab = ____
    # TODO: append best_pair to merges_log
    ____
    print(f"  Merge {step+1}: {best_pair[0]} (freq={best_pair[1]})")

print(f"\nAfter {len(merges_log)} merges: {len(bpe_vocab)} word forms")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Compare stemming vs lemmatization
# ══════════════════════════════════════════════════════════════════════


def simple_stem(word: str) -> str:
    """Porter-like suffix stripping (simplified)."""
    # TODO: define the suffixes list, in this order (the first match wins):
    #       ing, tion, ment, ness, able, ible, ed, ly, er, es, s
    suffixes = ____
    # TODO: for each suffix, if word.endswith(suffix) and len(word)-len(suffix) >= 3,
    #       return word with suffix stripped
    ____
    ____
    ____
    return word


# A stemmer cuts endings by rule. A lemmatizer looks each word up in a
# dictionary. Real ones hold many thousands of entries; this one holds only
# our test words, so that you can see the difference.
LEMMAS = {
    "running": "run",
    "universities": "university",
    "better": "good",
    "happiness": "happiness",
    "studies": "study",
    "economically": "economically",
}


def lemmatize(word: str) -> str:
    """Return the dictionary form of a word, or the word itself if unknown."""
    # TODO: look the word up in LEMMAS; use .get() with word as the default
    return ____


test_words = [
    "running",
    "universities",
    "better",
    "happiness",
    "studies",
    "economically",
]
print(f"\n{'Word':<18} {'Stemmed':<15} {'Lemma'}")
print("-" * 50)
for word in test_words:
    print(f"{word:<18} {simple_stem(word):<15} {lemmatize(word)}")

print("\nStemming: fast, uses rules, and may produce non-words such as 'studi'")
print("Lemmatization: uses a dictionary, so its results are real words")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Extract n-grams and analyze frequencies
# ══════════════════════════════════════════════════════════════════════


def extract_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Extract n-grams from a list of tokens."""
    # TODO: sliding window of size n: tuple(tokens[i:i+n]) for i in range(len-n+1)
    return ____


# TODO: loop over the text column of the whole df
#       (df.select("text").to_series().to_list()) and extend all_tokens with
#       word_tokenize(text) for each article
all_tokens: list[str] = []
____

for n in [1, 2, 3]:
    # TODO: ngrams = extract_ngrams over all_tokens with this n;
    #       freq = Counter(ngrams).most_common(10)
    ngrams = ____
    freq = ____
    label = {1: "Unigrams", 2: "Bigrams", 3: "Trigrams"}[n]
    print(f"\n--- Top 10 {label} ---")
    # TODO: print each gram joined by space and its count
    ____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Full preprocessing pipeline function
# ══════════════════════════════════════════════════════════════════════


def preprocess_corpus(
    df: pl.DataFrame,
    text_col: str = "text",
    max_vocab: int = 5000,
) -> pl.DataFrame:
    """End-to-end: normalize → tokenize → token_count → vocabulary."""
    # TODO: Step 1: normalized = df plus a "normalized" column. Use
    #       df.with_columns(pl.col(text_col).map_elements(normalize_text,
    #       return_dtype=pl.Utf8).alias("normalized"))
    ____
    # TODO: Step 2: tokenized = normalized plus a "tokens_str" column. Use
    #       map_elements on "normalized" with a function that returns
    #       " ".join(word_tokenize(t))
    ____
    # TODO: Step 3: tokenized plus a "token_count" column:
    #       pl.col("tokens_str").str.split(" ").list.len()
    result = ____
    # TODO: Step 4: loop over the "tokens_str" column of result and extend
    #       all_words with the words of each row; then
    #       vocab = Counter(all_words).most_common(max_vocab)
    all_words: list[str] = []
    ____
    vocab = ____

    print(
        f"\nPipeline: {result.height} docs, avg {result['token_count'].mean():.1f} tokens, vocab={len(vocab)}"
    )
    return result


processed = preprocess_corpus(df, text_col="text", max_vocab=5000)

explorer_post = DataExplorer()
post_summary = asyncio.run(explorer_post.profile(processed.select("token_count")))
print(f"\nToken count distribution:\n{post_summary}")
print(
    "\n✓ Exercise 1 complete — NLP preprocessing: tokenization, BPE, stemming, lemmatization, n-grams"
)
