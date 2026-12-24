# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 8: Capstone — Full NLP Pipeline (engine-first)
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build an end-to-end NLP system that reads a Singapore news article
#   and names its category, such as property or transport. It uses Kailash
#   engines; you never call sklearn's fit() yourself:
#     preprocess → TF-IDF features → TrainingPipeline → ModelRegistry
#     → OnnxBridge (real export) → test on held-back articles
#
# TASKS:
#   1. Preprocess corpus (normalize + tokenize)
#   2. Generate TF-IDF features into a polars DataFrame
#   3. Train classifier via TrainingPipeline (engine-first)
#   4. Promote the trained version via ModelRegistry
#   5. Export the registered model to ONNX via OnnxBridge
#   6. Test the model on held-back articles and measure its speed
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import math
import os
import pickle
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    ModelRegistry,
    ModelVisualizer,
    OnnxBridge,
    TrainingPipeline,
)
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.types import FeatureField, FeatureSchema

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Preprocess corpus
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
articles = loader.load("ascent08", "sg_news_articles.parquet")

print(f"=== Singapore News Articles ===")
print(f"Shape: {articles.shape}")
print(f"Columns: {articles.columns}")
print(f"Categories: {articles['category'].unique().sort().to_list()}")


def normalize_text(text: str) -> str:
    """Full NLP preprocessing pipeline."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)  # URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # Non-alphanumeric
    text = re.sub(r"\s+", " ", text).strip()  # Whitespace
    return text


def tokenize(text: str) -> list[str]:
    """Whitespace tokenizer with 2-30 character length filter."""
    return [t for t in text.split() if 2 <= len(t) <= 30]


articles = articles.with_columns(
    pl.col("text")
    .map_elements(normalize_text, return_dtype=pl.Utf8)
    .alias("clean_text"),
)

# The model needs a number for each category. Sorting the names first gives every
# category the same number on every run.
category_labels = sorted(articles["category"].unique().to_list())
label_to_idx = {lbl: i for i, lbl in enumerate(category_labels)}
# TODO: add a "label_idx" column by mapping pl.col("category") through label_to_idx.
#       Use pl.col("category").replace_strict(label_to_idx, return_dtype=pl.Int64).
articles = ____

print(f"\nLabel encoding ({len(category_labels)} classes):")
for lbl, idx in label_to_idx.items():
    print(f"  {idx} → {lbl}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Generate TF-IDF features
# ══════════════════════════════════════════════════════════════════════

# Shuffle the articles, then keep the last 20% back. No model sees them until Task 6.
# The shuffle uses a fixed seed, so every run holds back the same articles.
articles = articles.sample(fraction=1.0, shuffle=True, seed=42)
n_test = int(articles.height * 0.2)
n_train = articles.height - n_test

# Learn the vocabulary and the IDF weights from the training articles only. If the
# held-back articles helped to choose them, the final test would not be fair.
N_FEATURES = 200
all_texts = articles["clean_text"].to_list()
tokenized_corpus = [tokenize(t) for t in all_texts]
train_tokens = tokenized_corpus[:n_train]

doc_freq: Counter[str] = Counter()
for doc in train_tokens:
    doc_freq.update(set(doc))

vocab = [w for w, _ in doc_freq.most_common(N_FEATURES)]
vocab_idx = {w: i for i, w in enumerate(vocab)}
n_docs = len(train_tokens)
idf = {w: math.log((n_docs + 1) / (df + 1)) + 1.0 for w, df in doc_freq.items()}


def text_to_tfidf(tokens: list[str]) -> list[float]:
    counts = Counter(tokens)
    total = len(tokens) if tokens else 1
    vec = [0.0] * len(vocab)
    for tok, c in counts.items():
        idx = vocab_idx.get(tok)
        if idx is not None:
            vec[idx] = (c / total) * idf.get(tok, 0.0)
    return vec


# Every article gets a vector, but always with the training vocabulary and weights
feature_matrix = [text_to_tfidf(toks) for toks in tokenized_corpus]
feature_cols = [f"tfidf_{i}" for i in range(len(vocab))]

feature_df = pl.DataFrame(
    {col: [row[i] for row in feature_matrix] for i, col in enumerate(feature_cols)}
)

# Engine-ready DataFrame: entity_id + feature columns + label_idx target.
data = pl.DataFrame(
    {
        "article_id": list(range(articles.height)),
        "label_idx": articles["label_idx"].to_list(),
    }
).hstack(feature_df)

train_data = data.head(n_train)
test_data = data.tail(n_test)

print(f"\n=== TF-IDF Features ===")
print(f"Vocabulary: {len(vocab)} terms (top by document frequency)")
print(f"Feature DataFrame: {data.shape}")
print(f"For training: {train_data.height} rows, held back: {test_data.height} rows")
print(f"Top 10 vocab: {vocab[:10]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Train classifier via TrainingPipeline
# ══════════════════════════════════════════════════════════════════════

# sklearn.linear_model.LogisticRegression on TF-IDF features is the
# textbook NLP baseline. Wrapped by TrainingPipeline, the same .train()
# call handles validation, splitting, evaluation, and registry write.

# TODO: build a FeatureSchema named "sg_news_tfidf" over feature_cols
#       (each as dtype="float64") with entity_id_column="article_id". The
#       engine detects "label_idx" as the target automatically.
schema = ____

# TODO: build a ModelSpec for "sklearn.linear_model.LogisticRegression" with
#       hyperparameters max_iter=500, C=1.0 and random_state=42, and with
#       framework="sklearn".
model_spec = ____

# TODO: build an EvalSpec with metrics=["accuracy", "f1"], split_strategy="holdout",
#       test_size=0.2, min_threshold={"accuracy": 0.0}.
eval_spec = ____


async def train_via_pipeline():
    db_path = os.path.join(tempfile.gettempdir(), "ascent08_capstone.db")
    for suffix in ("", "-shm", "-wal", "-journal"):
        stale = db_path + suffix
        if os.path.exists(stale):
            os.remove(stale)
    conn = ConnectionManager(f"sqlite:///{db_path}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)
        # TODO: build a TrainingPipeline with feature_store=None and registry.
        pipeline = ____
        start = time.perf_counter()
        # TODO: await pipeline.train(...) with data=train_data, schema=schema,
        #       model_spec=model_spec, eval_spec=eval_spec and
        #       experiment_name="sg_news_lr".
        result = ____
        elapsed = time.perf_counter() - start
        return conn, registry, result, elapsed
    except Exception:
        await conn.close()
        raise


conn, registry, training_result, training_time = asyncio.run(train_via_pipeline())

print(f"\n=== TrainingPipeline ===")
print(f"Experiment:   sg_news_lr")
print(f"Model:        sklearn.linear_model.LogisticRegression")
print(f"Train time:   {training_time:.2f}s")
print(f"Metrics:      {training_result.metrics}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Promote the trained version via ModelRegistry
# ══════════════════════════════════════════════════════════════════════


async def promote_latest():
    # TODO: await registry.get_model_versions("sg_news_lr")
    versions = ____
    if not versions:
        raise RuntimeError("TrainingPipeline did not register a version")
    latest = versions[0]  # the list starts with the newest version
    # TODO: await registry.promote_model(...) with name="sg_news_lr",
    #       version=latest.version and target_stage="production"
    ____
    print(f"\n=== ModelRegistry ===")
    print(f"Versions registered: {len(versions)}")
    print(f"Latest version:      v{latest.version}")
    print(f"Stage:               production (promoted)")
    return latest


latest_version = asyncio.run(promote_latest())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Export the registered model to ONNX via OnnxBridge
# ══════════════════════════════════════════════════════════════════════


async def export_via_onnx():
    # TODO: await registry.load_artifact(...) with name="sg_news_lr" and
    #       version=latest_version.version
    artifact_bytes = ____
    model_obj = pickle.loads(artifact_bytes)

    # TODO: instantiate OnnxBridge; then call bridge.export(...) with
    #       model=model_obj, framework="sklearn", n_features=len(feature_cols)
    #       and output_path=onnx_path. export() is not async: do not await it.
    bridge = ____
    onnx_path = Path(tempfile.gettempdir()) / "sg_news_lr.onnx"
    export_result = ____
    return model_obj, export_result


model_obj, onnx_result = asyncio.run(export_via_onnx())

print(f"\n=== OnnxBridge ===")
if onnx_result.success:
    print(f"Exported to:  {onnx_result.onnx_path}")
    print(f"Size:         {onnx_result.model_size_bytes / 1024:.1f} KB")
    print(f"Export time:  {onnx_result.export_time_seconds:.3f}s")
    print(f"Format:       ONNX (platform-agnostic)")
else:
    print(f"Export status: {onnx_result.onnx_status}")
    print(f"Reason: {onnx_result.error_message}")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Test on held-back articles and measure speed
# ══════════════════════════════════════════════════════════════════════

# Use the rows that were held back before training. The timing is for the
# scikit-learn model in this process; we do not run the ONNX file here.
X_eval = test_data.select(feature_cols).to_numpy()
y_true = test_data["label_idx"].to_list()

# Warm up
_ = model_obj.predict(X_eval[:1])

start = time.perf_counter()
y_pred_arr = model_obj.predict(X_eval)
inproc_ms = (time.perf_counter() - start) * 1000 / max(len(X_eval), 1)
y_pred = [int(p) for p in y_pred_arr]

correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
eval_acc = correct / max(len(y_true), 1)

# A model must beat a simple guess: always name the most common training category
common_idx = train_data["label_idx"].mode().sort()[0]
guess_acc = sum(1 for a in y_true if a == common_idx) / max(len(y_true), 1)

# TODO: instantiate ModelVisualizer. Then call viz.confusion_matrix(...) with
#       y_true and y_pred as lists of category names, such as
#       [category_labels[v] for v in y_true], and labels=category_labels
viz = ____
fig = ____
fig.write_html("sg_news_confusion_matrix.html")

print(f"\n=== Held-Back Test ===")
print(f"In-process latency:   {inproc_ms:.3f} ms / sample")
print(f"Held-out accuracy:    {eval_acc:.4f} on {len(y_true)} articles")
print(f"Simple guess:         {guess_acc:.4f} (always '{category_labels[common_idx]}')")
if onnx_result.success:
    print(f"ONNX export size:     {onnx_result.model_size_bytes / 1024:.1f} KB")
print(f"Confusion matrix:     sg_news_confusion_matrix.html")
print(
    f"\nAlways compare a score with a simple guess before you trust a model. Here the"
)
print(
    f"words of an article say a lot about its category. This practice news is written"
)
print(f"from a fixed set of phrases for each category, so a score close to 1.0 is")
print(f"normal. Real news is harder: one article can belong to two categories.")


# ══════════════════════════════════════════════════════════════════════
# Engine-trace summary
# ══════════════════════════════════════════════════════════════════════


async def cleanup():
    await conn.close()
    # Delete the practice database and its side files
    for suffix in ("", "-shm", "-wal", "-journal"):
        path = os.path.join(tempfile.gettempdir(), "ascent08_capstone.db") + suffix
        if os.path.exists(path):
            os.remove(path)


asyncio.run(cleanup())

print(f"\n=== Capstone Engine Trace ===")
print(
    f"  1. FeatureSchema      → {len(schema.features)} TF-IDF features over {len(category_labels)} classes"
)
print(f"  2. TrainingPipeline   → pipeline.train() ({training_time:.2f}s)")
print(f"  3. ModelRegistry      → versioned + promoted to production")
print(
    f"  4. OnnxBridge         → {'exported ' + f'{onnx_result.model_size_bytes / 1024:.1f} KB' if onnx_result.success else 'export skipped'}"
)
print(f"  5. ModelVisualizer    → confusion matrix on the held-back rows")

print(f"\n=== Kailash Engine-First NLP Lifecycle ===")
print("  Training, versioning and export all ran through Kailash engines.")
print("  To try another scikit-learn model, such as a random forest, change")
print("  ModelSpec.model_class; the rest of the code stays the same.")

print("\n✓ Exercise 8 complete — full NLP pipeline via TrainingPipeline + OnnxBridge")
