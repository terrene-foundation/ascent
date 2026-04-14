# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 8: Capstone — Full NLP Pipeline (engine-first)
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build an end-to-end NLP system on Singapore Parliament speeches
#   using Kailash engines only — no hand-rolled centroid math, no raw
#   sklearn.fit():
#     preprocess → TF-IDF embeddings → TrainingPipeline → ModelRegistry
#     → OnnxBridge (real export) → InferenceServer-style readback
#
# TASKS:
#   1. Preprocess corpus (normalize + tokenize)
#   2. Generate TF-IDF embeddings into a polars DataFrame
#   3. Train classifier via TrainingPipeline (engine-first)
#   4. Promote the trained version via ModelRegistry
#   5. Export the registered model to ONNX via OnnxBridge
#   6. Compare in-process inference vs ONNX export size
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
speeches = loader.load("ascent08", "sg_parliament_speeches.parquet")

print(f"=== Singapore Parliament Speeches ===")
print(f"Shape: {speeches.shape}")
print(f"Columns: {speeches.columns}")
print(f"Sessions: {speeches['session'].unique().to_list()}")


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


speeches = speeches.with_columns(
    pl.col("text")
    .map_elements(normalize_text, return_dtype=pl.Utf8)
    .alias("clean_text"),
)

# Encode the session label as a deterministic integer so the engine can train
# a sklearn classifier without string-target gymnastics.
session_labels = sorted(speeches["session"].unique().to_list())
label_to_idx = {lbl: i for i, lbl in enumerate(session_labels)}
# TODO: add a "label_idx" column by mapping pl.col("session") through label_to_idx.
#       Use pl.col("session").replace_strict(label_to_idx, return_dtype=pl.Int64).
speeches = ____

print(f"\nLabel encoding ({len(session_labels)} classes):")
for lbl, idx in label_to_idx.items():
    print(f"  {idx} → {lbl}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Generate TF-IDF embeddings
# ══════════════════════════════════════════════════════════════════════

N_FEATURES = 200
all_texts = speeches["clean_text"].to_list()
tokenized_corpus = [tokenize(t) for t in all_texts]

doc_freq: Counter[str] = Counter()
for doc in tokenized_corpus:
    doc_freq.update(set(doc))

vocab = [w for w, _ in doc_freq.most_common(N_FEATURES)]
vocab_idx = {w: i for i, w in enumerate(vocab)}
n_docs = len(tokenized_corpus)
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


feature_matrix = [text_to_tfidf(toks) for toks in tokenized_corpus]
feature_cols = [f"tfidf_{i}" for i in range(len(vocab))]

feature_df = pl.DataFrame(
    {col: [row[i] for row in feature_matrix] for i, col in enumerate(feature_cols)}
)

# Engine-ready DataFrame: entity_id + feature columns + label_idx target.
data = pl.DataFrame(
    {
        "speech_id": list(range(speeches.height)),
        "label_idx": speeches["label_idx"].to_list(),
    }
).hstack(feature_df)

print(f"\n=== TF-IDF Embeddings ===")
print(f"Vocabulary: {len(vocab)} terms (top by document frequency)")
print(f"Feature DataFrame: {data.shape}")
print(f"Top 10 vocab: {vocab[:10]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Train classifier via TrainingPipeline
# ══════════════════════════════════════════════════════════════════════

# sklearn.linear_model.LogisticRegression on TF-IDF features is the
# textbook NLP baseline. Wrapped by TrainingPipeline, the same .train()
# call handles validation, splitting, evaluation, and registry write.

# TODO: build a FeatureSchema named "sg_parliament_tfidf" over feature_cols
#       (each as dtype="float64") with entity_id_column="speech_id". The
#       engine detects "label_idx" as the target automatically.
schema = ____

# TODO: build a ModelSpec for "sklearn.linear_model.LogisticRegression" with
#       hyperparameters max_iter=500, C=1.0, solver="liblinear",
#       random_state=42, framework="sklearn".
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
        # TODO: call pipeline.train(...) with data, schema, model_spec, eval_spec
        #       and experiment_name="sg_parliament_lr". Await the result.
        result = ____
        elapsed = time.perf_counter() - start
        return conn, registry, result, elapsed
    except Exception:
        await conn.close()
        raise


conn, registry, training_result, training_time = asyncio.run(train_via_pipeline())

print(f"\n=== TrainingPipeline ===")
print(f"Experiment:   sg_parliament_lr")
print(f"Model:        sklearn.linear_model.LogisticRegression")
print(f"Train time:   {training_time:.2f}s")
print(f"Metrics:      {training_result.metrics}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Promote the trained version via ModelRegistry
# ══════════════════════════════════════════════════════════════════════


async def promote_latest():
    # TODO: fetch every version of "sg_parliament_lr" via registry.get_model_versions(...).
    versions = ____
    if not versions:
        raise RuntimeError("TrainingPipeline did not register a version")
    latest = versions[-1]
    # TODO: promote the latest version to target_stage="production" via registry.promote_model(...).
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
    # TODO: load the artifact bytes for "sg_parliament_lr" at version=latest_version.version
    #       via registry.load_artifact(...).
    artifact_bytes = ____
    model_obj = pickle.loads(artifact_bytes)

    # TODO: instantiate OnnxBridge and export with framework="sklearn",
    #       n_features=len(feature_cols), output_path=onnx_path.
    bridge = ____
    onnx_path = Path(tempfile.gettempdir()) / "sg_parliament_lr.onnx"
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
# TASK 6: Compare in-process inference vs ONNX export size
# ══════════════════════════════════════════════════════════════════════

# Benchmark the registered (in-process) model end-to-end on a tail slice.
n_eval = max(1, int(data.height * 0.2))
eval_slice = data.tail(n_eval)
X_eval = eval_slice.select(feature_cols).to_numpy()
y_true = eval_slice["label_idx"].to_list()

# Warm up
_ = model_obj.predict(X_eval[:1])

start = time.perf_counter()
y_pred_arr = model_obj.predict(X_eval)
inproc_ms = (time.perf_counter() - start) * 1000 / max(len(X_eval), 1)
y_pred = [int(p) for p in y_pred_arr]

correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
eval_acc = correct / max(len(y_true), 1)

# TODO: instantiate ModelVisualizer and plot the confusion matrix on the
#       held-out tail. Cast labels to strings; class_names is the str(idx) list.
viz = ____
class_names = [str(i) for i in range(len(session_labels))]
fig = ____
fig.write_html("sg_parliament_confusion_matrix.html")

print(f"\n=== Inference Comparison ===")
print(f"In-process latency:   {inproc_ms:.3f} ms / sample")
print(f"Held-out accuracy:    {eval_acc:.4f}")
if onnx_result.success:
    print(f"ONNX export size:     {onnx_result.model_size_bytes / 1024:.1f} KB")
print(f"Confusion matrix:     sg_parliament_confusion_matrix.html")


# ══════════════════════════════════════════════════════════════════════
# Engine-trace summary
# ══════════════════════════════════════════════════════════════════════


async def cleanup():
    await conn.close()


asyncio.run(cleanup())

print(f"\n=== Capstone Engine Trace ===")
print(
    f"  1. FeatureSchema      → {len(schema.features)} TF-IDF features over {len(session_labels)} classes"
)
print(f"  2. TrainingPipeline   → pipeline.train() ({training_time:.2f}s)")
print(f"  3. ModelRegistry      → versioned + promoted to production")
print(
    f"  4. OnnxBridge         → {'exported ' + f'{onnx_result.model_size_bytes / 1024:.1f} KB' if onnx_result.success else 'export skipped'}"
)
print(f"  5. ModelVisualizer    → confusion matrix on held-out tail")

print(f"\n=== Kailash Engine-First NLP Lifecycle ===")
print("  Every stage runs through a Kailash engine instead of raw sklearn /")
print("  hand-rolled centroid math. Swap ModelSpec.model_class to upgrade")
print("  from logistic regression to a tree ensemble or transformer wrapper —")
print("  the surrounding TrainingPipeline / ModelRegistry / OnnxBridge code")
print("  does not change. That is the engine-first NLP contract.")

print("\n✓ Exercise 8 complete — full NLP pipeline via TrainingPipeline + OnnxBridge")
