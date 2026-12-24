# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT08 — Exercise 7: TF-IDF Baseline + AutoMLEngine Search
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a text classifier on Singapore product reviews entirely
#   through the Kailash engine layer. TF-IDF features feed a linear
#   baseline via TrainingPipeline. AutoMLEngine then compares three
#   scikit-learn models (random forest, gradient boosting and logistic
#   regression) and tunes the best one.
#     TF-IDF features → TrainingPipeline → ModelRegistry → AutoMLEngine
#   Every training step runs through a Kailash engine; you never call
#   sklearn's fit() yourself. Module 9 covers fine-tuning of language
#   models.
#
# TASKS:
#   1. Build TF-IDF features from review text into a polars DataFrame
#   2. Define a FeatureSchema for TrainingPipeline
#   3. Train a linear baseline classifier via TrainingPipeline (engine-first)
#   4. Inspect the registered model version via ModelRegistry
#   5. Compare random forest, gradient boosting and logistic regression (AutoMLEngine)
#   6. Evaluate with confusion matrix via ModelVisualizer
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import math
import os
import pickle
import re
import tempfile
from collections import Counter

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    AutoMLEngine,
    HyperparameterSearch,
    ModelRegistry,
    ModelVisualizer,
    TrainingPipeline,
)
from kailash_ml.engines.automl_engine import AutoMLConfig
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from kailash_ml.types import FeatureField, FeatureSchema

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Build TF-IDF features from review text
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
reviews = loader.load("ascent08", "sg_product_reviews.parquet")

print(f"=== Singapore Product Reviews ===")
print(f"Shape: {reviews.shape}")
print(f"Columns: {reviews.columns}")

label_counts = reviews.group_by("rating").agg(pl.len().alias("count")).sort("rating")
print(f"\nRating distribution:")
for row in label_counts.iter_rows():
    print(f"  Rating {row[0]}: {row[1]} reviews")

# TODO: filter out the neutral rating (3) and add a "sentiment" column where
#       rating >= 4 → 1 and rating <= 2 → 0. Use Int64 literals so the engine
#       infers the column as a classification target.
#       Hint: pl.when(pl.col("rating") >= 4).then(pl.lit(1, dtype=pl.Int64)).otherwise(pl.lit(0, dtype=pl.Int64))
reviews = ____

print(f"\nBinary sentiment: positive (rating ≥ 4) vs negative (rating ≤ 2)")
print(f"Total after filtering neutrals: {reviews.height}")


def tokenize_text(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


# Shuffle the reviews, then keep the last 20% back. No model sees them until Task 6.
# The shuffle uses a fixed seed, so every run holds back the same reviews.
reviews = reviews.sample(fraction=1.0, shuffle=True, seed=42)
n_test = int(reviews.height * 0.2)
n_train = reviews.height - n_test

# Learn the vocabulary and the IDF weights from the training reviews only. If the
# held-back reviews helped to choose them, the final test would not be fair.
N_FEATURES = 200
texts = reviews["review_text"].to_list()
tokenized = [tokenize_text(t) for t in texts]
train_tokens = tokenized[:n_train]

doc_freq: Counter[str] = Counter()
for doc in train_tokens:
    doc_freq.update(set(doc))

vocab = [w for w, _ in doc_freq.most_common(N_FEATURES)]
vocab_idx = {w: i for i, w in enumerate(vocab)}
n_docs = len(train_tokens)
idf = {w: math.log((n_docs + 1) / (df + 1)) + 1.0 for w, df in doc_freq.items()}


def tfidf_vector(tokens: list[str]) -> list[float]:
    counts = Counter(tokens)
    total = len(tokens) if tokens else 1
    vec = [0.0] * len(vocab)
    for tok, c in counts.items():
        idx = vocab_idx.get(tok)
        if idx is not None:
            vec[idx] = (c / total) * idf.get(tok, 0.0)
    return vec


# Every review gets a vector, but always with the training vocabulary and weights
feature_matrix = [tfidf_vector(toks) for toks in tokenized]

# Assemble the polars DataFrame the engine consumes — entity_id + features + label
feature_cols = [f"tfidf_{i}" for i in range(len(vocab))]
feature_df = pl.DataFrame(
    {col: [row[i] for row in feature_matrix] for i, col in enumerate(feature_cols)}
)
data = pl.DataFrame(
    {
        "review_id": list(range(reviews.height)),
        "sentiment": reviews["sentiment"].to_list(),
    }
).hstack(feature_df)

train_data = data.head(n_train)
test_data = data.tail(n_test)

print(f"\n=== Feature Matrix ===")
print(f"Vocabulary: {len(vocab)} TF-IDF terms")
print(f"DataFrame shape: {data.shape}")
print(f"For training: {train_data.height} rows, held back: {test_data.height} rows")
print(f"Top 10 vocabulary terms: {vocab[:10]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Define a FeatureSchema for TrainingPipeline
# ══════════════════════════════════════════════════════════════════════

# TODO: build a FeatureSchema named "sg_review_tfidf" over every column in
#       feature_cols (each as dtype="float64") with entity_id_column="review_id".
#       The engine will detect "sentiment" as the target automatically because
#       it is the only column not in features/entity.
schema = ____

print(f"\n=== FeatureSchema ===")
print(f"Name:     {schema.name} v{schema.version}")
print(f"Features: {len(schema.features)} TF-IDF columns")
print(f"Entity:   {schema.entity_id_column}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Train a baseline classifier via TrainingPipeline
# ══════════════════════════════════════════════════════════════════════

# sklearn.linear_model.LogisticRegression is the canonical text-classification
# baseline. The engine wraps fit/predict, dataset splitting, metric computation
# and registry persistence into a single train() call.

# TODO: build a ModelSpec for "sklearn.linear_model.LogisticRegression" with
#       hyperparameters max_iter=500, C=1.0, solver="liblinear", random_state=42,
#       and framework="sklearn".
baseline_spec = ____

# TODO: build an EvalSpec with metrics=["accuracy", "f1"], split_strategy="holdout",
#       test_size=0.2, and min_threshold={"accuracy": 0.0} so every run registers.
eval_spec = ____


async def train_baseline():
    db_path = os.path.join(tempfile.gettempdir(), "ascent08_ex7_registry.db")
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
        # TODO: await pipeline.train(...) with data=train_data, schema=schema,
        #       model_spec=baseline_spec, eval_spec=eval_spec and
        #       experiment_name="sg_review_baseline_lr".
        #       eval_spec splits train_data again, to score the model it trains.
        result = ____
        return conn, registry, pipeline, result
    except Exception:
        await conn.close()
        raise


conn, registry, pipeline, baseline_result = asyncio.run(train_baseline())

print(f"\n=== TrainingPipeline (baseline) ===")
print(f"Experiment: sg_review_baseline_lr")
print(f"Model:      sklearn.linear_model.LogisticRegression")
print(f"Metrics:    {baseline_result.metrics}")
print(f"Threshold met: {baseline_result.threshold_met}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Inspect the registered model version via ModelRegistry
# ══════════════════════════════════════════════════════════════════════


async def inspect_baseline():
    # TODO: await registry.get_model_versions("sg_review_baseline_lr")
    versions = ____
    if not versions:
        raise RuntimeError("TrainingPipeline did not register a baseline version")
    latest = versions[0]  # the list starts with the newest version
    # TODO: await registry.promote_model(...) with name="sg_review_baseline_lr",
    #       version=latest.version and target_stage="production".
    ____
    print(f"\n=== ModelRegistry (baseline) ===")
    print(f"Versions: {len(versions)}")
    print(f"Latest:   v{latest.version}")
    print(f"Stage:    production (promoted)")
    return latest


baseline_version = asyncio.run(inspect_baseline())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: AutoMLEngine — compare three models and tune the best
# ══════════════════════════════════════════════════════════════════════

# For classification, AutoMLEngine trains the same three models every time: a random
# forest, gradient boosting and logistic regression. You cannot choose others in this
# version. It then takes the best of the three and tries new settings for it
# (search_n_trials times).

# TODO: build an AutoMLConfig with task_type="classification",
#       metric_to_optimize="accuracy", direction="maximize",
#       search_strategy="random" and search_n_trials=4.
automl_config = ____


async def run_automl():
    # TODO: build HyperparameterSearch(pipeline=pipeline)
    search = ____
    # TODO: build an AutoMLEngine that takes pipeline=pipeline, search=search,
    #       and registry=registry.
    automl = ____
    # TODO: await automl.run(...) with data=train_data, schema=schema,
    #       config=automl_config, eval_spec=eval_spec and
    #       experiment_name="sg_review_automl".
    result = ____
    return result


automl_result = asyncio.run(run_automl())

best = automl_result.best_model
best_acc = automl_result.best_metrics.get("accuracy", 0.0)
best_f1 = automl_result.best_metrics.get("f1", 0.0)

print(f"\n=== AutoMLEngine ===")
print(f"Candidates evaluated: {len(automl_result.all_candidates)}")
print(f"Best model_class:     {best.model_class}")
print(f"Best framework:       {best.framework}")
print(f"Best accuracy:        {best_acc:.4f}")
print(f"Best f1:              {best_f1:.4f}")
print(f"Search wall time:     {automl_result.total_time_seconds:.1f}s")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Evaluate with confusion matrix via ModelVisualizer
# ══════════════════════════════════════════════════════════════════════

# Load the registered baseline model and test it on the rows we held back.


async def load_baseline_artifact():
    # TODO: return await registry.load_artifact(...) with
    #       name="sg_review_baseline_lr" and version=baseline_version.version
    return ____


artifact_bytes = asyncio.run(load_baseline_artifact())
baseline_model = pickle.loads(artifact_bytes)

X_eval = test_data.select(feature_cols).to_numpy()
y_true = test_data["sentiment"].to_list()
y_pred = [int(p) for p in baseline_model.predict(X_eval)]
held_out_acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

# TODO: instantiate ModelVisualizer, then call viz.confusion_matrix(...) with
#       y_true and y_pred as lists of strings, such as [str(v) for v in y_true],
#       and labels=["0", "1"]
viz = ____
fig = ____
fig.write_html("sg_review_confusion_matrix.html")
print(f"\n=== ModelVisualizer ===")
print(f"Accuracy on {len(y_true)} held-back reviews: {held_out_acc:.4f}")
print(f"Confusion matrix saved → sg_review_confusion_matrix.html")
print(f"These practice reviews are built from a small set of stock phrases, so a")
print(f"near-perfect score is normal here. Real reviews are much harder.")


# ══════════════════════════════════════════════════════════════════════
# Engine-trace summary
# ══════════════════════════════════════════════════════════════════════


async def cleanup():
    await conn.close()
    # Delete the practice database and its side files
    for suffix in ("", "-shm", "-wal", "-journal"):
        path = os.path.join(tempfile.gettempdir(), "ascent08_ex7_registry.db") + suffix
        if os.path.exists(path):
            os.remove(path)


asyncio.run(cleanup())

print(f"\n=== Engine-First NLP Trace ===")
print(f"  1. FeatureSchema      → {len(schema.features)} TF-IDF features")
print(f"  2. TrainingPipeline   → baseline LR registered (engine fit/eval/persist)")
print(f"  3. ModelRegistry      → baseline promoted to production")
print(
    f"  4. AutoMLEngine       → {len(automl_result.all_candidates)} candidates "
    f"(best={best.model_class} acc={best_acc:.4f})"
)
print(f"  5. ModelVisualizer    → confusion matrix on the held-back rows")
print(f"\nTo try another scikit-learn model, change ModelSpec.model_class; the rest")
print(f"of the code stays the same. AutoMLEngine always compares its own three models.")
print(f"Fine-tuning a language model needs other tools: Module 9 covers it.")

print("\n✓ Exercise 7 complete — TrainingPipeline + AutoMLEngine + ModelRegistry")
