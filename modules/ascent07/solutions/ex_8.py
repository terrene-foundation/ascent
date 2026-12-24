# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT07 — Exercise 8: Capstone — End-to-End Deep Learning Pipeline
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Complete DL pipeline from data to deployment using Kailash
#   engines only — no hand-rolled training loops:
#     TrainingPipeline → ModelRegistry → OnnxBridge → InferenceServer
#
# TASKS:
#   1. Load Fashion-MNIST and build a FeatureSchema
#   2. Train an MLP classifier via TrainingPipeline (engine-first)
#   3. Inspect the TrainingResult and the registered model version
#   4. Export the trained model via OnnxBridge
#   5. Serve predictions through InferenceServer (registry-backed)
#   6. Summary: which engine did what
# ════════════════════════════════════════════════════════════════════════
"""

import asyncio
import os
import tempfile
import time

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    ModelRegistry,
    ModelVisualizer,
    OnnxBridge,
    TrainingPipeline,
    InferenceServer,
)
from kailash_ml.engines.training_pipeline import ModelSpec, EvalSpec
from kailash_ml.types import FeatureField, FeatureSchema

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Load Fashion-MNIST and build a FeatureSchema
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
data = loader.load("ascent07", "fashion_mnist_sample.parquet")

pixel_cols = [c for c in data.columns if c != "label"]
n_samples = data.height

# Normalize pixels to [0, 1] and add entity id for the schema
data = data.with_columns(
    [(pl.col(c) / 255.0).alias(c) for c in pixel_cols],
).with_row_index(name="image_id")

# Keep the last 3 images away from training. Task 5 uses them as new, unseen images.
sample_rows = data.slice(n_samples - 3, 3)
data = data.slice(0, n_samples - 3)

schema = FeatureSchema(
    name="fashion_mnist_features",
    features=[FeatureField(name=c, dtype="float64") for c in pixel_cols],
    entity_id_column="image_id",
)

print("=== Fashion-MNIST Capstone ===")
print(f"Total samples: {n_samples}")
print(f"Pixel features: {len(pixel_cols)} (28×28 flattened)")
print(f"Classes: 10 (T-shirt, Trouser, Pullover, Dress, Coat,")
print(f"          Sandal, Shirt, Sneaker, Bag, Ankle boot)")
print(f"Schema: {schema.name} v{schema.version} (entity={schema.entity_id_column})")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Train an MLP classifier via TrainingPipeline
# ══════════════════════════════════════════════════════════════════════

# sklearn.neural_network.MLPClassifier is a real feed-forward neural network
# trained with backpropagation, like the ones you built by hand in ex_3 to ex_6.
# Here the engine layer runs the training.

model_spec = ModelSpec(
    model_class="sklearn.neural_network.MLPClassifier",
    hyperparameters={
        "hidden_layer_sizes": (64,),
        "activation": "relu",
        "solver": "adam",
        "learning_rate_init": 1e-3,
        "max_iter": 30,
        "batch_size": 128,
        "random_state": 42,
        "early_stopping": True,
        "n_iter_no_change": 5,
    },
    framework="sklearn",
)

eval_spec = EvalSpec(
    metrics=["accuracy", "f1"],
    split_strategy="holdout",
    test_size=0.2,
)


async def train_via_pipeline():
    db_path = os.path.join(tempfile.gettempdir(), "ascent07_capstone.db")
    # Start clean: SQLite keeps extra files beside the database
    for suffix in ("", "-shm", "-wal", "-journal"):
        if os.path.exists(db_path + suffix):
            os.remove(db_path + suffix)
    conn = ConnectionManager(f"sqlite:///{db_path}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)

        # feature_store=None is permitted for end-to-end training with a
        # DataFrame already in memory. In production you would wire a real
        # FeatureStore for offline/online parity.
        pipeline = TrainingPipeline(feature_store=None, registry=registry)

        start = time.perf_counter()
        result = await pipeline.train(
            data=data,
            schema=schema,
            model_spec=model_spec,
            eval_spec=eval_spec,
            experiment_name="fashion_mnist_mlp_capstone",
        )
        elapsed = time.perf_counter() - start

        return conn, registry, result, elapsed
    except Exception:
        await conn.close()
        raise


conn, registry, training_result, training_time = asyncio.run(train_via_pipeline())

print(f"\n=== TrainingPipeline ===")
print(f"Experiment: fashion_mnist_mlp_capstone")
print(f"Model:      sklearn.neural_network.MLPClassifier (1 hidden layer, 64 units)")
print(f"Train time: {training_time:.1f}s")
print(f"Metrics:    {training_result.metrics}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Inspect the registered model version
# ══════════════════════════════════════════════════════════════════════


async def inspect_registry():
    versions = await registry.get_model_versions("fashion_mnist_mlp_capstone")
    if not versions:
        raise RuntimeError("TrainingPipeline did not register a version")
    latest = versions[0]  # the list starts with the newest version

    # Promote to production as a governance gate
    await registry.promote_model(
        name="fashion_mnist_mlp_capstone",
        version=latest.version,
        target_stage="production",
    )

    print(f"\n=== ModelRegistry ===")
    print(f"Versions registered: {len(versions)}")
    print(f"Latest version:      v{latest.version}")
    print(f"Stage:               production (promoted)")
    return latest


latest_version = asyncio.run(inspect_registry())


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Export to ONNX via OnnxBridge
# ══════════════════════════════════════════════════════════════════════


async def export_via_onnx():
    import pickle
    from pathlib import Path

    bridge = OnnxBridge()
    onnx_path = Path(tempfile.gettempdir()) / "fashion_mnist_mlp.onnx"

    # Fetch the registered artifact through the engine interface and
    # rehydrate the sklearn model for ONNX export.
    artifact_bytes = await registry.load_artifact(
        name="fashion_mnist_mlp_capstone",
        version=latest_version.version,
    )
    model_obj = pickle.loads(artifact_bytes)

    try:
        export_result = bridge.export(
            model=model_obj,
            framework="sklearn",
            n_features=len(pixel_cols),
            output_path=onnx_path,
        )
        print(f"\n=== OnnxBridge ===")
        if export_result.success:
            print(f"Exported to: {export_result.onnx_path}")
            print(f"Size:        {export_result.model_size_bytes / 1024:.1f} KB")
            print(f"Export time: {export_result.export_time_seconds:.2f}s")
            print(f"Format:      ONNX (platform-agnostic)")
        else:
            print(f"Export status: {export_result.onnx_status}")
            print(f"Reason: {export_result.error_message}")
        return export_result
    except Exception as exc:
        print(f"\n=== OnnxBridge ===")
        print(f"Export skipped: {type(exc).__name__}: {exc}")
        return None


onnx_result = asyncio.run(export_via_onnx())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Serve predictions through InferenceServer
# ══════════════════════════════════════════════════════════════════════


async def serve_predictions():
    server = InferenceServer(registry, cache_size=4)
    try:
        await server.warm_cache(["fashion_mnist_mlp_capstone"])
    except Exception as exc:
        print(f"⚠ Cache warming skipped: {exc}")

    class_names = [
        "T-shirt",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]

    print(f"\n=== InferenceServer ===")
    print(f"Endpoint: registry-backed, cache_size=4")

    latencies = []
    for i in range(sample_rows.height):
        features = {c: float(sample_rows[c][i]) for c in pixel_cols}
        true_label = int(sample_rows["label"][i])

        t0 = time.perf_counter()
        result = await server.predict(
            model_name="fashion_mnist_mlp_capstone",
            features=features,
        )
        latencies.append((time.perf_counter() - t0) * 1000)

        predicted = int(result.prediction) if result.prediction is not None else -1
        pred_name = class_names[predicted] if 0 <= predicted < 10 else "?"
        true_name = class_names[true_label]
        match = "✓" if predicted == true_label else "✗"
        print(
            f"  sample {i+1}: true={true_name:10s} pred={pred_name:10s} "
            f"{match} ({latencies[-1]:.1f}ms)"
        )

    avg_latency = sum(latencies) / len(latencies)
    metrics = await server.get_metrics("fashion_mnist_mlp_capstone")
    print(f"Avg InferenceServer latency: {avg_latency:.1f}ms")
    print(f"Server metrics: {metrics}")
    return avg_latency


avg_inference_latency = asyncio.run(serve_predictions())


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Capstone summary — what engines did we actually touch?
# ══════════════════════════════════════════════════════════════════════

fig = ModelVisualizer().metric_comparison({"MLP": training_result.metrics})
fig.write_html("ex8_capstone_metrics.html")

print(f"\n=== Capstone Engine Trace ===")
print(f"  1. FeatureSchema         → {len(schema.features)} pixel features")
print(f"  2. TrainingPipeline      → pipeline.train() ({training_time:.1f}s)")
print(f"  3. ModelRegistry         → versioned + promoted to production")
print(
    f"  4. OnnxBridge            → {'exported' if onnx_result and onnx_result.success else 'not exported'}"
)
print(f"  5. InferenceServer       → {avg_inference_latency:.1f}ms avg latency")
print(f"  6. ModelVisualizer       → ex8_capstone_metrics.html")

print(f"\n=== Kailash Engine-First Deep Learning ===")
print("  Each stage ran through a Kailash engine: training, versioning, export and")
print("  serving. A PyTorch model would use the same stages, but you must first write")
print("  its Lightning model class, and export it with PyTorch's own ONNX tools.")


async def cleanup():
    await conn.close()


asyncio.run(cleanup())

print(
    "\n✓ Exercise 8 complete — end-to-end DL via TrainingPipeline/Registry/InferenceServer"
)
