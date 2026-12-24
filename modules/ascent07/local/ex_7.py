# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT07 — Exercise 7: CNNs for Image Classification
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Understand the convolution operation by hand, then train an
#   image classifier through the Kailash engine layer (TrainingPipeline +
#   ModelRegistry) and export it via OnnxBridge. The classifier is a plain
#   network (MLP), not a CNN: training a CNN needs a PyTorch model class.
#
# TASKS:
#   1. Load Fashion-MNIST and build a FeatureSchema
#   2. Convolution from scratch — one short demo + edge-detection kernels
#   3. Draw the edge map with ModelVisualizer
#   4. Train an MLP image classifier via TrainingPipeline (engine layer)
#   5. Export the trained model via OnnxBridge
#   6. Engine summary
# ════════════════════════════════════════════════════════════════════════
"""

import asyncio
import os
import pickle
import tempfile
import time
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
# TASK 1: Load Fashion-MNIST and build a FeatureSchema
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
data = loader.load("ascent07", "fashion_mnist_sample.parquet")

pixel_cols = [c for c in data.columns if c != "label"]
n_samples = data.height

# Normalize pixels to [0, 1] and add a row index to serve as entity_id.
data = data.with_columns(
    [(pl.col(c) / 255.0).alias(c) for c in pixel_cols],
).with_row_index(name="image_id")

# TODO: Build a FeatureSchema named "fashion_mnist_cnn_features" over every
#       pixel column as dtype="float64", with entity_id_column="image_id".
schema = ____

print("=== Fashion-MNIST: Convolution by Hand, Classifier by Engine ===")
print(f"Total samples: {n_samples}")
print(f"Pixel features: {len(pixel_cols)} (28×28 flattened)")
print(f"Schema: {schema.name} v{schema.version}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Convolution from scratch — one short demo
# ══════════════════════════════════════════════════════════════════════
#
# Convolution slides a small kernel over an image and computes a dot
# product at each position. Build it by hand on ONE sample to make the
# math concrete, then hand training off to the engine layer.


def to_image(row_values: list[float], h: int = 28, w: int = 28) -> list[list[float]]:
    """Reshape a flat pixel list into a 2D image."""
    return [row_values[i * w : (i + 1) * w] for i in range(h)]


def conv2d(
    image: list[list[float]],
    kernel: list[list[float]],
    padding: int = 1,
) -> list[list[float]]:
    """2D convolution with stride=1: slide kernel, dot product per position."""
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])

    if padding > 0:
        padded = [[0.0] * (w + 2 * padding) for _ in range(h + 2 * padding)]
        for i in range(h):
            for j in range(w):
                padded[i + padding][j + padding] = image[i][j]
        image = padded
        h, w = len(image), len(image[0])

    out_h = h - kh + 1
    out_w = w - kw + 1
    output = [[0.0] * out_w for _ in range(out_h)]
    for i in range(out_h):
        for j in range(out_w):
            # TODO: Compute the dot product of `kernel` with the image patch
            #       starting at (i, j). Use nested loops over (ki, kj).
            val = ____
            output[i][j] = val
    return output


sample_pixels = data.select(pixel_cols).row(0)
sample_img = to_image(list(sample_pixels))

horizontal_kernel = [[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
vertical_kernel = [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]

h_edges = conv2d(sample_img, horizontal_kernel, padding=1)
v_edges = conv2d(sample_img, vertical_kernel, padding=1)

h_max = max(abs(v) for row in h_edges for v in row)
v_max = max(abs(v) for row in v_edges for v in row)

print(f"\n=== Convolution From Scratch ===")
print(f"Output (padding=1): {len(h_edges)}×{len(h_edges[0])}")
print(f"Horizontal edge response (max |v|): {h_max:.3f}")
print(f"Vertical edge response   (max |v|): {v_max:.3f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Draw the edge map with ModelVisualizer
# ══════════════════════════════════════════════════════════════════════

viz = ModelVisualizer()

# One dot per pixel, coloured by how strongly the horizontal kernel responds
edge_points = pl.DataFrame(
    [
        {"column": j, "row": -i, "strength": abs(h_edges[i][j])}
        for i in range(28)
        for j in range(28)
    ]
)
# TODO: Draw it: viz.scatter(edge_points, x=..., y=..., color="strength").
fig = ____
fig.write_html("ex7_edge_map.html")
print(f"\n=== Edge Map ===")
print("Saved: ex7_edge_map.html (open it in a browser)")
print(f"Sample label: {int(data['label'][0])}  (Fashion-MNIST class 0..9)")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Train an MLP image classifier via TrainingPipeline
# ══════════════════════════════════════════════════════════════════════
#
# Engine layer: TrainingPipeline owns the train/val split, the model fit,
# the metric computation, and the registry write.

# TODO: Define a ModelSpec for "sklearn.neural_network.MLPClassifier" with a
#       single 64-unit hidden layer, activation="relu", solver="adam",
#       learning_rate_init=1e-3, max_iter=25, batch_size=128, random_state=42,
#       early_stopping=True, n_iter_no_change=5, framework="sklearn".
model_spec = ____

# TODO: Define an EvalSpec with metrics=["accuracy", "f1"],
#       split_strategy="holdout", test_size=0.2.
eval_spec = ____


async def train_via_pipeline():
    db_path = os.path.join(tempfile.gettempdir(), "ascent07_ex7_cnn.db")
    # Start clean: SQLite keeps extra files beside the database
    for suffix in ("", "-shm", "-wal", "-journal"):
        if os.path.exists(db_path + suffix):
            os.remove(db_path + suffix)
    conn = ConnectionManager(f"sqlite:///{db_path}")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)

        # TODO: Build a TrainingPipeline with feature_store=None and registry.
        pipeline = ____

        start = time.perf_counter()
        # TODO: Call await pipeline.train(data=..., schema=..., model_spec=...,
        #       eval_spec=..., experiment_name="fashion_mnist_cnn_classifier").
        result = ____
        elapsed = time.perf_counter() - start

        return conn, registry, result, elapsed
    except Exception:
        await conn.close()
        raise


conn, registry, training_result, training_time = asyncio.run(train_via_pipeline())

print(f"\n=== TrainingPipeline ===")
print(f"Model:      sklearn.neural_network.MLPClassifier (1 hidden layer, 64 units)")
print(f"Train time: {training_time:.1f}s")
print(f"Metrics:    {training_result.metrics}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Export the trained model via OnnxBridge
# ══════════════════════════════════════════════════════════════════════


async def export_via_onnx():
    bridge = OnnxBridge()
    onnx_path = Path(tempfile.gettempdir()) / "fashion_mnist_cnn.onnx"

    versions = await registry.get_model_versions("fashion_mnist_cnn_classifier")
    if not versions:
        raise RuntimeError("TrainingPipeline did not register a version")
    latest = versions[0]  # the list starts with the newest version

    # TODO: Load the registered artifact bytes via await registry.load_artifact
    #       (name="fashion_mnist_cnn_classifier", version=latest.version)
    #       and turn them back into a model with pickle.loads.
    artifact_bytes = ____
    model_obj = ____

    try:
        # TODO: Export with bridge.export(model=model_obj, framework="sklearn",
        #       n_features=len(pixel_cols), output_path=onnx_path).
        export_result = ____
        print(f"\n=== OnnxBridge ===")
        if export_result.success:
            print(f"Exported to: {export_result.onnx_path}")
            print(f"Size:        {export_result.model_size_bytes / 1024:.1f} KB")
        else:
            print(f"Export status: {export_result.onnx_status}")
            print(f"Reason:        {export_result.error_message}")
        return export_result
    except Exception as exc:
        print(f"\n=== OnnxBridge ===")
        print(f"Export skipped: {type(exc).__name__}: {exc}")
        return None


onnx_result = asyncio.run(export_via_onnx())


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Engine summary
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Engine Trace ===")
print(f"  1. FeatureSchema     → {len(schema.features)} pixel features")
print(f"  2. conv2d (by hand)  → 28×28 → {len(h_edges)}×{len(h_edges[0])} edge map")
print(f"  3. ModelVisualizer   → ex7_edge_map.html")
print(f"  4. TrainingPipeline  → fit + eval in {training_time:.1f}s")
print(
    f"  5. OnnxBridge        → {'exported' if onnx_result and onnx_result.success else 'not exported'}"
)


async def cleanup():
    await conn.close()


asyncio.run(cleanup())

print("\n✓ Exercise 7 complete — convolution by hand, engine training, ONNX export")
