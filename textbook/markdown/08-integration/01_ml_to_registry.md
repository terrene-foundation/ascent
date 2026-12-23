# Chapter 1: ML to Registry Pipeline

## Overview

The most common Kailash integration pattern connects **kailash-ml** training to the **ModelRegistry** for versioned model management. You train a model with `TrainingPipeline`, which scores it and saves it in the registry if it is good enough. Then you promote it to production. This chapter teaches the end-to-end pattern: train, register, promote, and load.

## Prerequisites

- Kailash ML installed (`pip install kailash-ml`)
- Kailash Core SDK installed (`pip install kailash`)
- Familiarity with TrainingPipeline from the ML section
- Understanding of model serialization (pickle)

## Concepts

### Concept 1: The ML Lifecycle in Kailash

Kailash's ML lifecycle follows four stages:

| Stage    | Framework        | What Happens                            |
| -------- | ---------------- | --------------------------------------- |
| Train    | TrainingPipeline | Fit a model on data, produce metrics    |
| Register | TrainingPipeline | Save the version if its scores pass     |
| Promote  | ModelRegistry    | Governance gate: staging -> production  |
| Serve    | InferenceServer  | Load model, serve predictions via Nexus |

- **What**: A four-stage pipeline connecting training to serving through versioned governance
- **Why**: Without registration and promotion, models go directly from training to production without review, creating untracked production deployments
- **How**: `TrainingPipeline.train()` registers the model at the `staging` stage; `ModelRegistry.promote_model()` moves it to `production`
- **When**: Every time a model is trained and intended for production use

### Concept 2: Artifact Serialization

ModelRegistry stores model artifacts as **bytes**, not model objects. `TrainingPipeline` does this for you. If you train a model yourself, turn it into bytes with `pickle.dumps()` before you register it.

> **Only use models you trust:** Loading a pickle file can run any code stored in it. `register_model()` loads the bytes too. Never register or load a model file from someone you do not trust.

- **What**: Converting a trained model object to a byte array for storage
- **Why**: The registry is framework-agnostic -- it stores bytes, not sklearn/xgboost/torch objects
- **How**: `model_bytes = pickle.dumps(trained_model)`
- **When**: Between training and registration

### Concept 3: MetricSpec

Metrics are registered alongside the model artifact using `MetricSpec` objects. Each spec has a `name` and a `value`. These metrics help you decide what to promote -- you compare versions by their registered metrics.

### Concept 4: A Stage Is a Label

Registering a new version does not change which version is at `production`. But `get_model("credit_scorer")` without a stage returns the newest version, even if nobody has approved it. When you load a model for real use, always ask for `stage="production"`.

### Key API

| Method / Class                          | Returns          | Description                                                                          |
| --------------------------------------- | ---------------- | ------------------------------------------------------------------------------------ |
| `TrainingPipeline(feature_store, registry)` | `TrainingPipeline` | Create a pipeline. `feature_store` can be `None` when you pass the data yourself |
| `await pipeline.train(data, schema, model_spec, eval_spec, experiment_name)` | `TrainingResult` | Train, score, and register if the scores pass |
| `ModelRegistry(conn, artifact_store)`   | `ModelRegistry`  | Details go in the database, model files in the artifact store                        |
| `await registry.promote_model(name, version, target_stage, reason=...)` | `ModelVersion` | Move a version to another stage |
| `await registry.get_model(name, version=None, stage=None)` | `ModelVersion` | Look up a version; the newest one if you name neither |
| `await registry.load_artifact(name, version)` | `bytes`    | Read the model file                                                                  |
| `await registry.register_model(name, artifact, metrics=...)` | `ModelVersion` | Register a model that you trained yourself |
| `MetricSpec(name, value)`               | `MetricSpec`     | One metric                                                                           |

## Code Walkthrough

The full script is `textbook/python/08-integration/01_ml_to_registry.py`. The script deletes its temporary folder at the end. In a notebook, `work_dir` below stays until you delete it.

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines after the imports inside `async def main():` and call `asyncio.run(main())`.

```python
import asyncio
import pickle
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    FeatureField,
    FeatureSchema,
    MetricSpec,
    ModelRegistry,
    TrainingPipeline,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec

# A new, empty folder for the database and the model files
work_dir = Path(tempfile.mkdtemp())
```

### Create Training Data

```python
rng = np.random.default_rng(42)
income = rng.normal(5.0, 1.5, 200)
debt_ratio = rng.uniform(0.0, 1.0, 200)
risk = 4.0 * debt_ratio - 0.6 * income + rng.normal(0.0, 0.4, 200)

df = pl.DataFrame(
    {
        "applicant_id": [f"a{i}" for i in range(200)],
        "income": income,
        "debt_ratio": debt_ratio,
        "defaulted": (risk > np.median(risk)).astype(int),
    }
)

assert df.shape == (200, 4)

# The schema names the feature columns and the id column.  The one column
# left over, "defaulted", is the target the model learns to predict.
schema = FeatureSchema(
    name="credit_features",
    features=[
        FeatureField(name="income", dtype="float64"),
        FeatureField(name="debt_ratio", dtype="float64"),
    ],
    entity_id_column="applicant_id",
)
```

A small, made-up classification dataset of 200 loan applicants. The schema names the features and the ID. The one column left over, `defaulted`, is the target.

### Open the Registry

```python
conn = ConnectionManager(f"sqlite:///{work_dir / 'registry.db'}")
await conn.initialize()

registry = ModelRegistry(conn, LocalFileArtifactStore(work_dir / "artifacts"))
```

### Train and Register

```python
pipeline = TrainingPipeline(feature_store=None, registry=registry)
result = await pipeline.train(
    data=df,
    schema=schema,
    model_spec=ModelSpec(
        model_class="sklearn.linear_model.LogisticRegression",
        hyperparameters={"max_iter": 500},
    ),
    eval_spec=EvalSpec(
        metrics=["accuracy", "auc"],
        min_threshold={"accuracy": 0.75},
    ),
    experiment_name="credit_scorer",
)

assert result.threshold_met is True
assert result.registered is True
assert result.metrics["accuracy"] >= 0.75
print(f"Trained: accuracy={result.metrics['accuracy']:.2f}")
```

`train()` keeps some rows aside, trains on the rest, and scores the model on the rows it has not seen. `min_threshold` is the quality gate.

### Look at the Registered Version

```python
version = result.model_version
assert version is not None
assert version.name == "credit_scorer"
assert version.version == 1
assert version.stage == "staging"
assert {m.name for m in version.metrics} == {"accuracy", "auc"}
print(f"Registered: {version.name} v{version.version} ({version.stage})")

# A model that misses the threshold is not registered
rejected = await pipeline.train(
    data=df,
    schema=schema,
    model_spec=ModelSpec(
        model_class="sklearn.dummy.DummyClassifier",
        hyperparameters={"strategy": "most_frequent"},
    ),
    eval_spec=EvalSpec(metrics=["accuracy"], min_threshold={"accuracy": 0.75}),
    experiment_name="credit_scorer",
)
assert rejected.registered is False
assert rejected.model_version is None
```

### Promote to Production

```python
# Use a real check here, not assert: Python can be told to skip asserts
if version is None or result.metrics["accuracy"] < 0.75:
    raise RuntimeError("This model did not pass the quality gate: do not promote it")

promoted = await registry.promote_model(
    name="credit_scorer",
    version=version.version,
    target_stage="production",
    reason="Accuracy is above the 0.75 threshold",
)
assert promoted.stage == "production"

# Always ask for the production stage by name.  Without it,
# get_model() returns the newest version, whatever its stage.
in_production = await registry.get_model("credit_scorer", stage="production")
assert in_production.version == 1
print("Model promoted to production")
```

Registering and promoting are two separate steps. The gap between them is where a person or a check reviews the model. The registry does not check who calls `promote_model()`, so your own process must decide that. The `reason` is saved with the change.

### Load the Production Model

```python
artifact = await registry.load_artifact("credit_scorer", in_production.version)
assert isinstance(artifact, bytes)
model = pickle.loads(artifact)
safe_applicant, risky_applicant = [9.0, 0.05], [1.5, 0.95]
assert model.predict([safe_applicant, risky_applicant]).tolist() == [0, 1]
```

### Register a Model You Trained Yourself

```python
manual = await registry.register_model(
    name="credit_scorer",
    artifact=pickle.dumps(model),
    metrics=[
        MetricSpec(name="accuracy", value=result.metrics["accuracy"]),
    ],
)
assert manual.version == 2
assert manual.stage == "staging"

# The newest version is now the one nobody has approved
newest = await registry.get_model("credit_scorer")
assert (newest.version, newest.stage) == (2, "staging")

await conn.close()
```

### The Complete Integration Pattern

```
TrainingPipeline.train()            train, score, register at staging
    -> ModelRegistry.promote_model()    move to production
        -> InferenceServer.predict()    answer with the production version
```

## Exercises

1. Create a ModelRegistry backed by an in-memory SQLite database. Register two versions of the same model with different accuracy metrics. Promote the one with higher accuracy to production.
2. Why does ModelRegistry require `bytes` instead of a model object? What advantages does this give for multi-framework support?
3. Extend the pattern to include evaluation: after registering, load the model bytes back with `pickle.loads()`, run predictions on a test set, and only promote if accuracy exceeds a threshold.

## Key Takeaways

- The ML lifecycle in Kailash is: Train -> Register -> Promote -> Serve
- `TrainingPipeline.train()` registers a model only if its scores pass the threshold
- ModelRegistry stores model artifacts as bytes -- use `pickle.dumps()` if you register a model yourself
- Ask for `stage="production"`; without it you get the newest version, approved or not
- MetricSpec attaches named metrics to registered versions for comparison
- Promotion is a separate step, so that someone can review the model first
- ModelRegistry is database-backed via ConnectionManager for production persistence

## Next Chapter

[Chapter 2: ML to Nexus Deployment](02_ml_to_nexus.md) -- Check a model's ONNX copy, serve it, and put it behind Nexus.
