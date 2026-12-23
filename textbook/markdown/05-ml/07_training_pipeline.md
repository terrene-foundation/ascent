# Chapter 7: TrainingPipeline

## Overview

TrainingPipeline orchestrates the full model training workflow: validate data against a FeatureSchema, split into train/test sets, train a model specified by ModelSpec, evaluate with EvalSpec, and optionally register the result in ModelRegistry. It integrates with FeatureStore and ExperimentTracker, making it the central engine for supervised ML.

This chapter covers:

- Defining models with `ModelSpec` (class, hyperparameters, framework)
- Configuring evaluation with `EvalSpec` (metrics, split strategies, thresholds)
- Training with `pipeline.train()` and inspecting `TrainingResult`
- Split strategies: holdout, k-fold, stratified k-fold, walk-forward
- Minimum threshold gating (reject models that do not meet quality bars)
- Evaluating registered models on new data
- Retraining with fresh data
- Allowlisted model classes for security

## Prerequisites

| Requirement        | Details                               |
| ------------------ | ------------------------------------- |
| Python             | 3.11+                                 |
| kailash-ml         | `pip install kailash-ml`              |
| kailash (core SDK) | For `ConnectionManager`               |
| Prior chapters     | 5-6 (FeatureStore, ExperimentTracker) |
| Level              | Intermediate                          |

## Concepts

```mermaid
flowchart LR
    D[Raw data] --> V[Validate vs FeatureSchema]
    V --> S[Split: holdout / kfold / stratified_kfold / walk_forward]
    S --> T[Train ModelSpec]
    T --> E[Evaluate EvalSpec metrics]
    E --> G{Threshold met?}
    G -->|yes| R[Register in ModelRegistry]
    G -->|no| X[Skip registration]
    R --> RES[TrainingResult]
    X --> RES
```

### ModelSpec

`ModelSpec` declares what to train. It contains:

- `model_class` -- A fully qualified class name (e.g., `"sklearn.ensemble.RandomForestClassifier"`)
- `hyperparameters` -- A dict of constructor arguments
- `framework` -- The ML framework (e.g., `"sklearn"`)
- `instantiate()` -- Creates a live model instance from the class name

Model classes are restricted to known ML packages, such as sklearn, xgboost, lightgbm, catboost, and torch. A name like `os.system` raises `ValueError`.

### EvalSpec

`EvalSpec` declares how to evaluate. It contains:

- `metrics` -- List of metric names (`"accuracy"`, `"f1"`, `"r2"`, `"rmse"`)
- `split_strategy` -- How to split data: `"holdout"`, `"kfold"`, `"stratified_kfold"`, or `"walk_forward"`
- `test_size` -- Fraction for holdout/walk_forward
- `n_splits` -- Number of parts, for the two k-fold strategies
- `min_threshold` -- Optional dict of metric -> minimum value. If the model fails to meet any threshold, it is not registered.

### Split Strategies

| Strategy           | Behavior                                                    | Best For                                   |
| ------------------ | ----------------------------------------------------------- | ------------------------------------------ |
| `holdout`          | Random split into train and test                            | Most datasets                              |
| `kfold`            | Random split into `n_splits` parts; tests on the first part | Choosing the test share by number of parts |
| `stratified_kfold` | Like `kfold`, but every part keeps the same mix of classes  | Imbalanced classes                         |
| `walk_forward`     | No shuffle; tests on the last rows                          | Time-series data, sorted by time           |

> **One model per train() call:** The k-fold strategies here do not average a score over all the parts. `n_splits=5` trains one model on 80% of the rows and tests it on the other 20%.

### Threshold Gating

When `min_threshold` is set, the pipeline checks each metric against its threshold after training. If any metric falls below, `threshold_met` is `False` and the model is not registered in ModelRegistry. This keeps weak models out of the registry.

Use a minimum only with metrics where higher is better, such as accuracy. For an error metric such as RMSE, a minimum would reject the good models and accept the bad ones.

### The Target Column

You do not name the target column. The pipeline takes the first column that is not a feature, the entity ID, or the timestamp. Keep exactly one such column in your data.

## Key API Reference

| Class / Method                                                          | Purpose                                                                                                  |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `TrainingPipeline(feature_store, registry)`                             | Create pipeline with FS and registry                                                                     |
| `pipeline.train(data, schema, model_spec, eval_spec, experiment_name)`  | Async. Train, evaluate, optionally register                                                              |
| `pipeline.evaluate(model_name, version, data, schema, eval_spec)`       | Async. Evaluate a registered model on new data                                                           |
| `pipeline.retrain(model_name, schema, model_spec, eval_spec, data)`     | Async. Retrain with fresh data                                                                           |
| `ModelSpec(model_class, hyperparameters, framework)`                    | What to train                                                                                            |
| `EvalSpec(metrics, split_strategy, test_size, n_splits, min_threshold)` | How to evaluate                                                                                          |
| `TrainingResult`                                                        | Fields: `metrics`, `training_time_seconds`, `data_shape`, `threshold_met`, `registered`, `model_version` |

## Code Walkthrough

### Step 1: Set Up Infrastructure

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/07_training_pipeline.py` does.

```python
import tempfile

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml.engines.feature_store import FeatureStore
from kailash_ml.engines.model_registry import LocalFileArtifactStore, ModelRegistry
from kailash_ml.engines.training_pipeline import TrainingPipeline, ModelSpec, EvalSpec

conn = ConnectionManager("sqlite:///:memory:")
await conn.initialize()

artifact_store = LocalFileArtifactStore(tempfile.mkdtemp())  # A new, empty folder
registry = ModelRegistry(conn, artifact_store)
fs = FeatureStore(conn)
await fs.initialize()

pipeline = TrainingPipeline(feature_store=fs, registry=registry)
```

> **Keep the database and the model folder together:** This database is only in memory, so its version numbers start at 1 again each time you run the code. With a fixed folder, the new version 1 would overwrite the old model file. To keep your models, use a database file and a fixed folder, and never start a new database with an old folder.

### Step 2: Create the Data

```python
df = pl.DataFrame({
    "entity_id": [f"e{i}" for i in range(200)],
    "feature_a": [float(i % 10) for i in range(200)],
    "feature_b": [float(i * 0.5) for i in range(200)],
    "feature_c": [float(i % 7) for i in range(200)],
    "target": [i % 2 for i in range(200)],
})
```

### Step 3: Define Schema, ModelSpec, and EvalSpec

```python
from kailash_ml import FeatureField, FeatureSchema

schema = FeatureSchema(
    name="binary_classification",
    features=[
        FeatureField(name="feature_a", dtype="float64"),
        FeatureField(name="feature_b", dtype="float64"),
        FeatureField(name="feature_c", dtype="float64"),
    ],
    entity_id_column="entity_id",
)

model_spec = ModelSpec(
    model_class="sklearn.ensemble.RandomForestClassifier",
    hyperparameters={"n_estimators": 20, "random_state": 42},
    framework="sklearn",
)

eval_spec = EvalSpec(
    metrics=["accuracy", "f1"],
    split_strategy="holdout",
    test_size=0.2,
)
```

### Step 4: Train

```python
result = await pipeline.train(
    data=df,
    schema=schema,
    model_spec=model_spec,
    eval_spec=eval_spec,
    experiment_name="tutorial_experiment",
)

assert result.threshold_met is True
assert result.registered is True
assert "accuracy" in result.metrics
assert result.model_version.stage == "staging"
```

### Step 5: Threshold Gating

```python
strict_eval = EvalSpec(
    metrics=["accuracy"],
    split_strategy="holdout",
    test_size=0.2,
    min_threshold={"accuracy": 0.99},  # Very high
)

strict_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=strict_eval,
    experiment_name="strict_experiment",
)

# The model scores below 0.99, so it is not registered
assert strict_result.threshold_met is False
assert strict_result.registered is False
assert strict_result.model_version is None
```

### Step 6: K-Fold and Walk-Forward Splits

```python
# K-fold: trains one model and tests on the first of the 5 parts
kfold_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=EvalSpec(metrics=["accuracy"], split_strategy="kfold", n_splits=5),
    experiment_name="kfold_experiment",
)

# Walk-forward (time-series)
wf_result = await pipeline.train(
    data=df, schema=schema,
    model_spec=model_spec,
    eval_spec=EvalSpec(metrics=["accuracy"], split_strategy="walk_forward", test_size=0.2),
    experiment_name="walk_forward_experiment",
)
```

### Step 7: Evaluate on New Data

```python
new_data = pl.DataFrame({
    "entity_id": [f"n{i}" for i in range(50)],
    "feature_a": [float(i % 10) for i in range(50)],
    "feature_b": [float(i * 0.3) for i in range(50)],
    "feature_c": [float(i % 5) for i in range(50)],
    "target": [i % 2 for i in range(50)],
})

eval_metrics = await pipeline.evaluate(
    model_name="tutorial_experiment",
    version=result.model_version.version,
    data=new_data,
    schema=schema,
    eval_spec=EvalSpec(metrics=["accuracy"]),
)
assert "accuracy" in eval_metrics
```

> **Only load models you trust:** `evaluate()` loads the saved model with pickle, which can run code stored in the file.

### Step 8: Retrain

```python
retrain_result = await pipeline.retrain(
    model_name="tutorial_experiment",
    schema=schema,
    model_spec=model_spec,
    eval_spec=eval_spec,
    data=new_data,
)

await conn.close()
```

## Common Mistakes

| Mistake                                         | What Happens          | Fix                                        |
| ----------------------------------------------- | --------------------- | ------------------------------------------ |
| Missing columns in data                         | `ValueError`          | Ensure all schema features + target exist  |
| Non-allowlisted model class (e.g., `os.system`) | `ValueError`          | Use sklearn, xgboost, or lightgbm classes  |
| Invalid split strategy                          | `ValueError`          | Use one of the four strategies above       |
| Leaving extra columns in the data               | Wrong target column   | Keep only schema columns and one target    |
| Setting threshold too high                      | Model never registers | Set realistic thresholds based on baseline |

## Exercises

1. **Split strategy comparison**: Train the same model with holdout, kfold, and walk_forward. How do the metrics differ? Which gives the most optimistic result?

2. **Threshold tuning**: Start with `min_threshold={"accuracy": 0.5}` and increase until the model fails to register. What is the boundary?

3. **Retrain workflow**: Train a model, evaluate on new data, then retrain with the new data. Does the retrained model improve?

## Key Takeaways

- TrainingPipeline integrates FeatureStore, ModelRegistry, and ExperimentTracker into a single training workflow.
- ModelSpec declares what to train; EvalSpec declares how to evaluate.
- Four split strategies cover different data scenarios. Each call trains one model.
- Threshold gating keeps weak models out of the registry. Use it with metrics where higher is better.
- Model classes are restricted to safe allowlists for security.
- `evaluate()` and `retrain()` support the full model lifecycle.

## Next Chapter

Chapter 8 covers **HyperparameterSearch** -- the engine that optimizes hyperparameters using grid, random, and Bayesian search strategies.
