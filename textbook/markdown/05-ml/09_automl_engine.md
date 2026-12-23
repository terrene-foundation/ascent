# Chapter 9: AutoMLEngine

## Overview

AutoMLEngine automates the full model selection process. It quick-trains multiple model families, ranks them by a target metric, and runs a hyperparameter search on the top candidate. It works without an LLM. The config also has settings for AI agents, but in kailash-ml 0.9.0 they have no effect.

This chapter covers:

- Configuring AutoML with `AutoMLConfig` (task type, metric, strategy)
- Which search strategies work, and what they need
- Running AutoML for classification and regression
- Understanding `AutoMLResult` and `CandidateResult`
- Which settings have no effect in this version, including the agent settings
- LLM cost tracking with `LLMCostTracker` and `LLMBudgetExceededError`
- Financial field validation (NaN/Inf/negative rejection)
- What the baseline recommendation is based on

## Prerequisites

| Requirement    | Details                                      |
| -------------- | -------------------------------------------- |
| Python         | 3.11+                                        |
| kailash-ml     | `pip install kailash-ml`                     |
| Prior chapters | 7-8 (TrainingPipeline, HyperparameterSearch) |
| Level          | Intermediate                                 |

## Concepts

### How AutoML Works

AutoMLEngine works in two phases:

1. **Quick-train** -- Train three model families with fixed settings and rank them. For classification these are RandomForest, GradientBoosting, and LogisticRegression. For regression, Ridge takes the place of LogisticRegression.
2. **Search** -- Run HyperparameterSearch on the top-ranked candidate to look for better hyperparameters.

Every model trained on the way is saved in the registry at the staging stage. The engine does not register one best model for you: `register_best` has no effect in kailash-ml 0.9.0, and `AutoMLResult.model_version` is `None`.

### Reading the Scores

`best_model.default_metrics` is the score before the search. `best_metrics` is the best score found by the search. The search does not include the default settings, so it can end up worse. Compare the two before you choose.

All of these scores come from the same test rows, and the winner was picked because it did well on them. Set some rows aside first, and check your choice on them.

### Search Strategies

| `search_strategy`    | Behavior                                                                   |
| -------------------- | -------------------------------------------------------------------------- |
| `random`             | Random values from a built-in search space (the default)                   |
| `grid`               | Every combination, ignoring `search_n_trials`. This can be very slow       |
| `bayesian`           | Needs optuna. Without it, the run stops with `ModuleNotFoundError`         |
| `successive_halving` | Needs optuna. Without it, the run stops with `ModuleNotFoundError`         |

kailash-ml does not install optuna for you. The error comes only after all the candidates have been trained, so check first.

### Settings That Have No Effect

You can set these fields, but the engine in kailash-ml 0.9.0 never reads them: `agent`, `auto_approve`, `max_llm_cost_usd`, `approval_timeout_seconds`, and `candidate_families`.

> **Not a safety check:** `agent=True` asks no LLM, and `auto_approve=False` does not pause the run for a person. If you need a person to approve a model, do it yourself before you promote the model in the registry.

### LLM Cost Tracking

`LLMCostTracker` is a small budget counter for your own code. The engine does not use it. After each LLM call you make, call `record()` with the number of tokens. When the total goes over the budget, it raises `LLMBudgetExceededError`. The call that broke the budget is already paid for, so leave some room.

The prices are estimates. Set the environment variables `KAILASH_ML_LLM_COST_INPUT_PER_1K` and `KAILASH_ML_LLM_COST_OUTPUT_PER_1K` to match your provider.

> **Check the numbers first:** `LLMCostTracker` checks only the budget you give it. `record()` accepts any token count and any price, and a wrong one makes the total wrong, so the budget may never stop you. Before you record a call, check that token counts are whole numbers, 0 or more, and that prices are finite numbers, 0 or more. Step 6 shows how.

### Baseline Recommendation

`AutoMLResult.baseline_recommendation` lists the three model families in a suggested order. It is a fixed rule based on the number of rows and features. It does not look at any score, so it can disagree with the ranking.

## Key API Reference

| Class / Method                                                 | Purpose                                                                                                                                                               |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AutoMLEngine(pipeline, hp_search, registry)`                  | Create with pipeline and search                                                                                                                                       |
| `engine.run(data, schema, config, eval_spec, experiment_name)` | Async. Run the full AutoML process                                                                                                                                    |
| `AutoMLConfig`                                                 | Fields: `task_type`, `metric_to_optimize`, `direction`, `search_strategy`, `search_n_trials`, `agent`, `auto_approve`, `max_llm_cost_usd`, `approval_timeout_seconds` |
| `AutoMLResult`                                                 | Fields: `best_model`, `best_metrics`, `all_candidates`, `total_time_seconds`, `baseline_recommendation`, `agent_recommendation`                                       |
| `CandidateResult`                                              | Fields: `model_class`, `framework`, `default_metrics`, `rank`                                                                                                         |
| `LLMCostTracker(max_budget_usd)`                               | Count LLM costs in your own code                                                                                                                                      |
| `LLMBudgetExceededError`                                       | Raised when budget exceeded                                                                                                                                           |

## Code Walkthrough

### Step 1: Set Up and Create Engine

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/09_automl_engine.py` does.

```python
import tempfile

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import FeatureField, FeatureSchema
from kailash_ml.engines.automl_engine import AutoMLEngine, AutoMLConfig
from kailash_ml.engines.feature_store import FeatureStore
from kailash_ml.engines.hyperparameter_search import HyperparameterSearch
from kailash_ml.engines.model_registry import LocalFileArtifactStore, ModelRegistry
from kailash_ml.engines.training_pipeline import EvalSpec, TrainingPipeline

conn = ConnectionManager("sqlite:///:memory:")
await conn.initialize()

registry = ModelRegistry(conn, LocalFileArtifactStore(tempfile.mkdtemp()))
fs = FeatureStore(conn)
await fs.initialize()
pipeline = TrainingPipeline(feature_store=fs, registry=registry)
hp_search = HyperparameterSearch(pipeline)

engine = AutoMLEngine(pipeline, hp_search, registry=registry)
```

### Step 2: Create the Data

```python
df = pl.DataFrame({
    "entity_id": [f"e{i}" for i in range(200)],
    "feat_a": [float(i % 10) for i in range(200)],
    "feat_b": [float(i * 0.5) for i in range(200)],
    "feat_c": [float((i * 3) % 11) for i in range(200)],
    "target": [i % 2 for i in range(200)],
})

schema = FeatureSchema(
    name="automl_demo",
    features=[
        FeatureField(name="feat_a", dtype="float64"),
        FeatureField(name="feat_b", dtype="float64"),
        FeatureField(name="feat_c", dtype="float64"),
    ],
    entity_id_column="entity_id",
)
```

### Step 3: Configure for Classification

```python
config = AutoMLConfig(
    task_type="classification",
    metric_to_optimize="accuracy",
    direction="maximize",
    search_strategy="random",
    search_n_trials=2,
)

eval_spec = EvalSpec(metrics=["accuracy", "f1"])
```

### Step 4: Run AutoML

```python
result = await engine.run(
    data=df,
    schema=schema,
    config=config,
    eval_spec=eval_spec,
    experiment_name="automl_classification",
)

assert result.best_model.rank == 1
assert "accuracy" in result.best_metrics
assert len(result.all_candidates) >= 1
assert result.model_version is None  # Nothing is registered as "the best"

# Did the search beat the default settings?
print(result.best_model.default_metrics, result.best_metrics)
```

### Step 5: Regression

```python
regression_df = pl.DataFrame({
    "entity_id": [f"r{i}" for i in range(200)],
    "sqft": [float(500 + i * 10) for i in range(200)],
    "bedrooms": [float(1 + i % 5) for i in range(200)],
    "price": [float(100000 + i * 5000) for i in range(200)],
})

reg_schema = FeatureSchema(
    name="automl_regression",
    features=[
        FeatureField(name="sqft", dtype="float64"),
        FeatureField(name="bedrooms", dtype="float64"),
    ],
    entity_id_column="entity_id",
)

reg_config = AutoMLConfig(
    task_type="regression",
    metric_to_optimize="r2",
    direction="maximize",
    search_strategy="random",
    search_n_trials=2,
)

reg_result = await engine.run(
    data=regression_df,
    schema=reg_schema,
    config=reg_config,
    eval_spec=EvalSpec(metrics=["r2", "rmse"]),
    experiment_name="automl_regression",
)

await conn.close()
```

### Step 6: LLM Cost Tracking

```python
import math
import os

from kailash_ml.engines.automl_engine import LLMCostTracker, LLMBudgetExceededError


def record_checked(tracker, model, input_tokens, output_tokens):
    # record() does not check these numbers, so check them first
    for tokens in (input_tokens, output_tokens):
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError("Token counts must be whole numbers, 0 or more")
    for name in (
        "KAILASH_ML_LLM_COST_INPUT_PER_1K",
        "KAILASH_ML_LLM_COST_OUTPUT_PER_1K",
    ):
        price = float(os.environ.get(name, "0"))
        if not math.isfinite(price) or price < 0:
            raise ValueError(f"{name} must be a finite number, 0 or more")
    tracker.record(model, input_tokens=input_tokens, output_tokens=output_tokens)


tracker = LLMCostTracker(max_budget_usd=0.10)
record_checked(tracker, "test-model", input_tokens=100, output_tokens=50)
assert tracker.total_spent > 0.0

try:
    record_checked(tracker, "test-model", input_tokens=100000, output_tokens=100000)
except LLMBudgetExceededError:
    pass  # Budget exceeded
else:
    raise AssertionError("Should go over the budget")
```

## Common Mistakes

| Mistake                                                     | What Happens                              | Fix                                           |
| ----------------------------------------------------------- | ----------------------------------------- | --------------------------------------------- |
| Expecting `agent=True` to ask an LLM                        | Nothing changes (no error)                | Call an LLM in your own code                  |
| Using `auto_approve=False` as a safety check                | The run does not pause                    | Review the model before you promote it        |
| Using `bayesian` without optuna                             | `ModuleNotFoundError`                     | Install optuna, or use `random`               |
| NaN/Inf/negative `max_llm_cost_usd`                         | `ValueError`                              | Use a positive finite number                  |
| Zero `approval_timeout_seconds`                             | `ValueError`                              | Use a positive integer                        |
| Invalid task type (e.g., "unsupervised")                    | `ValueError`                              | Use `classification` or `regression`          |

## Exercises

1. **Classification vs regression**: Run AutoML on a classification dataset and a regression dataset. Compare the model families that are ranked highest for each task type.

2. **Cost budgeting**: Create an `LLMCostTracker` with a $0.01 budget. Record calls until the budget is exceeded. How many typical calls can you make?

3. **Rule vs scores**: Compare `baseline_recommendation` with the ranking in `all_candidates`. Do they agree? Which one would you trust, and why?

## Key Takeaways

- AutoMLEngine automates model family selection and hyperparameter optimization.
- It quick-trains three model families, then searches settings for the best one.
- Use the `random` or `grid` strategy. The other two need optuna.
- The search can end up worse than the default settings, so compare the two scores.
- The agent, approval, and cost settings have no effect in this version. Do not use them as safety checks.
- LLMCostTracker counts costs that you record. It cannot stop a call that is already made.
- `max_llm_cost_usd` and the tracker's `max_budget_usd` reject NaN, Inf, and negative values. `record()` does not check token counts or prices, so check them yourself.

## Next Chapter

Chapter 10 covers **EnsembleEngine** -- the engine that combines multiple models using blending, stacking, bagging, and boosting.
