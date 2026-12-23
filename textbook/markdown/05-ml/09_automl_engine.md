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

Create `pipeline`, `registry`, `df`, and `schema` as in Chapter 7, and `hp_search` as in Chapter 8.

```python
from kailash_ml.engines.automl_engine import AutoMLEngine, AutoMLConfig

engine = AutoMLEngine(pipeline, hp_search, registry=registry)
```

### Step 2: Configure for Classification

```python
config = AutoMLConfig(
    task_type="classification",
    metric_to_optimize="accuracy",
    direction="maximize",
    search_strategy="random",
    search_n_trials=2,
)
```

### Step 3: Run AutoML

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

### Step 4: Regression

```python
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
```

### Step 5: LLM Cost Tracking

```python
from kailash_ml.engines.automl_engine import LLMCostTracker, LLMBudgetExceededError

tracker = LLMCostTracker(max_budget_usd=0.10)
tracker.record("test-model", input_tokens=100, output_tokens=50)
assert tracker.total_spent > 0.0

try:
    tracker.record("test-model", input_tokens=100000, output_tokens=100000)
except LLMBudgetExceededError:
    pass  # Budget exceeded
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
- Financial fields (costs, budgets) reject NaN, Inf, and negative values.

## Next Chapter

Chapter 10 covers **EnsembleEngine** -- the engine that combines multiple models using blending, stacking, bagging, and boosting.
