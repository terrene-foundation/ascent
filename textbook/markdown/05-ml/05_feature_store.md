# Chapter 5: FeatureStore

## Overview

FeatureStore bridges the gap between feature engineering and model training by providing one central place for computed features. You register a `FeatureSchema`, check raw data against it, store the rows in a database, and read them back by entity ID, by time window, or as they were at a chosen moment. That last kind of read, called a point-in-time read, keeps future information out of your training data.

This chapter covers:

- Setting up FeatureStore with a `ConnectionManager`
- Registering feature schemas with `register_features()`
- Checking features against the schema with `compute()`
- Storing features with `store()`
- Retrieving features by entity ID with `get_features()`
- Building training sets with time windows via `get_training_set()`
- Point-in-time reads with `get_features(as_of=...)`
- Lazy retrieval with `get_features_lazy()`
- Schema conflict handling and nullable validation

## Prerequisites

| Requirement        | Details                                    |
| ------------------ | ------------------------------------------ |
| Python             | 3.11+                                      |
| kailash-ml         | `pip install kailash-ml`                   |
| kailash (core SDK) | For `ConnectionManager`                    |
| polars             | Installed with kailash-ml                  |
| Prior chapters     | 1-4 (DataExplorer through FeatureEngineer) |
| Level              | Intermediate                               |

## Concepts

### Why a Feature Store?

Without a feature store, features are computed ad-hoc in notebooks, leading to:

- **Training/serving skew** -- Different code computes features for training vs inference.
- **Feature duplication** -- Multiple teams recompute the same features independently.
- **Point-in-time leakage** -- Training data accidentally includes future feature values.

FeatureStore helps with these by keeping feature definitions (schemas) in one place, storing values with timestamps, and offering reads that respect time. It cannot do this alone: you must record when each value was true, and ask for the right moment.

### Architecture

FeatureStore uses `ConnectionManager` from the Kailash core SDK for database access. It creates internal metadata tables on `initialize()` and one backing table per registered schema. Features are stored with `entity_id`, `created_at` timestamps, and the declared feature columns.

`store()` always adds rows. It never replaces or removes any, so storing the same data twice gives you every row twice.

> **One database per customer:** The store has no tenant or customer setting. Anyone who can use the connection can read every row. If different customers' data must stay apart, give each one a separate database.

### Point-in-Time Retrieval

A model for mid-January must not learn from February's values. To make this possible, declare a `timestamp_column` in the schema that says when each value was true. Then `get_features(..., as_of=moment)` returns each entity's newest row at or before that moment.

`get_training_set(schema, start, end)` returns every row whose time falls within the window. It can return several rows for one entity.

Without a `timestamp_column`, both use `created_at`, the moment you called `store()`. If you load old data today, all of it looks like today's data, and a time window cannot protect you from future values.

> **Store times as text with a "T":** The store compares times as text. `as_of` is written like `2026-01-15T09:00:00`, but with SQLite a datetime column is saved with a space instead of the `T`. Values from later on the same day then leak in, with no error. Convert the column first, as Step 6 shows, and use one time zone for everything.

### Lazy Retrieval

`get_features_lazy()` returns a polars `LazyFrame` instead of a `DataFrame`, so you can add more polars steps before you call `collect()`. It does not save memory: the store reads all the rows first and then wraps them.

## Key API Reference

| Class / Method                                            | Purpose                                                 |
| --------------------------------------------------------- | ------------------------------------------------------- |
| `FeatureStore(conn, table_prefix="kml_feat_")`            | Create store with a database connection                 |
| `fs.initialize()`                                         | Async. Create metadata tables (idempotent)              |
| `fs.register_features(schema)`                            | Async. Register a schema and create its backing table   |
| `fs.compute(data, schema)`                                | Validate data against schema, project to schema columns |
| `fs.store(data, schema)`                                  | Async. Add rows to the database                         |
| `fs.get_features(entity_ids, feature_names, schema)`      | Async. Newest row per entity; add `as_of` for the past  |
| `fs.get_training_set(schema, start, end)`                 | Async. Retrieve by time window                          |
| `fs.get_features_lazy(entity_ids, feature_names, schema)` | Async. Returns a polars LazyFrame                       |
| `fs.list_schemas()`                                       | Async. List all registered schemas                      |

## Code Walkthrough

### Step 1: Set Up Infrastructure

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines inside `async def main():` and call `asyncio.run(main())`, as the full script `textbook/python/05-ml/05_feature_store.py` does.

```python
from kailash.db.connection import ConnectionManager
from kailash_ml import FeatureField, FeatureSchema
from kailash_ml.engines.feature_store import FeatureStore

conn = ConnectionManager("sqlite:///:memory:")
await conn.initialize()

fs = FeatureStore(conn, table_prefix="kml_feat_")
await fs.initialize()
```

### Step 2: Define and Register a Schema

```python
schema = FeatureSchema(
    name="user_churn",
    features=[
        FeatureField(name="age", dtype="float64"),
        FeatureField(name="tenure_months", dtype="float64"),
        FeatureField(name="monthly_charges", dtype="float64"),
    ],
    entity_id_column="user_id",
)

await fs.register_features(schema)

# Re-registering the same schema is safe (idempotent)
await fs.register_features(schema)
```

### Step 3: Compute and Store Features

```python
import polars as pl

raw_data = pl.DataFrame({
    "user_id": [f"u{i}" for i in range(20)],
    "age": [25.0 + i for i in range(20)],
    "tenure_months": [1.0 + i * 2 for i in range(20)],
    "monthly_charges": [50.0 + i * 5.0 for i in range(20)],
})

computed = fs.compute(raw_data, schema)  # Validates and projects
stored_count = await fs.store(computed, schema)
assert stored_count == 20
```

### Step 4: Retrieve by Entity IDs

```python
features = await fs.get_features(
    entity_ids=["u0", "u1", "u2"],
    feature_names=["age", "tenure_months"],
    schema=schema,
)
assert features.height == 3

# Non-existent entities return empty DataFrame
missing = await fs.get_features(
    entity_ids=["nonexistent"],
    feature_names=["age"],
    schema=schema,
)
assert missing.height == 0
```

### Step 5: Build a Training Set by Time Window

```python
from datetime import datetime, timedelta, timezone

now = datetime.now(timezone.utc)
training_set = await fs.get_training_set(
    schema,
    start=now - timedelta(hours=1),
    end=now + timedelta(hours=1),
)
assert training_set.height == 20
```

### Step 6: Read Values as of a Past Moment

```python
charges_schema = FeatureSchema(
    name="charges_history",
    features=[FeatureField(name="monthly_charges", dtype="float64")],
    entity_id_column="user_id",
    timestamp_column="event_time",  # When each value was true
)
await fs.register_features(charges_schema)

history = pl.DataFrame({
    "user_id": ["u0", "u0", "u0"],
    "event_time": [datetime(2026, 1, 1), datetime(2026, 1, 15, 18), datetime(2026, 2, 1)],
    "monthly_charges": [50.0, 65.0, 80.0],
}).with_columns(
    # Text with a "T", so that times compare correctly
    pl.col("event_time").dt.strftime("%Y-%m-%dT%H:%M:%S")
)
await fs.store(fs.compute(history, charges_schema), charges_schema)

# At 9 am on 15 January, the 6 pm value is not known yet
morning = await fs.get_features(
    ["u0"], ["monthly_charges"],
    schema=charges_schema, as_of=datetime(2026, 1, 15, 9),
)
assert morning["monthly_charges"].to_list() == [50.0]
```

### Step 7: Storing Twice Repeats the Rows

```python
await fs.store(computed, schema)  # The same 20 rows again

with_repeats = await fs.get_training_set(
    schema,
    start=now - timedelta(hours=1),
    end=now + timedelta(hours=1),
)
assert with_repeats.height == 40

# Remove the repeats before you train
deduplicated = with_repeats.unique(
    subset=["user_id", "age", "tenure_months", "monthly_charges"]
)
assert deduplicated.height == 20
```

### Step 8: Lazy Retrieval

```python
lazy_features = await fs.get_features_lazy(
    entity_ids=["u0", "u5"],
    feature_names=["age", "monthly_charges"],
    schema=schema,
)
assert isinstance(lazy_features, pl.LazyFrame)

collected = lazy_features.collect()
assert collected.height == 2
```

### Step 9: Validation Edge Cases

```python
# Missing columns raises ValueError
try:
    fs.compute(pl.DataFrame({"user_id": ["u0"], "age": [30.0]}), schema)
except ValueError as e:
    assert "missing" in str(e).lower()
else:
    raise AssertionError("Should reject missing columns")

# Nulls in non-nullable column raises ValueError
strict_schema = FeatureSchema(
    name="strict_features",
    features=[FeatureField(name="value", dtype="float64", nullable=False)],
    entity_id_column="entity_id",
)
try:
    fs.compute(pl.DataFrame({"entity_id": ["a"], "value": [None]}), strict_schema)
except ValueError as e:
    assert "null" in str(e).lower()
else:
    raise AssertionError("Should reject nulls")
```

## Common Mistakes

| Mistake                                                                   | What Happens                   | Fix                                              |
| ------------------------------------------------------------------------- | ------------------------------ | ------------------------------------------------ |
| Storing the same data twice                                               | Repeated rows, no error        | Store once, or use `unique()` before training    |
| Relying on `created_at` as the time a value was true                      | Future values can leak in      | Declare a `timestamp_column` and use `as_of`     |
| Raising `version` but keeping the schema name                             | `ValueError` (schema conflict) | Give the changed schema a new name               |
| Re-registering with a different schema under the same name                | `ValueError` (schema conflict) | Use a unique name or keep the schema identical   |
| Using an invalid table prefix (starts with digit, contains special chars) | `ValueError`                   | Use alphanumeric + underscore prefixes           |
| Calling `compute()` with missing feature columns                          | `ValueError`                   | Ensure all schema fields are present in the data |
| Trusting `compute()` to check dtypes                                      | Wrong types pass, no error     | Check or cast the columns yourself               |
| Not closing `ConnectionManager`                                           | Resource leak                  | Call `await conn.close()` when done              |

## Exercises

1. **Time-window training**: Store features at two different times, using a schema with a `timestamp_column`. Use `get_training_set()` with a narrow window to retrieve only the first batch.

2. **Schema evolution**: Try registering a schema with the same name but different features. What error do you get? How would you handle schema evolution in practice?

3. **Lazy steps**: Use `get_features_lazy()`, then add a filter and a new column before you call `collect()`. Which part of the work happens before `collect()`, and which part after?

## Key Takeaways

- FeatureStore keeps feature definitions and values in one place, so training and serving can use the same ones.
- `compute()` validates data against the schema before storage, catching missing columns and null violations early. It does not check dtypes.
- `store()` always adds rows. Storing twice repeats them.
- `get_features()` retrieves by entity ID; `get_training_set()` retrieves by time window.
- For a point-in-time read, record when each value was true and pass `as_of`.
- The store does not separate customers. Use one database per customer.
- `get_features_lazy()` returns a `LazyFrame` for further polars steps; it does not save memory.
- Schema registration is idempotent, but conflicting schemas under the same name are rejected.
- Always pair `ConnectionManager` with `initialize()` and `close()`.

## Next Chapter

Chapter 6 covers **ExperimentTracker** -- the engine that tracks experiment runs, parameters, step-based metrics, tags, and provides run comparison.
