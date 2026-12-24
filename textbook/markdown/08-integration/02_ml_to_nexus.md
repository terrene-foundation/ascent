# Chapter 2: ML to Nexus Deployment

## Overview

After training and registering a model, the next step is making it available to consumers, such as web applications. This chapter teaches the deployment pipeline: check the model's ONNX copy with **OnnxBridge**, answer requests with **InferenceServer**, and expose it through **Nexus** as an HTTP endpoint.

## Prerequisites

- [Chapter 1: ML to Registry Pipeline](01_ml_to_registry.md)
- Kailash Nexus installed (`pip install kailash-nexus`)
- Understanding of ONNX format (helpful)

## Concepts

### Concept 1: The Deployment Pipeline

The full path from a trained model to a production endpoint:

```
TrainingPipeline.train()          # Train, score and register the model
    -> OnnxBridge.validate()          # Check the ONNX copy gives the same answers
    -> ModelRegistry.promote_model()  # Mark the version as production
    -> InferenceServer.predict()      # Answer with the production version
    -> @app.handler("predict")        # Let Nexus receive the requests
    -> app.add_plugin(NexusAuthPlugin(...))  # Check who is asking
    -> app.start()                    # Go live
```

- **What**: A seven-step pipeline from training artifacts to a live HTTP endpoint
- **Why**: Each step adds a capability -- ONNX for portability, InferenceServer for caching, Nexus for receiving requests
- **How**: Chain the output of each step into the next
- **When**: Whenever a model needs to serve live traffic

### Concept 2: OnnxBridge

OnnxBridge converts trained sklearn and lightgbm models to ONNX (Open Neural Network Exchange). When you register an sklearn model with a signature, the registry makes this ONNX copy for you, and `InferenceServer.predict()` uses it. ONNX models are portable across runtimes and languages, and enable hardware-specific optimizations.

- **What**: A converter from ML framework models to ONNX format with validation
- **Why**: ONNX decouples training framework from inference runtime, enabling optimized serving
- **How**: `OnnxBridge().validate(model, onnx_path, sample_rows)` compares the ONNX file with the original model
- **When**: After training, before you promote the model. A conversion can finish without an error and still give wrong answers

### Concept 3: Serve the Approved Version

`InferenceServer(registry)` reads models from the registry. Without a version, `predict()` uses the newest registered model, even one that nobody has approved. Look up the version at the `production` stage and pass its number with every request.

### Concept 4: An HTTP Endpoint via Nexus

When you register a handler, Nexus makes it available at `POST /workflows/predict/execute`. Any program that can send an HTTP request can use it.

- **What**: One registration gives your function an HTTP endpoint
- **Why**: Other programs can use the model without loading it themselves
- **How**: `@app.handler("predict")` registers the function, and `app.start()` opens the port
- **When**: Whenever a program outside your own needs the model's answers

> **AI agents (MCP):** when you register a handler, the log also prints "MCP Tool: workflow_predict". In this version that is not true: no MCP server is running, so agents cannot reach the handler as a tool. [MCP Transport](../02-nexus/03_mcp_transport.md) shows how to offer a tool to agents.

### Key API

| Method / Class                                             | Returns                | Description                                  |
| ---------------------------------------------------------- | ---------------------- | -------------------------------------------- |
| `OnnxBridge().validate(model, onnx_path, sample_rows)`     | `OnnxValidationResult` | Check that the ONNX copy matches the model   |
| `InferenceServer(registry)`                                | `InferenceServer`      | Create a prediction server                   |
| `await server.predict(name, features, version=...)`        | `PredictionResult`     | Single prediction                            |
| `await server.predict_batch(name, records, version=...)`   | list of results        | Batch prediction                             |
| `await server.warm_cache([name])`                          | `None`                 | Load the newest version before first use     |
| `Nexus()`                                                  | `Nexus`                | Create the app that receives requests        |
| `@app.handler(name, description=...)`                      | decorator              | Register a handler as an HTTP endpoint       |

## Code Walkthrough

The full script is `textbook/python/08-integration/02_ml_to_nexus.py`. The script deletes its temporary folder at the end. In a notebook, `work_dir` below stays until you delete it.

> **Where await works:** In a notebook, you can run these lines as they are. In a `.py` file, `await` outside a function is a syntax error. Put the lines after the imports inside `async def main():` and call `asyncio.run(main())`.

```python
import asyncio
import pickle
import tempfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import (
    FeatureField,
    FeatureSchema,
    InferenceServer,
    ModelRegistry,
    OnnxBridge,
    TrainingPipeline,
)
from kailash_ml.engines.model_registry import LocalFileArtifactStore
from kailash_ml.engines.training_pipeline import EvalSpec, ModelSpec
from nexus import Nexus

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

### Train and Register

```python
conn = ConnectionManager(f"sqlite:///{work_dir / 'registry.db'}")
await conn.initialize()

registry = ModelRegistry(conn, LocalFileArtifactStore(work_dir / "artifacts"))
trained = await TrainingPipeline(feature_store=None, registry=registry).train(
    data=df,
    schema=schema,
    model_spec=ModelSpec(
        model_class="sklearn.linear_model.LogisticRegression",
        hyperparameters={"max_iter": 500},
    ),
    eval_spec=EvalSpec(metrics=["accuracy"], min_threshold={"accuracy": 0.75}),
    experiment_name="credit_scorer",
)
version = trained.model_version
if version is None:
    raise RuntimeError("The model missed the threshold, so it was not registered")
```

### Check the ONNX Copy

```python
# Use real checks here, not assert: Python can be told to skip asserts
if version.onnx_status != "success":
    raise RuntimeError("There is no ONNX copy to serve")
onnx_path = work_dir / "model.onnx"
onnx_path.write_bytes(
    await registry.load_artifact("credit_scorer", version.version, "model.onnx")
)
# Only unpickle files that you or your team registered
model = pickle.loads(
    await registry.load_artifact("credit_scorer", version.version)
)
check = OnnxBridge().validate(
    model, onnx_path, df.select("income", "debt_ratio").to_numpy()
)
if not check.valid or check.n_samples != df.height:
    raise RuntimeError("The ONNX copy failed the check: do not promote it")

await registry.promote_model(
    "credit_scorer",
    version.version,
    "production",
    reason="ONNX copy matches the trained model",
)
```

The registry saved two files: `model.pkl` (the Python object) and `model.onnx` (the copy that `predict()` uses). Promote the model only if the two agree.

### Create the InferenceServer

```python
server = InferenceServer(registry)
await server.warm_cache(["credit_scorer"])  # Load before the first request
production = await registry.get_model("credit_scorer", stage="production")
```

The server predicts inside your program. It does not open a network port.

### Register the Nexus Handler

```python
app = Nexus(enable_durability=False)


@app.handler("predict", description="Predict whether an applicant defaults")
async def predict(income: float, debt_ratio: float) -> dict:
    answer = await server.predict(
        "credit_scorer",
        {"income": income, "debt_ratio": debt_ratio},
        version=production.version,
    )
    return {
        "defaulted": answer.prediction,
        "model_version": answer.model_version,
    }
```

The `@app.handler` decorator registers the function with Nexus. After `app.start()`, this handler answers requests sent to `POST /workflows/predict/execute`.

> **No login by default:** Nexus starts without authentication, so anyone who can reach the port can call your model. Before you open the port, install `NexusAuthPlugin`, as in Step 4 of [Presets](../02-nexus/06_presets.md).

### Send Real Requests

```python
transport = httpx.ASGITransport(app=app.fastapi_app)
async with httpx.AsyncClient(
    transport=transport, base_url="http://test"
) as client:
    for inputs, expected in (
        ({"income": 9.0, "debt_ratio": 0.05}, 0),  # Safe applicant
        ({"income": 1.5, "debt_ratio": 0.95}, 1),  # Risky applicant
    ):
        response = await client.post(
            "/workflows/predict/execute", json={"inputs": inputs}
        )
        # No login was needed for this request
        assert response.status_code == 200
        output = response.json()["outputs"]["handler"]
        assert output == {"defaulted": expected, "model_version": 1}
        print(f"{inputs} -> {output}")

app.close()
await conn.close()
```

`ASGITransport` passes HTTP requests straight to the app, so you can test the endpoint without opening a port. In production, first install `NexusAuthPlugin`, and then call `app.start()`.

## Exercises

1. Create a Nexus app with two handlers: one for single predictions and one for batch predictions. Both should wrap an InferenceServer. What HTTP endpoints does this produce?
2. `InferenceServer` loads the pickle file as well as the ONNX copy. What does this mean for who may write to your artifact folder?
3. Describe the difference between `server.predict()` and `server.predict_batch()`. When would you use each in a Nexus handler?

## Key Takeaways

- The deployment pipeline is: Train -> Check ONNX copy -> Promote -> InferenceServer -> Nexus
- Promote a model only after its ONNX copy passes `validate()`
- Pass the production version to `predict()`; without it, the newest version is served
- Nexus has no login by default. Install `NexusAuthPlugin` before you go live
- InferenceServer handles model loading, caching, and prediction (single + batch)
- Nexus makes each handler an HTTP endpoint. In this version it does not offer handlers to AI agents as MCP tools

## Next Chapter

[Chapter 3: Agent with ML Tools](03_agent_with_tools.md) -- Give a Kaizen AI agent access to ML engines as tools.
