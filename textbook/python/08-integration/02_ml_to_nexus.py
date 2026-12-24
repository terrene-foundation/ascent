# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Integration / ML to Nexus Deployment
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train a model → check its ONNX copy → serve via InferenceServer
#            → expose it through Nexus
# LEVEL: Advanced
# PARITY: Python-only (full stack integration)
# VALIDATES: TrainingPipeline → ModelRegistry → OnnxBridge.validate()
#            → InferenceServer.predict() → Nexus handler
#
# Run: uv run python textbook/python/08-integration/02_ml_to_nexus.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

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

# ── 1. The deployment pipeline ──────────────────────────────────────
# Full path from training to a web request:
#
#   TrainingPipeline.train()          train, score and register the model
#   OnnxBridge.validate()             check the ONNX copy gives the same answers
#   ModelRegistry.promote_model()     mark the version as production
#   InferenceServer.predict()         answer with the production version
#   @app.handler("predict")           let Nexus receive the requests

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

schema = FeatureSchema(
    name="credit_features",
    features=[
        FeatureField(name="income", dtype="float64"),
        FeatureField(name="debt_ratio", dtype="float64"),
    ],
    entity_id_column="applicant_id",
)


async def main(work_dir: Path) -> None:
    conn = ConnectionManager(f"sqlite:///{work_dir / 'registry.db'}")
    app = Nexus(enable_durability=False)
    await conn.initialize()

    try:
        # ── 2. Train and register ───────────────────────────────────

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
            raise RuntimeError(
                "The model missed the threshold, so it was not registered"
            )

        # ── 3. Check the ONNX copy ──────────────────────────────────
        # The registry saved two files: model.pkl (the Python object) and
        # model.onnx (the copy that predict() uses).  A conversion can finish
        # without an error and still give wrong answers, so compare the two
        # before you promote.  Use real checks here, not assert: Python can be
        # told to skip asserts.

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

        # ── 4. Create the InferenceServer ───────────────────────────
        # The server predicts inside this program.  It does not open a
        # network port: receiving requests is the job of Nexus.
        #
        # Without a version, the server uses the newest registered model,
        # even one that nobody has approved.  So look up the production
        # version and pass its number with every request.

        server = InferenceServer(registry)
        await server.warm_cache(["credit_scorer"])  # Load before the first request
        production = await registry.get_model("credit_scorer", stage="production")

        # ── 5. Register the Nexus handler ───────────────────────────
        # Nexus reads the inputs from the function signature and makes
        # "predict" available as an HTTP endpoint.  The log also prints an
        # "MCP Tool" line, but in this version no MCP server is running, so
        # AI agents cannot call the handler as a tool.
        #
        # SECURITY: Nexus starts without a login, so anyone who can reach
        # the port can call this model.  Before you open the port, install
        # NexusAuthPlugin (see 02-nexus/06_presets.py, section 8).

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

        assert app._mcp_server is None  # No MCP server

        # ── 6. Send real requests ───────────────────────────────────
        # ASGITransport passes HTTP requests straight to the app, so we can
        # test the endpoint without opening a port.  In production, first
        # install NexusAuthPlugin.  Then call app.start() and send requests to
        #   POST http://<host>:8000/workflows/predict/execute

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

    finally:
        # ── 7. Shut down ────────────────────────────────────────────
        app.close()
        await conn.close()


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(main(Path(tmp)))

print("PASS: 08-integration/02_ml_to_nexus")
