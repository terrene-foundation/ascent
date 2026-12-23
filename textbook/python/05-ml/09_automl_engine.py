# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / AutoMLEngine
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Automated model selection and hyperparameter
#            tuning.  AutoMLEngine quick-trains multiple model families,
#            ranks by metric, then runs HyperparameterSearch on the top
#            candidate.  Also shows which settings have no effect.
# LEVEL: Intermediate
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: AutoMLEngine, AutoMLConfig, AutoMLResult, CandidateResult,
#            LLMCostTracker, LLMBudgetExceededError — run()
#
# Run: uv run python textbook/python/05-ml/09_automl_engine.py
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import importlib.util
import math
import os
import tempfile

import polars as pl

from kailash.db.connection import ConnectionManager
from kailash_ml import FeatureField, FeatureSchema
from kailash_ml.engines.automl_engine import (
    AutoMLConfig,
    AutoMLEngine,
    AutoMLResult,
    CandidateResult,
    LLMBudgetExceededError,
    LLMCostTracker,
)
from kailash_ml.engines.feature_store import FeatureStore
from kailash_ml.engines.hyperparameter_search import HyperparameterSearch
from kailash_ml.engines.model_registry import LocalFileArtifactStore, ModelRegistry
from kailash_ml.engines.training_pipeline import EvalSpec, TrainingPipeline


def record_checked(
    tracker: LLMCostTracker, model: str, input_tokens: int, output_tokens: int
) -> None:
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


async def main() -> None:
    # ── 1. Set up infrastructure ────────────────────────────────────────

    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    with tempfile.TemporaryDirectory() as artifact_dir:
        artifact_store = LocalFileArtifactStore(artifact_dir)
        registry = ModelRegistry(conn, artifact_store)
        fs = FeatureStore(conn)
        await fs.initialize()

        pipeline = TrainingPipeline(feature_store=fs, registry=registry)
        hp_search = HyperparameterSearch(pipeline)

        engine = AutoMLEngine(pipeline, hp_search, registry=registry)
        assert isinstance(engine, AutoMLEngine)

        # ── 2. Create synthetic classification data ─────────────────────

        n_samples = 200
        df = pl.DataFrame(
            {
                "entity_id": [f"e{i}" for i in range(n_samples)],
                "feat_a": [float(i % 10) for i in range(n_samples)],
                "feat_b": [float(i * 0.5) for i in range(n_samples)],
                "feat_c": [float((i * 3) % 11) for i in range(n_samples)],
                "target": [i % 2 for i in range(n_samples)],
            }
        )

        schema = FeatureSchema(
            name="automl_demo",
            features=[
                FeatureField(name="feat_a", dtype="float64"),
                FeatureField(name="feat_b", dtype="float64"),
                FeatureField(name="feat_c", dtype="float64"),
            ],
            entity_id_column="entity_id",
        )

        # ── 3. AutoMLConfig — classification ─────────────────────────────
        # Use search_strategy "random" or "grid".  "bayesian" and
        # "successive_halving" need the optuna package, which kailash-ml
        # does not install for you (see section 9).

        config = AutoMLConfig(
            task_type="classification",
            metric_to_optimize="accuracy",
            direction="maximize",
            search_strategy="random",
            search_n_trials=2,  # Small for tutorial speed
            agent=False,  # No LLM; agent=True changes nothing (section 10)
        )

        assert config.task_type == "classification"
        assert config.agent is False
        assert config.auto_approve is False  # Default

        eval_spec = EvalSpec(metrics=["accuracy", "f1"])

        # ── 4. Run AutoML ────────────────────────────────────────────────

        result = await engine.run(
            data=df,
            schema=schema,
            config=config,
            eval_spec=eval_spec,
            experiment_name="automl_classification",
        )

        assert isinstance(result, AutoMLResult)
        assert isinstance(result.best_model, CandidateResult)
        assert "accuracy" in result.best_metrics
        assert len(result.all_candidates) >= 1
        assert result.total_time_seconds > 0

        # Candidates are ranked (rank 1 = best)
        assert result.best_model.rank == 1
        for i, candidate in enumerate(result.all_candidates):
            assert candidate.rank == i + 1

        # best_model.default_metrics is the score before the search, and
        # best_metrics is the best score found by the search.  The search does
        # not include the default settings, so it can end up worse.  Compare
        # the two before you choose.  Both come from the same test rows that
        # picked the winner, so check your choice on rows never used here.
        assert "accuracy" in result.best_model.default_metrics
        assert result.search_result.best_metrics == result.best_metrics

        # The run does not register one best model for you, even though
        # register_best is True.  It saves every model it trains, at the
        # staging stage: 3 candidates and 2 search trials.
        assert config.register_best is True
        assert result.model_version is None
        saved = {m["name"] for m in await registry.list_models()}
        assert len(saved) == 5
        assert "automl_classification_hp_search_trial_0" in saved

        # The baseline recommendation is a fixed rule based on the number of
        # rows and features.  It does not look at the scores.
        assert isinstance(result.baseline_recommendation, list)
        assert len(result.baseline_recommendation) >= 1

        # No agent is involved, so there is no agent recommendation
        assert result.agent_recommendation is None

        # ── 5. AutoMLConfig for regression ───────────────────────────────

        regression_df = pl.DataFrame(
            {
                "entity_id": [f"r{i}" for i in range(n_samples)],
                "sqft": [float(500 + i * 10) for i in range(n_samples)],
                "bedrooms": [float(1 + i % 5) for i in range(n_samples)],
                "price": [float(100000 + i * 5000) for i in range(n_samples)],
            }
        )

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

        reg_eval = EvalSpec(metrics=["r2", "rmse"])

        reg_result = await engine.run(
            data=regression_df,
            schema=reg_schema,
            config=reg_config,
            eval_spec=reg_eval,
            experiment_name="automl_regression",
        )

        assert isinstance(reg_result, AutoMLResult)
        assert len(reg_result.all_candidates) >= 1

        # ── 6. LLMCostTracker — a budget you apply yourself ──────────────
        # AutoMLEngine 0.9.0 makes no LLM call and does not use this class.
        # If your own code calls an LLM, record each call here.  record()
        # runs after the call, so the call that breaks the budget is already
        # paid for.  The prices are estimates: set
        # KAILASH_ML_LLM_COST_INPUT_PER_1K and
        # KAILASH_ML_LLM_COST_OUTPUT_PER_1K to match your provider.
        #
        # record() accepts any token count and any price, and a wrong one
        # makes the total wrong, so the budget may never stop you.
        # record_checked(), at the top of this file, checks them first.

        tracker = LLMCostTracker(max_budget_usd=0.10)
        assert tracker.total_spent == 0.0

        # Record a small call
        record_checked(tracker, "test-model", input_tokens=100, output_tokens=50)
        assert tracker.total_spent > 0.0
        assert len(tracker.calls) == 1

        # Budget exceeded raises LLMBudgetExceededError
        try:
            record_checked(
                tracker, "test-model", input_tokens=100000, output_tokens=100000
            )
            assert False, "Should raise LLMBudgetExceededError"
        except LLMBudgetExceededError:
            pass  # Expected

        # A wrong token count is refused before it reaches the total
        spent_before = tracker.total_spent
        try:
            record_checked(tracker, "test-model", input_tokens=-1, output_tokens=0)
            assert False, "Should refuse a negative token count"
        except ValueError:
            pass  # Expected
        assert tracker.total_spent == spent_before

        # ── 7. LLMCostTracker — budget validation ───────────────────────────────

        try:
            LLMCostTracker(max_budget_usd=-1.0)
            assert False, "Should reject negative budget"
        except ValueError:
            pass  # Expected

        try:
            LLMCostTracker(max_budget_usd=float("inf"))
            assert False, "Should reject infinite budget"
        except ValueError:
            pass  # Expected

        try:
            LLMCostTracker(max_budget_usd=float("nan"))
            assert False, "Should reject NaN budget"
        except ValueError:
            pass  # Expected

        # ── 8. AutoMLConfig — financial field validation ─────────────────

        try:
            AutoMLConfig(max_llm_cost_usd=float("nan"))
            assert False, "Should reject NaN cost"
        except ValueError:
            pass  # Expected

        try:
            AutoMLConfig(max_llm_cost_usd=float("inf"))
            assert False, "Should reject infinite cost"
        except ValueError:
            pass  # Expected

        try:
            AutoMLConfig(max_llm_cost_usd=-5.0)
            assert False, "Should reject negative cost"
        except ValueError:
            pass  # Expected

        try:
            AutoMLConfig(approval_timeout_seconds=0)
            assert False, "Should reject zero timeout"
        except ValueError:
            pass  # Expected

        # ── 9. Strategies that need optuna ───────────────────────────────
        # Without optuna, the engine trains every candidate first and only
        # then stops with ModuleNotFoundError.

        if importlib.util.find_spec("optuna") is None:
            for strategy in ("bayesian", "successive_halving"):
                try:
                    await engine.run(
                        data=df,
                        schema=schema,
                        config=AutoMLConfig(
                            search_strategy=strategy, search_n_trials=2
                        ),
                        eval_spec=eval_spec,
                        experiment_name=f"needs_optuna_{strategy}",
                    )
                    assert False, "Should raise ModuleNotFoundError without optuna"
                except ModuleNotFoundError as e:
                    assert "optuna" in str(e)

        # ── 10. Settings that do nothing in kailash-ml 0.9.0 ─────────────
        # agent, auto_approve, max_llm_cost_usd, approval_timeout_seconds and
        # candidate_families can be set, but the engine never reads them.  So
        # agent=True asks no LLM, and auto_approve=False does NOT pause for a
        # person.  Do not rely on them as a safety check.

        agent_result = await engine.run(
            data=df,
            schema=schema,
            config=AutoMLConfig(
                task_type="classification",
                search_n_trials=2,
                agent=True,
                auto_approve=False,
                max_llm_cost_usd=5.0,
                candidate_families=["LogisticRegression"],
            ),
            eval_spec=eval_spec,
            experiment_name="agent_flag",
        )
        # The same run as before: no agent answer, and all three families
        assert agent_result.agent_recommendation is None
        assert len(agent_result.all_candidates) == 3
        assert agent_result.best_metrics == result.best_metrics

        # ── 11. Serialization round-trips ────────────────────────────────

        # AutoMLConfig
        cfg_dict = config.to_dict()
        cfg_restored = AutoMLConfig.from_dict(cfg_dict)
        assert cfg_restored.task_type == config.task_type
        assert cfg_restored.agent == config.agent
        assert cfg_restored.search_n_trials == config.search_n_trials

        # CandidateResult
        cr_dict = result.best_model.to_dict()
        cr_restored = CandidateResult.from_dict(cr_dict)
        assert cr_restored.model_class == result.best_model.model_class
        assert cr_restored.rank == result.best_model.rank

        # AutoMLResult
        ar_dict = result.to_dict()
        ar_restored = AutoMLResult.from_dict(ar_dict)
        assert len(ar_restored.all_candidates) == len(result.all_candidates)
        assert ar_restored.total_time_seconds == result.total_time_seconds

        # ── 12. Edge case: invalid task type ─────────────────────────────

        try:
            bad_config = AutoMLConfig(task_type="unsupervised")
            await engine.run(
                data=df,
                schema=schema,
                config=bad_config,
                eval_spec=eval_spec,
                experiment_name="bad_task",
            )
            assert False, "Should raise ValueError for unknown task type"
        except ValueError:
            pass  # Expected

    # ── 13. Clean up ─────────────────────────────────────────────────────

    await conn.close()

    print("PASS: 05-ml/09_automl_engine")


asyncio.run(main())
