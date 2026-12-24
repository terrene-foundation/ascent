# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT05 — Exercise 6: ML Agent Pipeline
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Ask the six kailash-ml agents for advice, one for each stage of an
#   ML project: data analysis, features, model choice, reading results, drift
#   and retraining. The agents give advice in text; they do not train models.
#
# TASKS:
#   1. DataScientistAgent: first analysis of the data
#   2. FeatureEngineerAgent: suggest features
#   3. ModelSelectorAgent: recommend a model
#   4. ExperimentInterpreterAgent: explain results
#   5. DriftAnalystAgent, then RetrainingDecisionAgent on its answer
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import polars as pl
from dotenv import load_dotenv

import kaizen.core
from kaizen import InputField, OutputField, Signature
from kaizen.core.base_agent import BaseAgent, BaseAgentConfig


# The six agents of this kailash-ml version expect an older BaseAgent than the
# installed one. This class connects the two. You do not need to study it.
class _AgentForKailashML(BaseAgent):
    sig = None

    def __init__(self, model: str):
        config = BaseAgentConfig(
            llm_provider="openai",
            model=model,
            response_format={"type": "json_object"},  # Ask for an answer in JSON
        )
        super().__init__(config=config, signature=self.sig())

    async def run_async(self, **inputs):
        answer = await asyncio.to_thread(self.run, **inputs)
        if "error" in answer:
            raise RuntimeError(f"The model call failed: {answer['error']}")
        fields = {name: "(missing)" for name in self.signature.output_fields}
        return SimpleNamespace(**{**fields, **answer})


kaizen.core.BaseAgent = _AgentForKailashML
kaizen.core.Signature = Signature
kaizen.core.InputField = InputField
kaizen.core.OutputField = OutputField

from kailash_ml.agents.data_scientist import DataScientistAgent
from kailash_ml.agents.model_selector import ModelSelectorAgent
from kailash_ml.agents.feature_engineer import FeatureEngineerAgent
from kailash_ml.agents.experiment_interpreter import ExperimentInterpreterAgent
from kailash_ml.agents.drift_analyst import DriftAnalystAgent
from kailash_ml.agents.retraining_decision import RetrainingDecisionAgent

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

model = os.environ.get("DEFAULT_LLM_MODEL", os.environ.get("OPENAI_PROD_MODEL"))
if not model or not os.environ.get("OPENAI_API_KEY"):
    print("Set OPENAI_API_KEY and DEFAULT_LLM_MODEL in .env to run this exercise")
    raise SystemExit(0)


# ── Data Loading ──────────────────────────────────────────────────────

loader = ASCENTDataLoader()
credit = loader.load("ascent03", "sg_credit_scoring.parquet")

# Two columns must not be used as inputs:
#   customer_id only names the row
#   future_default_indicator is known only AFTER a customer has defaulted, so a
#   model that sees it is reading the answer. This mistake is called leakage.
credit = credit.drop("customer_id", "future_default_indicator")

data_context = {
    "dataset": "Singapore Credit Scoring",
    "rows": credit.height,
    "columns": credit.columns,
    "target": "default",
    "default_rate": float(credit["default"].mean()),
    "features": len(credit.columns) - 1,
}

print(f"=== ML Agent Pipeline ===")
print(f"Dataset: {data_context['dataset']}")
print(f"Shape: {data_context['rows']:,} x {data_context['features']} features")
print(f"Default rate: {data_context['default_rate']:.2%}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: DataScientistAgent — initial analysis
# ══════════════════════════════════════════════════════════════════════


async def step_1_data_scientist():
    agent = DataScientistAgent(model=model)

    # DataScientistAgent.analyze takes string descriptions, not DataFrames
    data_profile = (
        f"Dataset: Singapore Credit Scoring\n"
        f"Rows: {credit.height:,}, Columns: {len(credit.columns)}\n"
        f"Columns: {credit.columns}\n"
        f"Target: default (rate={float(credit['default'].mean()):.2%})\n"
        f"Numeric features: {[c for c in credit.columns if credit[c].dtype in (pl.Float64, pl.Int64)][:10]}"
    )

    result = await agent.analyze(
        data_profile=data_profile,
        business_context="Singapore credit scoring for a bank. 13% default rate. Need production model.",
    )

    print(f"\n=== Step 1: DataScientistAgent ===")
    for key, value in result.items():
        print(f"  {key}: {str(value)[:200]}")

    return result


ds_result = asyncio.run(step_1_data_scientist())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: FeatureEngineerAgent — suggest features
# ══════════════════════════════════════════════════════════════════════


async def step_2_feature_engineer():
    agent = FeatureEngineerAgent(model=model)

    data_profile = (
        f"Credit scoring dataset: {credit.height:,} rows, {len(credit.columns)} columns.\n"
        f"Target: default (13% positive rate).\n"
        f"Numeric features: income_sgd, debt_to_income, credit_utilization, etc."
    )

    result = await agent.suggest(
        data_profile=data_profile,
        target_description="Binary default prediction (0/1) for credit scoring",
        existing_features=", ".join(credit.columns),
    )

    print(f"\n=== Step 2: FeatureEngineerAgent ===")
    for key, value in result.items():
        print(f"  {key}: {str(value)[:200]}")

    return result


fe_result = asyncio.run(step_2_feature_engineer())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: ModelSelectorAgent — recommend model
# ══════════════════════════════════════════════════════════════════════


async def step_3_model_selector():
    agent = ModelSelectorAgent(model=model)

    data_characteristics = (
        f"Binary classification task. {credit.height:,} rows, "
        f"{len(credit.columns) - 1} features. 13% positive rate (imbalanced). "
        f"Numeric and categorical features. Singapore credit scoring domain."
    )

    result = await agent.select(
        data_characteristics=data_characteristics,
        task_type="binary_classification",
        constraints="High interpretability required. Inference latency < 50ms. Target metric: AUC-PR.",
    )

    print(f"\n=== Step 3: ModelSelectorAgent ===")
    for key, value in result.items():
        print(f"  {key}: {str(value)[:200]}")

    return result


ms_result = asyncio.run(step_3_model_selector())


# ══════════════════════════════════════════════════════════════════════
# TASK 4: ExperimentInterpreterAgent — explain results
# ══════════════════════════════════════════════════════════════════════

# Made-up results for this exercise, not your own results from Module 3
experiment_results = {
    "LightGBM": {"auc_roc": 0.89, "auc_pr": 0.62, "brier": 0.08, "log_loss": 0.31},
    "XGBoost": {"auc_roc": 0.88, "auc_pr": 0.60, "brier": 0.09, "log_loss": 0.33},
    "CatBoost": {"auc_roc": 0.87, "auc_pr": 0.58, "brier": 0.10, "log_loss": 0.35},
}


async def step_4_experiment_interpreter():
    agent = ExperimentInterpreterAgent(model=model)

    # Format experiment results as a string for the agent
    exp_str = "\n".join(
        f"  {name}: AUC-ROC={m['auc_roc']}, AUC-PR={m['auc_pr']}, "
        f"Brier={m['brier']}, LogLoss={m['log_loss']}"
        for name, m in experiment_results.items()
    )

    result = await agent.interpret(
        experiment_results=f"Model comparison results:\n{exp_str}",
        experiment_goal="Select best model for Singapore credit scoring (target metric: AUC-PR)",
        data_context="100k samples, 13% default rate, imbalanced binary classification",
    )

    print(f"\n=== Step 4: ExperimentInterpreterAgent ===")
    for key, value in result.items():
        print(f"  {key}: {str(value)[:200]}")

    return result


ei_result = asyncio.run(step_4_experiment_interpreter())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: DriftAnalyst + RetrainingDecision
# ══════════════════════════════════════════════════════════════════════

# A made-up drift report. Exercise 8 uses DriftMonitor to produce a real one.
drift_report = {
    "model": "credit_default_lgbm",
    "overall_severity": "moderate",
    "features_drifted": 3,
    "max_psi": 0.18,
    "drifted_features": ["income_sgd", "debt_to_income", "credit_utilization"],
    "current_auc_pr": 0.55,
    "baseline_auc_pr": 0.62,
}


async def step_5_drift_and_retrain():
    drift_agent = DriftAnalystAgent(model=model)

    # Format drift report as string
    drift_str = "\n".join(f"  {k}: {v}" for k, v in drift_report.items())

    drift_analysis = await drift_agent.analyze(
        drift_report=f"Drift report:\n{drift_str}",
        domain_context="Credit model in production for 6 months, economic downturn in Singapore",
    )

    print(f"\n=== Step 5a: DriftAnalystAgent ===")
    for key, value in drift_analysis.items():
        print(f"  {key}: {str(value)[:200]}")

    retrain_agent = RetrainingDecisionAgent(model=model)

    perf_degradation = drift_report["baseline_auc_pr"] - drift_report["current_auc_pr"]

    retrain_decision = await retrain_agent.decide(
        drift_assessment=str(drift_analysis),
        current_performance=f"AUC-PR degraded by {perf_degradation:.2f} (from {drift_report['baseline_auc_pr']} to {drift_report['current_auc_pr']})",
        training_cost="Estimated retraining cost: $500. Model age: 180 days.",
        business_impact="Credit scoring model serves Singapore bank loan decisions.",
    )

    print(f"\n=== Step 5b: RetrainingDecisionAgent ===")
    for key, value in retrain_decision.items():
        print(f"  {key}: {str(value)[:200]}")

    return drift_analysis, retrain_decision


drift_analysis, retrain_decision = asyncio.run(step_5_drift_and_retrain())


# ══════════════════════════════════════════════════════════════════════
# Summary: Full ML Agent Pipeline
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Full Pipeline Summary ===")
print(
    """
DataScientistAgent → FeatureEngineerAgent → ModelSelectorAgent
       ↓                    ↓                      ↓
  Data quality         Feature ideas          Model choice
       ↓                    ↓                      ↓
       └──────────→ Train + Evaluate ←─────────────┘
                         ↓
              ExperimentInterpreterAgent
                         ↓
                   Deploy to production
                         ↓
                 DriftAnalystAgent (monitor)
                         ↓
              RetrainingDecisionAgent (advise)

What the code above did, and did not do:
  - Each agent made one model call and returned named fields.
  - Only the last agent used another agent's answer. In a real project you would
    check each answer and use it in the next stage.
  - These agents take no budget_usd. If you need a cost limit, use a Delegate.
"""
)

print("✓ Exercise 6 complete — advice from six ML agents")
