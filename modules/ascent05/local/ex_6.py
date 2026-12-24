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
    # TODO: Implement step_1_data_scientist():
    #   1. Create DataScientistAgent(model=model)
    #   2. Build data_profile string from credit shape, columns, target rate, numeric features
    #   3. Call agent.analyze(data_profile=..., business_context="Singapore credit scoring for a bank. 13% default rate. Need production model.")
    #   4. Print each result key:value[:200]; return result
    ____
    ____
    ____
    ____
    ____
    ____
    ____


ds_result = asyncio.run(step_1_data_scientist())


# ══════════════════════════════════════════════════════════════════════
# TASK 2: FeatureEngineerAgent — suggest features
# ══════════════════════════════════════════════════════════════════════


async def step_2_feature_engineer():
    # TODO: Implement step_2_feature_engineer():
    #   1. Create FeatureEngineerAgent(model=model)
    #   2. Build data_profile string describing credit dataset rows, columns, target, and a few numeric
    #      features (income_sgd, debt_to_income, credit_utilization)
    #   3. Call agent.suggest(data_profile=..., target_description="Binary default prediction (0/1) for credit scoring", existing_features=", ".join(credit.columns))
    #   4. Print each result key:value[:200]; return result
    ____
    ____
    ____
    ____
    ____
    ____
    ____


fe_result = asyncio.run(step_2_feature_engineer())


# ══════════════════════════════════════════════════════════════════════
# TASK 3: ModelSelectorAgent — recommend model
# ══════════════════════════════════════════════════════════════════════


async def step_3_model_selector():
    # TODO: Implement step_3_model_selector():
    #   1. Create ModelSelectorAgent(model=model)
    #   2. Build data_characteristics string: binary classification, row count, features, 13% imbalance
    #   3. Call agent.select(data_characteristics=..., task_type="binary_classification",
    #      constraints="High interpretability required. Inference latency < 50ms. Target metric: AUC-PR.")
    #   4. Print each result key: value[:200]; return result
    ____
    ____
    ____
    ____
    ____
    ____
    ____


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
    # TODO: Implement step_4_experiment_interpreter():
    #   1. Create ExperimentInterpreterAgent(model=model)
    #   2. Format experiment_results dict as a string (model: AUC-ROC, AUC-PR, Brier, LogLoss per line)
    #   3. Call agent.interpret(experiment_results=f"Model comparison results:\n{exp_str}", experiment_goal="Select best model for Singapore credit scoring (target metric: AUC-PR)", data_context="100k samples, 13% default rate, imbalanced binary classification")
    #   4. Print result; return
    ____
    ____
    ____
    ____
    ____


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
    # TODO: Implement step_5_drift_and_retrain():
    #   1. Create DriftAnalystAgent(model=model); format drift_report as string
    #   2. Call drift_agent.analyze(drift_report=f"Drift report:\n{drift_str}", domain_context="Credit model in production for 6 months, economic downturn in Singapore")
    #   3. Print drift_analysis; create RetrainingDecisionAgent(model=model)
    #   4. Compute perf_degradation = baseline_auc_pr - current_auc_pr
    #   5. Call retrain_agent.decide(drift_assessment=str(drift_analysis), current_performance=f"AUC-PR degraded by {perf_degradation:.2f}...", training_cost="Estimated retraining cost: $500. Model age: 180 days.", business_impact="Credit scoring model serves Singapore bank loan decisions.")
    #   6. Print retrain_decision; return (drift_analysis, retrain_decision)
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____
    ____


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
