# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 4: Model Cards, Datasheets, and Compliance Artefacts
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Generate structured compliance documentation -- model cards,
#   dataset datasheets, bias audits, and system cards -- and use
#   DriftMonitor for post-deployment monitoring. A Kaizen Signature serves
#   as the schema of the model card; no language model runs.
#
# TASKS:
#   1. Describe a model card with a Signature, then fill one in
#   2. Run bias audit on fraud model — demographic parity, equalised odds
#      (the data has no customer details, so groups are bands of amount)
#   3. Generate DatasetDatasheet for sg_company_reports
#   4. Implement SystemCard for governed agent pipeline (EU AI Act mapping)
#   5. DriftMonitor post-deployment monitoring report
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import json
import os
import pickle
from datetime import datetime

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from kaizen import Signature, InputField, OutputField
from kailash.db.connection import ConnectionManager
from kailash_ml.engines.drift_monitor import DriftMonitor

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Describe a model card with a Signature, then fill one in
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
fraud_data = loader.load("ascent04", "credit_card_fraud.parquet")

print("=== Credit Card Fraud Dataset ===")
print(f"Shape: {fraud_data.shape}")
print(f"Columns: {fraud_data.columns}")
print(f"Fraud rate: {fraud_data['is_fraud'].mean():.4%}")

# Train a fraud detection model for evaluation
feature_cols = [c for c in fraud_data.columns if c.startswith("v")]
X = fraud_data.select(feature_cols + ["amount"]).to_numpy()
y = fraud_data["is_fraud"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = GradientBoostingClassifier(n_estimators=30, max_depth=4, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

overall_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "auc_roc": roc_auc_score(y_test, y_proba),
}

print(f"\n=== Fraud Model Trained ===")
for metric, value in overall_metrics.items():
    print(f"  {metric}: {value:.4f}")


# Here a Signature is only a schema: it lists what a model card must contain. We
# fill the card in ourselves below, so no language model is needed.
class ModelCardSignature(Signature):
    """Structured model card following Model Cards for Model Reporting (Mitchell et al., 2019)."""

    # Inputs
    model_name: str = InputField(desc="Name of the model")
    model_version: str = InputField(desc="Version identifier")
    model_type: str = InputField(desc="Type of model (e.g., classifier, regressor)")
    training_date: str = InputField(desc="Date model was trained")

    # Outputs
    intended_use: str = OutputField(desc="Primary intended use cases")
    out_of_scope_uses: str = OutputField(desc="Uses the model should NOT be used for")
    performance_summary: str = OutputField(desc="Overall performance metrics summary")
    per_group_metrics: str = OutputField(
        desc="Performance broken down by demographic group"
    )
    limitations: str = OutputField(desc="Known limitations and failure modes")
    ethical_considerations: str = OutputField(desc="Ethical risks and mitigations")
    regulatory_references: str = OutputField(
        desc="Applicable regulations (PDPA, MAS TRM, EU AI Act)"
    )


# Fill the card in. per_group_metrics follows in Task 2, after the bias audit.
model_card = {
    "model_name": "credit_fraud_detector_v1",
    "model_version": "1.0.0",
    "model_type": "GradientBoostingClassifier",
    "training_date": datetime.now().strftime("%Y-%m-%d"),
    "intended_use": (
        "Fraud detection for credit card transactions in Singapore banking. "
        "Designed as a first-pass screening tool to flag suspicious transactions "
        "for human review. Not intended for autonomous decision-making."
    ),
    "out_of_scope_uses": (
        "- Autonomous transaction blocking without human review\n"
        "- Credit scoring or loan approval decisions\n"
        "- Customer profiling for marketing purposes\n"
        "- Use outside Singapore regulatory jurisdiction"
    ),
    "performance_summary": {k: f"{v:.4f}" for k, v in overall_metrics.items()},
    "limitations": (
        "- Trained on synthetic/anonymised data; real-world distribution may differ\n"
        "- V1-V28 features are PCA-transformed; original feature semantics lost\n"
        "- The model does not use the time of a transaction (time_seconds)\n"
        "- Class imbalance ({:.2%} fraud) may cause false positive fatigue"
    ).format(y.mean()),
    "ethical_considerations": (
        "- False alarms may fall more on some customers than on others\n"
        "- Model should not be the sole basis for blocking transactions\n"
        "- Explainability limited due to PCA-transformed features\n"
        "- Audit for bias regularly, in line with the MAS FEAT Principles"
    ),
    "regulatory_references": (
        "- PDPA (Personal Data Protection Act): data minimisation applies\n"
        "- MAS TRM (Technology Risk Management) Guidelines: technology risk\n"
        "- MAS FEAT Principles: fairness, ethics, accountability, transparency\n"
        "- EU AI Act: Annex III leaves out fraud detection; we apply the\n"
        "  high-risk controls by choice"
    ),
}

print(f"\n=== Model Card ===")
for key, value in model_card.items():
    if isinstance(value, dict):
        print(f"\n{key}:")
        for k, v in value.items():
            print(f"  {k}: {v}")
    else:
        print(f"\n{key}:")
        print(f"  {value}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Bias audit — demographic parity, equalised odds
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Bias Audit ===")
print(f"{'=' * 70}")

# The data has no customer details, so bands of transaction amount stand in for
# customer groups. Amount is the last column of X_test, in the same row order
# as y_test and y_pred.
amount_test = X_test[:, -1]
segment_labels = np.where(
    amount_test < np.percentile(amount_test, 33),
    "low_value",
    np.where(
        amount_test < np.percentile(amount_test, 66),
        "mid_value",
        "high_value",
    ),
)

segments = ["low_value", "mid_value", "high_value"]
bias_report = {}

for segment in segments:
    mask = segment_labels == segment
    if mask.sum() == 0:
        continue

    seg_y = y_test[mask]
    seg_pred = y_pred[mask]

    # Skip if only one class present
    if len(np.unique(seg_y)) < 2:
        bias_report[segment] = {
            "n_samples": int(mask.sum()),
            "fraud_rate": float(seg_y.mean()),
            "note": "Single class - metrics undefined",
        }
        continue

    seg_metrics = {
        "n_samples": int(mask.sum()),
        "fraud_rate": float(seg_y.mean()),
        "accuracy": accuracy_score(seg_y, seg_pred),
        "precision": precision_score(seg_y, seg_pred, zero_division=0),
        "recall": recall_score(seg_y, seg_pred, zero_division=0),
        "f1": f1_score(seg_y, seg_pred, zero_division=0),
        "positive_rate": float(seg_pred.mean()),  # For demographic parity
        "false_positive_rate": float(seg_pred[seg_y == 0].mean()),
    }
    bias_report[segment] = seg_metrics

print(f"\nPer-segment metrics:")
print(
    f"{'Segment':<15} {'N':>6} {'Fraud%':>8} {'Acc':>8} {'Prec':>8} "
    f"{'Recall':>8} {'F1':>8} {'Pos Rate':>10}"
)
print("-" * 80)

for segment, metrics in bias_report.items():
    if "note" in metrics:
        print(
            f"{segment:<15} {metrics['n_samples']:>6} {metrics['fraud_rate']:>8.4f} "
            f"{'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>10}"
        )
    else:
        print(
            f"{segment:<15} {metrics['n_samples']:>6} {metrics['fraud_rate']:>8.4f} "
            f"{metrics['accuracy']:>8.4f} {metrics['precision']:>8.4f} "
            f"{metrics['recall']:>8.4f} {metrics['f1']:>8.4f} "
            f"{metrics['positive_rate']:>10.4f}"
        )

# The model card must show the results for each group too
model_card["per_group_metrics"] = bias_report
print(f"\nAdded per_group_metrics to the model card.")

# Demographic parity check: positive prediction rate should be similar across groups
valid_segments = {k: v for k, v in bias_report.items() if "positive_rate" in v}
if len(valid_segments) >= 2:
    pos_rates = [v["positive_rate"] for v in valid_segments.values()]
    max_gap = max(pos_rates) - min(pos_rates)
    print(f"\nDemographic parity gap: {max_gap:.4f}")
    print(f"  {'PASS' if max_gap <= 0.05 else 'FAIL'} (threshold: 0.05)")

    # Equalised odds: recall and false positive rate should match across groups
    recall_values = [v["recall"] for v in valid_segments.values()]
    recall_gap = max(recall_values) - min(recall_values)
    print(f"\nEqualised odds (recall gap): {recall_gap:.4f}")
    print(f"  {'PASS' if recall_gap <= 0.05 else 'FAIL'} (threshold: 0.05)")

    fpr_values = [v["false_positive_rate"] for v in valid_segments.values()]
    fpr_gap = max(fpr_values) - min(fpr_values)
    print(f"\nEqualised odds (false positive rate gap): {fpr_gap:.4f}")
    print(f"  {'PASS' if fpr_gap <= 0.05 else 'FAIL'} (threshold: 0.05)")

    print(f"\nFraud cases per segment:")
    for segment, v in valid_segments.items():
        print(f"  {segment}: {round(v['n_samples'] * v['fraud_rate'])}")
    print(f"With so few fraud cases, one missed case moves recall a lot.")
    print(f"Treat the recall gap as a reason to collect more data, not as proof.")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Generate DatasetDatasheet for sg_company_reports
# ══════════════════════════════════════════════════════════════════════

reports = loader.load("ascent10", "sg_company_reports.parquet")

print(f"\n{'=' * 70}")
print(f"=== Dataset Datasheet (Gebru et al., 2021) ===")
print(f"{'=' * 70}")

datasheet = {
    "dataset_name": "sg_company_reports",
    "version": "1.0.0",
    "created_date": "2026-01-15",
    "motivation": {
        "purpose": "NLP training and evaluation for Singapore financial document analysis",
        "creators": "Terrene Foundation (open-source educational use)",
        "funding": "Terrene Foundation (Singapore CLG, non-profit)",
    },
    "composition": {
        "instances": reports.height,
        "columns": reports.columns,
        "data_types": {col: str(reports[col].dtype) for col in reports.columns},
        "missing_values": {col: reports[col].null_count() for col in reports.columns},
        "categories": (
            reports["report_type"].unique().to_list()
            if "report_type" in reports.columns
            else []
        ),
    },
    "collection_process": {
        "method": "Synthetic generation based on real Singapore corporate report structures",
        "consent": "Not needed (made-up text, no real individuals)",
        "time_period": (
            f"Simulated FY{reports['fiscal_year'].min()}"
            f"-{reports['fiscal_year'].max()}"
        ),
    },
    "preprocessing": {
        "steps": [
            "None after generation",
            "Company names are real; the text and figures are made up",
        ],
    },
    "uses": {
        "intended": [
            "NLP model training (text classification, NER, summarisation)",
            "Educational exercises (ASCENT M8-M10)",
            "Benchmarking Singapore-domain NLP models",
        ],
        "not_intended": [
            "Financial advice or investment decisions",
            "Real company analysis (data is synthetic)",
            "Training production models without validation on real data",
        ],
    },
    "distribution": {
        "license": "Apache-2.0",
        "access": "Open (via ASCENTDataLoader)",
    },
    "maintenance": {
        "owner": "Terrene Foundation",
        "update_frequency": "Per ASCENT curriculum release",
        "contact": "https://github.com/terrene-foundation",
    },
}

print(f"\nDataset: {datasheet['dataset_name']} v{datasheet['version']}")
print(f"\nMotivation:")
for k, v in datasheet["motivation"].items():
    print(f"  {k}: {v}")
print(f"\nComposition:")
print(f"  Instances: {datasheet['composition']['instances']}")
print(f"  Columns: {datasheet['composition']['columns']}")
print(f"  Categories: {datasheet['composition']['categories']}")
print(f"\nIntended uses:")
for use in datasheet["uses"]["intended"]:
    print(f"  - {use}")
print(f"\nNot intended for:")
for use in datasheet["uses"]["not_intended"]:
    print(f"  - {use}")
print(f"\nLicense: {datasheet['distribution']['license']}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: SystemCard for governed agent pipeline (EU AI Act mapping)
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== System Card (EU AI Act Risk Mapping) ===")
print(f"{'=' * 70}")

# Annex III of the EU AI Act lists high-risk uses such as credit scoring, but it
# leaves out AI that detects financial fraud. This card treats the fraud model as
# HIGH by choice, because a false alarm can block a customer's card.
system_card = {
    "system_name": "ASCENT Governed Fraud Detection System",
    "version": "1.0.0",
    "components": [
        {
            "name": "Fraud Detection Model",
            "type": "ML Model (GradientBoostingClassifier)",
            "risk_category": "HIGH",
            "justification": (
                "Treated as high risk by choice; Annex III leaves out fraud detection"
            ),
            "mitigations": [
                "Human-in-the-loop review for all flagged transactions",
                "Model card with per-group metrics",
                "Regular bias audits (quarterly)",
                "DriftMonitor for distribution shift detection",
            ],
        },
        {
            "name": "PACT GovernanceEngine",
            "type": "Governance Framework",
            "risk_category": "N/A (infrastructure)",
            "justification": "Governance layer, not a decision-making AI",
            "mitigations": [
                "Blocks actions outside a role's envelope",
                "Audit trail when the sqlite store is on",
                "Frozen GovernanceContext (no self-modification)",
            ],
        },
        {
            "name": "Compliance Monitoring Agent",
            "type": "AI Agent (PactGovernedAgent)",
            "risk_category": "LIMITED",
            "justification": "Monitoring/advisory role, no autonomous decisions",
            "mitigations": [
                "Operating envelope restricts to read-only actions",
                "Clearance-based data access",
                "Action checks recorded when the sqlite store is on",
            ],
        },
    ],
    "regulatory_mapping": {
        "EU AI Act": {
            "Art 6": "High-risk controls applied to the fraud model by choice",
            "Art 9": "Risk management via PACT envelopes + DriftMonitor",
            "Art 10": "Data governance via DatasetDatasheet + bias audit",
            "Art 11": "Technical documentation via ModelCard + SystemCard",
            "Art 12": "Record-keeping via GovernanceEngine audit trail (sqlite store)",
            "Art 13": "Transparency via model card + system card",
            "Art 14": "Human oversight via human-in-the-loop design",
        },
        "MAS TRM": {
            "Risk management framework": "PACT governance",
            "Audit records": "GovernanceEngine audit trail (sqlite store)",
            "System availability": "DriftMonitor checks and alerts",
        },
        "PDPA": {
            "Purpose limitation": "Only the 28 PCA features and amount are used",
            "Protection (section 24)": "PACT clearance levels limit access",
        },
        "SG AI Verify": {
            "Accountability": "D/T/R chains trace to human delegator",
            "Fairness": "Bias audit with demographic parity checks",
            "Transparency": "Model card + system card published",
        },
    },
}

print(f"\nSystem: {system_card['system_name']} v{system_card['version']}")
print(f"\nComponents and EU AI Act risk categories:")
for comp in system_card["components"]:
    print(f"\n  {comp['name']} [{comp['risk_category']}]")
    print(f"    Type: {comp['type']}")
    print(f"    Justification: {comp['justification']}")
    print(f"    Mitigations:")
    for m in comp["mitigations"]:
        print(f"      - {m}")

print(f"\nRegulatory mapping:")
for regulation, articles in system_card["regulatory_mapping"].items():
    print(f"\n  {regulation}:")
    for article, description in articles.items():
        print(f"    {article}: {description}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: DriftMonitor post-deployment monitoring report
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Post-Deployment Monitoring (DriftMonitor) ===")
print(f"{'=' * 70}")

# Set up DriftMonitor with training data as reference
feature_names = feature_cols + ["amount"]


# With 29 features, a few would fail a 5% test by chance alone. The strict
# ks_threshold keeps that chance noise from raising an alarm.


async def _run_drift_monitoring():
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()
    try:
        mon = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001)
        ref_df = pl.DataFrame(X_train[:2000], schema=feature_names)
        await mon.set_reference_data(
            model_name="fraud_detector_v1",
            reference_data=ref_df,
            feature_columns=feature_names,
        )

        # Simulate production traffic with gradual drift
        rng = np.random.default_rng(42)

        # Week 1: no drift
        week1_data = X_test[:500]
        # Week 2: slight drift in amount feature
        week2_data = X_test[500:1000].copy()
        week2_data[:, -1] *= 1.3  # 30% increase in transaction amounts
        # Week 3: significant drift
        week3_data = X_test[1000:1500].copy()
        week3_data[:, -1] *= 2.0  # 100% increase in amounts
        week3_data[:, 0] += rng.normal(0.5, 0.2, 500)  # Shift V1

        weeks = [
            ("Week 1 (stable)", week1_data),
            ("Week 2 (mild drift)", week2_data),
            ("Week 3 (significant drift)", week3_data),
        ]

        for week_name, data in weeks:
            current_df = pl.DataFrame(data, schema=feature_names)
            report = await mon.check_drift("fraud_detector_v1", current_df)
            print(f"\n{week_name}:")
            print(f"  Drift detected: {report.overall_drift_detected}")
            print(f"  Severity: {report.overall_severity}")

            drifted = [f for f in report.feature_results if f.drift_detected]
            if drifted:
                print(f"  Drifted features:")
                for f in sorted(drifted, key=lambda f: f.ks_pvalue):
                    print(
                        f"    {f.feature_name}: PSI={f.psi:.4f}, "
                        f"KS p-value={f.ks_pvalue:.2g}"
                    )
            else:
                print(f"  No feature drifted")
    finally:
        await conn.close()


asyncio.run(_run_drift_monitoring())

# Monitoring summary
print(f"\nReading the report:")
print(f"  A feature is flagged when PSI > 0.2 or its KS p-value < 0.001.")
print(f"  Common PSI bands: below 0.1 stable, 0.1 to 0.2 look closer, above 0.2 act.")
print(f"  Week 2: amounts rose by 30%. With only 500 rows, chance decides whether the")
print(f"  test notices such a small change. No alarm does not mean no drift.")
print(f"  Week 3: the KS test catches the doubled amounts even though PSI stays")
print(f"  low. PSI uses equal-width bins, and a few huge amounts stretch the bins,")
print(f"  so nearly every row lands in the first one.")
print(f"\nRecommended actions for Week 3 drift:")
print(f"  1. Investigate root cause (shifts in v1 and in transaction amount)")
print(f"  2. Compare model performance on drifted vs reference data")
print(f"  3. Retrain if performance degradation exceeds 5% on key metrics")
print(f"  4. Update model card with new evaluation results")
print(f"  5. File incident report in governance audit trail")

print(
    "\n--- Exercise 4 complete: model cards, bias audit, datasheets, system cards, drift ---"
)
