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

# TODO: feature_cols = every column whose name starts with "v" (v1 to v28).
# TODO: X = those columns plus "amount" (amount last), y = is_fraud, both as NumPy.
feature_cols = ____
X = ____
y = ____

# TODO: Stratified 80/20 train/test split with random_state=42.
X_train, X_test, y_train, y_test = ____

# TODO: Train a GradientBoostingClassifier (n_estimators=30, max_depth=4,
# TODO: random_state=42).
model = ____
____

# TODO: Score the test set: predict + predict_proba[:, 1].
y_pred = ____
y_proba = ____

# TODO: Compute overall metrics dict (accuracy, precision, recall, f1, auc_roc).
overall_metrics = ____

print(f"\n=== Fraud Model Trained ===")
for metric, value in overall_metrics.items():
    print(f"  {metric}: {value:.4f}")


# Here a Signature is only a schema: it lists what a model card must contain. We
# fill the card in ourselves below, so no language model is needed.
class ModelCardSignature(Signature):
    """Structured model card following Model Cards for Model Reporting (Mitchell et al., 2019)."""

    # TODO: Declare InputFields for model_name, model_version, model_type, training_date.
    # TODO: One field looks like this: model_name: str = InputField(desc="Name of the model")
    # TODO: Declare OutputFields for intended_use, out_of_scope_uses, performance_summary,
    # TODO: per_group_metrics, limitations, ethical_considerations, regulatory_references.
    ____


# TODO: Build a model_card dict with these keys: model_name, model_version,
# TODO: model_type, training_date, intended_use, out_of_scope_uses,
# TODO: performance_summary (a dict made from overall_metrics), limitations,
# TODO: ethical_considerations, regulatory_references. Write for a Singapore card
# TODO: fraud screening model. In regulatory_references, name the PDPA, the MAS
# TODO: Technology Risk Management (TRM) Guidelines, the MAS FEAT Principles
# TODO: (Fairness, Ethics, Accountability and Transparency) and the EU AI Act.
# TODO: per_group_metrics follows in Task 2, after the bias audit.
model_card = ____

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
# customer groups.
# TODO: amount_test = the amount column of X_test (the last column), so that its
# TODO: rows match y_test and y_pred.
# TODO: segment_labels = "low_value" below the 33rd percentile of amount_test,
# TODO: "mid_value" below the 66th, and "high_value" otherwise (np.where).
amount_test = ____
segment_labels = ____

# TODO: For each segment, set bias_report[segment] to a dict with the keys
# TODO: n_samples, fraud_rate, accuracy, precision, recall, f1 (use
# TODO: zero_division=0), positive_rate (share of transactions flagged) and
# TODO: false_positive_rate (share of genuine transactions flagged).
# TODO: If a segment holds only one class, store n_samples, fraud_rate and
# TODO: note="Single class - metrics undefined" instead.
segments = ["low_value", "mid_value", "high_value"]
bias_report = {}

____

print(f"\nPer-segment metrics:")
print(
    f"{'Segment':<15} {'N':>6} {'Fraud%':>8} {'Acc':>8} {'Prec':>8} "
    f"{'Recall':>8} {'F1':>8} {'Pos Rate':>10}"
)
print("-" * 80)

# TODO: Print one row per segment from bias_report (handle the N/A case).
____

# TODO: Add bias_report to model_card under the key "per_group_metrics".
____

# TODO: valid_segments = the entries of bias_report that have a "positive_rate".
# TODO: Demographic parity gap = max(positive_rate) - min(positive_rate).
# TODO: Equalised odds compares two rates: take the same kind of gap for recall
# TODO: and for false_positive_rate. A gap of 0.05 or less passes.
valid_segments = ____
if len(valid_segments) >= 2:
    pos_rates = ____
    max_gap = ____
    print(f"\nDemographic parity gap: {max_gap:.4f}")
    print(f"  {'PASS' if max_gap <= 0.05 else 'FAIL'} (threshold: 0.05)")

    recall_values = ____
    recall_gap = ____
    print(f"\nEqualised odds (recall gap): {recall_gap:.4f}")
    print(f"  {'PASS' if recall_gap <= 0.05 else 'FAIL'} (threshold: 0.05)")

    fpr_values = ____
    fpr_gap = ____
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

# TODO: Build a datasheet dict following Gebru et al. (2021) structure:
# TODO:   - dataset_name, version, created_date
# TODO:   - motivation (purpose, creators, funding)
# TODO:   - composition (instances, columns, data_types, missing_values,
# TODO:     and categories = the different report_type values)
# TODO:   - collection_process, preprocessing
# TODO:   - uses, a dict of two lists: intended and not_intended
# TODO:   - distribution (license="Apache-2.0"), maintenance
# TODO: The reports are synthetic: company names are real, but the text and
# TODO: figures are made up. Say so.
datasheet = ____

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
# TODO: Build a system_card dict with the keys system_name, version, components
# TODO: and regulatory_mapping.
# TODO: components is a list of three dicts (Fraud Detection Model, PACT
# TODO: GovernanceEngine, Compliance Monitoring Agent). Give each one the keys
# TODO: name, type, risk_category (HIGH, N/A, LIMITED), justification and
# TODO: mitigations (a list). Claim only what is true: the engine blocks actions
# TODO: outside a role's envelope, and keeps an audit trail when the sqlite store
# TODO: is on.
# TODO: regulatory_mapping maps "EU AI Act", "MAS TRM", "PDPA" and "SG AI Verify"
# TODO: each to a dict of {requirement: how this system answers it}.
system_card = ____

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

feature_names = feature_cols + ["amount"]


# With 29 features, a few would fail a 5% test by chance alone. The strict
# ks_threshold keeps that chance noise from raising an alarm.


async def _run_drift_monitoring():
    # TODO: conn = ConnectionManager("sqlite:///:memory:"), then await
    # TODO: conn.initialize().
    conn = ____
    ____
    try:
        # TODO: mon = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001).
        mon = ____
        # TODO: ref_df = the first 2,000 rows of X_train as a polars DataFrame
        # TODO: with schema=feature_names. Then await mon.set_reference_data(
        # TODO: model_name="fraud_detector_v1", reference_data=ref_df,
        # TODO: feature_columns=feature_names).
        ref_df = ____
        ____

        rng = np.random.default_rng(42)

        # TODO: Week 1 (no change): the first 500 rows of X_test.
        week1_data = ____
        # TODO: Week 2 (small change): copy rows 500 to 1,000 of X_test, then
        # TODO: multiply the last column (amount) by 1.3.
        week2_data = ____
        ____
        # TODO: Week 3 (large change): copy rows 1,000 to 1,500, multiply amount
        # TODO: by 2.0, then add rng.normal(0.5, 0.2, 500) to column 0 (v1).
        week3_data = ____
        ____
        ____

        weeks = [
            ("Week 1 (stable)", week1_data),
            ("Week 2 (mild drift)", week2_data),
            ("Week 3 (significant drift)", week3_data),
        ]

        # TODO: For each week, build current_df (schema=feature_names) and
        # TODO: report = await mon.check_drift("fraud_detector_v1", current_df).
        # TODO: Print report.overall_drift_detected and report.overall_severity.
        # TODO: Then, for each f in report.feature_results where
        # TODO: f.drift_detected is True, print f.feature_name, f.psi and
        # TODO: f.ks_pvalue. If there are none, say that no feature drifted.
        ____
    finally:
        await conn.close()


asyncio.run(_run_drift_monitoring())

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
