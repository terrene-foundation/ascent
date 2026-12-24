# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 8: Capstone — Regulated AI System End-to-End
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a complete regulated AI system combining federated
#   learning, compliance artefacts, adversarial robustness, governance
#   registry, and governed deployment -- the full M10 stack.
#
# TASKS:
#   1. Train fraud model via federated learning (3 virtual banks) with DP
#   2. Generate model card and dataset datasheet, run bias audit
#   3. Adversarial training + certify robustness at R=0.1
#   4. Register in governance registry, apply compliance policies
#   5. Deploy via Nexus with PactGovernedAgent + DriftMonitor alerts
#   6. Run a compliance checklist, output a practice JSON attestation
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import beta, norm
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from kailash.db.connection import ConnectionManager
from kailash_ml.engines.model_registry import ModelRegistry
from kailash_ml.engines.inference_server import InferenceServer
from kailash_ml.engines.drift_monitor import DriftMonitor
from kailash_ml.types import FeatureSchema, FeatureField, ModelSignature, MetricSpec
from kailash.trust import ConfidentialityLevel, TrustPosture
from pact import GovernanceEngine, PactGovernedAgent, compile_org, load_org_yaml
from pact.governance import RoleClearance, RoleEnvelope, KnowledgeItem
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    OperationalConstraintConfig,
    TemporalConstraintConfig,
    DataAccessConstraintConfig,
    CommunicationConstraintConfig,
)
from kailash.trust.pact.stores import SqliteAuditLog
from nexus import Nexus

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


def count_audit_entries(db_path: Path) -> int:
    """Number of records in an audit file. 0 means that nothing was recorded."""
    return len(SqliteAuditLog(str(db_path)).get_all_entries())


# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
fraud_data = loader.load("ascent04", "credit_card_fraud.parquet")

print("=== CAPSTONE: Regulated AI System End-to-End ===")
print(f"Fraud dataset: {fraud_data.shape}")
print(f"Fraud rate: {fraud_data['is_fraud'].mean():.4%}\n")

# TODO: Build the design matrix using V-features + amount; target = is_fraud.
feature_cols = ____
X = ____
y = ____
feature_names = ____


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Federated learning with 3 virtual bank clients + DP
# ══════════════════════════════════════════════════════════════════════

print(f"{'=' * 70}")
print(f"  TASK 1: Federated Learning with Differential Privacy")
print(f"{'=' * 70}\n")

# TODO: Sort row positions by amount and partition into 3 non-IID clients
# TODO: (bank_sg, bank_my, bank_id). For each client do an 80/20 split
# TODO: (random_state=42)
# TODO: and store X_train/y_train/X_test/y_test in client_data.
sorted_indices = ____
n = ____
n_per_client = ____

client_indices = ____

client_data = {}
____

# TODO: Stratified 80/20 global split for evaluation (random_state=42).
X_train_all, X_test_all, y_train_all, y_test_all = ____


def fedavg_dp_train(
    client_data: dict,
    n_rounds: int,
    clip_norm: float,
    sigma: float,
) -> GradientBoostingClassifier:
    """Train one tree model per client and average their noisy predictions.

    Tree models have no weights to average, so this is not FedAvg (Exercise 2).
    The clients share predictions instead, and the noise is added to those.
    """
    # TODO: For each round (1 to n_rounds), train a GradientBoostingClassifier on
    # TODO: each client's X_train and y_train: n_estimators=min(40, 20 * round),
    # TODO: max_depth=3, random_state=42 + round, subsample=0.8. Keep only the
    # TODO: last round's models.
    # TODO: Write a class FederatedEnsemble with these parts:
    # TODO:   predict_proba(X): take each client's predict_proba, scale any row
    # TODO:     whose L2 norm is above clip_norm down to clip_norm, average the
    # TODO:     clients, add rng.normal(0, sigma * clip_norm, shape), clip to
    # TODO:     [0, 1], and divide each row by its sum
    # TODO:   predict(X): the class with the larger probability (np.argmax)
    # TODO:   classes_ = np.array([0, 1])
    # TODO: Return an instance.
    ____


def prediction_epsilon(n_predictions: int, sigma: float, n_clients: int) -> float:
    """Privacy budget (delta = 1e-5) for hiding one client, after n predictions.

    Swapping one client's data moves the average of n_clients clipped probability
    rows by at most sqrt(2) / n_clients times the clip norm.
    """
    shift = np.sqrt(2) / n_clients
    rho = n_predictions * shift**2 / (2 * sigma**2)
    return float(rho + 2 * np.sqrt(rho * np.log(1e5)))


# TODO: Train fed_model = fedavg_dp_train(client_data, n_rounds=3,
# TODO: clip_norm=1.0, sigma=1.0). Score it on X_test_all and y_test_all.
# TODO: Call fed_model.predict_proba(X_test_all) only once and keep it as fed_rows:
# TODO: every call adds new noise and uses up more budget. fed_pred is the class with
# TODO: the larger probability in each row, and fed_proba is column 1.
fed_model = ____

fed_rows = ____
fed_pred = ____
fed_proba = ____
fed_acc = ____
fed_auc = ____

# TODO: Train a centralised GradientBoostingClassifier baseline (n_estimators=100,
# TODO: max_depth=4, random_state=42) on X_train_all, y_train_all.
centralized = ____
____
cent_acc = ____
cent_auc = ____

print(f"\nFederated model (DP, sigma=1.0): accuracy={fed_acc:.4f}, AUC={fed_auc:.4f}")
print(f"Centralized baseline:            accuracy={cent_acc:.4f}, AUC={cent_auc:.4f}")
print(
    f"Utility gap: accuracy={abs(fed_acc - cent_acc):.4f}, AUC={abs(fed_auc - cent_auc):.4f}"
)
dp_epsilon = prediction_epsilon(1, sigma=1.0, n_clients=3)
test_epsilon = prediction_epsilon(len(y_test_all), sigma=1.0, n_clients=3)
print(f"\nPrivacy budget: epsilon={dp_epsilon:.2f} for one prediction, but")
print(f"  {test_epsilon:,.0f} for all {len(y_test_all):,} test predictions.")
print("An epsilon in the thousands protects nobody. People usually aim for about 1")
print("to 10 for everything a model answers. The noise also costs accuracy, so this")
print("design fails twice. Tasks 3 to 6 deploy a model trained on the pooled data,")
print("without DP, and the report must say so.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Model card, dataset datasheet, bias audit
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 2: Compliance Artefacts + Bias Audit")
print(f"{'=' * 70}\n")

# TODO: Bucket the global test set by amount (low_value, mid_value, high_value)
# TODO: into a segments dict (name -> mask). Cut at the 33rd and 66th percentiles
# TODO: of the amount column (the last one).
amount_test = ____
segments = ____

print(f"Bias audit of the federated model (per amount segment):")
print(f"{'Segment':<15} {'N':>6} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Pos Rate':>10}")
print("-" * 60)

# TODO: For each segment compute precision/recall/f1/positive_rate via fed_pred
# TODO: (skip groups with single class). Track positive rates for parity gap.
bias_pass = True
pos_rates = []
____

# TODO: Compute demographic parity gap = max(pos_rates) - min(pos_rates);
# TODO: PASS if <= 0.05, else set bias_pass=False.
if len(pos_rates) >= 2:
    max_gap = ____
    print(
        f"\nDemographic parity gap: {max_gap:.4f} ({'PASS' if max_gap <= 0.05 else 'FAIL'})"
    )
    if max_gap > 0.05:
        bias_pass = False

# TODO: Build a model_card dict for the federated model, with the keys
# TODO: model_name, version, type, intended_use, metrics (a dict of numbers:
# TODO: accuracy, auc_roc and dp_epsilon_one_prediction = dp_epsilon),
# TODO: bias_audit ("PASS" or "FAIL") and limitations (a list).
model_card = ____

print(f"\nModel card generated:")
print(f"  Name: {model_card['model_name']} v{model_card['version']}")
print(f"  Type: {model_card['type']}")
print(f"  Bias audit: {model_card['bias_audit']}")
for metric, value in model_card["metrics"].items():
    print(f"  {metric}: {value:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Adversarial training + certified robustness
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 3: Adversarial Training + Certified Robustness")
print(f"{'=' * 70}\n")

# TODO: Train an adv_model = GradientBoostingClassifier (n_estimators=30,
# TODO: max_depth=4, random_state=42) on the global training set.
adv_model = ____
____


def fgsm_attack(model, X_samples, y_samples, epsilon):
    """FGSM via numerical gradient approximation.

    A tree model does not react to tiny steps, so measure the slope over the
    distance the attack may move.
    """
    delta = epsilon
    # TODO: For each feature column, compute the slope of the loss, -log(predicted
    # TODO: probability of the true class), between +delta and -delta.
    # TODO: Return X_samples + epsilon * np.sign(slopes), as in Exercise 5.
    ____


def pick_rows(labels: np.ndarray, n_fraud: int, n_genuine: int) -> np.ndarray:
    """Positions of the first n_fraud fraud rows and n_genuine genuine rows.

    Fraud is so rare that the first few hundred rows hold almost none.
    """
    return np.concatenate(
        [np.where(labels == 1)[0][:n_fraud], np.where(labels == 0)[0][:n_genuine]]
    )


# TODO: Attack adv_model with fgsm_attack on these training rows at epsilon=0.1.
adv_rows = pick_rows(y_train_all, n_fraud=200, n_genuine=300)
X_adv = ____

# TODO: Build augmented training set (vstack X_train_all + X_adv) and labels
# TODO: (y_train_all followed by y_train_all[adv_rows]).
X_robust = ____
y_robust = ____

# TODO: Train robust_model on the augmented data, with adv_model's settings. This
# TODO: is the model you deploy.
robust_model = ____
____

robust_acc = ____
robust_auc = ____

test_rows = pick_rows(y_test_all, n_fraud=50, n_genuine=450)
X_eval, y_eval = X_test_all[test_rows], y_test_all[test_rows]
# TODO: Measure FGSM ASR (eps=0.1) on the robust model with (X_eval, y_eval): among
# TODO: the rows it gets right (correct_mask), the share that the attack flips.
X_adv_test = ____
clean_preds = ____
adv_preds = ____
correct_mask = ____
asr = ____

print(f"Adversarial training results:")
print(f"  Clean accuracy: {robust_acc:.4f} (baseline: {cent_acc:.4f})")
print(f"  Clean AUC:      {robust_auc:.4f} (baseline: {cent_auc:.4f})")
print(f"  FGSM ASR (eps=0.1): {asr:.4f}")

# The bias audit in Task 2 covered the federated model. Repeat it for this one.
# TODO: deployed_rates = the share of rows that robust_model flags in each segment
# TODO: mask of X_test_all. deployed_gap = largest minus smallest, as a float.
# TODO: bias_pass = True if the gap is 0.05 or less.
deployed_rates = ____
deployed_gap = ____
bias_pass = ____
model_card["deployed_model"] = {
    "name": "capstone_fraud_regulated",
    "type": "GBM on pooled data with FGSM examples, no differential privacy",
    "accuracy": robust_acc,
    "auc_roc": robust_auc,
    "demographic_parity_gap": deployed_gap,
}
print(
    f"  Demographic parity gap: {deployed_gap:.4f} ({'PASS' if bias_pass else 'FAIL'})"
)

# TODO: Certified robustness: for each i in certify_rows, add noise to
# TODO: X_test_all[i] n_noise_samples times (rng_smooth.normal(0, sigma, ...)),
# TODO: predict, and take the majority vote. p_lower = beta.ppf(0.05, votes,
# TODO: n_noise_samples - votes + 1), where votes counts the majority.
# TODO: Count the row if the vote is right, p_lower > 0.5, and
# TODO: sigma * norm.ppf(p_lower) >= target_radius.
rng_smooth = np.random.default_rng(42)
n_certify = 20
certify_rows = pick_rows(y_test_all, n_fraud=10, n_genuine=10)
n_noise_samples = 200
sigma = 0.25
target_radius = 0.1
target_prob = 0.95

certified_count = 0
____

certified_pct = certified_count / n_certify
print(f"\nCertified robustness (R={target_radius}, sigma={sigma}):")
print(f"  Certified: {certified_count}/{n_certify} ({certified_pct:.2%})")
print(f"  Target: {target_prob:.0%}")
print(f"  Status: {'PASS' if certified_pct >= target_prob else 'BELOW TARGET'}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Governance registry + compliance policies
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 4: Governance Registry + Compliance Policies")
print(f"{'=' * 70}\n")


async def register_in_governance():
    """Register capstone model in ModelRegistry and apply compliance policies."""
    # TODO: conn = ConnectionManager("sqlite:///:memory:"), then await
    # TODO: conn.initialize(). Leave it open: Task 5 uses it.
    # TODO: registry = ModelRegistry(conn). Pickle robust_model.
    # TODO: training_hash = hashlib.sha256 of X_robust.tobytes() +
    # TODO: y_robust.tobytes(): it identifies the training data, not the model.
    # TODO: Build a ModelSignature from FeatureSchema and FeatureField, as in
    # TODO: Exercise 2 (entity_id_column="transaction_id").
    # TODO: model_version = await registry.register_model(
    # TODO: name="capstone_fraud_regulated", artifact=..., metrics=[...],
    # TODO: signature=...). Metrics: robust_acc, robust_auc, asr, certified_pct
    # TODO: and deployed_gap, each as MetricSpec(name=..., value=float).
    # TODO: Print PASS or FAIL for five policies: bias_pass is True, drift below
    # TODO: 0.25 (0.0 so far), a non-empty hash, not retired, a recent audit date.
    # TODO: If one fails, close conn and raise RuntimeError: the model must stay in
    # TODO: staging. Only if all pass, await registry.promote_model(name=...,
    # TODO: version=model_version.version, target_stage="production", reason=...).
    # TODO: Return conn, registry, model_version.
    ____


conn, registry, model_version = asyncio.run(register_in_governance())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Deploy via Nexus with PactGovernedAgent + DriftMonitor
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 5: Governed Deployment + Drift Monitoring")
print(f"{'=' * 70}\n")

# TODO: Define a YAML org with two departments: fraud_ops (fraud_ops_lead has
# TODO: "heads: fraud_ops") and compliance (compliance_lead has
# TODO: "heads: compliance"). fraud_agent reports to fraud_ops_lead, and
# TODO: audit_agent to compliance_lead; both have agent: true.
# TODO: Clearances: fraud_ops_lead secret, fraud_agent confidential,
# TODO: compliance_lead top_secret, audit_agent secret. Compartments to share
# TODO: out: transaction_data, model_predictions, model_weights, audit_logs.
capstone_org_yaml = ____

# TODO: Write to temp, load, compile, build GovernanceEngine.
cap_file = ____
____
cap_loaded = ____
# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
# TODO: Pass store_backend="sqlite" and store_url=str(audit_db) to
# TODO: GovernanceEngine.
cap_engine = ____
cap_compiled = ____

# TODO: cap_roles maps node.node_id -> address for each entry of
# TODO: cap_compiled.nodes that has a role_definition and is not vacant.
cap_roles = ____
____

# TODO: level_map maps "confidential", "secret" and "top_secret" to
# TODO: ConfidentialityLevel values.
level_map = ____

# TODO: Grant the four role clearances on cap_engine.
____

# TODO: Set envelope for fraud_agent: predict_fraud, get_model_info, log_prediction.
fraud_env = ____
____

# TODO: Set envelope for audit_agent: run_audit, read_model_card,
# TODO: read_drift_status, generate_report.
audit_env = ____
____

# TODO: Wrap fraud_agent and audit_agent in PactGovernedAgent.
governed_fraud = ____
governed_audit = ____

print(f"Fraud agent: clearance={governed_fraud.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_fraud.context.allowed_actions)}")
print(f"Audit agent: clearance={governed_audit.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_audit.context.allowed_actions)}")


async def deploy_and_monitor():
    # TODO: server = InferenceServer(registry, cache_size=5), then
    # TODO: await server.warm_cache(["capstone_fraud_regulated"]).
    # TODO: monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001).
    # TODO: await monitor.set_reference_data(model_name="capstone_fraud_regulated",
    # TODO: reference_data=<X_train_all[:2000] as a polars DataFrame with
    # TODO: schema=feature_names>, feature_columns=feature_names).
    # TODO: report = await monitor.check_drift("capstone_fraud_regulated",
    # TODO: <X_test_all[:500] as a DataFrame>). Print
    # TODO: report.overall_drift_detected and the entry of report.feature_results
    # TODO: with the largest psi. Return server, monitor.
    ____


server, monitor = asyncio.run(deploy_and_monitor())


async def score_transaction(row: str) -> dict:
    """Ask PACT first, then score one row of the test set."""
    # TODO: verdict = cap_engine.verify_action(cap_roles["fraud_agent"],
    # TODO: "predict_fraud"). If verdict.level is not "auto_approved", return
    # TODO: {"allowed": False, "reason": verdict.reason}.
    # TODO: Otherwise result = await server.predict(model_name=..., features={...})
    # TODO: with X_test_all[int(row)] under feature_names, plus "transaction_id".
    # TODO: Return {"allowed": True, "prediction": result.prediction}.
    ____


# TODO: Create app = Nexus() and register the function with
# TODO: app.register_handler("score_transaction", score_transaction,
# TODO: description=...).
app = ____
____
# The server is not started here. We call the same function directly instead.
print(f"\nRoute once app.start() runs: POST /workflows/score_transaction/execute")
test_call = asyncio.run(score_transaction("0"))
print(f"Test call: {test_call}")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Compliance checklist — practice JSON attestation + audit report
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 6: Compliance Audit — End-to-End Attestation")
print(f"{'=' * 70}\n")

# TODO: Verify audit_agent governance check via cap_engine.verify_action.
audit_verdict = ____
print(f"Audit agent governance check: {audit_verdict.level}")

# TODO: Test the protection of customer data. Build a CONFIDENTIAL KnowledgeItem
# TODO: named raw_transactions, owned by fraud_ops_lead, with the compartment
# TODO: transaction_data. Then access = cap_engine.check_access(<address of
# TODO: audit_agent>, raw_transactions, TrustPosture.SUPERVISED). Another department
# TODO: asks here, so PACT should refuse.
raw_transactions = ____
access = ____
print(f"Audit agent reads raw transactions: {'ALLOW' if access.allowed else 'DENY'}")
print(f"  {access.reason}")

# TODO: audit_ok, audit_problem = cap_engine.verify_audit_integrity()
audit_ok, audit_problem = ____
audit_entries = count_audit_entries(audit_db)
# An empty trail also passes the integrity check, but it proves nothing
trail_ok = audit_ok and audit_entries > 0

# More evidence, each taken from what this program did:
# PACT refuses an action that is not in the envelope
refused = cap_engine.verify_action(cap_roles["fraud_agent"], "modify_model")
envelope_ok = refused.level == "blocked"
# The drift monitor has stored at least one check of the deployed model
drift_log = asyncio.run(monitor.get_drift_history("capstone_fraud_regulated"))
drift_ok = len(drift_log) > 0
# The model reads the PCA features and the amount, and nothing else
inputs_ok = all(f == "amount" or f.startswith("v") for f in feature_names)
# Every AI agent reports to a role
org_roles = cap_loaded.org_definition.roles
leads_ok = all(r.reports_to_role_id for r in org_roles if r.agent_id)
print(f"Envelope refuses modify_model: {envelope_ok}, drift checked: {drift_ok}")
print(f"Only expected inputs: {inputs_ok}, every agent has a lead: {leads_ok}")


def status(evidence: bool, text: str) -> str:
    """One checklist line: COMPLIANT only if the evidence is there."""
    return f"{'COMPLIANT' if evidence else 'NON_COMPLIANT'} - {text}"


# TODO: Build the attestation dict. Every claim must describe the model that you
# TODO: deployed, not the federated one from Task 1. Top-level keys and parts:
# TODO:   attestation_id, timestamp, system
# TODO:   scope: say that this is a practice document, not a legal certificate
# TODO:   model: name, version, type, training_method
# TODO:   privacy: federated_learning and differential_privacy (both False here),
# TODO:     note (say what Task 1 tested), tested_epsilon_one_prediction and
# TODO:     tested_epsilon_all_test_predictions (test_epsilon)
# TODO:   fairness: demographic_parity_gap (deployed_gap), threshold, status
# TODO:     ("PASS" or "FAIL")
# TODO:   robustness: fgsm_asr_eps01, and certified_robustness, a dict with
# TODO:     certified_percentage
# TODO:   governance: audit_trail_integrity (audit_ok) and audit_entries
# TODO:   compliance: "EU AI Act", "MAS TRM", "PDPA" and "SG AI Verify", each a
# TODO:     dict of {requirement: status(evidence, text)}. Never write True by
# TODO:     hand: use the evidence from above. trail_ok shows record-keeping,
# TODO:     envelope_ok and drift_ok risk management, inputs_ok the PDPA requirement
# TODO:     "Purpose Limitation", "not access.allowed" the PDPA requirement
# TODO:     "Protection", and leads_ok accountability
# TODO:   deployment: what is running
# TODO:   overall_verdict: "COMPLIANT" to begin with
# TODO: Pass status(False, ...) for anything you did not build. For example, no
# TODO: person reviews flagged transactions yet (EU AI Act Art 14).
attestation = ____

# TODO: Walk attestation['compliance'] and flip overall_verdict if any
# TODO: article string contains 'NON_COMPLIANT'.
____

print(f"=== Machine-Readable JSON Attestation ===")
print(json.dumps(attestation, indent=2, default=str))

print(f"\n{'=' * 70}")
print(f"  HUMAN-READABLE AUDIT REPORT")
print(f"  Attestation: {attestation['attestation_id']}")
print(f"  Date: {attestation['timestamp']}")
print(f"{'=' * 70}")

print(f"\n1. MODEL IDENTITY")
print(f"   Name: {attestation['model']['name']} v{attestation['model']['version']}")
print(f"   Type: {attestation['model']['type']}")
print(f"   Training: {attestation['model']['training_method']}")

print(f"\n2. PRIVACY")
print(f"   Federated learning: {attestation['privacy']['federated_learning']}")
print(f"   Differential privacy: {attestation['privacy']['differential_privacy']}")
print(f"   {attestation['privacy']['note']}")

print(f"\n3. FAIRNESS ASSESSMENT")
print(f"   Bias audit: {attestation['fairness']['status']}")
print(
    f"   Demographic parity gap: {attestation['fairness']['demographic_parity_gap']:.4f}"
)

print(f"\n4. ROBUSTNESS")
print(f"   Adversarial training: YES")
print(f"   FGSM ASR (eps=0.1): {attestation['robustness']['fgsm_asr_eps01']:.4f}")
print(
    f"   Certified at R={target_radius}: {attestation['robustness']['certified_robustness']['certified_percentage']:.2%}"
)

print(f"\n5. GOVERNANCE")
print(f"   PACT governed: {'YES' if envelope_ok else 'NO'}")
print(
    f"   Audit trail integrity: {'VALID' if attestation['governance']['audit_trail_integrity'] else 'BROKEN'}"
)
print(f"   Audit entries: {attestation['governance']['audit_entries']}")
print(f"   Frozen context: YES")

print(f"\n6. COMPLIANCE CHECKLIST")
for reg, articles in attestation["compliance"].items():
    compliant_count = sum(
        1 for s in articles.values() if "COMPLIANT" in s and "NON" not in s
    )
    total = len(articles)
    print(f"   {reg}: {compliant_count}/{total} items met")
    for name, line in articles.items():
        if "NON_COMPLIANT" in line:
            print(f"     Gap: {name}: {line}")

print(f"\n{'=' * 70}")
print(f"  OVERALL VERDICT: {attestation['overall_verdict']}")
print(f"  An honest report shows its gaps. Closing them is the next piece of work.")
print(f"{'=' * 70}")

print(f"\n=== Platform Stack ===")
print(
    f"""
  Layer 6: Compliance   Checklist + JSON attestation (practice)
  Layer 5: Nexus        One registered handler; app.start() would serve it
  Layer 4: PACT         D/T/R governance, envelopes, clearance, audit trail
  Layer 3: Robustness   FGSM training + randomised smoothing certificates
  Layer 2: Privacy      Federated learning + noisy predictions (tested only)
  Layer 1: ML           InferenceServer + DriftMonitor + ModelRegistry

  This is a small working model of a regulated AI system. A real one also needs
  human review, security testing, and a legal assessment.
"""
)

# TODO: Close the database with asyncio.run(conn.close()), then delete cap_file.
# In a notebook, write await conn.close() instead of asyncio.run(...).
____
____

print("--- Exercise 8 (CAPSTONE) complete: regulated AI system end-to-end ---")
print("  Module 10 complete: AI governance, safety, and enterprise at scale")
