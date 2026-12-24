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

feature_cols = [c for c in fraud_data.columns if c.startswith("v")]
X = fraud_data.select(feature_cols + ["amount"]).to_numpy()
y = fraud_data["is_fraud"].to_numpy()
feature_names = feature_cols + ["amount"]


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Federated learning with 3 virtual bank clients + DP
# ══════════════════════════════════════════════════════════════════════

print(f"{'=' * 70}")
print(f"  TASK 1: Federated Learning with Differential Privacy")
print(f"{'=' * 70}\n")

# Partition data into 3 virtual bank clients (non-IID by amount)
sorted_indices = np.argsort(fraud_data["amount"].to_numpy())
n = len(sorted_indices)
n_per_client = n // 3

client_indices = {
    "bank_sg": sorted_indices[:n_per_client],
    "bank_my": sorted_indices[n_per_client : 2 * n_per_client],
    "bank_id": sorted_indices[2 * n_per_client :],
}

client_data = {}
for name, idx in client_indices.items():
    X_c, y_c = X[idx], y[idx]
    # Split each client into train/test
    X_tr, X_te, y_tr, y_te = train_test_split(X_c, y_c, test_size=0.2, random_state=42)
    client_data[name] = {
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
    }
    print(f"  {name}: {len(y_tr)} train, {len(y_te)} test, fraud_rate={y_c.mean():.4%}")

# Global test set
X_train_all, X_test_all, y_train_all, y_test_all = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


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
    rng = np.random.default_rng(42)

    # Each round trains a larger local model; only the last round's are used
    local_models = {}

    for round_num in range(1, n_rounds + 1):
        round_models = {}
        for name, data in client_data.items():
            model = GradientBoostingClassifier(
                n_estimators=min(40, 20 * round_num),  # Progressive training, capped
                max_depth=3,
                random_state=42 + round_num,
                subsample=0.8,  # Each tree sees 80% of the rows
            )
            model.fit(data["X_train"], data["y_train"])
            round_models[name] = model
        local_models = round_models

    # Create federated ensemble by averaging predictions
    class FederatedEnsemble:
        """Ensemble that averages predictions from client models with DP noise."""

        def __init__(self, models, clip_norm, sigma, rng):
            self.models = models
            self.clip_norm = clip_norm
            self.sigma = sigma
            self.rng = rng
            self.classes_ = np.array([0, 1])

        def predict_proba(self, X):
            probas = []
            for model in self.models.values():
                p = model.predict_proba(X)
                # Clip contribution per client
                p_norm = np.linalg.norm(p, axis=1, keepdims=True)
                scale = np.minimum(1.0, self.clip_norm / (p_norm + 1e-10))
                p_clipped = p * scale
                probas.append(p_clipped)

            # Average and add Gaussian noise for DP
            avg_proba = np.mean(probas, axis=0)
            noise = self.rng.normal(0, self.sigma * self.clip_norm, avg_proba.shape)
            noisy_proba = avg_proba + noise

            # Renormalise to valid probabilities
            noisy_proba = np.clip(noisy_proba, 0, 1)
            row_sums = noisy_proba.sum(axis=1, keepdims=True)
            noisy_proba = noisy_proba / (row_sums + 1e-10)

            return noisy_proba

        def predict(self, X):
            return np.argmax(self.predict_proba(X), axis=1)

    ensemble = FederatedEnsemble(local_models, clip_norm, sigma, rng)
    return ensemble


def prediction_epsilon(n_predictions: int, sigma: float, n_clients: int) -> float:
    """Privacy budget (delta = 1e-5) for hiding one client, after n predictions.

    Swapping one client's data moves the average of n_clients clipped probability
    rows by at most sqrt(2) / n_clients times the clip norm.
    """
    shift = np.sqrt(2) / n_clients
    rho = n_predictions * shift**2 / (2 * sigma**2)
    return float(rho + 2 * np.sqrt(rho * np.log(1e5)))


# Train the federated model; noise is added to every prediction it makes
fed_model = fedavg_dp_train(client_data, n_rounds=3, clip_norm=1.0, sigma=1.0)

# Call predict_proba only once. Every call adds new noise and uses up more budget.
fed_rows = fed_model.predict_proba(X_test_all)
fed_pred = np.argmax(fed_rows, axis=1)
fed_proba = fed_rows[:, 1]
fed_acc = accuracy_score(y_test_all, fed_pred)
fed_auc = roc_auc_score(y_test_all, fed_proba)

# Centralized baseline for comparison
centralized = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
centralized.fit(X_train_all, y_train_all)
cent_acc = accuracy_score(y_test_all, centralized.predict(X_test_all))
cent_auc = roc_auc_score(y_test_all, centralized.predict_proba(X_test_all)[:, 1])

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

# Compute per-segment metrics for bias audit
amount_test = X_test_all[:, -1]
segments = {
    "low_value": amount_test < np.percentile(amount_test, 33),
    "mid_value": (amount_test >= np.percentile(amount_test, 33))
    & (amount_test < np.percentile(amount_test, 66)),
    "high_value": amount_test >= np.percentile(amount_test, 66),
}

print(f"Bias audit of the federated model (per amount segment):")
print(f"{'Segment':<15} {'N':>6} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Pos Rate':>10}")
print("-" * 60)

bias_pass = True
pos_rates = []
for seg_name, mask in segments.items():
    seg_y = y_test_all[mask]
    seg_pred = fed_pred[mask]

    if len(np.unique(seg_y)) < 2:
        print(
            f"{seg_name:<15} {mask.sum():>6} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>10}"
        )
        continue

    prec = precision_score(seg_y, seg_pred, zero_division=0)
    rec = recall_score(seg_y, seg_pred, zero_division=0)
    f1 = f1_score(seg_y, seg_pred, zero_division=0)
    pos_rate = seg_pred.mean()
    pos_rates.append(pos_rate)

    print(
        f"{seg_name:<15} {mask.sum():>6} {prec:>8.4f} {rec:>8.4f} {f1:>8.4f} {pos_rate:>10.4f}"
    )

if len(pos_rates) >= 2:
    max_gap = max(pos_rates) - min(pos_rates)
    print(
        f"\nDemographic parity gap: {max_gap:.4f} ({'PASS' if max_gap <= 0.05 else 'FAIL'})"
    )
    if max_gap > 0.05:
        bias_pass = False

# Model card summary
model_card = {
    "model_name": "capstone_fraud_federated_dp",
    "version": "1.0.0",
    "type": "Federated GBM ensemble, noise on every prediction (sigma=1.0)",
    "intended_use": "Fraud screening for ASEAN banking consortium",
    "metrics": {
        "accuracy": fed_acc,
        "auc_roc": fed_auc,
        "dp_epsilon_one_prediction": dp_epsilon,
    },
    "bias_audit": "PASS" if bias_pass else "FAIL",
    "limitations": [
        "Federated training with non-IID partitions (by transaction amount)",
        "Prediction noise hides most of the fraud signal",
        "PCA-transformed features limit post-hoc explainability",
    ],
}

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

# Train the model that the adversarial examples are made against
adv_model = GradientBoostingClassifier(n_estimators=30, max_depth=4, random_state=42)
adv_model.fit(X_train_all, y_train_all)


def fgsm_attack(model, X_samples, y_samples, epsilon):
    """FGSM via numerical gradient approximation.

    A tree model does not react to tiny steps, so measure the slope over the
    distance the attack may move.
    """
    delta = epsilon
    n_features = X_samples.shape[1]
    gradients = np.zeros_like(X_samples)

    for i in range(n_features):
        X_plus = X_samples.copy()
        X_minus = X_samples.copy()
        X_plus[:, i] += delta
        X_minus[:, i] -= delta

        prob_plus = model.predict_proba(X_plus)
        prob_minus = model.predict_proba(X_minus)

        for j in range(len(y_samples)):
            tc = int(y_samples[j])
            loss_plus = -np.log(np.clip(prob_plus[j, tc], 1e-10, 1.0))
            loss_minus = -np.log(np.clip(prob_minus[j, tc], 1e-10, 1.0))
            gradients[j, i] = (loss_plus - loss_minus) / (2 * delta)

    return X_samples + epsilon * np.sign(gradients)


def pick_rows(labels: np.ndarray, n_fraud: int, n_genuine: int) -> np.ndarray:
    """Positions of the first n_fraud fraud rows and n_genuine genuine rows.

    Fraud is so rare that the first few hundred rows hold almost none.
    """
    return np.concatenate(
        [np.where(labels == 1)[0][:n_fraud], np.where(labels == 0)[0][:n_genuine]]
    )


# Generate adversarial training examples
adv_rows = pick_rows(y_train_all, n_fraud=200, n_genuine=300)
X_adv = fgsm_attack(
    adv_model, X_train_all[adv_rows], y_train_all[adv_rows], epsilon=0.1
)

# Retrain with augmented data
X_robust = np.vstack([X_train_all, X_adv])
y_robust = np.concatenate([y_train_all, y_train_all[adv_rows]])

robust_model = GradientBoostingClassifier(n_estimators=30, max_depth=4, random_state=42)
robust_model.fit(X_robust, y_robust)

robust_acc = accuracy_score(y_test_all, robust_model.predict(X_test_all))
robust_auc = roc_auc_score(y_test_all, robust_model.predict_proba(X_test_all)[:, 1])

# Measure adversarial robustness
test_rows = pick_rows(y_test_all, n_fraud=50, n_genuine=450)
X_eval, y_eval = X_test_all[test_rows], y_test_all[test_rows]
X_adv_test = fgsm_attack(robust_model, X_eval, y_eval, epsilon=0.1)
clean_preds = robust_model.predict(X_eval)
adv_preds = robust_model.predict(X_adv_test)
correct_mask = clean_preds == y_eval
asr = (adv_preds[correct_mask] != y_eval[correct_mask]).sum() / correct_mask.sum()

print(f"Adversarial training results:")
print(f"  Clean accuracy: {robust_acc:.4f} (baseline: {cent_acc:.4f})")
print(f"  Clean AUC:      {robust_auc:.4f} (baseline: {cent_auc:.4f})")
print(f"  FGSM ASR (eps=0.1): {asr:.4f}")

# The bias audit in Task 2 covered the federated model. Repeat it for this one.
deployed_pred = robust_model.predict(X_test_all)
deployed_rates = [float(deployed_pred[mask].mean()) for mask in segments.values()]
deployed_gap = max(deployed_rates) - min(deployed_rates)
bias_pass = deployed_gap <= 0.05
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

# Certified robustness via randomised smoothing
rng_smooth = np.random.default_rng(42)
n_certify = 20
certify_rows = pick_rows(y_test_all, n_fraud=10, n_genuine=10)
n_noise_samples = 200
sigma = 0.25
target_radius = 0.1
target_prob = 0.95

certified_count = 0
for i in certify_rows:
    noise = rng_smooth.normal(0, sigma, (n_noise_samples, X_test_all.shape[1]))
    X_noisy = X_test_all[i].reshape(1, -1) + noise
    preds = robust_model.predict(X_noisy)
    classes, counts = np.unique(preds, return_counts=True)
    vote = classes[np.argmax(counts)]

    # 95% lower bound on the true share of votes (Clopper-Pearson, Exercise 5)
    p_lower = beta.ppf(0.05, counts.max(), n_noise_samples - counts.max() + 1)
    # Count a certificate only if the vote is also right
    if vote == y_test_all[i] and p_lower > 0.5:
        radius = sigma * norm.ppf(p_lower)
        if radius >= target_radius:
            certified_count += 1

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
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()

    registry = ModelRegistry(conn)

    model_bytes = pickle.dumps(robust_model)
    # Hash the data the model was trained on, not the model
    training_hash = hashlib.sha256(X_robust.tobytes() + y_robust.tobytes()).hexdigest()[
        :16
    ]

    signature = ModelSignature(
        input_schema=FeatureSchema(
            name="fraud_capstone_input",
            features=[FeatureField(name=f, dtype="float64") for f in feature_names],
            entity_id_column="transaction_id",
        ),
        output_columns=["is_fraud", "fraud_probability"],
        output_dtypes=["int64", "float64"],
        model_type="classifier",
    )

    model_version = await registry.register_model(
        name="capstone_fraud_regulated",
        artifact=model_bytes,
        metrics=[
            MetricSpec(name="accuracy", value=robust_acc),
            MetricSpec(name="auc_roc", value=robust_auc),
            MetricSpec(name="fgsm_asr_01", value=float(asr)),
            MetricSpec(name="certified_pct", value=float(certified_pct)),
            MetricSpec(name="demographic_parity_gap", value=deployed_gap),
        ],
        signature=signature,
    )

    print(f"Model registered: {model_version.name} v{model_version.version}")
    print(f"  Stage: {model_version.stage}")
    print(f"  Training data hash: {training_hash}")
    print(f"  Artefact size: {len(model_bytes):,} bytes")

    # Check the compliance policies before the model may go to production
    model_metadata = {
        "model_id": "capstone_fraud_regulated",
        "compliance_status": "COMPLIANT" if bias_pass else "PENDING",
        "drift_psi_latest": 0.0,
        "training_data_hash": training_hash,
        "retirement_status": "ACTIVE",
        "last_audit_at": datetime.now().isoformat(),
    }

    policies = [
        ("Compliance status", model_metadata["compliance_status"] == "COMPLIANT"),
        ("Drift threshold", model_metadata["drift_psi_latest"] < 0.25),
        ("Data provenance", bool(model_metadata["training_data_hash"])),
        ("Not retired", model_metadata["retirement_status"] != "RETIRED"),
        ("Recent audit", bool(model_metadata["last_audit_at"])),
    ]

    print(f"\nCompliance policy verdicts:")
    all_pass = True
    for policy_name, passed in policies:
        marker = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{marker}] {policy_name}")
    print(f"  Overall: {'APPROVED' if all_pass else 'BLOCKED'}")
    if not all_pass:
        await conn.close()
        raise RuntimeError("A policy failed: the model stays in staging. Stop here.")

    await registry.promote_model(
        name="capstone_fraud_regulated",
        version=model_version.version,
        target_stage="production",
        reason="Capstone: all compliance policies passed",
    )
    print(f"  Promoted to production")

    return conn, registry, model_version


conn, registry, model_version = asyncio.run(register_in_governance())


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Deploy via Nexus with PactGovernedAgent + DriftMonitor
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"  TASK 5: Governed Deployment + Drift Monitoring")
print(f"{'=' * 70}\n")

# PACT governance
capstone_org_yaml = """
org_id: capstone_regulated
name: "Capstone Regulated AI System"

departments:
  - id: fraud_ops
    name: "Fraud Operations"
  - id: compliance
    name: "Compliance"

roles:
  - id: fraud_ops_lead
    name: "Fraud Operations Lead"
    heads: fraud_ops

  - id: fraud_agent
    name: "Fraud Detection Agent"
    reports_to: fraud_ops_lead
    agent: true

  - id: compliance_lead
    name: "Chief Compliance Officer"
    heads: compliance

  - id: audit_agent
    name: "Compliance Audit Agent"
    reports_to: compliance_lead
    agent: true

clearances:
  - role: fraud_ops_lead
    level: secret
    compartments: [transaction_data, model_predictions, model_weights, audit_logs]
  - role: fraud_agent
    level: confidential
    compartments: [transaction_data, model_predictions]
  - role: compliance_lead
    level: top_secret
    compartments: [transaction_data, model_predictions, model_weights, audit_logs]
  - role: audit_agent
    level: secret
    compartments: [model_predictions, audit_logs]
"""

cap_file = Path(tempfile.mktemp(suffix=".yaml"))
cap_file.write_text(capstone_org_yaml)
cap_loaded = load_org_yaml(str(cap_file))
# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
cap_engine = GovernanceEngine(
    cap_loaded.org_definition,
    store_backend="sqlite",
    store_url=str(audit_db),
)
cap_compiled = compile_org(cap_loaded.org_definition)

cap_roles = {}
for addr, node in cap_compiled.nodes.items():
    if node.role_definition is not None and not node.is_vacant:
        cap_roles[node.node_id] = addr

level_map = {
    "confidential": ConfidentialityLevel.CONFIDENTIAL,
    "secret": ConfidentialityLevel.SECRET,
    "top_secret": ConfidentialityLevel.TOP_SECRET,
}

for cs in cap_loaded.clearances:
    if cs.role_id in cap_roles:
        clearance = RoleClearance(
            role_address=cap_roles[cs.role_id],
            max_clearance=level_map[cs.level],
            compartments=frozenset(cs.compartments),
            granted_by_role_address="system_init",
        )
        cap_engine.grant_clearance(cap_roles[cs.role_id], clearance)

# Set envelopes
fraud_env = RoleEnvelope(
    id=f"env-{uuid.uuid4().hex[:8]}",
    defining_role_address=cap_roles["fraud_ops_lead"],
    target_role_address=cap_roles["fraud_agent"],
    envelope=ConstraintEnvelopeConfig(
        id="fraud-agent-envelope",
        operational=OperationalConstraintConfig(
            allowed_actions=["predict_fraud", "get_model_info", "log_prediction"],
        ),
        temporal=TemporalConstraintConfig(),
        data_access=DataAccessConstraintConfig(),
        communication=CommunicationConstraintConfig(),
    ),
)
cap_engine.set_role_envelope(fraud_env)

audit_env = RoleEnvelope(
    id=f"env-{uuid.uuid4().hex[:8]}",
    defining_role_address=cap_roles["compliance_lead"],
    target_role_address=cap_roles["audit_agent"],
    envelope=ConstraintEnvelopeConfig(
        id="audit-agent-envelope",
        operational=OperationalConstraintConfig(
            allowed_actions=[
                "run_audit",
                "read_model_card",
                "read_drift_status",
                "generate_report",
            ],
        ),
        temporal=TemporalConstraintConfig(),
        data_access=DataAccessConstraintConfig(),
        communication=CommunicationConstraintConfig(),
    ),
)
cap_engine.set_role_envelope(audit_env)

governed_fraud = PactGovernedAgent(
    engine=cap_engine, role_address=cap_roles["fraud_agent"]
)
governed_audit = PactGovernedAgent(
    engine=cap_engine, role_address=cap_roles["audit_agent"]
)

print(f"Fraud agent: clearance={governed_fraud.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_fraud.context.allowed_actions)}")
print(f"Audit agent: clearance={governed_audit.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_audit.context.allowed_actions)}")


# Deploy via InferenceServer
async def deploy_and_monitor():
    server = InferenceServer(registry, cache_size=5)
    await server.warm_cache(["capstone_fraud_regulated"])

    # DriftMonitor — reuse the capstone ConnectionManager
    # 29 features means 29 tests; a strict ks_threshold avoids false alarms
    monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001)
    ref_df = pl.DataFrame(X_train_all[:2000], schema=feature_names)
    await monitor.set_reference_data(
        model_name="capstone_fraud_regulated",
        reference_data=ref_df,
        feature_columns=feature_names,
    )

    # Check production traffic
    prod_data = X_test_all[:500]
    prod_df = pl.DataFrame(prod_data, schema=feature_names)
    drift_report = await monitor.check_drift("capstone_fraud_regulated", prod_df)
    print(
        f"\nDriftMonitor status: "
        f"drift={'YES' if drift_report.overall_drift_detected else 'NO'}"
    )
    if drift_report.feature_results:
        max_feat = max(drift_report.feature_results, key=lambda f: f.psi)
        print(f"  Max PSI: {max_feat.feature_name}={max_feat.psi:.4f}")

    return server, monitor


server, monitor = asyncio.run(deploy_and_monitor())


async def score_transaction(row: str) -> dict:
    """Ask PACT first, then score one row of the test set."""
    verdict = cap_engine.verify_action(cap_roles["fraud_agent"], "predict_fraud")
    if verdict.level != "auto_approved":
        return {"allowed": False, "reason": verdict.reason}
    values = X_test_all[int(row)]
    result = await server.predict(
        model_name="capstone_fraud_regulated",
        features={
            **{name: float(v) for name, v in zip(feature_names, values)},
            "transaction_id": f"TXN-{row}",
        },
    )
    return {"allowed": True, "prediction": result.prediction}


app = Nexus()
app.register_handler(
    "score_transaction", score_transaction, description="Score one transaction"
)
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

# Governance check for audit agent
audit_verdict = cap_engine.verify_action(cap_roles["audit_agent"], "run_audit")
print(f"Audit agent governance check: {audit_verdict.level}")

# Test the protection of customer data: another department asks for transactions
raw_transactions = KnowledgeItem(
    item_id="raw_transactions",
    classification=ConfidentialityLevel.CONFIDENTIAL,
    owning_unit_address=cap_roles["fraud_ops_lead"],
    compartments=frozenset(["transaction_data"]),
)
access = cap_engine.check_access(
    cap_roles["audit_agent"], raw_transactions, TrustPosture.SUPERVISED
)
print(f"Audit agent reads raw transactions: {'ALLOW' if access.allowed else 'DENY'}")
print(f"  {access.reason}")

audit_ok, audit_problem = cap_engine.verify_audit_integrity()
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


# Build attestation. Every claim describes the model that is deployed.
attestation = {
    "attestation_id": f"ATT-{uuid.uuid4().hex[:8]}",
    "timestamp": datetime.now().isoformat(),
    "scope": "Practice document for a course. Not legal advice or a certificate.",
    "system": "Capstone Regulated AI System",
    "model": {
        "name": "capstone_fraud_regulated",
        "version": model_version.version,
        "type": "Gradient boosting + adversarial training",
        "training_method": "Pooled data from all three banks, no DP",
    },
    "privacy": {
        "federated_learning": False,
        "differential_privacy": False,
        "note": "The federated model with DP (Task 1) was tested, not deployed",
        "tested_epsilon_one_prediction": dp_epsilon,
        "tested_epsilon_all_test_predictions": test_epsilon,
    },
    "fairness": {
        "bias_audit_conducted": True,
        "demographic_parity_gap": deployed_gap,
        "threshold": 0.05,
        "status": "PASS" if bias_pass else "FAIL",
    },
    "robustness": {
        "adversarial_training": True,
        "fgsm_asr_eps01": float(asr),
        "certified_robustness": {
            "method": "randomised_smoothing",
            "sigma": sigma,
            "target_radius": target_radius,
            "certified_percentage": float(certified_pct),
            "target_probability": target_prob,
            "status": "PASS" if certified_pct >= target_prob else "BELOW_TARGET",
        },
    },
    "governance": {
        "pact_governed": envelope_ok,
        "org_id": "capstone_regulated",
        "fraud_agent_clearance": str(governed_fraud.context.effective_clearance_level),
        "audit_agent_clearance": str(governed_audit.context.effective_clearance_level),
        "audit_trail_integrity": audit_ok,
        "audit_entries": audit_entries,
        "frozen_context": True,
    },
    "compliance": {
        "EU AI Act": {
            "Art 9 (Risk Management)": status(
                envelope_ok and drift_ok, "tested: PACT envelope and drift check"
            ),
            "Art 10 (Data Governance)": status(bias_pass, "bias gap within 0.05"),
            "Art 12 (Record-keeping)": status(
                trail_ok, "PACT audit trail kept and intact"
            ),
            "Art 13 (Transparency)": status(
                "deployed_model" in model_card, "model card covers this model"
            ),
            "Art 14 (Human Oversight)": status(
                False, "no person reviews a flagged transaction yet"
            ),
        },
        "MAS TRM": {
            "Risk management framework": status(
                envelope_ok, "tested: PACT blocks an action outside the envelope"
            ),
            "Audit records": status(trail_ok, "PACT audit trail kept and intact"),
            "System availability": status(
                False, "no uptime target or recovery plan yet"
            ),
        },
        "PDPA": {
            "Purpose Limitation": status(
                inputs_ok, "the model reads only PCA features and amount"
            ),
            "Protection": status(
                not access.allowed,
                "tested: PACT refuses raw transactions to another department",
            ),
        },
        "SG AI Verify": {
            "Accountability": status(leads_ok, "every agent reports to a named lead"),
            "Fairness": status(bias_pass, "bias gap within 0.05"),
            "Transparency": status(
                "deployed_model" in model_card, "model card covers this model"
            ),
        },
    },
    "deployment": {
        "inference_server": True,
        "nexus_handler": "score_transaction (registered, server not started)",
        "drift_monitoring": drift_ok,
        "psi_threshold": 0.2,
    },
    "overall_verdict": "COMPLIANT",
}

# Check if any non-compliant items
for reg, articles in attestation["compliance"].items():
    for art, status in articles.items():
        if "NON_COMPLIANT" in status:
            attestation["overall_verdict"] = "NON_COMPLIANT"
            break

# Print machine-readable JSON attestation
print(f"=== Machine-Readable JSON Attestation ===")
print(json.dumps(attestation, indent=2, default=str))

# Print human-readable audit report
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

# Clean up
asyncio.run(conn.close())
cap_file.unlink()

print("--- Exercise 8 (CAPSTONE) complete: regulated AI system end-to-end ---")
print("  Module 10 complete: AI governance, safety, and enterprise at scale")
