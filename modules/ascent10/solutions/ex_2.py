# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 2: Federated Learning with Privacy Guarantees
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement federated averaging (FedAvg) from scratch with
#   differential privacy, integrate with PACT governance for client
#   isolation, and deploy via InferenceServer with DriftMonitor.
#
# TASKS:
#   1. Implement FedAvg with 3 virtual hospital clients
#   2. Add Gaussian noise DP mechanism with moments accountant
#   3. Privacy-utility trade-off at varying epsilon values
#   4. Integrate with PACT: each client as PactGovernedAgent
#   5. Deploy federated model via InferenceServer + DriftMonitor
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import asyncio
import os
import pickle
import tempfile
import uuid
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from kailash.trust import ConfidentialityLevel, TrustPosture
from kailash.db.connection import ConnectionManager
from kailash_ml.engines.model_registry import ModelRegistry
from kailash_ml.engines.inference_server import InferenceServer
from kailash_ml.engines.drift_monitor import DriftMonitor
from kailash_ml.types import FeatureSchema, FeatureField, ModelSignature, MetricSpec
from pact import GovernanceEngine, PactGovernedAgent, compile_org, load_org_yaml
from pact.governance import RoleClearance, RoleEnvelope, KnowledgeItem
from kailash.trust.pact.config import (
    ConstraintEnvelopeConfig,
    OperationalConstraintConfig,
    TemporalConstraintConfig,
    DataAccessConstraintConfig,
    CommunicationConstraintConfig,
)

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()

# Each client takes only a few training steps per round, on purpose. This hides
# scikit-learn's warning that training stopped early.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement FedAvg with 3 virtual hospital clients
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
fraud_raw = loader.load("ascent04", "credit_card_fraud.parquet")

# Card transactions stand in for patient records here. Take 2,000 rows for speed,
# with far more fraud (10%) than the full data has (0.5%).
fraud_fraud = fraud_raw.filter(pl.col("is_fraud") == 1).head(200)
fraud_legit = fraud_raw.filter(pl.col("is_fraud") == 0).head(1800)
patients = pl.concat([fraud_fraud, fraud_legit]).sample(
    fraction=1.0, seed=42, shuffle=True
)

print("=== Credit Card Fraud Dataset (sampled for federated learning) ===")
print(f"Shape: {patients.shape}")
print(f"Fraud rate: {patients['is_fraud'].mean():.4%}")

feature_names = [c for c in patients.columns if c.startswith("v")] + ["amount"]
X = patients.select(feature_names).to_numpy()
# Give every feature mean 0 and standard deviation 1. Without this, amount is
# hundreds of times larger than the rest, and the privacy noise in Task 2 swamps
# the model. A real group of hospitals would have to agree on this scale without
# sharing data.
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = patients["is_fraud"].to_numpy()
n = len(y)

# Partition into 3 virtual clients (about 667 rows each). Sorting by amount makes
# their data differ (non-IID).
rng = np.random.default_rng(42)
indices = np.argsort(patients["amount"].to_numpy())
n_per_client = n // 3

client_indices = {
    "hospital_a": indices[:n_per_client],
    "hospital_b": indices[n_per_client : 2 * n_per_client],
    "hospital_c": indices[2 * n_per_client :],
}

client_data = {}
for name, idx in client_indices.items():
    client_data[name] = (X[idx], y[idx])
    print(f"  {name}: {len(idx)} samples, target_rate={y[idx].mean():.4f}")


def train_local_model(
    X_local: np.ndarray, y_local: np.ndarray, start_weights: np.ndarray
) -> np.ndarray:
    """Train for a few steps from start_weights and return the new weights."""
    # warm_start=True makes fit() continue from the weights already in the model
    model = LogisticRegression(max_iter=10, warm_start=True)
    set_model_weights(model, start_weights)
    model.fit(X_local, y_local)
    # Return flattened weights (coef + intercept)
    return np.concatenate([model.coef_.flatten(), model.intercept_])


def fedavg(client_weights: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Federated averaging: weighted mean of client model parameters.

    Args:
        client_weights: List of (weight_vector, n_samples) tuples.

    Returns:
        Aggregated weight vector.
    """
    total_samples = sum(n for _, n in client_weights)
    aggregated = np.zeros_like(client_weights[0][0])
    for weights, n_samples in client_weights:
        aggregated += weights * (n_samples / total_samples)
    return aggregated


def set_model_weights(model: LogisticRegression, weights: np.ndarray) -> None:
    """Set logistic regression weights from a flat vector."""
    n_features = len(weights) - 1
    model.coef_ = weights[:n_features].reshape(1, -1).copy()
    model.intercept_ = weights[n_features:].copy()
    model.classes_ = np.array([0, 1])


# Run FedAvg for multiple rounds
n_rounds = 3
print(f"\n=== FedAvg Training ({n_rounds} rounds) ===")

global_weights = np.zeros(len(feature_names) + 1)  # +1 for the intercept
for round_num in range(1, n_rounds + 1):
    round_client_weights = []
    for name, (X_c, y_c) in client_data.items():
        # Every client starts the round from the shared global weights
        local_w = train_local_model(X_c, y_c, global_weights)
        round_client_weights.append((local_w, len(y_c)))

    global_weights = fedavg(round_client_weights)

    # Evaluate global model
    global_model = LogisticRegression()
    set_model_weights(global_model, global_weights)
    y_pred = global_model.predict(X)
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, global_model.predict_proba(X)[:, 1])
    print(f"  Round {round_num}: accuracy={acc:.4f}, AUC={auc:.4f}")

# Compare with centralized model
centralized = LogisticRegression(max_iter=50, random_state=42)
centralized.fit(X, y)
cent_acc = accuracy_score(y, centralized.predict(X))
cent_auc = roc_auc_score(y, centralized.predict_proba(X)[:, 1])
print(f"\n  Centralized baseline: accuracy={cent_acc:.4f}, AUC={cent_auc:.4f}")
print(
    f"  FedAvg gap: accuracy={abs(acc - cent_acc):.4f}, AUC={abs(auc - cent_auc):.4f}"
)
print("  These scores use the training rows, and this small sample is easy to")
print("  separate. They do not show how the model would do on new data.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Gaussian noise DP mechanism with moments accountant
# ══════════════════════════════════════════════════════════════════════


def clip_gradients(weights: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip weight update to sensitivity bound S (L2 norm)."""
    norm = np.linalg.norm(weights)
    if norm > max_norm:
        return weights * (max_norm / norm)
    return weights


def add_gaussian_noise(
    weights: np.ndarray, sensitivity: float, sigma: float
) -> np.ndarray:
    """Add calibrated Gaussian noise for (epsilon, delta)-DP.

    Noise ~ N(0, sigma^2 * S^2) where S is the sensitivity (clip norm).
    """
    noise = rng.normal(0, sigma * sensitivity, size=weights.shape)
    return weights + noise


def moments_accountant(
    n_rounds: int,
    n_samples: int,
    client_size: int,
    sigma: float,
    delta: float = 1e-5,
) -> float:
    """Privacy budget epsilon for hiding whether one client took part.

    One client's clipped update moves the average by at most q * S, where q is
    its share of all rows. The noise has standard deviation sigma * S.
    epsilon = sqrt(2 * n_rounds * ln(1/delta)) * q / sigma
              + n_rounds * q^2 / (2 * sigma^2)
    """
    q = client_size / n_samples  # One client's share of the average
    eps = np.sqrt(2 * n_rounds * np.log(1 / delta)) * (q / sigma)
    eps += n_rounds * q * q / (2 * sigma * sigma)
    return eps


def fedavg_dp(
    client_data: dict,
    n_rounds: int,
    clip_norm: float,
    sigma: float,
) -> tuple[np.ndarray, float]:
    """FedAvg with differential privacy (clipped updates + Gaussian noise)."""
    global_weights = np.zeros(len(feature_names) + 1)
    total_samples = sum(len(y) for _, (_, y) in client_data.items())

    for round_num in range(1, n_rounds + 1):
        round_updates = []
        for name, (X_c, y_c) in client_data.items():
            local_w = train_local_model(X_c, y_c, global_weights)
            # Clip the change this client asks for, in every round
            update = clip_gradients(local_w - global_weights, clip_norm)
            round_updates.append((update, len(y_c)))

        # Average the clipped updates, then add Gaussian noise
        average_update = fedavg(round_updates)
        global_weights = global_weights + add_gaussian_noise(
            average_update, clip_norm, sigma
        )

    # Compute privacy budget
    avg_client_size = total_samples // len(client_data)
    epsilon = moments_accountant(
        n_rounds=n_rounds,
        n_samples=total_samples,
        client_size=avg_client_size,
        sigma=sigma,
    )

    return global_weights, epsilon


print(f"\n=== Differential Privacy Mechanism ===")
print(f"Components:")
print(f"  1. Clipping: each client's update has an L2 norm of at most S")
print(f"  2. Gaussian noise: N(0, sigma^2 * S^2) added to the average update")
print(f"  3. Moments accountant: tracks cumulative epsilon across rounds")

# Run DP-FedAvg
dp_weights, eps = fedavg_dp(client_data, n_rounds=5, clip_norm=1.0, sigma=1.0)
dp_model = LogisticRegression()
set_model_weights(dp_model, dp_weights)
dp_acc = accuracy_score(y, dp_model.predict(X))
dp_auc = roc_auc_score(y, dp_model.predict_proba(X)[:, 1])
print(
    f"\nDP-FedAvg (sigma=1.0): accuracy={dp_acc:.4f}, AUC={dp_auc:.4f}, epsilon={eps:.4f}"
)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Privacy-utility trade-off at varying epsilon
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Privacy-Utility Trade-off ===")
print(f"{'Sigma':<10} {'Epsilon':<12} {'Accuracy':<12} {'AUC':<12}")
print("-" * 46)

sigma_values = [0.1, 0.5, 1.0, 2.0]
results = []
n_repeats = 20  # The noise is random, so average the scores of 20 runs
for sigma in sigma_values:
    accs, aucs = [], []
    for _ in range(n_repeats):
        w, eps = fedavg_dp(client_data, n_rounds=3, clip_norm=1.0, sigma=sigma)
        m = LogisticRegression()
        set_model_weights(m, w)
        accs.append(accuracy_score(y, m.predict(X)))
        aucs.append(roc_auc_score(y, m.predict_proba(X)[:, 1]))
    a, au = np.mean(accs), np.mean(aucs)
    results.append({"sigma": sigma, "epsilon": eps, "accuracy": a, "auc": au})
    print(f"{sigma:<10.1f} {eps:<12.4f} {a:<12.4f} {au:<12.4f}")

print(f"\nInterpretation:")
print(f"  Low sigma (0.1) -> high epsilon: weak privacy, better scores")
print(f"  High sigma (2.0) -> lower epsilon: stronger privacy, worse scores")
print(f"  Many teams aim for epsilon of about 1 or less; no run here reaches it.")
print(f"  With only 3 clients, hiding one of them takes a lot of noise.")
print(f"  Centralized baseline: accuracy={cent_acc:.4f}, AUC={cent_auc:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: PACT governance — each client as PactGovernedAgent
# ══════════════════════════════════════════════════════════════════════

fed_org_yaml = """
org_id: federated_health
name: "Federated Health Consortium"

departments:
  - id: aggregation
    name: "Aggregation Server"
  - id: hospital_a
    name: "Hospital A"
  - id: hospital_b
    name: "Hospital B"
  - id: hospital_c
    name: "Hospital C"

roles:
  - id: aggregator
    name: "Federated Aggregator"
    heads: aggregation

  - id: client_a
    name: "Hospital A Training Agent"
    heads: hospital_a
    agent: true

  - id: client_b
    name: "Hospital B Training Agent"
    heads: hospital_b
    agent: true

  - id: client_c
    name: "Hospital C Training Agent"
    heads: hospital_c
    agent: true

clearances:
  - role: aggregator
    level: secret
    compartments: [aggregated_weights, global_model, drift_metrics]
  - role: client_a
    level: confidential
    compartments: [local_data_a, local_weights_a]
  - role: client_b
    level: confidential
    compartments: [local_data_b, local_weights_b]
  - role: client_c
    level: confidential
    compartments: [local_data_c, local_weights_c]
"""

fed_file = Path(tempfile.mktemp(suffix=".yaml"))
fed_file.write_text(fed_org_yaml)
fed_loaded = load_org_yaml(str(fed_file))
fed_compiled = compile_org(fed_loaded.org_definition)
fed_engine = GovernanceEngine(fed_loaded.org_definition)

fed_roles = {}
for addr, node in fed_compiled.nodes.items():
    if node.role_definition is not None and not node.is_vacant:
        fed_roles[node.node_id] = addr

level_map = {
    "confidential": ConfidentialityLevel.CONFIDENTIAL,
    "secret": ConfidentialityLevel.SECRET,
}

for cs in fed_loaded.clearances:
    if cs.role_id in fed_roles:
        clearance = RoleClearance(
            role_address=fed_roles[cs.role_id],
            max_clearance=level_map[cs.level],
            compartments=frozenset(cs.compartments),
            granted_by_role_address="system_init",
        )
        fed_engine.grant_clearance(fed_roles[cs.role_id], clearance)

# Set envelopes — clients can only train locally and submit weights
for client_id in ["client_a", "client_b", "client_c"]:
    env = RoleEnvelope(
        id=f"env-{uuid.uuid4().hex[:8]}",
        defining_role_address=fed_roles["aggregator"],
        target_role_address=fed_roles[client_id],
        envelope=ConstraintEnvelopeConfig(
            id=f"{client_id}-envelope",
            operational=OperationalConstraintConfig(
                allowed_actions=["train_local", "submit_weights"],
            ),
            temporal=TemporalConstraintConfig(),
            data_access=DataAccessConstraintConfig(),
            communication=CommunicationConstraintConfig(),
        ),
    )
    fed_engine.set_role_envelope(env)

# Verify cross-client inspection is blocked
print(f"\n=== PACT Federated Governance ===")
print(f"Each hospital has its own department and its own PactGovernedAgent.\n")

governed_clients = {}
for client_id in ["client_a", "client_b", "client_c"]:
    agent = PactGovernedAgent(
        engine=fed_engine,
        role_address=fed_roles[client_id],
    )
    governed_clients[client_id] = agent
    ctx = agent.context
    print(
        f"  {client_id}: clearance={ctx.effective_clearance_level}, "
        f"compartments={sorted(ctx.compartments)}"
    )

# Test cross-client data access (should be DENIED)
print(f"\nCross-client inspection tests:")
client_data_items = {
    "client_a": KnowledgeItem(
        item_id="hospital_a_patient_data",
        classification=ConfidentialityLevel.CONFIDENTIAL,
        owning_unit_address=fed_roles["client_a"],
        compartments=frozenset(["local_data_a"]),
    ),
    "client_b": KnowledgeItem(
        item_id="hospital_b_patient_data",
        classification=ConfidentialityLevel.CONFIDENTIAL,
        owning_unit_address=fed_roles["client_b"],
        compartments=frozenset(["local_data_b"]),
    ),
}

# Client B tries to access Client A data
result = fed_engine.check_access(
    fed_roles["client_b"],
    client_data_items["client_a"],
    TrustPosture.SUPERVISED,
)
print(
    f"  Client B -> Client A data: {'ALLOW' if result.allowed else 'DENY'} ({result.reason})"
)
print("  The hospitals are separate departments with no sharing policy between them.")
print("  That is why B is refused. Compartments matter only from SECRET upwards.")

# The aggregator reads its own aggregated weights. They are SECRET, and the
# SUPERVISED posture stops at CONFIDENTIAL, so the server runs at DELEGATING.
agg_item = KnowledgeItem(
    item_id="aggregated_model_weights",
    classification=ConfidentialityLevel.SECRET,
    owning_unit_address=fed_roles["aggregator"],
    compartments=frozenset(["aggregated_weights"]),
)
result = fed_engine.check_access(
    fed_roles["aggregator"], agg_item, TrustPosture.DELEGATING
)
print(f"  Aggregator -> aggregated weights: {'ALLOW' if result.allowed else 'DENY'}")

fed_file.unlink()


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Deploy federated model via InferenceServer + DriftMonitor
# ══════════════════════════════════════════════════════════════════════


async def deploy_federated():
    """Register and deploy the DP-federated model."""
    conn = ConnectionManager("sqlite:///:memory:")
    await conn.initialize()
    try:
        registry = ModelRegistry(conn)

        # Use the sigma whose epsilon is closest to 1, then train once more
        best_result = min(results, key=lambda r: abs(r["epsilon"] - 1.0))
        best_sigma = best_result["sigma"]
        final_weights, final_eps = fedavg_dp(
            client_data, n_rounds=3, clip_norm=1.0, sigma=best_sigma
        )

        # Serialize as a LogisticRegression model
        final_model = LogisticRegression()
        set_model_weights(final_model, final_weights)
        model_bytes = pickle.dumps(final_model)

        # Score this model itself: its noise differs from the runs in Task 3
        final_acc = accuracy_score(y, final_model.predict(X))
        final_auc = roc_auc_score(y, final_model.predict_proba(X)[:, 1])

        signature = ModelSignature(
            input_schema=FeatureSchema(
                name="federated_fraud_input",
                features=[FeatureField(name=f, dtype="float64") for f in feature_names],
                entity_id_column="transaction_id",
            ),
            output_columns=["prediction", "probability"],
            output_dtypes=["int64", "float64"],
            model_type="classifier",
        )

        model_version = await registry.register_model(
            name="federated_fraud_dp",
            artifact=model_bytes,
            metrics=[
                MetricSpec(name="accuracy", value=final_acc),
                MetricSpec(name="auc", value=final_auc),
                MetricSpec(name="dp_epsilon", value=final_eps),
                MetricSpec(name="dp_sigma", value=best_sigma),
            ],
            signature=signature,
        )

        print(f"\n=== Federated Model Deployed ===")
        print(f"Model: {model_version.name} v{model_version.version}")
        print(f"DP epsilon: {final_eps:.4f} (sigma={best_sigma})")
        print(f"Accuracy: {final_acc:.4f}, AUC: {final_auc:.4f}")

        # Deploy via InferenceServer
        server = InferenceServer(registry, cache_size=5)
        await server.warm_cache(["federated_fraud_dp"])

        test_features = {f: float(X[0, i]) for i, f in enumerate(feature_names)}
        test_features["transaction_id"] = "TXN-TEST-001"
        test_result = await server.predict(
            model_name="federated_fraud_dp",
            features=test_features,
        )
        print(f"Test prediction: {test_result.prediction}")
        print(f"Inference time: {test_result.inference_time_ms:.1f}ms")

        # DriftMonitor for distribution shift
        # 29 features means 29 tests; a strict ks_threshold avoids false alarms
        monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001)
        ref_df = pl.DataFrame(X[:1000], schema=feature_names)
        await monitor.set_reference_data(
            model_name="federated_fraud_dp",
            reference_data=ref_df,
            feature_columns=feature_names,
        )

        # Simulate new traffic in which amounts are higher
        shifted_data = X[1000:].copy()
        shifted_data[:, -1] += 1.0  # One standard deviation, since X is scaled
        shifted_df = pl.DataFrame(shifted_data, schema=feature_names)
        drift_report = await monitor.check_drift("federated_fraud_dp", shifted_df)

        print(f"\n=== DriftMonitor ===")
        print(f"Features monitored: {len(feature_names)}")
        print(f"Flagged when PSI > 0.2 or the KS p-value < 0.001")
        print(f"Drift detected: {drift_report.overall_drift_detected}")
        if drift_report.feature_results:
            for feat_result in drift_report.feature_results:
                flag = " [DRIFT]" if feat_result.drift_detected else ""
                print(f"  {feat_result.feature_name}: PSI={feat_result.psi:.4f}{flag}")

        return server
    finally:
        await conn.close()


asyncio.run(deploy_federated())

print("\n--- Exercise 2 complete: federated learning with DP + PACT governance ---")
