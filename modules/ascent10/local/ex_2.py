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

# Card transactions stand in for patient records here. The sample has far more
# fraud (10%) than the full data (0.5%), so that every client sees some.
# TODO: Take the first 200 fraud rows and the first 1,800 other rows, then concat
# TODO: and shuffle with sample(fraction=1.0, seed=42, shuffle=True).
fraud_fraud = ____
fraud_legit = ____
patients = ____

print("=== Credit Card Fraud Dataset (sampled for federated learning) ===")
print(f"Shape: {patients.shape}")
print(f"Fraud rate: {patients['is_fraud'].mean():.4%}")

# TODO: feature_names = the columns starting with "v", plus "amount" (last).
# TODO: X = those columns as NumPy, y = is_fraud as NumPy.
feature_names = ____
X = ____
# Give every feature mean 0 and standard deviation 1. Without this, amount is
# hundreds of times larger than the rest, and the privacy noise in Task 2 swamps
# the model. A real group of hospitals would have to agree on this scale without
# sharing data.
X = (X - X.mean(axis=0)) / X.std(axis=0)
y = ____
n = len(y)

# TODO: Partition into 3 clients whose data differ (non-IID): indices = the row
# TODO: order that sorts the amount column (np.argsort), cut into thirds.
# TODO: client_indices maps "hospital_a", "hospital_b", "hospital_c" to a third.
rng = np.random.default_rng(42)
indices = ____
n_per_client = ____

client_indices = ____

client_data = {}
# TODO: Build client_data[name] = (X[idx], y[idx]) and print sizes.
____


def train_local_model(
    X_local: np.ndarray, y_local: np.ndarray, start_weights: np.ndarray
) -> np.ndarray:
    """Train for a few steps from start_weights and return the new weights."""
    # TODO: Create LogisticRegression(max_iter=10, warm_start=True). With
    # TODO: warm_start, fit() continues from the weights already in the model.
    # TODO: Call set_model_weights(model, start_weights) (defined below), then fit.
    # TODO: Return np.concatenate([model.coef_.flatten(), model.intercept_]).
    ____


def fedavg(client_weights: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Federated averaging: weighted mean of client model parameters."""
    # TODO: Compute total_samples across all clients.
    # TODO: Initialise an aggregated zero vector matching weight shape.
    # TODO: Sum weights * (n_samples / total_samples) per client.
    ____


def set_model_weights(model: LogisticRegression, weights: np.ndarray) -> None:
    """Set logistic regression weights from a flat vector."""
    # TODO: model.coef_ = all but the last weight, as a copy with shape (1, n).
    # TODO: model.intercept_ = the last weight, as a copy with shape (1,).
    # TODO: model.classes_ = np.array([0, 1]).
    ____


# TODO: Run FedAvg for 3 rounds. Each round:
# TODO:   1. for each client's data, called X_c and y_c, run
# TODO:      train_local_model(X_c, y_c, global_weights)
# TODO:   2. pass a list of (weights, len(y_c)) pairs to fedavg() to get the new
# TODO:      global_weights
# TODO:   3. put them in a new LogisticRegression with set_model_weights, and
# TODO:      print its accuracy and AUC on (X, y). Call these two acc and auc;
# TODO:      the comparison below uses the last round's values.
n_rounds = 3
print(f"\n=== FedAvg Training ({n_rounds} rounds) ===")

global_weights = np.zeros(len(feature_names) + 1)  # +1 for the intercept
____

# TODO: Train a centralised baseline LogisticRegression on (X, y) and print
# TODO: its accuracy + AUC for comparison.
centralized = ____
____
cent_acc = ____
cent_auc = ____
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
    # TODO: If L2 norm exceeds max_norm, scale to max_norm.
    ____


def add_gaussian_noise(
    weights: np.ndarray, sensitivity: float, sigma: float
) -> np.ndarray:
    """Add calibrated Gaussian noise for (epsilon, delta)-DP."""
    # TODO: Draw noise with rng.normal(0, sigma * sensitivity, size=weights.shape)
    # TODO: (rng comes from Task 1) and add it to weights.
    ____


def moments_accountant(
    n_rounds: int,
    n_samples: int,
    client_size: int,
    sigma: float,
    delta: float = 1e-5,
) -> float:
    """Privacy budget epsilon for hiding whether one client took part."""
    # One client's clipped update moves the average by at most q * S, where q is
    # its share of all rows. The noise has standard deviation sigma * S.
    # TODO: Compute q = client_size / n_samples.
    # TODO: Return epsilon = sqrt(2*n_rounds*ln(1/delta)) * (q/sigma)
    # TODO: + n_rounds * q^2 / (2 * sigma^2).
    ____


def fedavg_dp(
    client_data: dict,
    n_rounds: int,
    clip_norm: float,
    sigma: float,
) -> tuple[np.ndarray, float]:
    """FedAvg with differential privacy (clipped updates + Gaussian noise)."""
    # TODO: Start global_weights as zeros, as in Task 1.
    # TODO: In each round, train each client with train_local_model, clip its
    # TODO: update (new weights minus global_weights) to clip_norm, average the
    # TODO: clipped updates with fedavg, add noise with add_gaussian_noise(
    # TODO: average, clip_norm, sigma), and add the result to global_weights.
    # TODO: Clip in every round, the first one included.
    # TODO: Then epsilon = moments_accountant(n_rounds, total rows, average rows
    # TODO: per client, sigma). Return global_weights, epsilon.
    ____


print(f"\n=== Differential Privacy Mechanism ===")
print(f"Components:")
print(f"  1. Clipping: each client's update has an L2 norm of at most S")
print(f"  2. Gaussian noise: N(0, sigma^2 * S^2) added to the average update")
print(f"  3. Moments accountant: tracks cumulative epsilon across rounds")

# TODO: Run fedavg_dp at sigma=1.0, clip_norm=1.0, n_rounds=5; report metrics.
dp_weights, eps = ____
dp_model = ____
____
dp_acc = ____
dp_auc = ____
print(
    f"\nDP-FedAvg (sigma=1.0): accuracy={dp_acc:.4f}, AUC={dp_auc:.4f}, epsilon={eps:.4f}"
)


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Privacy-utility trade-off at varying epsilon
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Privacy-Utility Trade-off ===")
print(f"{'Sigma':<10} {'Epsilon':<12} {'Accuracy':<12} {'AUC':<12}")
print("-" * 46)

# TODO: For each sigma, run fedavg_dp(n_rounds=3, clip_norm=1.0) n_repeats times
# TODO: and average the accuracy and the AUC. Append a dict with the keys sigma,
# TODO: epsilon, accuracy, auc to results, and print one row.
sigma_values = [0.1, 0.5, 1.0, 2.0]
results = []
n_repeats = 20  # The noise is random, so average the scores of 20 runs
____

print(f"\nInterpretation:")
print(f"  Low sigma (0.1) -> high epsilon: weak privacy, better scores")
print(f"  High sigma (2.0) -> lower epsilon: stronger privacy, worse scores")
print(f"  Many teams aim for epsilon of about 1 or less; no run here reaches it.")
print(f"  With only 3 clients, hiding one of them takes a lot of noise.")
print(f"  Centralized baseline: accuracy={cent_acc:.4f}, AUC={cent_auc:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: PACT governance — each client as PactGovernedAgent
# ══════════════════════════════════════════════════════════════════════

# TODO: Define a YAML org with 4 departments: aggregation, hospital_a,
# TODO: hospital_b, hospital_c. Each has one role that heads it (heads: <id>):
# TODO: aggregator, client_a, client_b, client_c. The clients have agent: true.
# TODO: Clearances: aggregator secret, with the compartment aggregated_weights;
# TODO: each client confidential, with its own local_data_X and local_weights_X.
fed_org_yaml = ____

# TODO: Write to temp file, load_org_yaml, compile_org, build GovernanceEngine.
fed_file = ____
____
fed_loaded = ____
fed_compiled = ____
fed_engine = ____

# TODO: Build fed_roles (role_id -> address), map the level names to
# TODO: ConfidentialityLevel values in level_map, and grant the clearances, as in
# TODO: Exercise 1.
fed_roles = ____
____

level_map = ____

____

# TODO: For each client role, set a RoleEnvelope allowing only train_local
# TODO: and submit_weights. Defining role is the aggregator.
____

print(f"\n=== PACT Federated Governance ===")
print(f"Each hospital has its own department and its own PactGovernedAgent.\n")

# TODO: Wrap each client_X in PactGovernedAgent and print clearance + compartments.
governed_clients = {}
____

# TODO: client_data_items maps "client_a" and "client_b" to a CONFIDENTIAL
# TODO: KnowledgeItem each, owned by that client's address. Then
# TODO: result = fed_engine.check_access(client_b's address, client_a's item,
# TODO: TrustPosture.SUPERVISED). It should be denied.
print(f"\nCross-client inspection tests:")
client_data_items = ____

# Client B tries to access Client A data
result = ____
print(
    f"  Client B -> Client A data: {'ALLOW' if result.allowed else 'DENY'} ({result.reason})"
)
print("  The hospitals are separate departments with no sharing policy between them.")
print("  That is why B is refused. Compartments matter only from SECRET upwards.")

# TODO: Build a SECRET KnowledgeItem owned by the aggregator, with the compartment
# TODO: aggregated_weights, and check that the aggregator can read it. SUPERVISED
# TODO: stops at CONFIDENTIAL, so use TrustPosture.DELEGATING here.
agg_item = ____
result = ____
print(f"  Aggregator -> aggregated weights: {'ALLOW' if result.allowed else 'DENY'}")

# TODO: Clean up temp YAML file.
____


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Deploy federated model via InferenceServer + DriftMonitor
# ══════════════════════════════════════════════════════════════════════


async def deploy_federated():
    """Register and deploy the DP-federated model."""
    # TODO: conn = ConnectionManager("sqlite:///:memory:"), then await
    # TODO: conn.initialize(). Close it at the end (try / finally).
    # TODO: registry = ModelRegistry(conn). Pick the entry of results whose
    # TODO: epsilon is closest to 1.0 and run fedavg_dp once more with its sigma
    # TODO: (n_rounds=3, clip_norm=1.0).
    # TODO: Put the weights in a new LogisticRegression, score it on (X, y), and
    # TODO: pickle it.
    # TODO: signature = ModelSignature(input_schema=FeatureSchema(name=...,
    # TODO: features=[FeatureField(name=f, dtype="float64") for f in
    # TODO: feature_names], entity_id_column="transaction_id"),
    # TODO: output_columns=[...], output_dtypes=[...], model_type="classifier").
    # TODO: await registry.register_model(name="federated_fraud_dp",
    # TODO: artifact=<pickled bytes>, metrics=[MetricSpec(name=..., value=...)],
    # TODO: signature=signature). Register the scores and epsilon of this model,
    # TODO: not the averages from Task 3.
    # TODO: server = InferenceServer(registry, cache_size=5), then
    # TODO: await server.warm_cache(["federated_fraud_dp"]) and
    # TODO: await server.predict(model_name=..., features={feature: value, ...,
    # TODO: "transaction_id": "TXN-TEST-001"}). Print result.prediction.
    # TODO: monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.001).
    # TODO: Use X[:1000] as the reference:
    # TODO: await monitor.set_reference_data(model_name=...,
    # TODO: reference_data=<polars DataFrame>, feature_columns=feature_names).
    # TODO: Copy X[1000:], add 1.0 to the last column (amount), await
    # TODO: monitor.check_drift(...) and print overall_drift_detected.
    ____


asyncio.run(deploy_federated())

print("\n--- Exercise 2 complete: federated learning with DP + PACT governance ---")
