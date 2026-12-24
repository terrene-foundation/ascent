# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 3: Privacy-Preserving ML and Data Minimisation
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement k-anonymity, membership inference attacks and
#   defences, synthetic data generation, and PACT-governed inference
#   with clearance-based access control.
#
# TASKS:
#   1. Implement k-anonymity on ICU patients — measure utility at k=5,10,50
#   2. Membership inference attack via shadow model
#   3. Defend with a smaller, simpler forest, measure AUC reduction
#   4. Generate synthetic data using Gaussian copula, verify properties
#   5. PACT-governed inference with GovernanceEngine checking permissions
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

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

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


def count_audit_entries(db_path: Path) -> int:
    """Number of records in an audit file. 0 means that nothing was recorded."""
    return len(SqliteAuditLog(str(db_path)).get_all_entries())


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement k-anonymity — generalise quasi-identifiers
# ══════════════════════════════════════════════════════════════════════

loader = ASCENTDataLoader()
patients = loader.load("ascent02", "icu_patients.parquet")

print("=== ICU Patient Dataset ===")
print(f"Shape: {patients.shape}")
print(f"Columns: {patients.columns}")
print(patients.head(5))


def generalise_age(age: float, bin_size: int) -> str:
    """Generalise age into bins (e.g., 25.4 -> '20-29' for bin_size=10)."""
    # TODO: Compute lower = int(age // bin_size) * bin_size and
    # TODO: upper = lower + bin_size - 1. Return f"{lower}-{upper}".
    ____


def apply_k_anonymity(
    df: pl.DataFrame,
    quasi_identifiers: list[str],
    age_bin_size: int,
    k: int,
) -> tuple[pl.DataFrame, dict]:
    """Apply k-anonymity by generalising quasi-identifiers."""
    # TODO: Drop direct identifier patient_id.
    # TODO: Generalise age via map_elements(..., return_dtype=pl.Utf8) into
    # TODO: age_group, then drop age.
    # TODO: Group by the quasi-identifiers (with age_group in place of age) and
    # TODO: count the records in each group. A group is an "equivalence class".
    # TODO: Suppress (anti-join) records in classes with count < k.
    # TODO: Return the DataFrame and a dict with the keys original_rows,
    # TODO: anonymised_rows, suppression_rate and equivalence_classes.
    ____


print(f"\n=== k-Anonymity Analysis ===")
print(f"Quasi-identifiers: age, gender")
print(f"Direct identifier removed: patient_id\n")

# TODO: Sweep k in [5, 10, 50] with bin_size = max(5, k // 2);
# TODO: print rows kept, suppression rate, equivalence class count.
k_values = [5, 10, 50]
____

print(f"\nTrade-off: a higher k gives stronger privacy, but costs detail (wider age")
print(f"groups) or rows (suppression).")
print(f"Singapore's PDPC suggests k=5 when de-identified data leaves the company.")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Membership inference attack via shadow model
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Membership Inference Attack ===")
print(f"Goal: determine whether a specific record was in the training set.")
print(
    f"Method: train shadow model, use confidence scores to train attack classifier.\n"
)

# The features are random numbers with no link to age. The model can only learn
# its training rows by heart, which makes the leak easy to see.
# TODO: features = rng.normal(0, 1, (n, 6)). labels = 1 where age is above the
# TODO: median age, else 0.
rng = np.random.default_rng(42)
n = patients.height
features = ____
median_age = ____
labels = ____

# TODO: Split data 50/50 into target_data vs shadow_data via train_test_split.
# TODO: Use random_state=42 here and in the two splits below.
X_target, X_shadow, y_target, y_shadow = ____

# TODO: Split target_data 50/50 again into train and holdout.
X_train, X_holdout, y_train, y_holdout = ____

# TODO: Train target_model = RandomForestClassifier(n_estimators=100,
# TODO: random_state=42) on (X_train, y_train).
target_model = ____
____

# TODO: Split shadow_data 50/50 into shadow_train + shadow_test.
X_shadow_train, X_shadow_test, y_shadow_train, y_shadow_test = ____
# TODO: Train shadow_model, with the same settings, on (X_shadow_train,
# TODO: y_shadow_train).
shadow_model = ____
____


def attack_features(probabilities: np.ndarray) -> np.ndarray:
    """Sort each row, so the attack sees how sure the model is, not which class."""
    return np.sort(probabilities, axis=1)


# TODO: Build attack training set, passing each result through attack_features():
# TODO:   members = predict_proba(X_shadow_train) (label=1)
# TODO:   non-members = predict_proba(X_shadow_test) (label=0)
# TODO: attack_X stacks the two (np.vstack); attack_y holds their labels.
shadow_train_probs = ____
shadow_test_probs = ____

attack_X = ____
attack_y = ____

# TODO: Fit attack_model = LogisticRegression(random_state=42) on (attack_X, attack_y).
attack_model = ____
____

# TODO: Apply the attack to the target model: predict_proba(X_train) (members, 1)
# TODO: vs predict_proba(X_holdout) (non-members, 0), again through
# TODO: attack_features(). Evaluate attack accuracy + AUC.
target_train_probs = ____
target_holdout_probs = ____

eval_X = ____
eval_y = ____

attack_preds = ____
attack_probs = ____

attack_acc = ____
attack_auc = ____

print(
    f"Target model accuracy: {accuracy_score(y_holdout, target_model.predict(X_holdout)):.4f}"
)
print(f"Membership inference attack:")
print(f"  Attack accuracy: {attack_acc:.4f} (random baseline = 0.5)")
print(f"  Attack AUC: {attack_auc:.4f}")
print(f"  {'Vulnerable!' if attack_auc > 0.6 else 'Reasonably private'}")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Defend with a smaller, simpler forest
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Defence: A Smaller, Simpler Forest ===")

# TODO: Build a defended model: RandomForestClassifier(n_estimators=50,
# TODO: max_depth=3, min_samples_leaf=10, random_state=42). Shallow trees cannot
# TODO: learn single rows by heart. Fit it on (X_train, y_train).
defended_model = ____
____

# TODO: Re-run the same attack_model on the defended model, through
# TODO: attack_features(), and compute its accuracy and AUC.
# TODO: model_acc = the defended model's accuracy on (X_holdout, y_holdout).
defended_train_probs = ____
defended_holdout_probs = ____

defended_eval_X = ____
defended_attack_probs = ____
defended_attack_preds = ____

defended_acc = ____
defended_auc = ____

model_acc = ____

print(f"Defended model accuracy: {model_acc:.4f} (0.5 is a coin toss: the features")
print(f"  are random, so neither model can predict new patients)")
print(f"Attack on defended model:")
print(f"  Attack accuracy: {defended_acc:.4f} (was {attack_acc:.4f})")
print(f"  Attack AUC: {defended_auc:.4f} (was {attack_auc:.4f})")
print(f"  AUC reduction: {attack_auc - defended_auc:.4f}")
print(f"\nRegularisation reduces overfitting, which reduces the gap between")
print(f"member and non-member confidence distributions -- making MI harder.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Synthetic data via Gaussian copula
# ══════════════════════════════════════════════════════════════════════

print(f"\n=== Synthetic Data Generation (Gaussian Copula) ===")


def fit_gaussian_copula(
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a Gaussian copula by estimating marginal CDFs and correlation."""
    # TODO: Step 1 - rank-normalise each column to uniform marginals (clip to [0.001, 0.999]).
    # TODO: Step 2 - probit transform via stats.norm.ppf -> standard normals.
    # TODO: Step 3 - compute corr_matrix via np.corrcoef on the normals.
    # TODO: Also compute marginal_means and marginal_stds for inverse transform.
    ____


def sample_gaussian_copula(
    n_samples: int,
    corr_matrix: np.ndarray,
    marginal_means: np.ndarray,
    marginal_stds: np.ndarray,
    generator: np.random.Generator,
) -> np.ndarray:
    """Generate synthetic data from fitted Gaussian copula."""
    # TODO: Sample from generator.multivariate_normal(zeros, corr_matrix,
    # TODO: size=n_samples).
    # TODO: Return normals * marginal_stds + marginal_means. This is right only
    # TODO: for columns that follow a normal curve, as ours do.
    ____


# TODO: Fit copula on first 200 rows of features; sample 200 synthetic rows,
# TODO: passing rng as the generator.
real_data = ____
corr_mat, means, stds = ____

synthetic_data = ____

print(f"Real data shape: {real_data.shape}")
print(f"Synthetic data shape: {synthetic_data.shape}")

print(f"\nMean comparison (real vs synthetic):")
# TODO: Print real vs synthetic mean for each of the first 6 features.
____

print(f"\nStd comparison (real vs synthetic):")
# TODO: Print real vs synthetic std for each of the first 6 features.
____

# TODO: Compare correlation matrices via mean absolute difference.
real_corr = ____
synth_corr = ____
corr_diff = ____
print(f"\nMean absolute correlation difference: {corr_diff:.4f}")
print(f"Correlation structure {'preserved' if corr_diff < 0.1 else 'divergent'}")

print(f"\nNo real row is copied into the synthetic data. That alone does not prove")
print(f"privacy: the averages and correlations still come from real people. A proof")
print(f"needs a method such as differential privacy (Exercise 2).")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: PACT-governed inference with clearance checking
# ══════════════════════════════════════════════════════════════════════

# TODO: Define a YAML org in the same shape as Exercise 1. Departments:
# TODO: ml_service (service_admin has "heads: ml_service") and data_governance
# TODO: (dpo has "heads: data_governance"). researcher, external_user and
# TODO: inference_agent (agent: true) report to service_admin.
# TODO: Clearances (level, compartments):
# TODO:   service_admin: secret, [patient_data, model_outputs, audit_logs]
# TODO:   researcher: confidential, [model_outputs, anonymised_data]
# TODO:   external_user: restricted, [model_outputs]
# TODO:   inference_agent: confidential, [patient_data, model_outputs]
# TODO:   dpo: top_secret, all four compartments
privacy_org_yaml = ____

# TODO: Write to temp file, load, compile, build GovernanceEngine.
priv_file = ____
____
priv_loaded = ____
priv_compiled = ____
# The sqlite store keeps an audit trail. By default an engine keeps none.
audit_db = Path(tempfile.mkdtemp()) / "audit.db"
# TODO: Pass store_backend="sqlite" and store_url=str(audit_db) to
# TODO: GovernanceEngine.
priv_engine = ____

# TODO: Build priv_roles (role_id -> address) for non-vacant nodes.
priv_roles = ____
____

# TODO: level_map maps "restricted", "confidential", "secret" and "top_secret" to
# TODO: ConfidentialityLevel values.
level_map = ____

# TODO: For each yaml clearance, build RoleClearance + grant on the engine.
____

# TODO: Build a RoleEnvelope for inference_agent restricted to predict,
# TODO: get_model_info, log_request. Apply with priv_engine.set_role_envelope.
inf_env = ____
____

# TODO: Build a list of 3 KnowledgeItems. Each owner is an address in priv_roles:
# TODO:   raw_patient_record: SECRET, owner service_admin, [patient_data]
# TODO:   model_prediction_output: CONFIDENTIAL, owner inference_agent,
# TODO:     [model_outputs]
# TODO:   anonymised_dataset: RESTRICTED, owner dpo, [anonymised_data]
inference_items = ____

print(f"\n=== PACT-Governed Inference ===")
print(f"Access control matrix:\n")

requesters = ["researcher", "external_user", "inference_agent", "dpo"]
# TODO: For each item and each requester role, run check_access with
# TODO: TrustPosture.SUPERVISED and print ALLOW/DENY with decision.reason.
____
print("SUPERVISED caps every role at CONFIDENTIAL, so nobody here can open the SECRET")
print("patient record, not even the top-secret data protection officer.")

# TODO: Wrap inference_agent in a PactGovernedAgent and print its
# TODO: clearance, allowed_actions and compartments.
governed_inf = ____

print(f"Governed inference agent:")
print(f"  Clearance: {governed_inf.context.effective_clearance_level}")
print(f"  Actions: {sorted(governed_inf.context.allowed_actions)}")
print(f"  Compartments: {sorted(governed_inf.context.compartments)}")

# TODO: For each action in [predict, get_model_info, export_raw_data, modify_model],
# TODO: call priv_engine.verify_action and print ALLOW/BLOCK.
____

# TODO: Call priv_engine.verify_audit_integrity(), which returns two values: True
# TODO: or False, and a message (None if all is well). Then delete the YAML file.
audit_ok, audit_problem = ____
print(f"\nAudit integrity: {'VALID' if audit_ok else audit_problem}")
print(f"Audit entries: {count_audit_entries(audit_db)}")

____

print(
    "\n--- Exercise 3 complete: privacy-preserving ML with k-anonymity, MI defence, PACT ---"
)
