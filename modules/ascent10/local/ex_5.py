# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT10 — Exercise 5: Adversarial Robustness and Attacks
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Implement adversarial attacks (FGSM, PGD) and defences
#   (adversarial training, randomised smoothing) on a tabular fraud
#   detection model. Measure attack success rates and certified robustness.
#
# TASKS:
#   1. Implement FGSM on tabular fraud model — measure ASR at varying epsilon
#   2. Implement PGD (iterative FGSM with projection) — compare ASR vs FGSM
#   3. Adversarial training: augment data with FGSM/PGD examples
#   4. Data poisoning attack: detect labels the model finds unlikely
#   5. Certified robustness via randomised smoothing
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl
from scipy.stats import beta, norm
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from shared import ASCENTDataLoader
from shared.kailash_helpers import setup_environment

setup_environment()


# ── Data Loading ─────────────────────────────────────────────────────

loader = ASCENTDataLoader()
fraud_data = loader.load("ascent04", "credit_card_fraud.parquet")

print("=== Credit Card Fraud Dataset ===")
print(f"Shape: {fraud_data.shape}")
print(f"Fraud rate: {fraud_data['is_fraud'].mean():.4%}")

# TODO: feature_cols = the columns starting with "v". X = those plus "amount"
# TODO: (last) as NumPy, y = is_fraud as NumPy.
feature_cols = ____
X = ____
y = ____

# TODO: Stratified 80/20 split (random_state=42).
X_train, X_test, y_train, y_test = ____

# TODO: Train baseline GradientBoostingClassifier (n_estimators=100, max_depth=4,
# TODO: random_state=42).
baseline_model = ____
____

baseline_acc = ____
baseline_auc = ____
print(f"\nBaseline model: accuracy={baseline_acc:.4f}, AUC={baseline_auc:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Implement FGSM on tabular fraud model
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== FGSM (Fast Gradient Sign Method) ===")
print(f"{'=' * 70}")


def compute_numerical_gradient(
    model: GradientBoostingClassifier,
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Approximate gradient of NLL loss w.r.t. inputs via finite differences.

    A tree model's output is a staircase: a tiny step changes nothing, so its
    slope is 0 almost everywhere. We therefore take a large step, delta.
    """
    # NLL (negative log-likelihood) = -log(predicted probability of the true class)
    # TODO: For each feature column, build X_plus and X_minus perturbed by +/- delta.
    # TODO: Get predict_proba for both, compute NLL of true class (clip to 1e-10).
    # TODO: gradients[j, i] = (loss_plus - loss_minus) / (2 * delta) for row j and
    # TODO: feature i. Return gradients, which has the same shape as X_sample.
    ____


def fgsm_attack(
    model: GradientBoostingClassifier,
    X_samples: np.ndarray,
    y_samples: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """FGSM: x_adv = x + epsilon * sign(grad_x L(x, y))."""
    # TODO: gradients = compute_numerical_gradient(..., delta=epsilon), to measure
    # TODO: the slope over the distance the attack may move.
    # TODO: Return X_samples + epsilon * np.sign(gradients).
    ____


def attack_success_rate(
    model: GradientBoostingClassifier,
    X_clean: np.ndarray,
    X_adv: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """ASR: fraction of correctly-classified samples that flip after attack."""
    # TODO: Restrict to samples that were correct before attack, then count flips.
    ____


# The first 500 test rows would hold only a few fraud cases, so choose the rows.
# TODO: attack_rows = the positions of every fraud case in y_test (np.where), then
# TODO: the first genuine ones, 500 positions in all (np.concatenate).
n_attack = 500
attack_rows = ____
X_attack = ____
y_attack = ____

print(f"\nFGSM attack on {n_attack} test samples:")
print(f"{'Epsilon':<12} {'ASR':>8} {'Adv Accuracy':>14} {'Clean Accuracy':>16}")
print("-" * 55)

# TODO: For each epsilon, attack baseline_model with fgsm_attack, then append a
# TODO: dict with the keys "epsilon", "asr" and "adv_acc" to fgsm_results. Print a row,
# TODO: with the accuracy on the clean rows as well.
epsilons = [0.01, 0.05, 0.1, 0.3, 0.5]
fgsm_results = []
____


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Implement PGD (iterative FGSM with projection)
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== PGD (Projected Gradient Descent) ===")
print(f"{'=' * 70}")


def pgd_attack(
    model: GradientBoostingClassifier,
    X_samples: np.ndarray,
    y_samples: np.ndarray,
    epsilon: float,
    step_size: float,
    n_steps: int,
) -> np.ndarray:
    """PGD: iterative FGSM with projection back into epsilon-ball."""
    # TODO: X_adv = X_samples plus random noise between -epsilon and +epsilon
    # TODO: (np.random.default_rng(42).uniform).
    # TODO: n_steps times: add step_size * sign(gradient at X_adv, delta=epsilon),
    # TODO: then clip X_adv - X_samples to [-epsilon, epsilon]. Return X_adv.
    ____


print(f"\nPGD attack (10 steps, step_size=epsilon/4):")
print(f"{'Epsilon':<12} {'PGD ASR':>10} {'FGSM ASR':>10} {'Difference':>12}")
print("-" * 50)

# TODO: For each epsilon, run pgd_attack(step_size=eps/4, n_steps=10),
# TODO: compare PGD ASR vs FGSM ASR, append to pgd_results, print row.
pgd_results = []
____

print(
    f"\nPGD repeats small FGSM steps, so on smooth models it usually flips more rows."
)
print(f"A tree model is a staircase, so the extra steps may add little or nothing.")
print(f"The Difference column shows what happened here.")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Adversarial training — augment with FGSM/PGD examples
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Adversarial Training ===")
print(f"{'=' * 70}")

# TODO: train_rows = the positions of every fraud case in y_train, then the first
# TODO: 1,800 genuine ones. X_train_subset and y_train_subset are those rows.
# TODO: X_adv_train = FGSM examples of them, against baseline_model, at
# TODO: adv_epsilon.
adv_epsilon = 0.3
train_rows = ____
X_train_subset = ____
y_train_subset = ____

X_adv_train = ____

# TODO: Augment training set: vstack X_train + X_adv_train; concat labels.
X_augmented = ____
y_augmented = ____

# TODO: Train robust_model on the augmented set, with the baseline's settings.
robust_model = ____
____

robust_clean_acc = ____
robust_clean_auc = ____

print(f"\nAdversarial training (augmented with FGSM at eps={adv_epsilon}):")
print(f"  Clean accuracy:  {robust_clean_acc:.4f} (baseline: {baseline_acc:.4f})")
print(f"  Clean AUC:       {robust_clean_auc:.4f} (baseline: {baseline_auc:.4f})")

print(f"\nRobust model vs attacks:")
print(f"{'Epsilon':<12} {'Baseline ASR':>14} {'Robust ASR':>12} {'Reduction':>12}")
print("-" * 55)

# TODO: For each epsilon, FGSM-attack each model with its own gradients (rows
# TODO: X_attack, y_attack), and print both ASRs and baseline minus robust.
____

print(
    f"\nA positive Reduction means the robust model was harder to fool. Expect the gain"
)
print(
    f"near the epsilon used in training ({adv_epsilon}); far below it there may be none."
)
print(f"Clean accuracy can fall in exchange. Compare the two lines above the table.")


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Data poisoning attack + influence function detection
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Data Poisoning Attack & Detection ===")
print(f"{'=' * 70}")

# TODO: Flip labels on a random 5% of training data: poison_indices =
# TODO: rng.choice(len(y_train), n_poison, replace=False). Change a copy of
# TODO: y_train, not y_train itself.
rng = np.random.default_rng(42)
n_poison = ____
poison_indices = ____

X_poisoned = ____
y_poisoned = ____
____

# TODO: Train a fresh GBM on the poisoned data, with the baseline's settings, and
# TODO: score it on the clean test set.
poisoned_model = ____
____

poisoned_acc = ____
poisoned_auc = ____

print(
    f"\nPoisoning: flipped {n_poison} labels ({n_poison/len(y_train):.1%} of training data)"
)
print(f"  Clean model accuracy:    {baseline_acc:.4f}")
print(f"  Poisoned model accuracy: {poisoned_acc:.4f}")
print(f"  Accuracy drop:           {baseline_acc - poisoned_acc:.4f}")
print(f"  Random flips spread thinly, so accuracy may barely move. Checking accuracy")
print(f"  alone would miss them.")


def label_suspicion(
    model: GradientBoostingClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    """Score each training row by how unlikely the model finds its label.

    This is a simple stand-in for influence functions, which estimate how the
    test loss would change if the row were removed.
    """
    # TODO: For each candidate idx, compute the model's predicted probability of
    # TODO: the label y_train[idx]. Score = -log(clip(probability, 1e-10, 1.0)).
    # TODO: Return one score per candidate, as an array.
    ____


print(f"\nPoison detection:")
candidate_indices = np.arange(min(2000, len(y_poisoned)))
# TODO: influences = label_suspicion(poisoned_model, X_poisoned, y_poisoned,
# TODO: candidate_indices). threshold = its 90th percentile, and flagged = the
# TODO: candidates above it.
influences = ____

threshold = ____
flagged = ____

# TODO: poison_set = the poison_indices that are among the candidates.
# TODO: true_positives = how many of them were flagged. precision = share of
# TODO: flagged rows that were poisoned; recall = share of poison_set flagged.
poison_set = ____
flagged_set = ____

true_positives = ____
precision = ____
recall = ____

print(f"  Flagged as suspicious: {len(flagged)} samples")
print(f"  True positives: {true_positives}")
print(f"  Detection precision: {precision:.4f}")
print(f"  Detection recall: {recall:.4f}")
print(f"  (Random baseline precision: {len(poison_set)/len(candidate_indices):.4f})")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Certified robustness via randomised smoothing
# ══════════════════════════════════════════════════════════════════════

print(f"\n{'=' * 70}")
print(f"=== Certified Robustness (Randomised Smoothing) ===")
print(f"{'=' * 70}")


def randomised_smoothing_predict(
    model: GradientBoostingClassifier,
    x: np.ndarray,
    sigma: float,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Predict with randomised smoothing — majority vote over noisy samples."""
    # TODO: Sample n_samples Gaussian perturbations of x at scale sigma.
    # TODO: Predict, take the majority class (np.unique with return_counts=True).
    # TODO: Return (int(majority class), its count / n_samples).
    ____


def certify_radius(
    confidence: float,
    sigma: float,
    n_samples: int,
    alpha: float = 0.05,
) -> float:
    """Certified L2 radius: R = sigma * Phi^{-1}(p_lower)."""
    # We saw only n_samples votes, so use a lower bound on the true share.
    # TODO: votes = round(confidence * n_samples), then
    # TODO: p_lower = beta.ppf(alpha, votes, n_samples - votes + 1).
    # TODO: Return 0.0 if confidence <= 0.5 or p_lower <= 0.5, otherwise
    # TODO: sigma * norm.ppf(p_lower).
    ____


print(f"\nRandomised smoothing: add Gaussian noise, take majority vote.")
print(f"Gives a radius R within which the majority vote does not change. We estimate")
print(f"the vote from samples, so each radius holds with 95% confidence.\n")

sigma_values = [0.1, 0.25, 0.5, 1.0]
n_certify = 50
# 25 fraud cases and 25 genuine ones; the first 50 test rows hold almost no fraud
certify_rows = np.concatenate(
    [np.where(y_test == 1)[0][:25], np.where(y_test == 0)[0][:25]]
)
n_noise_samples = 200

rng = np.random.default_rng(42)

print(f"{'Sigma':<8} {'Avg Radius':>12} {'Certified %':>13} {'Smooth Acc':>12}")
print("-" * 50)

# TODO: For each sigma, run randomised_smoothing_predict on X_test[i] for every i in
# TODO: certify_rows. If the vote matches y_test[i], append
# TODO: certify_radius(confidence, sigma, n_noise_samples) to radii; if not,
# TODO: append 0.0, since a guarantee is only useful for a right answer.
# TODO: Print the average radius, the share with radius > 0, and the accuracy of
# TODO: the votes.
____

print(f"\nInterpretation:")
print(f"  More noise gives a larger radius when the votes stay one-sided.")
print(f"  Too much noise hides the signal, and accuracy falls. Watch Smooth Acc.")
print(f"\nThe guarantee covers the smoothed vote, not the original model, and it holds")
print(f"against any change with an L2 size below R. Adversarial training gives no such")
print(f"guarantee. Other certified methods exist too.")

print(f"\n=== Adversarial Robustness Summary ===")
print(f"  FGSM:     Single-step, fast")
print(f"  PGD:      Multi-step, slower, a standard benchmark")
print(f"  Adv Training: Empirical defence, no formal guarantee")
print(f"  Rand Smoothing: Certified defence, L2 guarantee at 95% confidence")
print(f"  Poisoning Detection: Labels the model finds unlikely flag bad rows")

print(
    "\n--- Exercise 5 complete: adversarial attacks, defences, certified robustness ---"
)
