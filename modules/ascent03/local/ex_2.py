# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# ASCENT03 — Exercise 2: Gradient Boosting Deep Dive
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Compare XGBoost, LightGBM, and CatBoost on Singapore credit
#   data. Understand hyperparameter sensitivity and learning dynamics.
#
# TASKS:
#   1. Load and prepare credit scoring data with kailash_ml.interop
#   2. Train XGBoost, LightGBM, CatBoost with default params
#   3. Compare learning curves (score against amount of training data)
#   4. Hyperparameter sensitivity analysis (learning rate, depth, regularisation)
#   5. Evaluate with proper metrics (AUC-PR, calibration, log loss)
#   6. Visualise with ModelVisualizer
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    brier_score_loss,
    roc_auc_score,
    classification_report,
)
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

from kailash_ml import PreprocessingPipeline, ModelVisualizer
from kailash_ml.interop import to_sklearn_input

from shared import ASCENTDataLoader


# ── Data Loading & Preparation ────────────────────────────────────────

loader = ASCENTDataLoader()
credit = loader.load("ascent03", "sg_credit_scoring.parquet")

# Two columns must not be used as inputs:
#   customer_id only names the row
#   future_default_indicator is known only AFTER a customer has defaulted, so a
#   model that sees it is reading the answer. This mistake is called leakage.
credit = credit.drop("customer_id", "future_default_indicator")

print(f"=== Singapore Credit Data ===")
print(f"Shape: {credit.shape}")
print(f"Default rate: {credit['default'].mean():.2%}")

# TODO: Instantiate PreprocessingPipeline (no args)
pipeline = ____  # Hint: PreprocessingPipeline()

# TODO: Call pipeline.setup with data=credit, target="default", train_size=0.8,
#       seed=42, normalize=False (trees don't need it),
#       categorical_encoding="ordinal", imputation_strategy="median"
result = ____

print(f"\nTask type: {result.task_type}")
print(f"Train: {result.train_data.shape}, Test: {result.test_data.shape}")

# Convert to sklearn format
X_train, y_train, col_info = to_sklearn_input(
    result.train_data,
    feature_columns=[c for c in result.train_data.columns if c != "default"],
    target_column="default",
)

X_test, y_test, _ = to_sklearn_input(
    result.test_data,
    feature_columns=[c for c in result.test_data.columns if c != "default"],
    target_column="default",
)

feature_names = col_info["feature_columns"]
print(f"Features: {len(feature_names)}")


# ══════════════════════════════════════════════════════════════════════
# TASK 1: Train all three boosting algorithms with defaults
# ══════════════════════════════════════════════════════════════════════

# TODO: Build a dict of three models keyed by name:
#   "XGBoost": xgb.XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=6,
#                                eval_metric="logloss", random_state=42, verbosity=0)
#   "LightGBM": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.1, max_depth=6,
#                                  num_leaves=31, random_state=42, verbose=-1)
#   "CatBoost": cb.CatBoostClassifier(iterations=500, learning_rate=0.1, depth=6,
#                                     random_seed=42, verbose=0)
models = ____

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")

    # All three train on the training data only. The test data must not choose
    # when training stops, or the final scores would look better than they are.
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # TODO: Compute roc_auc_score(y_test, y_proba)
    auc_roc = ____
    # TODO: Compute average_precision_score(y_test, y_proba)
    auc_pr = ____
    # TODO: Compute log_loss(y_test, y_proba)
    ll = ____
    # TODO: Compute brier_score_loss(y_test, y_proba)
    brier = ____

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "log_loss": ll,
        "brier": brier,
    }

    print(f"  AUC-ROC: {results[name]['auc_roc']:.4f}")
    print(f"  AUC-PR:  {results[name]['auc_pr']:.4f}")
    print(f"  Log Loss: {results[name]['log_loss']:.4f}")
    print(f"  Brier:   {results[name]['brier']:.4f}")


# ══════════════════════════════════════════════════════════════════════
# TASK 2: Compare learning curves
# ══════════════════════════════════════════════════════════════════════

viz = ModelVisualizer()

# Learning curves showing bias-variance trade-off
print("\n=== Learning Curves ===")
for name, r in results.items():
    # TODO: Use viz.learning_curve(r["model"], X_train, y_train, cv=5,
    #       train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0])
    fig = ____
    fig.update_layout(title=f"Learning Curve: {name}")
    fig.write_html(f"ex1_learning_curve_{name.lower()}.html")
    print(f"  Saved: ex1_learning_curve_{name.lower()}.html")


# ══════════════════════════════════════════════════════════════════════
# TASK 3: Hyperparameter sensitivity (learning rate)
# ══════════════════════════════════════════════════════════════════════

learning_rates = [0.01, 0.05, 0.1, 0.2, 0.5]
lr_results = {name: {} for name in ["XGBoost", "LightGBM"]}

for lr in learning_rates:
    # XGBoost
    # TODO: Build xgb.XGBClassifier with n_estimators=500, learning_rate=lr,
    #       max_depth=6, eval_metric="logloss", random_state=42, verbosity=0
    xgb_model = ____
    xgb_model.fit(X_train, y_train)
    y_proba = xgb_model.predict_proba(X_test)[:, 1]
    lr_results["XGBoost"][lr] = roc_auc_score(y_test, y_proba)

    # LightGBM
    # TODO: Build lgb.LGBMClassifier with n_estimators=500, learning_rate=lr,
    #       max_depth=6, random_state=42, verbose=-1
    lgb_model = ____
    lgb_model.fit(X_train, y_train)
    y_proba = lgb_model.predict_proba(X_test)[:, 1]
    lr_results["LightGBM"][lr] = roc_auc_score(y_test, y_proba)

print("\n=== Learning Rate Sensitivity ===")
print(f"{'LR':>6} {'XGBoost':>10} {'LightGBM':>10}")
print("─" * 30)
for lr in learning_rates:
    print(
        f"{lr:>6.2f} {lr_results['XGBoost'][lr]:>10.4f} {lr_results['LightGBM'][lr]:>10.4f}"
    )


# ══════════════════════════════════════════════════════════════════════
# TASK 4: Comprehensive evaluation — AUC-PR vs AUC-ROC
# ══════════════════════════════════════════════════════════════════════
# With a default rate of about 13%, AUC-ROC can be misleading.
# AUC-PR is more informative for imbalanced classification.

print(f"\n=== Model Comparison ===")
print(f"{'Model':<12} {'AUC-ROC':>10} {'AUC-PR':>10} {'Log Loss':>10} {'Brier':>10}")
print("─" * 55)
for name, r in results.items():
    print(
        f"{name:<12} {r['auc_roc']:>10.4f} {r['auc_pr']:>10.4f} "
        f"{r['log_loss']:>10.4f} {r['brier']:>10.4f}"
    )

# Best model
# TODO: Select the model with highest AUC-PR
best_model = ____  # Hint: max(results.items(), key=lambda x: x[1]["auc_pr"])
print(f"\nBest by AUC-PR: {best_model[0]}")


# ══════════════════════════════════════════════════════════════════════
# TASK 5: Calibration analysis
# ══════════════════════════════════════════════════════════════════════

for name, r in results.items():
    # TODO: Use viz.calibration_curve(y_test, r["y_proba"])
    fig = ____
    fig.update_layout(title=f"Calibration: {name}")
    fig.write_html(f"ex1_calibration_{name.lower()}.html")

print("\nCalibration plots saved.")
print("→ A model with AUC=0.95 but poor calibration is NOT production-ready.")
print("  Calibration = 'when the model says 20% chance, it happens 20% of the time'")


# ══════════════════════════════════════════════════════════════════════
# TASK 6: Final comparison visualisation
# ══════════════════════════════════════════════════════════════════════

metric_comparison = {
    name: {
        "AUC_ROC": r["auc_roc"],
        "AUC_PR": r["auc_pr"],
        "Log_Loss": r["log_loss"],
        "Brier_Score": r["brier"],
    }
    for name, r in results.items()
}

# TODO: Build viz.metric_comparison(metric_comparison)
fig = ____
fig.update_layout(title="Gradient Boosting Comparison: Singapore Credit Scoring")
fig.write_html("ex1_model_comparison.html")
print("Saved: ex1_model_comparison.html")

# Feature importance for best model
# TODO: Use viz.feature_importance(best_model[1]["model"], feature_names, top_n=15)
fig_fi = ____
fig_fi.update_layout(title=f"Feature Importance: {best_model[0]}")
fig_fi.write_html("ex1_feature_importance.html")
print("Saved: ex1_feature_importance.html")

print("\n✓ Exercise 2 complete — gradient boosting comparison on credit data")
