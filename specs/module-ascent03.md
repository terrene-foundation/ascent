# ASCENT03 — Supervised ML: Theory to Production

_From theory to production — workflow orchestration, model registry, governed deployment._

| Attribute     | Value                                         |
| ------------- | --------------------------------------------- |
| Certificate   | Foundation                                    |
| Position      | 3 / 10                                        |
| Scaffolding   | ~50% (method calls + setup stripped)          |
| Prerequisites | ASCENT01, ASCENT02                            |
| Time          | ~32 contact hours (8 exercises × 4h)          |
| Quiz          | `modules/assessment/quizzes/quiz_ascent03.py` |

## Learning Outcomes

On completing M3 a student can:

1. Explain bias-variance tradeoff and apply L1/L2 regularisation with cross-validation
2. Compare gradient boosting variants (XGBoost 2nd-order Taylor, LightGBM GOSS, CatBoost ordered boosting)
3. Handle class imbalance with cost-sensitive learning, Focal Loss, Platt scaling, and isotonic regression
4. Run a SHAP analysis with fairness audit using Shapley axioms, TreeSHAP, KernelSHAP, LIME, PDP, and ALE
5. Build a production ML workflow with `WorkflowBuilder`, `LocalRuntime`, and `PythonCodeNode`
6. Persist ML results to a `DataFlow` database using `@db.model` and `db.express`
7. Run Bayesian hyperparameter optimisation with `HyperparameterSearch` + `SearchSpace` and promote models through `ModelRegistry` staging → production
8. Ship an end-to-end production pipeline with model cards and experiment tracking

## Lesson Inventory

| #   | Lesson                           | Theory                                                        | Kailash SDK                                                              | Exercise                                          |
| --- | -------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------- |
| 3.1 | Bias-Variance & Regularisation   | Bias-variance tradeoff, L1 / L2, cross-validation             | `PreprocessingPipeline`, `ModelVisualizer`, `interop`                    | Regularisation comparison on credit data          |
| 3.2 | Gradient Boosting                | XGBoost 2nd-order Taylor, LightGBM GOSS, CatBoost ordered     | `PreprocessingPipeline`, `ModelVisualizer`                               | XGBoost vs LightGBM vs CatBoost comparison        |
| 3.3 | Class Imbalance & Calibration    | SMOTE failures, cost-sensitive, Focal Loss, Platt / isotonic  | `ModelVisualizer.calibration_curve()`, `precision_recall_curve()`        | Imbalance workshop with calibration               |
| 3.4 | SHAP, LIME & Fairness            | Shapley axioms, TreeSHAP, KernelSHAP, LIME, PDP, ALE, bias    | `ModelVisualizer.feature_importance()`                                   | Full SHAP analysis with fairness audit            |
| 3.5 | Workflow Orchestration           | `WorkflowBuilder`, nodes, connections, custom nodes           | `WorkflowBuilder`, `LocalRuntime`, `PythonCodeNode`                      | ML workflow: load → preprocess → train → evaluate |
| 3.6 | DataFlow & Persistence           | Database models, CRUD operations, ML result storage           | `DataFlow`, `@db.model`, `db.express`                                    | Persist ML evaluation results to DataFlow         |
| 3.7 | Hyperparameter Search & Registry | Bayesian optimisation, model versioning, staging → production | `HyperparameterSearch`, `SearchSpace`, `ModelRegistry`, `ModelSignature` | Bayesian optimisation → staging → production      |
| 3.8 | Production Pipeline Capstone     | Model cards, experiment tracking, full pipeline               | `ModelRegistry`, `ExperimentTracker`, `PreprocessingPipeline`            | End-to-end production pipeline with model card    |

## Datasets

All lessons use one synthetic dataset (see `datasets.md`, "What is committed today"):

- `ascent03/sg_credit_scoring` (100,000 loan applications, about 13% default, with protected attributes and a leaking column)

## Kailash Surface Area

| Package            | Floor     | Used for                                                                              |
| ------------------ | --------- | ------------------------------------------------------------------------------------- |
| `kailash`          | `>=2.8.5` | `WorkflowBuilder`, `LocalRuntime`, `PythonCodeNode`, `ConnectionManager`              |
| `kailash-ml`       | `>=0.9.0` | `PreprocessingPipeline`, `HyperparameterSearch`, `ModelRegistry`, `ExperimentTracker` |
| `kailash-dataflow` | `>=2.0.6` | `@db.model`, `db.express` — the only module that uses DataFlow directly               |

M3 is the module where Core SDK and DataFlow both land. Before M3 students have only used kailash-ml engines; from M3 onwards they can build orchestrated pipelines and persist ML results.

## Pedagogy Notes

- **Workflows are the payoff of imbalance / SHAP work**: 3.1-3.4 produce models worth orchestrating; 3.5-3.8 are the orchestration payoff.
- **DataFlow once, referenced forever**: M3 is the only module that teaches DataFlow as a primary focus. Downstream modules reference it but don't re-teach.
- **From memory** (`feedback_mlfp_design_decisions.md`): "SML teaches pipeline" — the supervised learning module is where orchestration becomes the focus, not the algorithm.

## Active Deferrals

See `deferrals.md` § D1 — the following exercises use raw `sklearn` / `xgboost` / `lightgbm` / `catboost` imports pending kailash-ml surface area expansion (upstream issues kailash-py #341-348):

- 3.1 `sklearn.linear_model.Ridge / Lasso / ElasticNet / LinearRegression`, `sklearn.preprocessing.PolynomialFeatures`, `sklearn.pipeline.Pipeline`
- 3.2 `xgboost`, `lightgbm`, `catboost` directly
- 3.3 `sklearn.calibration.CalibratedClassifierCV`
- 3.4 TreeSHAP (via `shap` package)
- Metrics: `sklearn.metrics.roc_auc_score`, `average_precision_score`, `mean_squared_error`, etc.

Scope guard: new exercises MUST NOT add new raw-sklearn usage. The deferral covers the existing surface area only; retrofits happen when the matching kailash-ml engine ships.

## Prerequisites for downstream modules

M3's `WorkflowBuilder` fluency is assumed from M4 onwards. `ModelRegistry` and `ExperimentTracker` are referenced in every subsequent module that trains a model.

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 3.
