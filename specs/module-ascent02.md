# ASCENT02 — Feature Engineering & Experiment Design

_Statistical foundations taught through experiment tracking and feature engineering._

| Attribute     | Value                                                          |
| ------------- | -------------------------------------------------------------- |
| Certificate   | Foundation                                                     |
| Position      | 2 / 10                                                         |
| Scaffolding   | ~60% (most code given, arguments + some method calls stripped) |
| Prerequisites | ASCENT01                                                       |
| Time          | ~32 contact hours (8 exercises × 4h)                           |
| Quiz          | `modules/assessment/quizzes/quiz_ascent02.py`                  |

## Learning Outcomes

On completing M2 a student can:

1. Reason about probability distributions (Normal, Beta, Poisson) and apply conjugate priors with Bayesian thinking
2. Compute confidence intervals, run MLE, and apply the bootstrap for uncertainty quantification
3. Design a hypothesis test with explicit Neyman-Pearson structure, power analysis, MDE, and multiple-comparison corrections
4. Implement percentile / BCa bootstrap and permutation tests
5. Run a CUPED variance-reduction analysis on an experiment dataset, with SRM checks
6. Apply difference-in-differences and propensity matching for causal inference
7. Generate and select features using `FeatureEngineer` with mutual information, Boruta, and VIF
8. Build a `FeatureStore` with point-in-time correctness and data lineage

## Lesson Inventory

| #   | Lesson                          | Theory                                                              | Kailash SDK                                                            | Exercise                                      |
| --- | ------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------- | --------------------------------------------- |
| 2.1 | Probability & Bayesian Thinking | Normal, Beta, Poisson, conjugate priors, Bayes' theorem             | `ModelVisualizer` for posterior plots                                  | Bayesian estimation on HDB prices             |
| 2.2 | Estimation & Inference          | CLT, confidence intervals, MLE, bootstrap intro                     | `ModelVisualizer` for sampling distributions                           | Estimation and inference on real data         |
| 2.3 | Hypothesis Testing              | Neyman-Pearson, power analysis, MDE, Bonferroni / BH-FDR            | `ModelVisualizer` for test visualisations                              | A/B test with multiple corrections            |
| 2.4 | Bootstrap & Resampling          | Percentile / BCa bootstrap, permutation tests, jackknife            | `ModelVisualizer`, `ExperimentTracker`                                 | Bootstrap confidence intervals and comparison |
| 2.5 | CUPED & Variance Reduction      | Power analysis, SRM check, CUPED variance reduction                 | `ExperimentTracker` full lifecycle, `ConnectionManager`                | CUPED implementation on experiment data       |
| 2.6 | Sequential Testing & Causal     | DiD, propensity matching, sequential tests, parallel trends         | `ExperimentTracker` for causal logging, `ConnectionManager`            | DiD on Singapore cooling measures             |
| 2.7 | Feature Engineering             | Mutual information, Boruta, VIF, temporal features, target encoding | `FeatureEngineer` (generate + select), `FeatureSchema`, `FeatureField` | Feature engineering with experiment tracking  |
| 2.8 | Feature Store Capstone          | Point-in-time correctness, data lineage, versioning                 | `FeatureStore` lifecycle: define → compute → version → retrieve        | `FeatureStore` with leakage prevention        |

## Datasets

All data is synthetic unless noted (see `datasets.md`, "What is committed today"):

- `ascent01/hdb_resale` (150,750 flat sales, 2.1, 2.6 and 2.8)
- `ascent02/economic_indicators` (52 quarters, 2.2)
- `ascent01/ecommerce_ab_test` (10,000 users, 2.3)
- `ascent02/experiment_data` (500,000 users, 2.4)
- `ascent02/ecommerce_experiment` (20,000 users, 2.5)
- `ascent02/sg_cooling_measures` (5 real policy events, 2.6)
- `ascent02/icu_*` (60,000 admissions of 20,000 patients, with vital signs, laboratory results and medication, 2.7)

## Kailash Surface Area

| Package      | Floor     | Used for                                                                  |
| ------------ | --------- | ------------------------------------------------------------------------- |
| `kailash`    | `>=2.8.5` | `ConnectionManager` for experiment persistence                            |
| `kailash-ml` | `>=0.9.0` | `FeatureEngineer`, `FeatureStore`, `ExperimentTracker`, `ModelVisualizer` |

M2 introduces the first Core SDK primitive (`ConnectionManager`) via `ExperimentTracker`'s persistence backend — but `WorkflowBuilder` is still deferred to M3.

## Pedagogy Notes

- **Statistics teaches models** (from memory: `feedback_mlfp_design_decisions.md`). Statistical tests and distributions are motivated by the ML use case — e.g., Bayesian posteriors drive the bootstrap; bootstrap drives the model-comparison workflow.
- **Bridges theory → model → application**: every lesson triples its output (statistical claim → SDK call → applied interpretation). This is the USML bridge pattern from memory note `feedback_usml_bridge.md`.
- **Experiment infra is the payoff**: by 2.5-2.8 the student has a working `FeatureStore` with point-in-time retrieval, which M3 then uses as the upstream for supervised learning.

## Prerequisites for downstream modules

M3 depends on the `FeatureStore` and `ExperimentTracker` being familiar. M4 depends on `ModelVisualizer` and the bootstrap intuition.

## Active Deferrals

None specific to M2.

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 2.
