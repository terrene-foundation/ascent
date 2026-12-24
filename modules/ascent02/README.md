# Module 2: Feature Engineering & Experiment Design

**Kailash**: kailash-ml (FeatureStore, FeatureEngineer, ExperimentTracker) | **Scaffolding**: 60%

## Lecture (3h)

- **2A** Feature Engineering Theory: mutual information, Boruta, collinearity (VIF), temporal features, target encoding (James-Stein), domain-specific engineering
- **2B** Experiment Design & Causal Inference: A/B testing (power, bandits, sequential), CUPED, causal inference (Rubin/Pearl), diff-in-diff, propensity matching, Double ML
- **2C** Feature Management: FeatureSchema contracts, FeatureStore versioning, ExperimentTracker

## Lab (3h) — 8 Exercises

1. Probability and Bayesian thinking with posterior visualization
2. Estimation and inference: CLT, confidence intervals, MLE
3. Hypothesis testing with multiple testing correction
4. Bootstrap and resampling methods (percentile, BCa)
5. CUPED and variance reduction with ExperimentTracker
6. Sequential testing and causal inference (diff-in-diff)
7. Feature engineering with FeatureEngineer and ExperimentTracker
8. Capstone: FeatureStore lifecycle with leakage prevention

## Datasets

All data is synthetic, written by a program, unless noted.

- `ascent01/hdb_resale` (150,750 flat sales, 2.1, 2.6 and 2.8)
- `ascent02/economic_indicators` (52 quarters, 2.2)
- `ascent01/ecommerce_ab_test` (10,000 users, 2.3)
- `ascent02/experiment_data` (500,000 users, 2.4)
- `ascent02/ecommerce_experiment` (20,000 users, 2.5)
- `ascent02/sg_cooling_measures` (5 real policy events, 2.6)
- `ascent02/icu_*` (60,000 admissions of 20,000 patients, with vital signs, laboratory results and medication, 2.7)
