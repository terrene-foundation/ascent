# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 2 — AI-Resilient Assessment Questions

Feature Engineering & Experiment Design
Covers: Bayesian inference, MLE, hypothesis testing, CUPED, bootstrap,
        causal inference, FeatureEngineer, FeatureStore, ExperimentTracker
"""

QUIZ = {
    "module": "ASCENT02",
    "title": "Feature Engineering & Experiment Design",
    "questions": [
        # ── Lesson 1: MLE and Bayesian inference ──────────────────────────
        {
            "id": "2.1.1",
            "lesson": "2.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You use the Normal-Normal method of Exercise 1 on a small sample: 20 flats with "
                "a mean price of S$485,000 and a standard deviation of S$78,000. "
                "Your prior has a mean of S$450,000 and a standard deviation of S$50,000. "
                "The posterior mean comes out at about S$481,200. "
                "Why is it closer to the sample mean than to the prior mean, although n is only 20?"
            ),
            "options": [
                "A) The prior is wrong; a correct prior would always equal the sample mean",
                "B) Normal-Normal conjugacy always places the posterior mean exactly at the sample mean",
                "C) The posterior mean weights each side by its precision. The data has n/σ² = 20/78,000², about 8.2 times the prior's 1/σ₀² = 1/50,000², so the data gets about 89% of the weight",
                "D) The posterior mean is closer to the sample mean because the prior std is too small"
            ],
            "answer": "C",
            "explanation": (
                "In Normal-Normal conjugacy, the posterior precision is 1/σ₀² + n/σ². "
                "Here n/σ² = 3.29×10⁻⁹ and 1/σ₀² = 4×10⁻¹⁰. The data's share is 3.29 / 3.69 = 89%, "
                "and 0.89 × 485,000 + 0.11 × 450,000 is about 481,200. "
                "A smaller prior std would pull the result towards the prior, not away from it. "
                "With more flats the data's weight grows towards 100%. In Exercise 1, with 33,046 flats, "
                "the posterior mean is almost equal to the MLE."
            ),
            "learning_outcome": "Explain why posterior mean converges to MLE with large samples",
        },
        {
            "id": "2.1.2",
            "lesson": "2.1",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "Exercise 1 computes a 95% Bayesian credible interval [CI_low, CI_high] "
                "and a 95% bootstrap confidence interval. A regulator asks: "
                "'Does this mean there is a 95% probability the true mean lies in [CI_low, CI_high]?' "
                "Answer correctly for the Bayesian interval and the bootstrap interval separately."
            ),
            "options": [
                "A) Bayesian credible interval: yes, given the prior and data, there is 95% posterior probability the mean lies in the interval. Bootstrap confidence interval: no — it means 95% of such intervals constructed from repeated samples would contain the true mean; any single interval either does or does not contain it",
                "B) Yes for both — both intervals have 95% probability of containing the true mean",
                "C) Neither — only a full posterior distribution can make probability statements",
                "D) Bootstrap interval: yes; Bayesian interval: no — the Bayesian interval depends on the prior which may be wrong"
            ],
            "answer": "A",
            "explanation": (
                "The frequentist confidence interval is a statement about the procedure, not a single interval. "
                "The Bayesian credible interval is a statement about the parameter given the observed data and prior. "
                "This distinction matters for regulatory communication: a 95% credible interval gives a direct "
                "probability statement, which is what most stakeholders intuitively want."
            ),
            "learning_outcome": "Correctly interpret Bayesian credible intervals vs frequentist confidence intervals",
        },
        # ── Lesson 3: Hypothesis testing, SRM, power analysis ─────────────
        {
            "id": "2.3.1",
            "lesson": "2.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Running the SRM check from Exercise 3 on another A/B test, planned as a 50/50 split, "
                "produces this output:\n\n"
                "  chi2_stat=20.28, p_value=0.0000067\n"
                "  Expected: control=10100, treatment=10100\n"
                "  Observed: control=10420, treatment=9780\n\n"
                "The head of product asks: 'Our treatment conversion was 2% higher — "
                "should we ship the feature?' What do you advise and why?"
            ),
            "options": [
                "A) No — the SRM (Sample Ratio Mismatch) indicates that the assignment or the data collection went wrong. The p-value of 0.0000067 is far below 0.01, so a true 50/50 split would almost never give these counts. Any observed lift may be a selection artifact, not a causal effect of the feature",
                "B) Yes — a 2% lift is significant and the sample is large",
                "C) Borderline — run the experiment for another week to get a balanced split",
                "D) Yes — 10,420 and 9,780 are close enough, and the test is only a formality"
            ],
            "answer": "A",
            "explanation": (
                "χ² = (10,420 - 10,100)²/10,100 + (9,780 - 10,100)²/10,100 = 20.28. "
                "The split of 51.6% to 48.4% looks harmless, but with 20,200 users it is "
                "extremely unlikely under a true 50/50 assignment. "
                "The groups may then differ in more than the feature, so the comparison is not valid. "
                "Do not ship on this data. Find the cause first "
                "(for example a bucketing bug, bot traffic in one arm, or lost log entries), then run the test again."
            ),
            "learning_outcome": "Interpret SRM chi-square results and decide experiment validity",
        },
        {
            "id": "2.3.2",
            "lesson": "2.3",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "An A/B test measures three metrics at once: conversion rate, "
                "average order value (AOV), and revenue per user. All three are higher in the treatment group. "
                "You use the Bonferroni correction from Exercise 3 with α=0.05, so the adjusted threshold is 0.0167. "
                "Your p-values are: conversion=0.009, AOV=0.042, revenue=0.018. "
                "Which metrics survive Bonferroni correction, and what conclusion do you draw "
                "about the treatment's effect on overall business value?"
            ),
            "options": [
                "A) All three survive; the treatment improves the full funnel",
                "B) None survive; Bonferroni is too conservative for business decisions",
                "C) Only conversion survives (0.009 < 0.0167); AOV (0.042) and revenue (0.018) fail the corrected threshold. There is reliable evidence that more people buy, but not that they spend more per order or that total revenue rises",
                "D) AOV and revenue survive; conversion is the primary metric and must not be corrected"
            ],
            "answer": "C",
            "explanation": (
                "Bonferroni correction: α_adj = 0.05/3 = 0.0167. "
                "Only conversion (0.009) is below 0.0167. "
                "AOV (0.042) and revenue (0.018) both fail. "
                "This does not prove that spending stays the same. It means that this test gives no "
                "statistically reliable evidence of a change at the corrected threshold. "
                "For now, the business case must rest on the conversion lift alone."
            ),
            "learning_outcome": "Apply Bonferroni correction across multiple metrics and interpret business impact",
        },
        # ── Lesson 4: Bootstrap and resampling ────────────────────────────
        {
            "id": "2.4.1",
            "lesson": "2.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student implements bootstrap confidence intervals but every run gives "
                "a different interval even with the same data. What is missing?"
            ),
            "code": (
                "def bootstrap_ci(data, n_bootstrap=1000, ci=0.95):\n"
                "    boot_means = []\n"
                "    for _ in range(n_bootstrap):\n"
                "        sample = np.random.choice(data, size=len(data), replace=True)\n"
                "        boot_means.append(sample.mean())\n"
                "    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)\n"
                "    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)\n"
                "    return lo, hi\n"
                "\n"
                "ci = bootstrap_ci(revenue_data)  # no seed"
            ),
            "options": [
                "A) np.random.choice() should be np.random.sample()",
                "B) percentile boundaries are computed incorrectly for 95% CI",
                "C) replace=True should be replace=False for bootstrap",
                "D) np.random.seed() or a Generator with a fixed seed is missing — without it, the random resampling differs each run, making results non-reproducible"
            ],
            "answer": "D",
            "explanation": (
                "Bootstrap relies on random resampling. Without a fixed seed, results change each run, "
                "so nobody can reproduce the interval in a report. "
                "Set np.random.seed(42) before the loop, or better use "
                "rng = np.random.default_rng(42) and sample = rng.choice(data, ...). "
                "The seed does not make the interval more accurate, only repeatable. "
                "If two seeds give clearly different intervals, increase n_bootstrap."
            ),
            "learning_outcome": "Ensure bootstrap reproducibility with a fixed random seed",
        },
        {
            "id": "2.4.2",
            "lesson": "2.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "In Exercise 4, you compare three bootstrap methods: percentile, basic (pivotal), "
                "and BCa (bias-corrected and accelerated). "
                "Suppose your bootstrap distribution of a treatment lift is skewed right (long tail toward positive). "
                "Which method should you report to regulators and why?"
            ),
            "options": [
                "A) Percentile — it corrects for skewness automatically",
                "B) Basic (pivotal) — it is the most conservative and protects against false positives",
                "C) BCa — it corrects for both bias in the bootstrap estimate and skewness in the sampling distribution, so it is usually the most accurate of the three when the distribution is asymmetric",
                "D) The mean of all three intervals — averaging reduces variance"
            ],
            "answer": "C",
            "explanation": (
                "The percentile interval reads its limits straight from the bootstrap distribution. "
                "It makes no correction when that distribution is shifted or when the standard error "
                "changes with the value of the statistic, and both are common with skewed data. "
                "The BCa interval applies two corrections: the bias correction (z₀) adjusts for "
                "the shift, and the acceleration (a) adjusts for the changing standard error. "
                "The basic interval mirrors the percentile interval around the estimate, "
                "so with skewed data its long side often points the wrong way."
            ),
            "learning_outcome": "Select the appropriate bootstrap CI method based on distribution shape",
        },
        # ── Lesson 5: CUPED and variance reduction ────────────────────────
        {
            "id": "2.5.1",
            "lesson": "2.5",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You apply CUPED, as in Exercise 5, to another experiment. "
                "The pre-experiment covariate X (pre-period revenue) "
                "has correlation ρ = 0.68 with the post-period metric Y (revenue). "
                "The unadjusted variance is Var(Y) = 12,400. "
                "What is the variance of the CUPED-adjusted metric Y_adj, "
                "and by approximately what factor does the confidence interval width shrink?"
            ),
            "options": [
                "A) Var(Y_adj) = 12,400 × 0.68 = 8,432; CI width shrinks by 32%",
                "B) CUPED does not reduce variance when ρ > 0.5; additional covariates are needed",
                "C) Var(Y_adj) = 12,400 × (1 - 0.68) = 3,968; CI width shrinks by 68%",
                "D) Var(Y_adj) = 12,400 × (1 - 0.68²) = 12,400 × 0.5376 = 6,666; the CI width is multiplied by √(1 - 0.68²) ≈ 0.733, a 26.7% reduction"
            ],
            "answer": "D",
            "explanation": (
                "CUPED variance formula: Var(Y_adj) = Var(Y)(1 - ρ²). "
                "With ρ = 0.68: 1 - 0.68² = 1 - 0.4624 = 0.5376. "
                "Var(Y_adj) = 12,400 × 0.5376 ≈ 6,666. "
                "CI width is proportional to √Var, so the factor is √0.5376 ≈ 0.733. "
                "This means CIs are ~27% narrower, the same gain as having 1/0.5376 ≈ 1.86 times as many users. "
                "In the data of Exercise 5 the correlation is much lower, so the gain there is small."
            ),
            "learning_outcome": "Apply the CUPED variance reduction formula and compute CI width change",
        },
        {
            "id": "2.5.2",
            "lesson": "2.5",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "In Exercise 5, you use ExperimentTracker to log the CUPED run. "
                "A colleague suggests logging only the unadjusted result 'because it is simpler'. "
                "What information do you lose, "
                "and how does the exercise record it?"
            ),
            "options": [
                "A) You lose the record of which pre-experiment covariate was used, its coefficient θ, the variance reduction and the adjusted lift. Inside 'async with tracker.run(...) as run:', run.log_params() stores the settings and run.log_metrics() stores the numbers",
                "B) Nothing is lost; ExperimentTracker automatically applies CUPED when it detects a covariate",
                "C) Nothing is lost if you call run.log_cuped(), which works out all of this from the unadjusted result",
                "D) You lose only the p-value; ExperimentTracker cannot store numbers, so write it to a CSV file"
            ],
            "answer": "A",
            "explanation": (
                "tracker.run() opens a run and closes it at the end of the block. "
                "log_params() takes settings as text: the method, pre_covariate and cuped_theta. "
                "log_metrics() takes numbers: lift_cuped, se_cuped, p_cuped and variance_reduction. "
                "Without them, nobody can repeat the adjusted analysis or check which covariate "
                "reduced the variance. "
                "The tracker stores only what your code passes to it."
            ),
            "learning_outcome": "Use ExperimentTracker to log CUPED runs with full reproducibility metadata",
        },
        # ── Lesson 6: Causal inference, DiD ──────────────────────────────
        {
            "id": "2.6.1",
            "lesson": "2.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You repeat the DiD analysis of Exercise 6 for another cooling measure. "
                "Before the policy date, prices in the treatment towns already rise much faster "
                "than in the control towns. What does this mean for your DiD estimate, "
                "and which robustness check from Exercise 6 can confirm the problem?"
            ),
            "options": [
                "A) Pre-period divergence is expected; DiD adjusts for it automatically",
                "B) Parallel trends only need to hold after the policy date; pre-period divergence is irrelevant",
                "C) DiD is still valid as long as the pre-period is longer than the post-period",
                "D) Different trends before the policy date speak against the parallel trends assumption, so the DiD estimate is probably biased. The placebo test can confirm it: apply the DiD design to a fake, earlier policy date, where the true effect is zero. If DiD finds a significant 'effect' there, do not trust the design"
            ],
            "answer": "D",
            "explanation": (
                "DiD's key identifying assumption is parallel counterfactual trends: "
                "absent the treatment, both groups would have moved together. "
                "Nobody can observe this after the policy date, "
                "but different trends before it are strong evidence against it. "
                "The placebo test in Exercise 6 moves the policy date one year earlier, where "
                "no true effect should exist. If DiD still finds a 'significant' effect, "
                "the design is detecting differences that were already there, not causal effects."
            ),
            "learning_outcome": "Test and interpret the parallel trends assumption in DiD designs",
        },
        # ── Lesson 7: FeatureEngineer ─────────────────────────────────────
        {
            "id": "2.7.1",
            "lesson": "2.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student tries to generate clinical features using FeatureEngineer "
                "but gets an AttributeError. What is wrong?"
            ),
            "code": (
                "from kailash_ml import FeatureEngineer\n"
                "engineer = FeatureEngineer()\n"
                "# The student tries to 'fit' the engineer as if it were an sklearn transformer\n"
                "features = engineer.fit(vitals_df, target='mortality')\n"
                "selected = engineer.transform(vitals_df)"
            ),
            "options": [
                "A) FeatureEngineer has no fit() and no transform(). Its two steps are generate(), which creates candidate features, and select(), which ranks them against the target and keeps the best",
                "B) FeatureEngineer requires a target column, but 'mortality' is a reserved name",
                "C) FeatureEngineer must be called with await because it runs asynchronously",
                "D) vitals_df must be converted to a numpy array before passing to FeatureEngineer"
            ],
            "answer": "A",
            "explanation": (
                "FeatureEngineer is a Kailash engine with its own API, not an sklearn transformer. "
                "The correct pattern is: candidates = engineer.generate(vitals_df, schema) "
                "followed by selected = engineer.select(candidates.data, candidates, target='mortality'). "
                "The schema is a FeatureSchema that names the columns to build from. "
                "Neither call needs await. "
                "The fit/transform naming comes from sklearn, so here it causes AttributeError."
            ),
            "learning_outcome": "Use the correct FeatureEngineer API (generate/select, not fit/transform)",
        },
        {
            "id": "2.7.2",
            "lesson": "2.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In a hospital, doctors order a lactate test mainly for patients who look very ill. "
                "You build a table with one row per ICU admission and profile it with DataExplorer: "
                "lactate_level has 62% nulls "
                "and creatinine has 41% nulls. Why does this missing data pattern matter "
                "for choosing between plain mean imputation and imputation with an indicator column?"
            ),
            "options": [
                "A) The missingness is informative: a null in lactate_level often means that the doctor saw no reason for the test. Mean imputation alone hides this. A binary indicator column (lactate_level_is_null = 1/0) keeps the information as a feature for the model",
                "B) The missing data is MCAR so any imputation is equivalent",
                "C) 62% nulls means the column should always be dropped",
                "D) Median imputation is always superior to mean imputation regardless of missing mechanism"
            ],
            "answer": "A",
            "explanation": (
                "The values are not missing completely at random (not MCAR): whether a value exists depends on "
                "how ill the patient looks. If the recorded data explains this fully, it is called MAR. "
                "If it depends on the missing value itself, it is MNAR. "
                "In both cases, mean imputation gives every untested patient the average of the tested, sicker "
                "patients. An indicator column lets the model learn from "
                "'this patient did not get a lactate test'."
            ),
            "learning_outcome": "Distinguish MCAR/MAR/MNAR and choose imputation strategy accordingly",
        },
        # ── Lesson 8: FeatureStore ─────────────────────────────────────────
        {
            "id": "2.8.1",
            "lesson": "2.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student wants to save features with FeatureStore, but the script stops with a "
                "RuntimeError at fs.initialize(). What is missing from this async function?"
            ),
            "code": (
                "async def store_features():\n"
                "    conn = ConnectionManager('sqlite:///ascent02_feature_store.db')\n"
                "    fs = FeatureStore(conn, table_prefix='kml_feat_')\n"
                "    await fs.initialize()\n"
                "    await fs.register_features(schema)  # schema: a FeatureSchema\n"
                "    await fs.store(features_df, schema)\n"
                "    print('Features stored')\n"
                "\n"
                "asyncio.run(store_features())"
            ),
            "options": [
                "A) table_prefix must not have underscores",
                "B) asyncio.run() cannot be used with FeatureStore; use a thread pool instead",
                "C) FeatureStore must be imported from kailash_ml.feature_store, not kailash_ml",
                "D) await conn.initialize() is missing after creating the ConnectionManager — it opens the connection to the database, and without it fs.initialize() cannot create its tables"
            ],
            "answer": "D",
            "explanation": (
                "ConnectionManager('...') only remembers the address. "
                "await conn.initialize() opens the connection. "
                "FeatureStore.initialize() then uses this connection to create its own table. "
                "Without an open connection it raises "
                "'RuntimeError: ConnectionManager is not initialized'. "
                "The pattern is always: create → await initialize → use → await close."
            ),
            "learning_outcome": "Follow the ConnectionManager initialisation lifecycle correctly",
        },
        {
            "id": "2.8.2",
            "lesson": "2.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 8 reads features from FeatureStore at different points in time. "
                "A data scientist asks: 'Why not just store features as a Parquet file and join "
                "at training time?' Which two things does FeatureStore do for you that "
                "you would have to write yourself with a Parquet file?"
            ),
            "options": [
                "A) It reads every table faster than Parquet, and it keeps all features in memory",
                "B) It compresses data better than Parquet, and it encrypts each column",
                "C) (1) Retrieval by date: get_features(..., as_of=date) returns, for each entity, the latest row stamped on or before that date. (2) Registered schemas: each feature set has a name, a version and typed fields, and registering a different definition under the same name raises an error",
                "D) It stores column types, which Parquet cannot do, and it trains the model on the features"
            ],
            "answer": "C",
            "explanation": (
                "With a plain file, everybody writes the date filter again, and one mistake lets data from the "
                "future into training. With as_of, the store applies the filter. "
                "It relies on the timestamps you gave it: it cannot see how a value was computed, "
                "so your feature code must also avoid future data. "
                "The store does not record which model used which features. Exercise 8 does that with "
                "ExperimentTracker, by logging the schema name, its version and the cut-off date with the run."
            ),
            "learning_outcome": "Explain point-in-time retrieval and registered schemas as FeatureStore value propositions",
        },
        {
            "id": "2.8.3",
            "lesson": "2.8",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "Your FeatureStore holds the schema hdb_features (version 1). "
                "You need one more column, rolling_12m_price_sqm, for a new model. "
                "The production model, trained on version 1, is still running. "
                "How do you add the new feature set, and how does the production model keep reading "
                "exactly the features it was trained on?"
            ),
            "options": [
                "A) Store the new column in hdb_features; the production model ignores columns it does not know",
                "B) Register the new definition under the same name with version=2; FeatureStore keeps both and returns the version that each model needs",
                "C) Register the new set under a new name, hdb_features_v2. The production model keeps calling fs.get_features(entity_ids, feature_names, schema=schema_v1, as_of=prediction_time), which reads only the table of version 1",
                "D) Give the new column the name of an old one, so that the number of columns stays the same"
            ],
            "answer": "C",
            "explanation": (
                "Production models have a fixed input contract — the exact feature columns and their meaning. "
                "FeatureStore keeps one table for each schema NAME. Registering a changed definition "
                "under an existing name raises ValueError, even with a new version number. "
                "That is why Exercise 8 uses the name hdb_property_features_v2. "
                "The old table stays as it was, and schema_v1 always leads to it. "
                "as_of leaves out rows that are stamped later than the prediction time."
            ),
            "learning_outcome": "Use separate FeatureStore schema names to protect production model input contracts",
        },
        # ── Additional questions covering lessons 1–8 breadth ─────────────
        {
            "id": "2.2.1",
            "lesson": "2.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "When computing the MLE for a Bernoulli parameter (e.g., the share of viewings that end in a sale), "
                "you observe 42 successes in 180 trials. The MLE is p̂ = 0.233. "
                "A student argues 'MLE always gives the most likely value so we can report it alone'. "
                "What does this argument miss, and what does the Fisher Information "
                "tell you about the reliability of this estimate?"
            ),
            "options": [
                "A) Nothing is missing: MLE is always reliable regardless of sample size; Fisher Information is irrelevant",
                "B) A single number hides its uncertainty. Fisher Information I(p) = n / (p(1-p)) measures the precision of the MLE — a higher I means a lower Cramér-Rao bound. For n=180 and p=0.233, I ≈ 1006, giving SE = 1/√1006 ≈ 0.032. The 95% CI is [0.172, 0.295], which is fairly wide",
                "C) MLE is biased for Bernoulli parameters; use Bayes estimate instead",
                "D) Fisher Information only applies to continuous distributions",
            ],
            "answer": "B",
            "explanation": (
                "The MLE is the value that makes the observed data most likely. That does not make it precise. "
                "Fisher Information measures how sharply the likelihood peaks around the MLE. "
                "I(p) = n/(p(1-p)) for Bernoulli. The Cramér-Rao bound gives the minimum variance "
                "of an unbiased estimator: Var(p̂) >= 1/I(p). "
                "For n=180, the SE is ~3.2 percentage points — meaningful uncertainty for business decisions."
            ),
            "learning_outcome": "Use Fisher Information to quantify MLE reliability and compute Cramer-Rao bound",
        },
        {
            "id": "2.3.3",
            "lesson": "2.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student writes the permutation test of Exercise 3 as a function. It returns a p-value of "
                "exactly 1.0 for every dataset, even when the two groups are very different. What is the bug?"
            ),
            "code": (
                "def permutation_test(control, treatment, n_permutations=10000):\n"
                "    observed_diff = treatment.mean() - control.mean()\n"
                "    combined = np.concatenate([control, treatment])\n"
                "    n_control = len(control)\n"
                "    perm_diffs = []\n"
                "    for _ in range(n_permutations):\n"
                "        perm = combined\n"
                "        perm_diffs.append(perm[n_control:].mean() - perm[:n_control].mean())\n"
                "    return np.mean(np.abs(perm_diffs) >= np.abs(observed_diff))"
            ),
            "options": [
                "A) combined must be sorted before permutation",
                "B) The loop never shuffles combined — it reuses the original array each time, so all 10,000 'permutations' are identical to the real data. Fix: perm = rng.permutation(combined), with rng = np.random.default_rng(42) before the loop",
                "C) np.concatenate should be np.stack for 1D arrays",
                "D) The comparison should be > instead of >=, which makes the p-value correct",
            ],
            "answer": "B",
            "explanation": (
                "The permutation test relies on randomly reassigning observations to groups. "
                "Without a shuffle, every iteration uses the original order: "
                "perm[:n_control] is always the control group, so every perm_diff equals the observed difference. "
                "All 10,000 values pass the test '>= observed', and the p-value is 1.0. "
                "With > instead, it would always be 0.0, which is just as wrong. "
                "A Generator with a fixed seed makes the shuffles random but repeatable."
            ),
            "learning_outcome": "Implement a correct permutation test with random shuffling on each iteration",
        },
        {
            "id": "2.6.2",
            "lesson": "2.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 4 logs three bootstrap runs to one ExperimentTracker experiment. "
                "The CUPED analysis (Exercise 5) and the DiD analysis (Exercise 6) go to two different "
                "experiments. Why does this split make sense, "
                "and what does one shared experiment give the three bootstrap runs?"
            ),
            "options": [
                "A) One experiment is simpler to manage; there is no analytical benefit",
                "B) ExperimentTracker only allows one run per experiment; Exercise 4 logs its runs by mistake",
                "C) The three bootstrap runs answer one question with the same metrics (ci_lower, ci_upper, ci_width). In one experiment, list_runs() returns them together and compare_runs() puts their values side by side. CUPED and DiD study different data and different questions, so their numbers cannot be ranked against each other",
                "D) ExperimentTracker averages the metrics of all runs in an experiment, and DiD would change the average"
            ],
            "answer": "C",
            "explanation": (
                "ExperimentTracker organises work as experiments → runs → params and metrics. "
                "Put runs in one experiment when you want to choose between them or explain their differences: "
                "here, the same median with three interval methods. "
                "list_runs(experiment_name) returns the runs, and compare_runs(run_ids) aligns their params and "
                "metrics by name. The names must match: a metric that only one run has shows None for the others. "
                "An A/B test on shop revenue and a study of flat prices share no such question."
            ),
            "learning_outcome": "Decide which runs belong in one ExperimentTracker experiment so that they can be compared",
        },
        {
            "id": "2.7.3",
            "lesson": "2.7",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "The vitals table in Exercise 7 is an irregular time-series: "
                "readings come at different intervals. "
                "Suppose you compute the average heart rate of the last hour with Polars, "
                "and the result is null for 31% of rows. "
                "Explain the root cause, which way of filling the nulls would leak future data, "
                "and how a FeatureSchema helps you to notice them."
            ),
            "options": [
                "A) Null rolling features are a data loading bug; reload the vitals table",
                "B) Some 1-hour windows contain no reading, so there is nothing to average. A backward fill would copy a LATER reading into an earlier row: the model would see data it could not have at prediction time. A forward fill uses only earlier readings, but they may be old. Declare the column as FeatureField(nullable=False), and FeatureStore.compute() raises ValueError while it still holds nulls, so you must decide what to do",
                "C) A forward fill leaks future data and a backward fill does not; FeatureSchema chooses the right one by itself",
                "D) 31% nulls means the feature should be dropped; FeatureSchema removes every column with more than 20% nulls",
            ],
            "answer": "B",
            "explanation": (
                "A 1-hour window in which nobody measured the heart rate has no average. "
                "The gap can carry information of its own, because stable patients are often measured less. "
                "Forward fill repeats the last known value, which was available at that time. "
                "Backward fill brings in a value from the future, which is leakage. "
                "A FeatureSchema on its own is only a description. The check happens in FeatureStore.compute(). "
                "store() does not check, so call compute() first. "
                "Then fill forward, add an indicator column, or keep the nulls and declare the column nullable."
            ),
            "learning_outcome": "Diagnose irregular time-series nulls, identify backward-fill leakage, and apply FeatureSchema null validation",
        },
        {
            "id": "2.4.3",
            "lesson": "2.4",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "You repeat one bootstrap interval from Exercise 4 with different numbers of resamples "
                "(100, 1000, 10000) and log the three runs to ExperimentTracker. The CI widths are "
                "[47.2, 41.8, 41.3] respectively. "
                "What does this convergence pattern tell you about the choice of n_bootstrap, "
                "and at what value would you stop increasing it?"
            ),
            "options": [
                "A) From 1000 to 10000 resamples the width changes by only about 1% (41.8 to 41.3), so 1000 is enough for routine use. The random error of the bootstrap itself shrinks as O(1/√B): ten times more resamples reduce it by about 68%, but at 1000 it is already small",
                "B) Never stop: the interval becomes narrower without limit when n_bootstrap grows",
                "C) n_bootstrap should equal the sample size; use n_bootstrap=len(data)",
                "D) The convergence means bootstrap is not applicable to this data distribution"
            ],
            "answer": "A",
            "explanation": (
                "The random error of a bootstrap result falls as O(1/√B), where B is the number of resamples. "
                "Ten times more resamples leave 1/√10 ≈ 32% of it, a reduction of about 68%. "
                "From 100 to 1000 this changed the width visibly. "
                "From 1000 to 10000 the change (41.8 → 41.3) no longer matters for practical decisions. "
                "The width does not go to zero: it settles at a value set by the data and the sample size. "
                "For a final report, 10000 is still a good choice if it is quick to compute."
            ),
            "learning_outcome": "Use logged CI widths to justify a sufficient n_bootstrap value",
        },
        {
            "id": "2.1.3",
            "lesson": "2.1",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student wants to save the results of Exercise 1 in the team's database. "
                "Their .env file has the line DATABASE_URL=sqlite:///team_runs.db. "
                "The script runs without an error, but it prints sqlite:///ascent.db, "
                "and the runs do not appear in team_runs.db. What is the correct fix?"
            ),
            "code": (
                "from kailash_ml import ExperimentTracker\n"
                "from shared.kailash_helpers import get_connection_manager\n"
                "\n"
                "# Uses DATABASE_URL, or sqlite:///ascent.db when it is not set\n"
                "conn = get_connection_manager()\n"
                "print(conn.url)\n"
                "tracker = ExperimentTracker(conn)"
            ),
            "options": [
                "A) ExperimentTracker always writes to ascent.db; the address cannot be changed",
                "B) The address in .env must be in quotation marks, otherwise it is ignored",
                "C) Import get_connection_manager before ExperimentTracker, because the order of the imports decides",
                "D) Nothing in the script reads the .env file. Import setup_environment from shared.kailash_helpers and call setup_environment() before get_connection_manager()",
            ],
            "answer": "D",
            "explanation": (
                "A .env file is only a text file. Python does not read it by itself. "
                "setup_environment() finds the file and loads it with load_dotenv(), "
                "and then DATABASE_URL is an environment variable of the program. "
                "Call it before any code that needs such a variable. "
                "Exercises 4–8 of this module all begin with: "
                "from shared.kailash_helpers import setup_environment; setup_environment(). "
                "Without it there is often no error, only a default that you did not want."
            ),
            "learning_outcome": "Load environment variables with setup_environment() before code that reads them",
        },
        {
            "id": "2.5.3",
            "lesson": "2.5",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You check an online experiment every week with an always-valid p-value, as in Exercise 5. "
                "It stays above 0.05 for the first 3 weeks, then drops below 0.05 in week 4. "
                "Your manager says: 'Next time, let us use the traditional test. "
                "Its p-value was already 0.03 in week 2, so we could have shipped then.' "
                "Why is this reasoning wrong, and what does 'always-valid' mean for early stopping?"
            ),
            "options": [
                "A) The manager is right; the first sub-0.05 p-value is always the correct stopping point",
                "B) A traditional p-value is valid for one look that was planned in advance. Stopping at the first of several looks with p < 0.05 gives a false positive rate well above 5%. 'Always-valid' means that the false positive rate stays at or below 5% even if you check after every week and stop when the p-value crosses 0.05, so stopping in week 4 is sound",
                "C) The traditional p-value is wrong only because week 2 has fewer users; with twice as many users it could be checked at any time",
                "D) The always-valid p-value is just a lagging indicator; use the traditional p-value for decision timing",
            ],
            "answer": "B",
            "explanation": (
                "Traditional hypothesis testing assumes a single look at the end. "
                "Each additional look at the growing data gives chance another opportunity: "
                "with 10 equally spaced looks at α=0.05, the false positive rate is about 19%, not 5%. "
                "Always-valid (anytime-valid) p-values, such as those of the "
                "mixture sequential probability ratio test (mSPRT), keep the Type I error "
                "under control at every possible stopping time. "
                "The price is that they usually need more data to reach 0.05."
            ),
            "learning_outcome": "Explain why always-valid p-values are required for sequential testing and early stopping",
        },
        {
            "id": "2.8.4",
            "lesson": "2.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student runs the same script twice. Now get_training_set() returns every row twice. "
                "What is wrong, and what is a correct fix?"
            ),
            "code": (
                "async def save_features():\n"
                "    conn = ConnectionManager('sqlite:///features.db')\n"
                "    await conn.initialize()\n"
                "    fs = FeatureStore(conn)\n"
                "    await fs.register_features(schema)\n"
                "    await fs.store(features_df, schema)  # 15,000 rows\n"
                "    await conn.close()\n"
                "\n"
                "asyncio.run(save_features())  # after the second run: 30,000 rows"
            ),
            "options": [
                "A) Replace store() with fs.upsert(), which overwrites the old rows",
                "B) store() always adds rows. It does not check whether the same entity and timestamp are already there, and the second run adds the same 15,000 rows again. Store each row only once: for a full rebuild, start from an empty database file, as Exercise 8 does; for an update, pass only the new rows",
                "C) features_df needs a column called 'index'; store() then skips rows it already has",
                "D) Nothing is wrong; keep the rows with the latest timestamp after retrieving",
            ],
            "answer": "B",
            "explanation": (
                "register_features() does nothing the second time, because the same schema is already registered. "
                "store() then inserts the rows again. FeatureStore has no method that replaces or deletes rows, "
                "and changing only the version number does not help: the schema's name decides the table. "
                "The two copies have the same timestamp, so a filter on the latest timestamp keeps both. "
                "list_schemas() shows a row_count for each schema: "
                "look at it before you store, and you see whether the rows are already there."
            ),
            "learning_outcome": "Prevent FeatureStore duplicate rows by storing each row only once",
        },
        {
            "id": "2.3.4",
            "lesson": "2.3",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 3 applies Benjamini-Hochberg (BH-FDR) correction as an alternative "
                "to Bonferroni. Suppose you test three metrics: conversion (p=0.009), AOV (p=0.042) and revenue (p=0.018). "
                "BH-FDR with α=0.05 and m=3 gives thresholds k=1: 0.017, k=2: 0.033, k=3: 0.050. "
                "Rank the p-values and determine which survive BH-FDR. "
                "Does this differ from Bonferroni, and when should you prefer each?"
            ),
            "options": [
                "A) BH-FDR and Bonferroni always give identical results; they differ only in computation",
                "B) BH-FDR requires independent p-values; since conversion, AOV, and revenue are correlated, it cannot be applied",
                "C) BH-FDR is always less conservative; always prefer it over Bonferroni",
                "D) Ranked p-values: p(1)=0.009 ≤ 0.017 ✓, p(2)=0.018 ≤ 0.033 ✓, p(3)=0.042 ≤ 0.050 ✓. All three survive BH-FDR vs only one under Bonferroni. Use Bonferroni when controlling FWER (zero false positives critical, e.g., clinical trials); use BH-FDR when controlling FDR (acceptable to have some false positives among many discoveries, e.g., exploratory metric analysis)"
            ],
            "answer": "D",
            "explanation": (
                "BH-FDR step: rank p-values ascending, threshold k = (k/m)α. "
                "p(1)=0.009: threshold = (1/3)×0.05 = 0.017. 0.009 ≤ 0.017 ✓. "
                "p(2)=0.018: threshold = (2/3)×0.05 = 0.033. 0.018 ≤ 0.033 ✓. "
                "p(3)=0.042: threshold = (3/3)×0.05 = 0.050. 0.042 ≤ 0.050 ✓. "
                "All three survive. BH-FDR controls the expected fraction of false discoveries (FDR), "
                "not the probability of any false discovery (FWER). "
                "For exploratory business metrics, FDR control is often the right trade-off."
            ),
            "learning_outcome": "Apply BH-FDR step-up procedure and choose between FWER and FDR control based on context",
        },
        {
            "id": "2.1.4",
            "lesson": "2.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 1, you set a prior for the mean HDB price with μ₀=500,000 and σ₀=100,000. "
                "A classmate uses σ₀=500,000 (diffuse prior). "
                "With n=2,000 observations and a price std of about 129,000, how do the two posterior means differ, "
                "and what does the choice of σ₀ communicate to a stakeholder?"
            ),
            "options": [
                "A) The diffuse prior gives a posterior mean exactly equal to the MLE; the other prior gives 500,000",
                "B) Both posterior means are very close to the MLE, because the prior precision 1/σ₀² is tiny next to n/σ². σ₀=100,000 pulls the result towards 500,000 by less than 0.1% of the distance, σ₀=500,000 by even less. A diffuse prior says 'I have almost no prior knowledge'; σ₀=100,000 says 'I believe the mean is near 500,000, with moderate confidence'",
                "C) The diffuse prior pulls the posterior mean further towards 500,000, because a larger σ₀ gives the prior more weight",
                "D) σ₀ never affects the posterior mean, for any n; it affects only the width of the interval",
            ],
            "answer": "B",
            "explanation": (
                "Normal-Normal posterior precision: 1/σ₀² + n/σ². "
                "The data gives n/σ² = 2,000/129,000² = 1.2×10⁻⁷. "
                "With σ₀=500,000 the prior adds 4×10⁻¹², with σ₀=100,000 it adds 1×10⁻¹⁰. "
                "The prior's share is 0.003% in the first case and 0.08% in the second. "
                "The practical difference is communication: informative priors document domain expertise; "
                "diffuse priors signal the analysis is data-driven. With only a few observations, "
                "the choice would change the result."
            ),
            "learning_outcome": "Explain prior width's effect on posterior in Normal-Normal conjugate with large n",
        },
    ],
}

if __name__ == "__main__":
    for q in QUIZ["questions"]:
        print(f"\n{'=' * 60}")
        print(f"[{q['id']}] ({q['type']}) — Lesson {q['lesson']}  [{q['difficulty']}]")
        print(f"{'=' * 60}")
        print(q["question"])
        if q.get("code"):
            print(f"\n```python\n{q['code']}\n```")
        for opt in q["options"]:
            print(f"  {opt}")
        print(f"\nAnswer: {q['answer']}")
