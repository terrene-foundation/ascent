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
                (
                    "A) The prior mean is wrong by S$35,000, and the method moves a wrong prior onto the "
                    "sample mean"
                ),
                (
                    "B) The Normal-Normal method returns the sample mean, apart from a small rounding error"
                ),
                (
                    "C) Each side is weighted by its precision, and the data's n/σ² is about 8 times the "
                    "prior's 1/σ₀²"
                ),
                (
                    "D) The prior's standard deviation is smaller than the sample's, so the prior gets less "
                    "of the weight"
                )
            ],
            "answer": "C",
            "explanation": (
                "In Normal-Normal conjugacy, the posterior precision is 1/σ₀² + n/σ². Here n/σ² = "
                "3.29×10⁻⁹ and 1/σ₀² = 4×10⁻¹⁰. So the data's precision is about 8.2 times the prior's. "
                "The data's share is 3.29 / 3.69 = 89%, and 0.89 × 485,000 + 0.11 × 450,000 is about "
                "481,200. A smaller prior std would pull the result towards the prior, not away from it. "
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
                "Exercise 1 computes a 95% Bayesian credible interval [CI_low, CI_high] and a 95% "
                "bootstrap confidence interval. A regulator asks: 'Does this mean there is a 95% "
                "probability the true mean lies in [CI_low, CI_high]?' What is the right answer for each "
                "interval?"
            ),
            "options": [
                (
                    "A) Bayesian: yes, given the prior and the data. Bootstrap: no, the 95% describes the "
                    "method"
                ),
                (
                    "B) Bayesian: yes, given the prior and the data. Bootstrap: yes, it was built from the "
                    "same data"
                ),
                (
                    "C) Bayesian: no, only a full posterior gives a probability. Bootstrap: no, it has no "
                    "posterior"
                ),
                (
                    "D) Bayesian: no, because the prior may be wrong. Bootstrap: yes, because it uses only "
                    "the data"
                )
            ],
            "answer": "A",
            "explanation": (
                "The frequentist confidence interval is a statement about the procedure, not a single "
                "interval: 95% of the intervals built from repeated samples would contain the true mean. "
                "Any one interval contains it or does not. The Bayesian credible interval is a statement "
                "about the parameter given the observed data and prior. This distinction matters for "
                "regulatory communication: a 95% credible interval gives a direct probability statement, "
                "which is what most stakeholders intuitively want."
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
                (
                    "A) No. These counts are very unlikely under a true 50/50 split, so the lift may not come"
                    " from the feature"
                ),
                (
                    "B) Yes. With more than 20,000 users in the test, a lift of 2% is large enough to be "
                    "significant"
                ),
                (
                    "C) Not yet. Run the test for one more week, so that the two groups become equal in size"
                ),
                (
                    "D) Yes. The split of 51.6% to 48.4% is close to 50/50, and the very low p-value confirms"
                    " that it is correct"
                )
            ],
            "answer": "A",
            "explanation": (
                "χ² = (10,420 - 10,100)²/10,100 + (9,780 - 10,100)²/10,100 = 20.28. The split of 51.6% to"
                " 48.4% looks harmless, but with 20,200 users it is extremely unlikely under a true 50/50"
                " assignment: the p-value is far below 0.01. This is a sample ratio mismatch (SRM). It "
                "shows that the assignment or the data collection went wrong. The groups may then differ "
                "in more than the feature, so the comparison is not valid. More weeks do not repair a "
                "faulty assignment. Do not ship on this data. Find the cause first (for example a "
                "bucketing bug, bot traffic in one arm, or lost log entries), then run the test again."
            ),
            "learning_outcome": "Interpret SRM chi-square results and decide experiment validity",
        },
        {
            "id": "2.3.2",
            "lesson": "2.3",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "An A/B test measures three metrics at once: conversion rate, average order value (AOV), "
                "and revenue per user. All three are higher in the treatment group. You use the "
                "Bonferroni correction from Exercise 3 with α=0.05, so the adjusted threshold is 0.0167. "
                "Your p-values are: conversion=0.009, AOV=0.042, revenue=0.018. Which metrics survive "
                "Bonferroni correction, and what can you conclude about the treatment?"
            ),
            "options": [
                (
                    "A) All three, because each p-value is below 0.05. More people buy, they spend more, and "
                    "revenue rises"
                ),
                (
                    "B) None, because the three p-values together are above 0.0167. The test shows no effect "
                    "of the treatment"
                ),
                (
                    "C) Only conversion. More people buy, but there is no reliable evidence that they spend "
                    "more"
                ),
                (
                    "D) Conversion and revenue, because 0.018 is close to 0.0167. More people buy, and total "
                    "revenue rises"
                )
            ],
            "answer": "C",
            "explanation": (
                "Bonferroni correction: α_adj = 0.05/3 = 0.0167. Only conversion (0.009) is below 0.0167."
                " AOV (0.042) and revenue (0.018) both fail. The threshold is fixed before the test, so a"
                " value close to it does not count. This does not prove that spending stays the same. It "
                "means that this test gives no statistically reliable evidence, at the corrected "
                "threshold, that people spend more per order or that total revenue rises. For now, the "
                "business case must rest on the conversion lift alone."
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
                "A student implements bootstrap confidence intervals but every run gives a different "
                "interval even with the same data. What is the cause?"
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
                "ci = bootstrap_ci(revenue_data)"
            ),
            "options": [
                "A) np.random.choice() draws from a normal distribution and not from the data",
                "B) The two percentile limits are wrong, so it is not a 95% interval",
                "C) replace=True draws some values twice; a bootstrap needs replace=False",
                "D) No random seed is fixed, so each run draws a different set of samples"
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
                (
                    "A) Percentile: it reads its limits from the distribution, so it corrects for the skew by"
                    " itself"
                ),
                (
                    "B) Basic (pivotal): it mirrors the percentile interval, so its long side points the "
                    "right way"
                ),
                (
                    "C) BCa: it corrects for bias and for skewness, so it is usually the most accurate of the"
                    " three"
                ),
                (
                    "D) The mean of all three intervals: the errors of the three methods cancel each other "
                    "out"
                )
            ],
            "answer": "C",
            "explanation": (
                "The percentile interval reads its limits straight from the bootstrap distribution. It "
                "makes no correction when that distribution is shifted or when the standard error changes"
                " with the value of the statistic, and both are common with skewed data. The BCa interval"
                " applies two corrections: the bias correction (z₀) adjusts for the shift, and the "
                "acceleration (a) adjusts for the changing standard error. The basic interval mirrors the"
                " percentile interval around the estimate, so with skewed data its long side often points"
                " the wrong way. So BCa is usually the most accurate of the three when the distribution "
                "is skewed. The mean of three intervals makes no such correction."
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
                "You apply CUPED, as in Exercise 5, to another experiment. The pre-experiment covariate X"
                " (pre-period revenue) has correlation ρ = 0.68 with the post-period metric Y (revenue). "
                "The unadjusted variance is Var(Y) = 12,400. What is the variance of the CUPED-adjusted "
                "metric Y_adj, and by about how much does the confidence interval become narrower?"
            ),
            "options": [
                "A) Var(Y_adj) = 12,400 × 0.68 = 8,432; the interval becomes about 32% narrower",
                "B) Var(Y_adj) = 12,400 × 0.68² = 5,734; the interval becomes about 32% narrower",
                (
                    "C) Var(Y_adj) = 12,400 × (1 - 0.68) = 3,968; the interval becomes about 68% narrower"
                ),
                (
                    "D) Var(Y_adj) = 12,400 × (1 - 0.68²) = 6,666; the interval becomes about 27% narrower"
                )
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
                "In Exercise 5, you use ExperimentTracker to log the CUPED run. A colleague suggests "
                "logging only the unadjusted result 'because it is simpler'. What do you lose, and how "
                "can the tracker record it?"
            ),
            "options": [
                (
                    "A) The covariate, θ and the adjusted lift; log_params() stores settings, log_metrics() "
                    "stores numbers"
                ),
                (
                    "B) Nothing; the tracker applies CUPED by itself as soon as it detects a covariate in the"
                    " data"
                ),
                (
                    "C) Nothing; run.log_cuped() can work out the adjusted result later from the unadjusted "
                    "one"
                ),
                (
                    "D) Only the adjusted p-value; the tracker stores settings but no numbers, so write it to"
                    " a CSV file"
                )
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
                "You repeat the DiD analysis of Exercise 6 for another cooling measure. Before the policy"
                " date, prices in the treatment towns already rise much faster than in the control towns."
                " What does this mean for your DiD estimate, and what do you do next?"
            ),
            "options": [
                (
                    "A) DiD removes the difference between the trends, so the estimate is sound. Report it "
                    "with its standard error"
                ),
                (
                    "B) Trends matter only after the policy date, so the estimate is sound. Compare the later"
                    " trends to confirm it"
                ),
                (
                    "C) The estimate is biased only if the pre-period is short. Add earlier months until it "
                    "is the longer period"
                ),
                (
                    "D) The estimate is probably biased. Run a placebo test: the same DiD with a fake, "
                    "earlier policy date"
                )
            ],
            "answer": "D",
            "explanation": (
                "DiD's key identifying assumption is parallel counterfactual trends: absent the "
                "treatment, both groups would have moved together. Nobody can observe this after the "
                "policy date, but different trends before it are strong evidence against it. DiD removes "
                "a constant gap between the groups, not a difference in trend, and a longer pre-period "
                "does not change that. The placebo test in Exercise 6 moves the policy date one year "
                "earlier, where no true effect should exist. If DiD still finds a 'significant' effect, "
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
                "features = engineer.fit(vitals_df, target='mortality')\n"
                "selected = engineer.transform(vitals_df)"
            ),
            "options": [
                (
                    "A) FeatureEngineer has no fit() or transform(); its steps are generate() and select()"
                ),
                (
                    "B) FeatureEngineer reserves the name 'mortality'; the target column needs another name"
                ),
                (
                    "C) FeatureEngineer runs asynchronously; fit() and transform() must be called with await"
                ),
                (
                    "D) FeatureEngineer takes only NumPy arrays; vitals_df must be converted before fit()"
                )
            ],
            "answer": "A",
            "explanation": (
                "FeatureEngineer is a Kailash engine with its own API, not an sklearn transformer. The "
                "correct pattern is: candidates = engineer.generate(vitals_df, schema) followed by "
                "selected = engineer.select(candidates.data, candidates, target='mortality'). generate() "
                "creates candidate features. select() ranks them against the target and keeps the best. "
                "The schema is a FeatureSchema that names the columns to build from. Neither call needs "
                "await. The fit/transform naming comes from sklearn, so here it causes AttributeError."
            ),
            "learning_outcome": "Use the correct FeatureEngineer API (generate/select, not fit/transform)",
        },
        {
            "id": "2.7.2",
            "lesson": "2.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In a hospital, doctors order a lactate test mainly for patients who look very ill. You "
                "build a table with one row per ICU admission and profile it with DataExplorer: "
                "lactate_level has 62% nulls and creatinine has 41% nulls. Should you fill the nulls with"
                " the mean alone, or also add an indicator column?"
            ),
            "options": [
                (
                    "A) Add an indicator: a null often means that the doctor saw no need for the test"
                ),
                (
                    "B) The mean alone: the nulls are spread by chance (MCAR), so they tell you nothing"
                ),
                "C) Neither: a column with more than 50% nulls holds no information, so drop it",
                "D) The mean alone: a null often means that the patient was too ill for the test"
            ],
            "answer": "A",
            "explanation": (
                "The values are not missing completely at random (not MCAR): whether a value exists "
                "depends on how ill the patient looks. If the recorded data explains this fully, it is "
                "called MAR. If it depends on the missing value itself, it is MNAR. In both cases, mean "
                "imputation gives every untested patient the average of the tested, sicker patients. An "
                "indicator column (lactate_level_is_null = 1 or 0) lets the model learn from 'this "
                "patient did not get a lactate test'. That is useful even when 62% of the values are "
                "missing."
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
                "RuntimeError at fs.initialize(). What is wrong with this async function?"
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
                "A) table_prefix must not end with an underscore, so no table can be created",
                "B) asyncio.run() cannot run FeatureStore, so the function needs a thread pool",
                "C) register_features() must come before fs.initialize(), so that a table exists",
                "D) await conn.initialize() is missing, so there is no open database connection"
            ],
            "answer": "D",
            "explanation": (
                "ConnectionManager('...') only remembers the address. await conn.initialize() must come "
                "next: it opens the connection. FeatureStore.initialize() then uses this connection to "
                "create its own table. Without an open connection it raises 'RuntimeError: "
                "ConnectionManager is not initialized'. The pattern is always: create → await initialize "
                "→ use → await close."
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
                (
                    "A) It reads every table faster than Parquet, and it keeps all features in memory between"
                    " two runs"
                ),
                (
                    "B) It finds values that were computed with future data, and it removes them before the "
                    "training"
                ),
                (
                    "C) It returns the latest row up to a given date, and it refuses a changed schema under "
                    "an old name"
                ),
                (
                    "D) It stores the type of each column, and it records by itself which model used which "
                    "features"
                )
            ],
            "answer": "C",
            "explanation": (
                "With a plain file, everybody writes the date filter again, and one mistake lets data "
                "from the future into training. With get_features(..., as_of=date), the store applies the"
                " filter: for each entity, it returns the latest row stamped on or before that date. Each"
                " registered schema has a name, a version and typed fields, and a different definition "
                "under the same name raises an error. Parquet also stores column types, but it does not "
                "check them against a definition. The store relies on the timestamps you gave it: it "
                "cannot see how a value was computed, so your feature code must also avoid future data. "
                "The store does not record which model used which features. Exercise 8 does that with "
                "ExperimentTracker, by logging the schema name, its version and the cut-off date with the"
                " run."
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
                (
                    "A) Add the column to hdb_features; the production model ignores columns that it does not"
                    " know"
                ),
                (
                    "B) Register it as hdb_features with version=2; the store keeps both versions, and each "
                    "model picks one"
                ),
                (
                    "C) Register it under a new name, hdb_features_v2; the production model keeps reading "
                    "with schema_v1"
                ),
                (
                    "D) Store the new values in a column that exists; the number of columns then stays the "
                    "same"
                )
            ],
            "answer": "C",
            "explanation": (
                "Production models have a fixed input contract — the exact feature columns and their "
                "meaning. FeatureStore keeps one table for each schema NAME. Registering a changed "
                "definition under an existing name raises ValueError, even with a new version number. "
                "That is why Exercise 8 uses the name hdb_property_features_v2. The old table stays as it"
                " was, and schema_v1 always leads to it: fs.get_features(entity_ids, feature_names, "
                "schema=schema_v1, as_of=prediction_time). as_of leaves out rows that are stamped later "
                "than the prediction time."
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
                "When computing the MLE for a Bernoulli parameter (e.g., the share of viewings that end "
                "in a sale), you observe 42 successes in 180 trials. The MLE is p̂ = 0.233. A student "
                "argues 'MLE always gives the most likely value so we can report it alone'. The Fisher "
                "Information is I(p) = n / (p(1-p)) ≈ 1006. What does it tell you about this argument?"
            ),
            "options": [
                (
                    "A) The student is right: with I(p) ≈ 1006, far above n = 180, the estimate has no error"
                ),
                "B) The estimate is uncertain: the standard error is 1 / √I(p), about 0.032",
                (
                    "C) The estimate is biased: the MLE of a share is too low by 1 / √I(p), about 0.032"
                ),
                "D) The estimate is almost exact: the standard error is 1 / I(p), about 0.001",
            ],
            "answer": "B",
            "explanation": (
                "The MLE is the value that makes the observed data most likely. That does not make it "
                "precise. Fisher Information measures how sharply the likelihood peaks around the MLE. A "
                "higher I(p) means a smaller possible error. The Cramér-Rao bound gives the minimum "
                "variance of an unbiased estimator: Var(p̂) >= 1/I(p). The MLE of a share is unbiased. "
                "Here SE = 1/√1006 ≈ 0.032, or 3.2 percentage points, and the 95% CI is [0.172, 0.295]. "
                "This is fairly wide, so report it together with the estimate."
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
                "A) combined is not sorted, so its first part does not match the control group",
                "B) The loop never shuffles combined, so every 'permutation' is the real data",
                "C) np.concatenate() mixes the two groups; np.stack() would keep them apart",
                "D) The comparison >= also counts equal values; with > the p-value is correct",
            ],
            "answer": "B",
            "explanation": (
                "The permutation test relies on randomly reassigning observations to groups. Without a "
                "shuffle, every iteration uses the original order: perm[:n_control] is always the control"
                " group, so every perm_diff equals the observed difference. All 10,000 values pass the "
                "test '>= observed', and the p-value is 1.0. With > instead, it would always be 0.0, "
                "which is just as wrong. The fix: perm = rng.permutation(combined), with rng = "
                "np.random.default_rng(42) before the loop. A Generator with a fixed seed makes the "
                "shuffles random but repeatable."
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
                (
                    "A) An experiment holds the runs of one exercise file only. In it, the names of the runs "
                    "must differ"
                ),
                (
                    "B) An experiment holds three runs at most. In it, the tracker marks the run with the "
                    "best interval"
                ),
                (
                    "C) The bootstrap runs answer one question. In one experiment, their shared metrics can "
                    "be compared"
                ),
                (
                    "D) The tracker averages all runs of an experiment. In it, the average interval is the "
                    "final result"
                )
            ],
            "answer": "C",
            "explanation": (
                "ExperimentTracker organises work as experiments → runs → params and metrics. Put runs in"
                " one experiment when you want to choose between them or explain their differences: here,"
                " the same median with three interval methods, each with ci_lower, ci_upper and ci_width."
                " list_runs(experiment_name) returns the runs, and compare_runs(run_ids) aligns their "
                "params and metrics by name. The names must match: a metric that only one run has shows "
                "None for the others. An A/B test on shop revenue and a study of flat prices share no "
                "such question, so their numbers cannot be ranked against each other."
            ),
            "learning_outcome": "Decide which runs belong in one ExperimentTracker experiment so that they can be compared",
        },
        {
            "id": "2.7.3",
            "lesson": "2.7",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "The vitals table in Exercise 7 is an irregular time-series: readings come at different "
                "intervals. Suppose you compute the average heart rate of the last hour with Polars, and "
                "the result is null for 31% of rows. You declare the column as "
                "FeatureField(nullable=False) and call FeatureStore.compute(). You could fill the nulls "
                "forward (with the last earlier value) or backward (with the next later value). Which "
                "statement about the cause, the filling and the check is right?"
            ),
            "options": [
                (
                    "A) The file was loaded in the wrong order. Both fills leak future data. compute() sorts "
                    "the rows"
                ),
                (
                    "B) Some windows hold no reading. A backward fill leaks future data. compute() raises an "
                    "error"
                ),
                (
                    "C) Some windows hold no reading. A forward fill leaks future data. compute() fills the "
                    "nulls"
                ),
                (
                    "D) One hour is too long for a window. Neither fill leaks future data. compute() drops "
                    "the column"
                ),
            ],
            "answer": "B",
            "explanation": (
                "A 1-hour window in which nobody measured the heart rate has no average. The gap can "
                "carry information of its own, because stable patients are often measured less. Forward "
                "fill repeats the last known value, which was available at that time, although it may be "
                "old. Backward fill brings in a value from the future, which is leakage. A FeatureSchema "
                "on its own is only a description. The check happens in FeatureStore.compute(): it raises"
                " ValueError while a column with nullable=False still holds nulls, so you must decide "
                "what to do. store() does not check, so call compute() first. Then fill forward, add an "
                "indicator column, or keep the nulls and declare the column nullable."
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
                "(100, 1000, 10000) and log the three runs to ExperimentTracker. The CI widths are [47.2,"
                " 41.8, 41.3] respectively. What does this convergence pattern tell you about the choice "
                "of n_bootstrap, and where would you stop for routine use?"
            ),
            "options": [
                (
                    "A) Stop at 1000: with ten times more resamples, the width changes by only about 1%"
                ),
                (
                    "B) Go on after 10000: the interval becomes narrower without limit when n_bootstrap grows"
                ),
                (
                    "C) Stop at the sample size: with fewer resamples than rows, some rows are left out"
                ),
                (
                    "D) Stop at 100: it gives the widest interval, and a wider interval is more accurate"
                )
            ],
            "answer": "A",
            "explanation": (
                "The random error of a bootstrap result falls as O(1/√B), where B is the number of "
                "resamples. Ten times more resamples leave 1/√10 ≈ 32% of it, a reduction of about 68%. "
                "From 100 to 1000 this changed the width visibly. From 1000 to 10000 the change (41.8 → "
                "41.3) no longer matters for practical decisions. The width does not go to zero: it "
                "settles at a value set by the data and the sample size. For a final report, 10000 is "
                "still a good choice if it is quick to compute. The number of resamples does not depend "
                "on the number of rows, because every resample already has the size of the data. The "
                "wider interval at 100 comes from random error, and it is not more accurate."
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
                (
                    "A) ExperimentTracker writes only to ascent.db; copy the runs to team_runs.db after each "
                    "run"
                ),
                (
                    "B) The address in the .env file has no quotation marks; add them, or Python ignores the "
                    "line"
                ),
                (
                    "C) The imports are in the wrong order; import get_connection_manager before "
                    "ExperimentTracker"
                ),
                "D) Nothing in the script reads the .env file; first call setup_environment()",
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
                "You check an online experiment every week with an always-valid p-value, as in Exercise "
                "5. It stays above 0.05 for the first 3 weeks, then drops below 0.05 in week 4. Your "
                "manager says: 'Next time, let us use the traditional test. Its p-value was already 0.03 "
                "in week 2, so we could have shipped then.' What do you answer?"
            ),
            "options": [
                (
                    "A) Good idea: the first p-value below 0.05 is the right moment to stop, whichever test "
                    "you use"
                ),
                (
                    "B) The traditional p-value is valid for one planned look, the always-valid one for a "
                    "stop after any look"
                ),
                (
                    "C) Week 2 had too few users; with twice as many, the traditional p-value could be "
                    "checked every week"
                ),
                (
                    "D) The always-valid p-value only reacts later; both tests give the same rate of false "
                    "positives"
                ),
            ],
            "answer": "B",
            "explanation": (
                "Traditional hypothesis testing assumes a single look at the end. Each additional look at"
                " the growing data gives chance another opportunity: with 10 equally spaced looks at "
                "α=0.05, the false positive rate is about 19%, not 5%. Always-valid (anytime-valid) "
                "p-values, such as those of the mixture sequential probability ratio test (mSPRT), keep "
                "the Type I error (the false positive rate) at or below 5% at every possible stopping "
                "time. So it was sound to stop in week 4. The price is that they usually need more data "
                "to reach 0.05."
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
                (
                    "A) store() cannot replace old rows; use fs.upsert() instead, which overwrites them"
                ),
                (
                    "B) store() always adds rows; store each row only once, or rebuild from an empty file"
                ),
                (
                    "C) features_df needs a column 'index'; with it, store() skips the rows it already has"
                ),
                (
                    "D) The rows are stored correctly; after reading, keep those with the latest timestamp"
                ),
            ],
            "answer": "B",
            "explanation": (
                "register_features() does nothing the second time, because the same schema is already "
                "registered. store() then inserts the same 15,000 rows again, because it does not check "
                "whether an entity and timestamp are already there. For a full rebuild, start from an "
                "empty database file, as Exercise 8 does. For an update, pass only the new rows. "
                "FeatureStore has no method that replaces or deletes rows, and changing only the version "
                "number does not help: the schema's name decides the table. The two copies have the same "
                "timestamp, so a filter on the latest timestamp keeps both. list_schemas() shows a "
                "row_count for each schema: look at it before you store, and you see whether the rows are"
                " already there."
            ),
            "learning_outcome": "Prevent FeatureStore duplicate rows by storing each row only once",
        },
        {
            "id": "2.3.4",
            "lesson": "2.3",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 3 applies Benjamini-Hochberg (BH-FDR) correction as an alternative to "
                "Bonferroni. Suppose you test three metrics: conversion (p=0.009), AOV (p=0.042) and "
                "revenue (p=0.018). BH-FDR with α=0.05 and m=3 gives thresholds k=1: 0.017, k=2: 0.033, "
                "k=3: 0.050. Which metrics survive each correction, and when does BH-FDR suit better?"
            ),
            "options": [
                (
                    "A) BH-FDR: only conversion. Bonferroni: only conversion. The two differ in the "
                    "calculation, so use either one"
                ),
                (
                    "B) BH-FDR: conversion and revenue. Bonferroni: only conversion. BH-FDR suits a search "
                    "among many metrics"
                ),
                (
                    "C) BH-FDR: all three. Bonferroni: only conversion. BH-FDR suits a trial where no false "
                    "positive is allowed"
                ),
                (
                    "D) BH-FDR: all three. Bonferroni: only conversion. BH-FDR suits a search among many "
                    "metrics"
                )
            ],
            "answer": "D",
            "explanation": (
                "BH-FDR step: rank p-values ascending, threshold k = (k/m)α. p(1)=0.009: threshold = "
                "(1/3)×0.05 = 0.017. 0.009 ≤ 0.017 ✓. p(2)=0.018: threshold = (2/3)×0.05 = 0.033. 0.018 ≤"
                " 0.033 ✓. p(3)=0.042: threshold = (3/3)×0.05 = 0.050. 0.042 ≤ 0.050 ✓. All three "
                "survive, against only one under Bonferroni (threshold 0.017). BH-FDR controls the "
                "expected fraction of false discoveries (FDR), not the probability of any false discovery"
                " (FWER). For exploratory business metrics, FDR control is often the right trade-off: "
                "some false positives among many findings are acceptable. Where a single false positive "
                "does harm, as in a clinical trial, use Bonferroni."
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
                (
                    "A) The diffuse prior gives the MLE and the other one gives 500,000. A small σ₀ says "
                    "'ignore the data'"
                ),
                (
                    "B) Both means are very close to the MLE. A small σ₀ says 'I am fairly sure', a large one"
                    " 'I know little'"
                ),
                (
                    "C) The diffuse prior pulls the mean further towards 500,000. A large σ₀ says 'I am very "
                    "sure'"
                ),
                (
                    "D) σ₀ does not affect the mean, only the width of the interval. A large σ₀ says 'my "
                    "sample is small'"
                ),
            ],
            "answer": "B",
            "explanation": (
                "Normal-Normal posterior precision: 1/σ₀² + n/σ². The data gives n/σ² = 2,000/129,000² = "
                "1.2×10⁻⁷. With σ₀=500,000 the prior adds 4×10⁻¹², with σ₀=100,000 it adds 1×10⁻¹⁰. The "
                "prior's share is 0.003% in the first case and 0.08% in the second, so each prior moves "
                "the result towards 500,000 by less than 0.1% of the distance. The practical difference "
                "is communication: informative priors document domain expertise; diffuse priors signal "
                "the analysis is data-driven. σ₀=100,000 says 'I believe the mean is near 500,000, with "
                "moderate confidence'. With only a few observations, the choice would change the result."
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
