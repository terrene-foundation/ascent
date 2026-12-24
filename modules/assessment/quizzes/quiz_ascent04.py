# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 4 — AI-Resilient Assessment Questions

Unsupervised ML, Anomaly Detection & NLP
Covers: clustering, EM/GMM, PCA, EnsembleEngine, NLP (TF-IDF/BERTopic),
        DriftMonitor, deep learning, OnnxBridge
"""

QUIZ = {
    "module": "ASCENT04",
    "title": "Unsupervised ML, Anomaly Detection & NLP",
    "questions": [
        # ── Lesson 1: Clustering ──────────────────────────────────────────
        {
            "id": "4.1.1",
            "lesson": "4.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You run the methods of Exercise 1 on the customers of another shop. "
                "The silhouette scores are:\n\n"
                "  K-means (k=5):  0.41\n"
                "  GMM (k=5):      0.38\n"
                "  HDBSCAN:        0.52 (18% of the customers are noise, label -1, and are not scored)\n\n"
                "A marketing team wants 5 segments, and every customer must be in exactly one of them. "
                "Which algorithm should you recommend and why?"
            ),
            "options": [
                (
                    "A) HDBSCAN — it has the highest silhouette score, so its segments are the best for every"
                    " use"
                ),
                (
                    "B) GMM — it gives shares per customer, so nobody needs to be put into only one segment"
                ),
                (
                    "C) K-means — it puts every customer into one of 5 segments and scores better than GMM"
                ),
                (
                    "D) HDBSCAN with a larger min_cluster_size — it then finds 5 segments and has no noise"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The scores do not measure the same thing. The 0.52 covers only the customers that "
                "HDBSCAN was sure about; the difficult 18% are left out, which lifts the score. The "
                "team's requirement decides here, not the highest number: HDBSCAN leaves 18% of the "
                "customers without a segment, and you cannot tell it to find 5. A larger min_cluster_size"
                " usually gives fewer clusters and does not remove the noise. HDBSCAN would be a good "
                "choice if 'belongs to no group' were a useful answer."
            ),
            "learning_outcome": "Select clustering algorithm based on operational constraints, not just silhouette score",
        },
        {
            "id": "4.1.2",
            "lesson": "4.1",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student runs K-means on customer data. The four clusters differ only in "
                "total_revenue; satisfaction_score is the same in all of them. What is wrong?"
            ),
            "code": (
                "from kailash_ml import ClusteringEngine\n"
                "\n"
                "# total_revenue: 0 to 10,000 dollars; satisfaction_score: 1 to 5\n"
                "data = customers.select('total_revenue', 'satisfaction_score')\n"
                "result = ClusteringEngine().fit(data, algorithm='kmeans', n_clusters=4)"
            ),
            "options": [
                (
                    "A) K-means needs a target column; without one it uses only the first column of the data"
                ),
                (
                    "B) n_clusters must equal the number of features, so with these two columns it must be 2"
                ),
                (
                    "C) The features are not scaled, so revenue outweighs satisfaction in the distances"
                ),
                (
                    "D) random_state is missing, so K-means starts from revenue and ignores satisfaction"
                ),
            ],
            "answer": "C",
            "explanation": (
                "K-means assigns each point to the nearest centre, and the distance adds up the squared "
                "differences of all features. A difference of 1,000 dollars counts a million, and a "
                "difference of 4 points in satisfaction counts only 16. So scale the features first. "
                "StandardScaler, for example, gives every feature mean 0 and standard deviation 1, so "
                "each one can influence the clusters. Exercise 1 scales the data before it clusters. "
                "(random_state only makes the result repeatable.)"
            ),
            "learning_outcome": "Scale features before distance-based clustering",
        },
        # ── Lesson 2: EM and GMM ──────────────────────────────────────────
        {
            "id": "4.2.1",
            "lesson": "4.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You fit a GMM with 3 components to customer revenue data. The fitted component means are"
                " S$180, S$520, and S$1,840 with mixing weights 0.62, 0.31, and 0.07. After E-step, "
                "customer A has responsibilities [0.71, 0.24, 0.05]. What does this mean in practice, and"
                " what happens to it if you keep only one label per customer, as K-means does?"
            ),
            "options": [
                (
                    "A) A is most likely a low-value customer. One label hides the 24% chance of being "
                    "mid-value"
                ),
                (
                    "B) A belongs to all three segments equally. One label hides two memberships of the same "
                    "size"
                ),
                (
                    "C) The values add up to 1, so the GMM has converged. One label keeps all of this "
                    "information"
                ),
                (
                    "D) A spends 71% of the money in the low-value segment. One label hides where the rest "
                    "goes"
                ),
            ],
            "answer": "A",
            "explanation": (
                "GMM responsibilities (posterior probabilities from the E-step) represent soft "
                "membership. Customer A is most likely low-value (0.71) but has meaningful mid-value "
                "probability (0.24). These are probabilities, not parts of what the customer spends. They"
                " add up to 1 after every E-step, so the sum says nothing about convergence. With one "
                "label, customer A is simply in segment 1 (lowest mean). K-means gives only the number of"
                " the nearest centre, so you cannot see whether a customer is a clear case or close to "
                "the border. GMM's soft assignment is useful when the 24% mid-value probability should "
                "influence which campaign tier the customer receives."
            ),
            "learning_outcome": "Interpret GMM responsibility values and contrast with K-means hard assignment",
        },
        # ── Lesson 3: PCA and dimensionality reduction ─────────────────────
        {
            "id": "4.3.1",
            "lesson": "4.3",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Your e-commerce dataset has 85 features after one-hot encoding. "
                "You want to show the customer groups in a 2D picture. "
                "With PCA the groups lie on top of each other, and the first two components hold "
                "only 28% of the variance. You propose UMAP. "
                "Why can UMAP show more here, and what do you give up?"
            ),
            "options": [
                (
                    "A) It keeps near neighbours together and may bend the space. You give up axes that you "
                    "can read"
                ),
                (
                    "B) It keeps 100% of the variance in only two dimensions. You give up nothing but "
                    "computing time"
                ),
                (
                    "C) It is PCA with a faster algorithm. You give up the exact position of each single "
                    "customer"
                ),
                (
                    "D) It looks for clusters with K-means first. You give up all clusters that are not "
                    "spherical"
                ),
            ],
            "answer": "A",
            "explanation": (
                "PCA is linear: it looks at the data from the one direction that shows the most variance."
                " 72% of the variance is not in this picture, so groups can hide behind each other. UMAP "
                "builds a graph of near neighbours and draws a map that respects it. It may bend the "
                "space to do so, so groups that lie on top of each other in PCA's flat picture can come "
                "apart. The price is the meaning of the axes: a PCA component is a weighted sum of "
                "features that you can read, a UMAP axis is not. Use the map for the question 'which "
                "customers are alike?'. Do not read the size of a group or the distance between two "
                "groups as a fact, and check the groups in the original features."
            ),
            "learning_outcome": "Select a dimensionality reduction method and name what is lost with it",
        },
        # ── Lesson 4: EnsembleEngine ──────────────────────────────────────
        {
            "id": "4.4.1",
            "lesson": "4.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You run EnsembleEngine().stack(models, data, target='default') on a credit scoring task. "
                "On the same held-out rows the base models score AUC 0.847 (LightGBM), 0.839 (XGBoost) and "
                "0.801 (LogisticRegression). The stacked ensemble scores 0.861. "
                "A colleague points out that the gain over the best single model is small (0.014). "
                "Under what conditions is stacking NOT worth the added complexity?"
            ),
            "options": [
                (
                    "A) When one base model scores lower than the others, because it pulls the whole ensemble"
                    " down"
                ),
                (
                    "B) When the gain in AUC is smaller than 0.05, because a gain of that size can only be "
                    "luck"
                ),
                (
                    "C) When the base models make different mistakes, because the second model cannot combine"
                    " them"
                ),
                (
                    "D) When the base models make mostly the same mistakes, because little is left to correct"
                ),
            ],
            "answer": "D",
            "explanation": (
                "Stacking gains most when the base models are good and differ from each other. LightGBM "
                "and XGBoost both build boosted trees, so their mistakes are often alike. If they are "
                "wrong about the same customers, the second model has little to correct. Then a small "
                "gain may not pay for running, storing and watching three base models instead of one. The"
                " logistic regression is weaker, but it works differently and may add more. In production"
                " every request must pass through all base models and the second model, and a decision is"
                " harder to explain. No fixed limit decides this. Whether 0.014 is worth that depends on "
                "the money behind it, and first on whether the gain holds on other rows."
            ),
            "learning_outcome": "Identify when stacking adds insufficient value due to base model correlation",
        },
        # ── Lesson 5: NLP, TF-IDF, BERTopic ─────────────────────────────
        {
            "id": "4.5.1",
            "lesson": "4.5",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Use the plain formulas from Exercise 5: TF-IDF = TF × IDF, with IDF = ln(N / df). "
                "In a collection of Singapore news, the word 'Singapore' appears in 94% of all documents, so its "
                "IDF is 0.062. The word 'monetary' appears in 3% of the documents, so its IDF is 3.507. "
                "One document contains both words with TF = 0.08 each. "
                "What are the TF-IDF scores for each word in this document, "
                "and which word says more about it?"
            ),
            "options": [
                (
                    "A) Singapore 0.08, monetary 0.08. Neither says more, because TF is the same for both "
                    "words"
                ),
                (
                    "B) Singapore 0, monetary 0.281. 'monetary', because a word in over 90% of the documents "
                    "gets 0"
                ),
                (
                    "C) Singapore 0.062, monetary 3.507. 'monetary', because only the IDF counts and not the "
                    "TF"
                ),
                (
                    "D) Singapore 0.005, monetary 0.281. 'monetary', because it separates this document from "
                    "others"
                ),
            ],
            "answer": "D",
            "explanation": (
                "ln(1 / 0.94) = 0.062 and ln(1 / 0.03) = 3.507. Singapore: 0.08 × 0.062 = 0.005. "
                "monetary: 0.08 × 3.507 = 0.281. TF is the same for both words, so the scores differ only"
                " through IDF: the score of 'monetary' is about 57 times higher. 'Singapore' says almost "
                "nothing here, because nearly every document contains it. But its score is not 0: with "
                "this formula, only a word in all documents gets 0. Few documents contain 'monetary', so "
                "it separates this document from the others. scikit-learn uses a slightly different IDF, "
                "ln((1 + N) / (1 + df)) + 1, and then scales each document to length 1. Its numbers are "
                "different, but the order of the two words is the same."
            ),
            "learning_outcome": "Compute and interpret TF-IDF values to identify discriminative terms",
        },
        {
            "id": "4.5.2",
            "lesson": "4.5",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You have 50,000 news articles and want to discover topics. Different newspapers "
                "use different words for the same thing, such as 'flat', 'apartment' and 'unit'. "
                "You can use one GPU for 2 hours. "
                "Exercise 5 contains both NMF (on TF-IDF) and BERTopic. "
                "Which fits this problem better, and what does BERTopic "
                "require that NMF does not?"
            ),
            "options": [
                (
                    "A) NMF — it compares the meaning of articles. BERTopic needs a much larger TF-IDF table"
                ),
                (
                    "B) NMF — it works without labels. BERTopic needs articles that already have a topic "
                    "label"
                ),
                (
                    "C) BERTopic — it compares the meaning of articles. It needs a pretrained embedding model"
                ),
                (
                    "D) BERTopic — it treats synonyms as one word. It needs a list of words with the same "
                    "meaning"
                ),
            ],
            "answer": "C",
            "explanation": (
                "NMF splits the TF-IDF table into topics, so it sees only which words appear together. It"
                " needs only that table and the number of topics, and it runs quickly on a CPU. BERTopic "
                "turns each article into an embedding, so articles with a similar meaning can end up "
                "together even if they use other words. It needs no labels and no list of synonyms, but a"
                " pretrained sentence-embedding model, such as all-MiniLM-L6-v2. After the embedding it "
                "reduces the dimensions with UMAP, finds groups with HDBSCAN and describes each group "
                "with its typical words. all-MiniLM-L6-v2 is a small model, so 2 hours on a GPU should be"
                " enough, but time it on 1,000 articles first. Such a model reads only the beginning of a"
                " long article. Whether the topics are really better is a question for your data: compare"
                " both methods with NPMI, as in Exercise 5, and read some articles of each topic."
            ),
            "learning_outcome": "Identify BERTopic's sentence transformer requirement vs NMF's TF-IDF input",
        },
        # ── Lesson 6: DriftMonitor ────────────────────────────────────────
        {
            "id": "4.6.1",
            "lesson": "4.6",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You watch a credit model with DriftMonitor, as in Exercise 6. One feature of the report "
                "looks like this:\n"
                "\n"
                "  feature_name: debt_to_income\n"
                "  psi: 0.42\n"
                "  ks_statistic: 0.31, ks_pvalue: 0.0001\n"
                "  drift_type: severe\n"
                "\n"
                "The model was trained in 2023. It is now the end of 2026. You look after this model in a"
                " Singapore bank. What should you do?"
            ),
            "options": [
                (
                    "A) Do nothing: a PSI below 0.5 is within the normal range for a model that is three "
                    "years old"
                ),
                (
                    "B) Raise psi_threshold to 0.5, and record that the limit must grow with the age of the "
                    "model"
                ),
                (
                    "C) Check the data, test the model on recent customers with known results, and record "
                    "what you decide"
                ),
                (
                    "D) Retrain at once: the PSI proves that the link between the feature and default has "
                    "changed"
                ),
            ],
            "answer": "C",
            "explanation": (
                "Common rules of thumb: PSI below 0.1 = no relevant shift, 0.1 to 0.25 = moderate "
                "(investigate), above 0.25 = severe (act). So 0.42 is a severe shift, and the age of the "
                "model does not change these limits. PSI compares the values of an input column, then and"
                " now. It does not see whether the predictions are still right (option D): for that you "
                "need the real results. The report does not say why the column moved, so do not guess: "
                "look. A changed unit or form can cause it too. If the shift is real, test the model on "
                "recent customers whose result is known, and retrain and validate it if it has become "
                "worse. Record what you found and decided. The MAS Guidelines on AI Risk Management, "
                "issued in October 2026, expect banks to monitor their AI models. They take effect in "
                "steps from October 2027. They are not a law, and they do not set the PSI limits: the "
                "bank chooses its own and acts on them."
            ),
            "learning_outcome": "Interpret PSI thresholds and trigger appropriate model revalidation governance",
        },
        {
            "id": "4.6.2",
            "lesson": "4.6",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student sets up DriftMonitor, but the call of set_reference_data() stops with a "
                "TypeError. What is wrong, and how do you fix it?"
            ),
            "code": (
                "async def setup_monitoring():\n"
                "    conn = ConnectionManager('sqlite:///ascent04_drift.db')\n"
                "    await conn.initialize()\n"
                "\n"
                "    monitor = DriftMonitor(conn, psi_threshold=0.2, ks_threshold=0.05)\n"
                "\n"
                "    await monitor.set_reference_data(\n"
                "        model_name='credit_default_lgbm',\n"
                "        reference_data=reference_df,\n"
                "    )\n"
                "    report = await monitor.check_drift('credit_default_lgbm', current_df)\n"
                "    print(report.overall_drift_detected)"
            ),
            "options": [
                (
                    "A) The call does not say which columns to compare. Add feature_columns with their names"
                ),
                (
                    "B) The monitor is not open. Put the same calls into an 'async with monitor:' block"
                ),
                (
                    "C) The two limits are in the wrong place. Move them from DriftMonitor() to this call"
                ),
                (
                    "D) The call does not know the database. Add the ConnectionManager as the first argument"
                ),
            ],
            "answer": "A",
            "explanation": (
                "DriftMonitor.set_reference_data has signature "
                "(model_name, reference_data, feature_columns). The feature_columns list tells the monitor "
                "which columns to compare in subsequent check_drift() calls — the reference distribution "
                "and production distribution must be computed over the same columns. "
                "Fix:\n"
                "    await monitor.set_reference_data(\n"
                "        model_name='credit_default_lgbm',\n"
                "        reference_data=reference_df,\n"
                "        feature_columns=['age', 'income_sgd', 'debt_to_income'],\n"
                "    )\n"
                "Thresholds are passed to DriftMonitor's constructor, not per-call."
            ),
            "learning_outcome": "Call DriftMonitor.set_reference_data with model_name, reference_data, and feature_columns",
        },
        # ── Lesson 7: Deep learning, OnnxBridge ───────────────────────────
        {
            "id": "4.7.1",
            "lesson": "4.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You train a CNN with cosine annealing with warm restarts, which raises the learning rate (LR) again after each cycle. "
                "The training loss curve shows:\n\n"
                "  Epoch 1-5:   loss drops from 0.82 to 0.41\n"
                "  Epoch 6-20:  loss goes up and down between 0.38 and 0.44; each rise follows a restart\n"
                "  Epoch 21-30: loss falls to 0.31 (last cycle, LR close to its minimum at the end)\n\n"
                "A student says the waves in epochs 6-20 show that the training is unstable. "
                "Why are they wrong, and what is the purpose of raising the LR again?"
            ),
            "options": [
                (
                    "A) Each rise follows a restart, as planned. A higher LR gives a chance to leave a poor "
                    "spot"
                ),
                (
                    "B) The loss is still below 0.82. A higher LR makes sure that the final loss is the "
                    "lowest one"
                ),
                (
                    "C) The waves are only rounding errors. A higher LR makes them disappear in the later "
                    "epochs"
                ),
                (
                    "D) The schedule reacts to bad epochs. A higher LR follows each time that the loss has "
                    "risen"
                ),
            ],
            "answer": "A",
            "explanation": (
                "The clue is the timing: each rise comes directly after a restart. The steps are then "
                "large again and the loss rises; later the LR falls and the loss falls with it. The jump "
                "gives the network a chance to leave a poor spot and find a better one, but it guarantees"
                " nothing. Waves without such a pattern, or a loss that keeps growing, would be a "
                "warning. The schedule is fixed in advance and does not look at the loss (option D). The "
                "final 0.31 is lower than 0.41, but a run without restarts might also have reached it "
                "after 30 epochs: only a comparison can show whether the restarts helped. And this is the"
                " training loss: look at the validation loss before you call the model good. Exercise 7 "
                "uses the plain version, one cycle without restarts."
            ),
            "learning_outcome": "Interpret cosine annealing loss curves and distinguish planned waves from instability",
        },
        {
            "id": "4.7.2",
            "lesson": "4.7",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student exports a CNN to ONNX and checks the result as shown below. "
                "In production the ONNX model gives different predictions from the PyTorch model. "
                "What is missing from the check?"
            ),
            # Reason for using torch directly: the student exports a PyTorch model here, and
            # OnnxBridge in this version of kailash-ml cannot export one.
            "code": (
                "import os\n"
                "import torch\n"
                "\n"
                "cnn_model.eval()\n"
                "example = torch.randn(1, 1, 64, 64)\n"
                "torch.onnx.export(cnn_model, example, 'cnn.onnx', dynamo=False)\n"
                "\n"
                "# Validation\n"
                "assert os.path.exists('cnn.onnx')"
            ),
            "options": [
                (
                    "A) Nothing: the ONNX format guarantees the same predictions as the PyTorch model"
                ),
                (
                    "B) A look at the size: a file of more than 1 MB contains all the weights of the CNN"
                ),
                (
                    "C) A test of the structure: a file that onnx.checker accepts gives the right predictions"
                ),
                "D) A comparison: PyTorch and ONNX Runtime must give nearly the same outputs",
            ],
            "answer": "D",
            "explanation": (
                "A file that exists can still hold a wrong model, and so can a large file or one that "
                "onnx.checker accepts: the checker tests whether the file is valid ONNX, not whether the "
                "predictions are right. Exercise 7 runs the same images through the PyTorch model and "
                "through onnxruntime.InferenceSession and compares the outputs. Small differences in the "
                "last decimals are normal, so use a small tolerance, for example np.allclose(pytorch_out,"
                " onnx_out, atol=1e-4)."
            ),
            "learning_outcome": "Validate ONNX export correctness by comparing numerical outputs, not file existence",
        },
        # ── Lesson 8: InferenceServer, deployment ─────────────────────────
        {
            "id": "4.8.1",
            "lesson": "4.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "A credit model is stored in the ModelRegistry. Your web service must calculate "
                "predictions with it, and you want to notice when the incoming applications start to look"
                " different from the training data. Which two kailash-ml engines do these two jobs?"
            ),
            "options": [
                (
                    "A) TrainingPipeline for the predictions, and DriftMonitor for the changes in the data"
                ),
                (
                    "B) InferenceServer for the predictions, and DriftMonitor for the changes in the data"
                ),
                (
                    "C) ModelRegistry for the predictions, and ExperimentTracker for the changes in the data"
                ),
                (
                    "D) InferenceServer for the predictions, and FeatureStore for the changes in the data"
                ),
            ],
            "answer": "B",
            "explanation": (
                "InferenceServer loads a trained model from the ModelRegistry, keeps it in memory and "
                "returns predictions for single rows or batches. Its setting cache_size=5 is the number "
                "of models kept in memory. To offer them on the web, put Nexus in front of it, as in "
                "Exercise 8. DriftMonitor compares the columns of new data with the reference (training) "
                "data using PSI and the KS test. Its setting psi_threshold=0.2 is the limit for an alert."
                " It does not watch requests by itself: your code must collect them and give each new "
                "batch to check_drift(). The other engines have other jobs: TrainingPipeline trains "
                "models, ModelRegistry stores their versions, ExperimentTracker records runs and "
                "FeatureStore stores features."
            ),
            "learning_outcome": "Identify InferenceServer and DriftMonitor as the production serving pair",
        },
        # ── Additional questions covering lessons 1–8 breadth ─────────────
        {
            "id": "4.2.2",
            "lesson": "4.2",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "The 2,000 points in X form five clear groups. The student's GMM reports success, "
                "but its five means are almost equal, all near the middle of the data. With "
                "the default settings of scikit-learn the lower bound is much better, -4.43. "
                "What went wrong?"
            ),
            "code": (
                "from sklearn.mixture import GaussianMixture\n"
                "\n"
                "gmm = GaussianMixture(\n"
                "    n_components=5,\n"
                "    covariance_type='full',\n"
                "    init_params='random',\n"
                "    max_iter=10,\n"
                ")\n"
                "gmm.fit(X)\n"
                "print(gmm.converged_, gmm.n_iter_, round(gmm.lower_bound_, 2))  # True 2 -5.46"
            ),
            "options": [
                (
                    "A) The data has too few columns: a GMM with five components needs at least five of them"
                ),
                (
                    "B) The shape is wrong: covariance_type='full' gives all components the same mean"
                ),
                "C) The limit is too low: with max_iter=100 the five means would move apart",
                (
                    "D) The start is bad: random shares put all five means near the middle of the data"
                ),
            ],
            "answer": "D",
            "explanation": (
                "init_params='random' gives every point random shares in all five components, so all five"
                " start as almost the same average of the data. From there EM improves so little that it "
                "stops after 2 steps. Use the default init_params='kmeans', and n_init=10 to try several "
                "starts and keep the best. EM never lowers the log-likelihood, but it only climbs to a "
                "point near its start. converged_=True means 'the last step brought almost nothing', not "
                "'this is the best solution'. A higher max_iter does not help, because EM stopped by "
                "itself after 2 of 10 steps. Starting from a K-means result places the components in "
                "different parts of the data. Compare lower_bound_ between runs, and look at the means "
                "before you trust a fit. Setting random_state makes the result repeatable, but it does "
                "not make it better."
            ),
            "learning_outcome": "Recognise a bad EM start in GaussianMixture and choose a better one",
        },
        {
            "id": "4.3.2",
            "lesson": "4.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Running PCA on a scaled dataset with 85 features, the explained variance "
                "ratios for the first 5 components are [0.31, 0.18, 0.12, 0.08, 0.06]. "
                "The cumulative variance is [0.31, 0.49, 0.61, 0.69, 0.75]. "
                "A colleague wants to retain 90% variance. "
                "What can you say about the number of components, and what does the shape of the "
                "list tell you?"
            ),
            "options": [
                (
                    "A) 5 components are enough. The first value is the largest, so it holds most of the "
                    "information"
                ),
                (
                    "B) Exactly 8 components are needed. Each further one adds 0.06, so three more are enough"
                ),
                (
                    "C) At least 8 components are needed. The values fall step by step, so there is no clear "
                    "elbow"
                ),
                (
                    "D) 77 components are needed. To keep 90% of the variance, keep 90% of the 85 features"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The components are sorted, so each further one adds at most 0.06. 0.90 - 0.75 = 0.15, "
                "and 0.15 / 0.06 = 2.5, so you need at least 3 more. If the next values are smaller than "
                "0.06, you need more than 8. The cumulative list of all components gives the exact "
                "number, as in Exercise 3. A sharp drop after some component (an elbow) would suggest a "
                "natural place to stop. Here there is none: no single direction describes these "
                "customers. Without an elbow, the choice comes from the purpose, such as the 90% here."
            ),
            "learning_outcome": "Interpret PCA explained variance ratios and scree plot shape for component selection",
        },
        {
            "id": "4.4.2",
            "lesson": "4.4",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student builds a stacking ensemble by hand. It looks excellent on the training "
                "rows and disappoints on new rows. What is wrong with this setup?"
            ),
            "code": (
                "base_preds_train = []\n"
                "for model in [lgb_model, lr_model, xgb_model]:\n"
                "    model.fit(X_train, y_train)\n"
                "    base_preds_train.append(model.predict_proba(X_train)[:, 1])\n"
                "\n"
                "meta_X = np.column_stack(base_preds_train)\n"
                "meta_learner.fit(meta_X, y_train)"
            ),
            "options": [
                (
                    "A) The meta-learner gets predictions as its input, but it must get the original features"
                ),
                (
                    "B) The meta-learner learns from predictions on rows that the base models already know"
                ),
                (
                    "C) The three base models are of different types, but stacking needs models of one type"
                ),
                (
                    "D) The meta-learner is trained on the training rows, but it must be trained on test rows"
                ),
            ],
            "answer": "B",
            "explanation": (
                "A base model has already seen the answers of its own training rows, so its predictions "
                "there are better than on new rows. The meta-learner then trusts the base models too "
                "much. Use out-of-fold predictions, cross_val_predict(model, X_train, y_train, cv=5, "
                "method='predict_proba')[:, 1]: each training row gets a prediction from a model that was"
                " not trained on it. EnsembleEngine().stack(models, data, target) does this for you: "
                "fold=5 is its default."
            ),
            "learning_outcome": "Implement stacking with out-of-fold base predictions to prevent meta-learner leakage",
        },
        {
            "id": "4.6.3",
            "lesson": "4.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "DriftMonitor flagged debt_to_income with PSI=0.42, so "
                "you retrained the credit model on data from 2026. "
                "Then you call set_reference_data() with the new training data and run check_drift() on "
                "last month's applications. Now PSI is 0.04. "
                "What does this tell you, and what about psi_threshold from now on?"
            ),
            "options": [
                (
                    "A) The new model predicts well. Raise the limit, because the shift is now under control"
                ),
                (
                    "B) The 2023 data should have stayed the reference. Set the limit for that data again"
                ),
                (
                    "C) The new reference is wrong, because PSI must be 0.00. Lower the limit to 0.04"
                ),
                (
                    "D) Last month's data looks like the training data. That is no reason to change the limit"
                ),
            ],
            "answer": "D",
            "explanation": (
                "Last month's applications look like the data the new model learned from. This does not "
                "tell you whether the predictions are good: test that separately. The reference should be"
                " the data that the current model was trained on, because the question is 'does the model"
                " meet something new?'. So a new model needs a new reference. Two samples from the same "
                "source are never identical, so a small PSI such as 0.04 is normal. A low threshold finds"
                " a shift sooner but brings more false alarms; a high one is quieter but later. So choose"
                " it by what you can act on: 0.1 warns early and more often, 0.25 only for severe shifts."
                " psi_threshold decides what is flagged. The word in drift_type always uses 0.1 and 0.25 "
                "in kailash-ml 0.9.0."
            ),
            "learning_outcome": "Update DriftMonitor reference after retraining and choose the threshold deliberately",
        },
        {
            "id": "4.5.3",
            "lesson": "4.5",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You run BERTopic on 50,000 news articles. It finds 47 topics, and 3,000 articles "
                "are in topic -1, the articles without a clear topic. "
                "Your stakeholder wants exactly 10 topics. "
                "Which BERTopic parameter controls the number of topics, "
                "and how do you get there without fitting the model again?"
            ),
            "options": [
                (
                    "A) min_topic_size: call topic_model.reduce_topics(docs, min_topic_size=10) to get 10 "
                    "topics"
                ),
                (
                    "B) nr_topics: call topic_model.reduce_topics(docs, nr_topics=11), because topic -1 "
                    "counts too"
                ),
                (
                    "C) nr_topics: call topic_model.reduce_topics(docs, nr_topics=10), because topic -1 does "
                    "not count"
                ),
                (
                    "D) embedding_model: load a smaller sentence transformer, because it finds exactly 10 "
                    "topics"
                ),
            ],
            "answer": "B",
            "explanation": (
                "reduce_topics() compares the topics with each other and merges the ones that are most "
                "alike. The articles keep their embeddings and clusters, so it is quick, and you can try "
                "several numbers. With nr_topics=11 you get topic -1 and 10 real topics. With "
                "nr_topics=10 you would get 9 real topics plus topic -1. Without any leftover articles, "
                "10 would be right, so look at get_topic_info() afterwards. You can also set nr_topics in"
                " the constructor before the fit. min_topic_size sets the smallest group that counts as a"
                " topic. A higher value gives fewer topics, but not a fixed number."
            ),
            "learning_outcome": "Control BERTopic topic count via nr_topics and post-hoc reduce_topics()",
        },
        {
            "id": "4.7.3",
            "lesson": "4.7",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "After Exercise 7 you also time the CNN in both formats. Suppose you measure:\n"
                "\n"
                "  PyTorch (CPU): 4.2 ms/sample\n"
                "  ONNX Runtime (CPU): 1.1 ms/sample\n"
                "\n"
                "A developer asks: 'Why is ONNX Runtime almost 4× faster if it runs the same model?' The "
                "developer fears that ONNX Runtime changes the model to save time. Which answer is right?"
            ),
            "options": [
                (
                    "A) It leaves out some layers and uses rounded weights, so the predictions are only "
                    "roughly the same"
                ),
                (
                    "B) It uses the GPU even when told to use the CPU, so the predictions come from other "
                    "hardware"
                ),
                (
                    "C) It joins neighbouring steps and calculates fixed parts once, so only tiny rounding "
                    "differences appear"
                ),
                (
                    "D) It trains the model a little further for more speed, so the predictions are better "
                    "than before"
                ),
            ],
            "answer": "C",
            "explanation": (
                "When you call model(x), PyTorch carries out one operation after the other as the Python "
                "code asks for them. It does not see the whole model in advance. ONNX Runtime has the "
                "complete graph before the first prediction, so it can rearrange it. Operator fusion "
                "turns neighbouring steps, such as Conv and the ReLU after it, into one step, so there is"
                " less reading and writing of memory. Constant folding calculates parts that never change"
                " once, when the file is loaded. These steps do not change what the model calculates, so "
                "the predictions are the same apart from tiny differences. These are typical reasons, but"
                " the timing alone does not prove how much each one contributes. The speedup depends on "
                "the model, the number of threads and the computer, so always measure it. (PyTorch can "
                "also optimise a whole graph, with torch.compile.)"
            ),
            "learning_outcome": "Explain ONNX Runtime operator fusion and graph optimisation as sources of inference speedup",
        },
        {
            "id": "4.1.3",
            "lesson": "4.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Exercise 1 evaluates clusters with three metrics: silhouette (higher=better), "
                "Calinski-Harabasz (CH, higher=better), and Davies-Bouldin (DB, lower=better). "
                "On your own data K-means gives:\n\n"
                "  k=5: silhouette 0.41, CH 1240, DB 0.89\n"
                "  k=8: silhouette 0.38, CH 1680, DB 0.72\n\n"
                "The metrics disagree. The marketing team has the budget for five campaigns, one for each "
                "segment. How do you decide?"
            ),
            "options": [
                (
                    "A) Take k=5: it fits the five campaigns and scores well enough. Check that the profiles "
                    "make sense"
                ),
                (
                    "B) Take k=8: CH shows the largest difference between the two, so it is the metric that "
                    "decides here"
                ),
                (
                    "C) Take k=8: two metrics prefer it and only one prefers k=5, so the majority of the "
                    "metrics decides"
                ),
                (
                    "D) Take the k with the better average of the three scores, because it uses all the "
                    "information"
                ),
            ],
            "answer": "A",
            "explanation": (
                "Silhouette compares, for each point, its own cluster with the nearest other one. CH "
                "compares the spread between the clusters with the spread inside them. DB looks at how "
                "similar each cluster is to its closest neighbour. So they can disagree: silhouette "
                "prefers k=5, CH and DB prefer k=8. None of them knows what the clusters are for, and "
                "there is no true answer to check against. When the scores are close, the purpose "
                "decides. An average of the three (option D) has no meaning: CH is in the thousands, the "
                "others are near 1, and for DB lower is better."
            ),
            "learning_outcome": "Resolve clustering metric disagreement using business constraints as tiebreaker",
        },
        {
            "id": "4.8.2",
            "lesson": "4.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "Version 1 of a credit model is in production. After the weekly retraining, "
                "version 2 is registered but nobody has promoted it: its stage is 'staging'. "
                "Still, the service answers with version 2 at once. Why, and what is the fix?"
            ),
            "code": (
                "server = InferenceServer(registry, cache_size=5)\n"
                "\n"
                "result = await server.predict(\n"
                "    model_name='credit_default',\n"
                "    features=application,\n"
                ")\n"
                "print(result.model_version)  # 2"
            ),
            "options": [
                (
                    "A) register_model() promotes each new version. Register version 2 only after its "
                    "approval"
                ),
                (
                    "B) cache_size=5 mixes the versions in memory. Set it to 1, so that only one version "
                    "stays"
                ),
                (
                    "C) InferenceServer reads the newest file, not the registry. Delete the file of version 2"
                ),
                (
                    "D) Without a version, predict() uses the newest one. Pass the number of the approved one"
                ),
            ],
            "answer": "D",
            "explanation": (
                "In kailash-ml 0.9.0 predict() asks the registry for the newest version on each call, so "
                "a new version answers as soon as it is registered. The stage is a label: it protects "
                "customers only if your code looks at it. So ask the registry for the approved version, "
                "prod = await registry.get_model('credit_default', stage='production'), and call "
                "predict(..., version=prod.version). With version=prod.version the service changes when "
                "somebody promotes version 2, and not before. The cache keeps each version under its own "
                "key, so it does not serve old weights."
            ),
            "learning_outcome": "Serve the approved model version and not simply the newest one",
        },
        {
            "id": "4.2.3",
            "lesson": "4.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "After fitting a scikit-learn GMM with 5 components to customer data, you print "
                "gmm.converged_. It is False. lower_bound_, the average log-likelihood per customer, is "
                "-4.71 at the end. What does converged_ = False mean here, and what can you do about it?"
            ),
            "options": [
                (
                    "A) The fit is not finished. Raise max_iter, or try several starts with n_init=10"
                ),
                "B) The data has no clusters. Use K-means instead, or keep only one component",
                (
                    "C) It means nothing with more than 3 components. Use the fit, or hide the message"
                ),
                (
                    "D) The lower bound must be positive. Scale the data, or remove unusual customers"
                ),
            ],
            "answer": "A",
            "explanation": (
                "Each EM step raises the log-likelihood or leaves it as it is. converged_ becomes True "
                "when a step gains less than tol. False means that the limit of steps, max_iter, came "
                "first, while the log-likelihood was still improving. So raise the limit, for example "
                "from 100 to 500. Or set n_init=10: scikit-learn then tries 10 starts and keeps the one "
                "with the highest lower_bound_. Check converged_ again afterwards. The number of "
                "components does not matter for this rule. A slow fit often has clusters that overlap a "
                "lot, and another start can get there faster. The best of 10 starts is still not "
                "guaranteed to be the best possible solution. A negative value is normal here: it is the "
                "logarithm of a density, and only the comparison between fits on the same data has a "
                "meaning."
            ),
            "learning_outcome": "Interpret GaussianMixture converged_ and lower_bound_ and apply remediation",
        },
        {
            "id": "4.3.3",
            "lesson": "4.3",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student reduces 85 features to 10 with PCA. On the test rows the model is now "
                "almost as bad as guessing. The features have very different units: income in "
                "dollars, age in years. Which two mistakes do you see?"
            ),
            "code": (
                "from sklearn.decomposition import PCA\n"
                "\n"
                "X_pca_train = PCA(n_components=10).fit_transform(X_train)\n"
                "X_pca_test = PCA(n_components=10).fit_transform(X_test)\n"
                "\n"
                "model.fit(X_pca_train, y_train)\n"
                "model.predict(X_pca_test)"
            ),
            "options": [
                "A) PCA did not get the target y_train, and n_components must be larger than 85",
                (
                    "B) The features were not scaled, and PCA was fitted a second time on the test rows"
                ),
                (
                    "C) PCA was applied before the model was trained, and the test rows need more components"
                ),
                (
                    "D) fit_transform() was used on the training rows, and PCA works only with whole numbers"
                ),
            ],
            "answer": "B",
            "explanation": (
                "(1) PCA looks for the largest variance. Income in dollars has a huge variance only "
                "because of its unit, so the first components follow mainly this one feature. "
                "StandardScaler removes the effect of the unit. (2) The second PCA finds its own "
                "directions in the test rows. Its columns can come in another order or with the opposite "
                "sign, so the model reads column 1 as something it is not. The second mistake is the one "
                "that ruins the predictions. So fit the scaler and PCA on X_train, then only transform "
                "X_test with the same objects. In code: scaler and pca call fit_transform(X_train), and "
                "later only transform(X_test)."
            ),
            "learning_outcome": "Apply PCA correctly with prior standardisation and train-only fitting",
        },
        {
            "id": "4.6.4",
            "lesson": "4.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Your DriftMonitor is configured with psi_threshold=0.25 and ks_threshold=0.05. "
                "The reference and the current data have 20,000 rows each. For one feature it reports:\n\n"
                "  psi: 0.04\n"
                "  ks_statistic: 0.08, ks_pvalue: below 0.0001\n"
                "  drift_detected: True, drift_type: none\n\n"
                "Why do PSI and the KS p-value seem to disagree, and what should you do?"
            ),
            "options": [
                (
                    "A) One of the two has a bug, because both measure the same shift. Repair the monitor "
                    "first"
                ),
                (
                    "B) The p-value shows that there is a shift, PSI that it is small. Watch it; do not "
                    "retrain now"
                ),
                (
                    "C) Both numbers use the same scale. Compare their average with 0.25, and then decide"
                ),
                (
                    "D) The p-value shows that the shift is large, PSI that it is new. Retrain the model now"
                ),
            ],
            "answer": "B",
            "explanation": (
                "DriftMonitor flags a feature if either limit is crossed. The p-value depends on the "
                "number of rows. The same small shift gives a high p-value with 200 rows and a tiny one "
                "with 20,000. So for large tables look at the size of the shift first: psi, and "
                "ks_statistic, the largest gap between the two cumulative curves (0.08 = 8 percentage "
                "points). With few rows the danger is the opposite: PSI itself jumps around by chance. "
                "Exercise 6 gives the same advice: do not act on the KS flag alone."
            ),
            "learning_outcome": "Tell the size of a shift (PSI, KS statistic) from its certainty (p-value)",
        },
        {
            "id": "4.5.4",
            "lesson": "4.5",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "Every article in a corpus contains the word 'singapore'. A student learned that "
                "IDF = ln(N / df), so this word should get weight 0. But in scikit-learn it has "
                "a weight above 0 in every article, and in articles that repeat it often it is even "
                "the strongest word. Why, and how can the student remove it?"
            ),
            "code": (
                "from sklearn.feature_extraction.text import TfidfVectorizer\n"
                "\n"
                "vectorizer = TfidfVectorizer(stop_words='english', max_df=1.0, min_df=1)\n"
                "X = vectorizer.fit_transform(corpus)\n"
                "print(vectorizer.idf_[vectorizer.vocabulary_['singapore']])  # 1.0"
            ),
            "options": [
                "A) stop_words='english' protects the names of countries. Remove this argument",
                (
                    "B) The IDF of scikit-learn is 1 for this word, not 0. Set a lower max_df, such as 0.85"
                ),
                (
                    "C) min_df=1 raises the IDF of all words to at least 1. Set min_df=0, so that it can be 0"
                ),
                "D) fit_transform() skips the IDF step. Call fit() first and then transform()",
            ],
            "answer": "B",
            "explanation": (
                "scikit-learn uses IDF = ln((1 + N) / (1 + df)) + 1, which is 1 and not 0 for a word in "
                "every document. 1 is the lowest IDF that it gives. A rare word gets a higher value, but "
                "a common word can still win if an article repeats it often enough, because TF is "
                "multiplied in. max_df=1.0 is the default and removes nothing. With max_df=0.85, words "
                "that appear in more than 85% of the documents are left out. Exercise 5 uses max_df=0.95 "
                "for the news corpus. The right limit depends on the corpus, so check which words "
                "disappear. You can also add 'singapore' to your own list of stop words."
            ),
            "learning_outcome": "Set max_df in TfidfVectorizer to remove near-universal terms that keep a weight",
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
