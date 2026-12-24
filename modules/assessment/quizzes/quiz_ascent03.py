# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 3 — AI-Resilient Assessment Questions

Supervised ML — Theory to Production
Covers: bias-variance, regularisation, boosting, class imbalance, SHAP,
        WorkflowBuilder, DataFlow, ModelRegistry, TrainingPipeline
"""

QUIZ = {
    "module": "ASCENT03",
    "title": "Supervised ML — Theory to Production",
    "questions": [
        # ── Lesson 1: Bias-variance, regularisation ───────────────────────
        {
            "id": "3.1.1",
            "lesson": "3.1",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "In Exercise 1 you fit polynomials to 80 training points from a noisy sine "
                "curve and test them on 20 other points. Part of the output:\n\n"
                "  Degree   Train MSE   Test MSE\n"
                "       1      0.1830     0.1875\n"
                "       4      0.0379     0.0399\n"
                "       9      0.0331     0.0430\n"
                "      15      0.0300     0.0541\n\n"
                "What do the numbers from degree 4 to degree 15 show, and what could you do "
                "if you still want to use degree 15?"
            ),
            "options": [
                "A) Underfitting: the training error is still falling, so use an even higher degree",
                "B) The test points are bad; choose the degree by the training error instead",
                "C) Nothing: a test error always rises when the degree rises, starting at degree 1",
                "D) Overfitting: the training error keeps falling while the test error rises, so the model is learning the noise of the 80 points. Ridge (L2) regularisation can help: it penalises large coefficients, so a degree-15 model stays smoother. Choose its strength by cross-validation",
            ],
            "answer": "D",
            "explanation": (
                "From degree 1 to 4 both errors fall: the simple model was underfitting. After that only "
                "the training error falls. The gap between the two errors grows from 0.002 to 0.024, "
                "which is the sign of high variance. "
                "Ridge adds a penalty on the squared coefficients to the training error. The wild "
                "curves of a high degree need large coefficients, so the penalty holds them back. "
                "More training points would help too."
            ),
            "learning_outcome": "Diagnose overfitting from training and test errors and select correct regularisation",
        },
        {
            "id": "3.1.2",
            "lesson": "3.1",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 1 fits Ridge, Lasso, and ElasticNet on the credit data to predict how much "
                "of their credit limit customers use, and counts the coefficients that are zero. "
                "Lasso with α=0.001 keeps 10 of the 33 features, while Ridge keeps all 33, and "
                "their errors are almost equal. A risk officer needs to submit a "
                "model explanation to MAS (Monetary Authority of Singapore). "
                "Which model family should you prefer, and what property makes it preferable for regulatory submission?"
            ),
            "options": [
                "A) Ridge — keeping all features shows the model considered all available information",
                "B) ElasticNet — the combination of L1 and L2 is always best for regulatory models",
                "C) Lasso — its L1 penalty drives many coefficients to exactly zero, producing a sparse model with only 10 input variables. This sparsity makes the model interpretable: the officer can show exactly which features the prediction uses",
                "D) Neither — neural networks are required for credit scoring in Singapore",
            ],
            "answer": "C",
            "explanation": (
                "Lasso's L1 geometry produces corners in the constraint region that coincide with sparse solutions. "
                "A model with 10 features is auditable — a regulator can read and understand the coefficients. "
                "Ridge retains all 33 features with small but non-zero weights, making it harder to explain "
                "what feature X contributes when its coefficient is 0.003. "
                "No rule of MAS asks for Lasso; a short list is simply easier to explain and to check. "
                "One warning: if two features say almost the same, Lasso may keep either one, so do not read "
                "a zero as 'this feature has nothing to do with it'."
            ),
            "learning_outcome": "Select Lasso for sparse interpretable models required in regulatory contexts",
        },
        # ── Lesson 2: Boosting and SHAP ───────────────────────────────────
        {
            "id": "3.2.1",
            "lesson": "3.2",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "You train a LightGBM model on the credit scoring data and compute SHAP values. "
                "For customer A (declined for credit), the four largest SHAP values are:\n\n"
                "  debt_to_income: +0.42\n"
                "  credit_utilization: +0.31\n"
                "  months_employed: -0.18\n"
                "  income_sgd: -0.09\n\n"
                "(Positive SHAP = pushes toward default prediction)\n\n"
                "Write one sentence that tells the customer the reason in plain language, "
                "citing the top two factors that contributed to the decline."
            ),
            "options": [
                "A) 'Your application was declined primarily because of your high debt-to-income ratio and high credit utilisation, which together indicate elevated default risk based on your credit profile.'",
                "B) 'Your application was declined due to our credit scoring model scoring below threshold.'",
                "C) 'Your application was declined; the SHAP values for your features were 0.42 and 0.31.'",
                "D) 'Your application was declined because of your employment history and income level.'",
            ],
            "answer": "A",
            "explanation": (
                "The two largest positive SHAP contributors (pushing toward default) are "
                "debt_to_income (+0.42) and credit_utilization (+0.31). Employment and income "
                "counted in the customer's favour, so option D gives the wrong reason. "
                "A useful reason names the actual factors, not model scores or SHAP values. This fits "
                "the transparency principle of the MAS FEAT principles, which are guidance, not law. "
                "Option A translates SHAP outputs into "
                "customer-facing language while correctly identifying the top two drivers."
            ),
            "learning_outcome": "Translate SHAP values into a reason that a customer can understand",
        },
        # ── Lesson 3: Class imbalance and calibration ─────────────────────
        {
            "id": "3.3.1",
            "lesson": "3.3",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You repeat the comparison of Exercise 3 on another dataset, with 5% defaults. "
                "On the same test rows you get:\n\n"
                "  Baseline:   ROC-AUC 0.84, Average Precision 0.31\n"
                "  With SMOTE: ROC-AUC 0.83, Average Precision 0.22\n\n"
                "How can Average Precision fall so much while ROC-AUC hardly moves, "
                "and what does this tell you about using ROC-AUC as the only metric for imbalanced data?"
            ),
            "options": [
                "A) The two metrics must always move together, so one of them was calculated wrongly",
                "B) SMOTE changed the share of defaults in the test rows, so the scores cannot be compared",
                "C) After SMOTE, more good customers stand at the top of the risk list. They are a tiny share of all good customers, so the false positive rate and ROC-AUC hardly notice. But they are a large share of the first names on the list, where precision is measured. With rare defaults, look at Average Precision too",
                "D) Average Precision is not meaningful for credit scoring; use accuracy instead",
            ],
            "answer": "C",
            "explanation": (
                "Take 200,000 customers with 10,000 defaults. If 1,900 good customers "
                "move to the very top, the false positive rate rises by only 1 percentage point (1,900 of 190,000). "
                "But the first 2,000 names on the list are now mostly good customers, so precision there is poor. "
                "SMOTE does not always do this. In Exercise 3 it changes both scores very little. "
                "And it is applied to the training rows only, never to the test rows."
            ),
            "learning_outcome": "Explain why ROC-AUC and Average Precision diverge under class imbalance",
        },
        {
            "id": "3.3.2",
            "lesson": "3.3",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 3 covers post-hoc calibration with Platt scaling and isotonic regression. "
                "The reliability diagram of your model has an odd shape. Below 0.4 the probabilities are "
                "honest. But of the customers with a predicted risk of 0.5, 0.7 or 0.9, always "
                "about 42% default. You have 50,000 labelled rows that the model has not seen "
                "in training. Which calibrator fits better, and why?"
            ),
            "options": [
                "A) Platt scaling — it is always more accurate than isotonic regression",
                "B) Platt scaling — isotonic regression overfits on datasets larger than 10,000 samples",
                "C) Neither — a model with wrong probabilities can only be repaired by training it again",
                "D) Isotonic regression — it can follow any curve that never goes down, also one that rises and then stays flat. Platt scaling can only bend the probabilities along one S-shaped curve, which does not fit here. And 50,000 rows are plenty for the more flexible method",
            ],
            "answer": "D",
            "explanation": (
                "Platt scaling fits a logistic curve with two numbers. That is enough for the common "
                "S-shaped errors and works with few rows. Here it has to compromise: it would put the "
                "group at 0.5 below 0.42 and the group at 0.9 above it, and it would spoil the honest "
                "probabilities below 0.4. Isotonic regression learns a rising staircase from the data. "
                "With few rows (below about 1,000) it can learn noise; with 50,000 that is no problem. "
                "Fit either one on rows that the model was not trained on, and compare the Brier scores "
                "on test rows."
            ),
            "learning_outcome": "Select calibration method based on the shape of the reliability diagram and sample size",
        },
        # ── Lesson 5: WorkflowBuilder and Core SDK patterns ──────────────
        {
            "id": "3.5.1",
            "lesson": "3.5",
            "type": "code_debug",
            "difficulty": "foundation",
            "question": (
                "A student's workflow stops with this error:\n\n"
                "  RuntimeExecutionError: ... AttributeError: 'WorkflowBuilder' object has no attribute 'validate'\n\n"
                "What is the bug?"
            ),
            "code": (
                "from kailash.workflow.builder import WorkflowBuilder\n"
                "from kailash.runtime import LocalRuntime\n"
                "\n"
                "workflow = WorkflowBuilder()\n"
                "workflow.add_node('PythonCodeNode', 'preprocess',\n"
                "                  {'code': \"result = {'target': 'default'}\"})\n"
                "workflow.add_node('PythonCodeNode', 'train',\n"
                "                  {'code': \"result = {'uses': previous['target']}\"})\n"
                "workflow.add_connection('preprocess', 'result', 'train', 'previous')\n"
                "\n"
                "runtime = LocalRuntime()\n"
                "results, run_id = runtime.execute(workflow)"
            ),
            "options": [
                "A) runtime.execute() received the WorkflowBuilder itself. It needs the finished workflow, which build() returns: runtime.execute(workflow.build())",
                "B) The student must call workflow.validate() before runtime.execute()",
                "C) add_connection() argument order is wrong; it should start with the 'train' node",
                "D) LocalRuntime cannot run two nodes; use one node for both steps",
            ],
            "answer": "A",
            "explanation": (
                "The builder is only your drawing of the workflow. build() turns the drawing into a "
                "Workflow object, and the runtime runs that object. "
                "The error names the class it received, 'WorkflowBuilder': that is the clue. "
                "Always write runtime.execute(workflow.build())."
            ),
            "learning_outcome": "Apply the mandatory workflow.build() pattern before runtime.execute()",
        },
        {
            "id": "3.5.2",
            "lesson": "3.5",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student has a DataFlow model EvalResult with the fields model_name, roc_auc and run_id. "
                "DataFlow made the node EvalResultCreateNode for it. The workflow below stops with "
                "\"Node 'store_result' missing required inputs: ['model_name', 'roc_auc', 'run_id']\". "
                "What is wrong with the node config?"
            ),
            "code": (
                "workflow.add_node(\n"
                "    'EvalResultCreateNode',\n"
                "    'store_result',\n"
                "    {\n"
                "        'data': {\n"
                "            'model_name': 'lightgbm_v1',\n"
                "            'roc_auc': 0.84,\n"
                "            'run_id': 'abc123',\n"
                "        }\n"
                "    }\n"
                ")\n"
                "results, _ = runtime.execute(workflow.build())"
            ),
            "options": [
                "A) The three fields must be sent by three other nodes; a config cannot hold values",
                "B) workflow.add_node() requires a fourth positional argument for connections",
                "C) roc_auc cannot be a float in a DataFlow node; it must be cast to str first",
                "D) The values are one level too deep. The node looks for model_name, roc_auc and run_id at the top level of the config and finds only 'data'. Leave out 'data' and write the three fields directly into the config",
            ],
            "answer": "D",
            "explanation": (
                "The node made for a DataFlow model takes one input for each field of the model. "
                "Correct: {'model_name': 'lightgbm_v1', 'roc_auc': 0.84, 'run_id': 'abc123'}. "
                "The error message lists exactly the fields that the node did not find, "
                "so compare that list with the top level of your config."
            ),
            "learning_outcome": "Use flat parameter dicts for DataFlow create nodes (not nested under 'data')",
        },
        # ── Lesson 6: DataFlow, async patterns ───────────────────────────
        {
            "id": "3.6.1",
            "lesson": "3.6",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student stores a result under the key 7. The create call works, but "
                "read('EvalResult', '7') returns None. What is wrong with the model?"
            ),
            "code": (
                "from dataflow import DataFlow\n"
                "\n"
                "db = DataFlow(DB_URL)  # an absolute path, as in Exercise 6\n"
                "\n"
                "@db.model\n"
                "class EvalResult:\n"
                "    primary_key: int  # meant as the primary key\n"
                "    model_name: str\n"
                "    roc_auc: float\n"
                "\n"
                "# later, inside an async function\n"
                "await db.express.create('EvalResult',\n"
                "    {'primary_key': 7, 'model_name': 'lgbm', 'roc_auc': 0.84})\n"
                "row = await db.express.read('EvalResult', '7')  # None"
            ),
            "options": [
                "A) DataFlow models must inherit from a base class",
                "B) @db.model decorator must include the table name as a string argument",
                "C) DataFlow uses the field named 'id' as the primary key. This model has none, so DataFlow adds its own id (1, 2, 3, ...), and read() looks for id 7. Rename the field primary_key to id",
                "D) float is not a supported DataFlow field type; use Decimal",
            ],
            "answer": "C",
            "explanation": (
                "DataFlow recognises the primary key by its name: 'id'. "
                "A field with any other name is an ordinary column, so the row above gets id 1 "
                "and the value 7 sits in a column that read() never looks at. "
                "DataFlow also adds created_at and updated_at and fills them in, "
                "so leave both out of the model."
            ),
            "learning_outcome": "Define DataFlow @db.model with correct 'id' primary key naming",
        },
        {
            "id": "3.6.2",
            "lesson": "3.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "Exercise 6 stores its evaluation results with db.express. A colleague wants to build a "
                "workflow with WorkflowBuilder and one create node instead. For a training script that "
                "stores one evaluation result per model run, which approach fits better, and why?"
            ),
            "options": [
                "A) db.express — storing one record is exactly what it is made for: one line, one await. A workflow would have to be built, checked and run as a graph, although there is only one step and nothing to connect",
                "B) WorkflowBuilder — only a workflow can write to a DataFlow database",
                "C) WorkflowBuilder — db.express forgets the record when the script ends",
                "D) WorkflowBuilder — db.express cannot be used inside async functions",
            ],
            "answer": "A",
            "explanation": (
                "A workflow is worth its extra work when there are several steps that depend on "
                "each other. For a single write it adds code and time, and nothing else. "
                "Both ways store the same row in the same table. "
                "Inside an async function: await db.express.create('ModelRun', {...})"
            ),
            "learning_outcome": "Distinguish when db.express is correct versus WorkflowBuilder based on operation complexity",
        },
        # ── Lesson 7: TrainingPipeline, ModelRegistry ─────────────────────
        {
            "id": "3.7.1",
            "lesson": "3.7",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "You use TrainingPipeline with EvalSpec to evaluate a credit model. "
                "The spec includes auc as a metric, and you compute the other two with scikit-learn. "
                "On held-out rows you get:\n\n"
                "  auc: 0.847\n"
                "  average_precision: 0.392\n"
                "  brier_score: 0.089\n\n"
                "The production model in the ModelRegistry scores auc=0.831 on the same rows. "
                "Should you promote the new model to production, and what additional check "
                "beyond raw metrics should you perform before promotion?"
            ),
            "options": [
                "A) Yes — any improvement in ROC-AUC justifies promotion",
                "B) No — production models should never be replaced without a minimum 5% improvement",
                "C) The metric improvement (0.847 vs 0.831) looks promising, but before promotion check the calibration (reliability diagram), and compare the confusion matrices of both models at the threshold you really use — a better AUC can come with more false alarms or more missed defaults at that threshold",
                "D) Yes — brier_score < 0.1 confirms the model is well-calibrated, no further checks needed",
            ],
            "answer": "C",
            "explanation": (
                "AUC looks at all thresholds together, but the bank uses one. "
                "For a credit scoring model, you also need: "
                "(1) calibration check — does P(default | score=0.3) actually equal 30%? "
                "(2) business threshold analysis — at the operational cut-off, did the false positive rate change? "
                "(3) fairness checks — did the improvement come at the cost of a demographic group? "
                "A Brier score alone is no proof (option D): with 13% defaults, a model that gives everyone "
                "13% already scores 0.113. "
                "Call ModelRegistry.promote_model() only after these checks pass."
            ),
            "learning_outcome": "Identify the full model promotion checklist beyond raw metrics",
        },
        {
            "id": "3.7.2",
            "lesson": "3.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student registers a model in ModelRegistry but cannot retrieve it by name "
                "in a subsequent script. What is wrong?"
            ),
            "code": (
                "# Script 1 — training\n"
                "conn = ConnectionManager('sqlite:///:memory:')\n"
                "await conn.initialize()\n"
                "registry = ModelRegistry(conn)\n"
                "await registry.register_model(\n"
                "    name='credit_v1', artifact=pickle.dumps(model),\n"
                "    metrics=[MetricSpec(name='auc', value=0.84)])\n"
                "\n"
                "# Script 2 — serving (separate process)\n"
                "conn = ConnectionManager('sqlite:///:memory:')\n"
                "await conn.initialize()\n"
                "registry = ModelRegistry(conn)\n"
                "loaded = await registry.get_model('credit_v1')  # ModelNotFoundError"
            ),
            "options": [
                "A) get_model() should be load_model() in the ModelRegistry API",
                "B) ModelRegistry is session-scoped; both scripts must be in the same Python session",
                "C) register_model() stores only the metrics, so the model itself can never be found again",
                "D) 'sqlite:///:memory:' keeps the registry's tables in the memory of one process. They are gone when script 1 ends, and script 2 starts with an empty registry. Give both scripts the address of the same file or database server",
            ],
            "answer": "D",
            "explanation": (
                "A ModelRegistry keeps its records in the database behind the ConnectionManager. "
                "An in-memory database lives only as long as its process. "
                "To share models across scripts or services, point both to the same place, "
                "for example ConnectionManager('sqlite:///ascent03_models.db') or a PostgreSQL server. "
                "The model file itself goes into the folder .kailash_ml/artifacts where the script runs, "
                "so start both scripts in the same folder. "
                "ExperimentTracker and FeatureStore take a ConnectionManager in the same way."
            ),
            "learning_outcome": "Configure ModelRegistry with persistent storage for cross-process model sharing",
        },
        # ── Lesson 8: End-to-end pipeline ─────────────────────────────────
        {
            "id": "3.8.1",
            "lesson": "3.8",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You are building a production credit scoring pipeline for a Singapore bank. "
                "Which two Kailash packages do you combine to (a) train and version the model "
                "and (b) serve predictions via a REST API with session management? "
                "Name the specific classes used from each package."
            ),
            "options": [
                "A) kailash-ml (TrainingPipeline + ModelRegistry) for training; kailash-nexus (Nexus) for serving",
                "B) kailash-ml (TrainingPipeline) for training; kailash-kaizen (Delegate) for serving — Delegate handles REST automatically",
                "C) kailash (WorkflowBuilder) for training; kailash-dataflow (DataFlow) for serving via database reads",
                "D) kailash-ml (AutoMLEngine) for training; kailash-align (AlignmentPipeline) for serving",
            ],
            "answer": "A",
            "explanation": (
                "kailash-ml covers the training: TrainingPipeline trains and scores a model, "
                "ModelRegistry numbers its versions and keeps their stage. "
                "kailash-nexus covers the serving: Nexus() offers a handler function or a workflow through a REST API and the command line, "
                "and create_session() starts a session. "
                "Inside the handler, InferenceServer (also kailash-ml) loads the model and calculates the prediction. "
                "Who may call the service is a separate decision that you must set up yourself. "
                "Together: train → register → deploy via Nexus."
            ),
            "learning_outcome": "Identify the correct Kailash packages for training-to-serving pipelines",
        },
        {
            "id": "3.8.2",
            "lesson": "3.8",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "Exercise 8 takes a credit model from training to the stage 'production'. "
                "Describe the four steps in the right order, "
                "and name the Kailash class that does the work in steps 3 and 4."
            ),
            "options": [
                "A) 1. promote the model; 2. train it; 3. test it (ModelVisualizer); 4. save it (DataFlow)",
                "B) 1. train and calibrate; 2. register_model(), which also promotes the model at once; 3. check the scores on the training rows (InferenceServer); 4. delete the older versions (ModelRegistry)",
                "C) 1. train and calibrate the model on the training rows; 2. measure AUC-PR and the coverage of the conformal prediction sets on rows it has not seen; 3. register it, and promote it only if both pass the quality gate (ModelRegistry); 4. log the settings, the scores and the stage of the run (ExperimentTracker)",
                "D) 1. train the model; 2. write the model card; 3. promote it because the card is complete (ExperimentTracker); 4. measure the scores later in production (ModelRegistry)",
            ],
            "answer": "C",
            "explanation": (
                "register_model() saves the model with the stage 'staging'. promote_model() is a separate "
                "call, and the exercise makes it only if AUC-PR is at least 0.30 and the coverage at least 0.88. "
                "If the check fails, the model stays in staging, and the tracker records that too. "
                "The order matters: a check after the promotion protects nobody. "
                "The model card is written as well, but it describes the model; it does not test it."
            ),
            "learning_outcome": "Trace the steps from training over registration and quality gate to the logged run",
        },
        # ── Additional questions covering lessons 1–8 breadth ─────────────
        {
            "id": "3.2.2",
            "lesson": "3.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You train LightGBM on the credit dataset and draw a SHAP summary plot, which sorts "
                "the features by their mean absolute SHAP value. "
                "The feature credit_utilization is at the top, with SHAP values "
                "from -0.8 (low utilisation) to +1.2 (high utilisation). "
                "What do these numbers tell you about the feature, "
                "and how do you interpret a SHAP value of exactly 0.0 for a customer?"
            ),
            "options": [
                "A) credit_utilization has the largest average effect on the model's output. For some customers it lowers the raw score (the log-odds of default) by up to 0.8, for others it raises it by up to 1.2. A SHAP value of 0.0 means that for this customer the feature moves the score neither up nor down from the average prediction",
                "B) The range is 2.0 wide, so credit_utilization is 2.0 times as important as the base rate",
                "C) SHAP value 0.0 means the feature is missing for that customer",
                "D) The asymmetric range (-0.8 to +1.2) indicates the model is biased and should be recalibrated",
            ],
            "answer": "A",
            "explanation": (
                "SHAP values share out the difference between one prediction and the average "
                "prediction (the base value) among the features. "
                "The place in the plot comes from the average size of the SHAP values, not from the range: "
                "a feature with one extreme customer has a wide range and can still be unimportant. "
                "A value of 0.0 says something about the effect, not about the feature's own value: the "
                "customer's utilisation need not be average. "
                "An asymmetric range is normal and is no sign of bias."
            ),
            "learning_outcome": "Interpret SHAP value ranges and zero-value SHAP for individual features",
        },
        {
            "id": "3.4.1",
            "lesson": "3.4",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "You want to tune five LightGBM settings with three values each. A grid search with "
                "5-fold cross-validation would need 3 × 3 × 3 × 3 × 3 = 243 combinations and 1,215 model fits. "
                "You have time for about 40 trials. A colleague suggests Bayesian optimisation. "
                "Why does it suit this situation, and what does kailash-ml provide for it?"
            ),
            "options": [
                "A) It does not suit it: only a grid search can find good settings, so buy more computers",
                "B) It learns from earlier trials: after some first trials it tries settings similar to those that scored well, so 40 trials are used better than 40 points of a grid. In kailash-ml, give HyperparameterSearch a SearchConfig(strategy='bayesian', n_trials=40), as in Exercise 7",
                "C) It trains all 243 combinations too, but it hides the bad ones from the report",
                "D) It does not suit it: Bayesian optimisation needs at least 10,000 trials before it works",
            ],
            "answer": "B",
            "explanation": (
                "A grid grows quickly: every further setting with three values multiplies the work by three. And it "
                "forgets everything, because trial 40 does not use what trials 1 to 39 have shown. "
                "Bayesian optimisation keeps a simple model of which settings gave good scores and uses "
                "it to choose the next trial. kailash-ml uses the library Optuna for this. "
                "Good results are likely, not guaranteed: check the winner on all five folds, "
                "because in kailash-ml 0.9.0 each trial is scored on one fold only."
            ),
            "learning_outcome": "Select a HyperparameterSearch strategy based on search space size and compute budget",
        },
        {
            "id": "3.3.3",
            "lesson": "3.3",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "After applying cost-sensitive learning as in Exercise 3 (scale_pos_weight), "
                "your precision on the default class drops from 0.68 to 0.51 while recall "
                "rises from 0.42 to 0.71. A bank risk manager says the lower precision is "
                "unacceptable (too many false alarms). "
                "Walk through how you would use threshold optimisation to find the threshold "
                "that achieves at least 0.65 precision while maximising recall."
            ),
            "options": [
                "A) Retrain with a lower class weight; threshold optimisation cannot increase precision",
                "B) Threshold optimisation only works with uncalibrated models; calibrate first",
                "C) Set threshold=0.65 directly; precision equals the threshold value",
                (
                    "D) Compute precision_recall_curve(y_val, y_scores). Among the thresholds with precision "
                    "of at least 0.65, take the one with the highest recall"
                ),
            ],
            "answer": "D",
            "explanation": (
                "precision_recall_curve() returns the precision and the recall for every possible "
                "threshold. Keep only the thresholds with a precision of at least 0.65. Among these, the "
                "one with the highest recall finds the most real defaults. In code: precision, recall, "
                "thresholds = precision_recall_curve(y_val, y_scores); ok = precision[:-1] >= 0.65; best "
                "= thresholds[ok][np.argmax(recall[:-1][ok])]. Do this on validation rows (y_val): the "
                "test rows only check the choice afterwards. Exercise 3 chooses its threshold in the same"
                " way, with the lowest cost as the goal."
            ),
            "learning_outcome": "Implement constraint-based threshold optimisation using the precision-recall curve",
        },
        {
            "id": "3.1.3",
            "lesson": "3.1",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student predicts credit_utilization with Ridge. Compared with a model without "
                "a penalty, the coefficient of num_late_payments shrinks to about half. The coefficient of "
                "savings_balance stays almost the same. The student concludes: 'Savings matter "
                "more.' Which preparation step is missing?"
            ),
            "code": (
                "from sklearn.linear_model import Ridge\n"
                "\n"
                "rows = credit.head(500)\n"
                "# savings_balance: 0 to several 100,000 dollars; num_late_payments: 0, 1, 2, ...\n"
                "X = rows.select('savings_balance', 'num_late_payments').to_numpy()\n"
                "y = rows['credit_utilization'].to_numpy()\n"
                "\n"
                "model = Ridge(alpha=400)\n"
                "model.fit(X, y)"
            ),
            "options": [
                "A) Ridge does not accept numpy arrays; use a Polars DataFrame",
                (
                    "B) The features are not on the same scale, so the penalty treats them unequally. Use "
                    "PreprocessingPipeline with normalize=True"
                ),
                "C) Ridge needs a target of 0 and 1, so credit_utilization must be rounded first",
                "D) The columns are in the wrong order; Ridge shrinks the last column most",
            ],
            "answer": "B",
            "explanation": (
                "Ridge adds alpha times the sum of the squared coefficients. If you measure savings "
                "in dollars, the coefficient is very small, and its square is almost nothing. Measure "
                "the same savings in millions and the coefficient is a million times larger: "
                "now the penalty hits it. So without scaling, the unit decides how "
                "much a feature is shrunk. After scaling, both coefficients here shrink to about half. "
                "Exercise 1 uses normalize=True for this reason."
            ),
            "learning_outcome": "Explain why Ridge requires feature normalisation due to scale-dependent regularisation",
        },
        {
            "id": "3.6.3",
            "lesson": "3.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You use the ModelRun table of Exercise 6 for a project of your own. It holds "
                "5 model runs with ROC-AUC [0.821, 0.834, 0.847, 0.839, 0.851]. "
                "You want to mark the best one as production candidate with db.express.update(). "
                "A colleague says 'just take the highest AUC and update that row'. "
                "What should you check first, and why might the 0.847 model be preferable?"
            ),
            "options": [
                "A) Check: (1) calibration — compare brier_score and the reliability diagrams; the 0.851 model may give worse probabilities. (2) spread — compare the scores over the cross-validation folds; a lead of 0.004 may be luck. (3) complexity — if the 0.851 model is much larger, such a small gain may not be worth its cost",
                "B) Nothing: a higher AUC also means better probabilities and more stable scores",
                "C) Only the date: the newest run is always the best candidate",
                "D) Nothing: five runs are enough to prove that 0.851 is significantly better than 0.847",
            ],
            "answer": "A",
            "explanation": (
                "AUC measures only the order of the customers, so it does not show whether "
                "a predicted 20% really means 20%. "
                "A difference of 0.004 is often smaller than the difference between two folds. "
                "ModelRun stores one score per run and no spread, so calculate it with cross_val_score, "
                "or add a field for it to your own model. "
                "And if one run uses 1,000 trees and the other 200, the larger one is slower and "
                "harder to look after."
            ),
            "learning_outcome": "Apply multi-criteria model selection beyond AUC before marking a production candidate",
        },
        {
            "id": "3.5.3",
            "lesson": "3.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Exercise 5 defines a ModelSignature, which lists the inputs and outputs of the "
                "credit model. A student asks: 'Why define a signature if sklearn "
                "models already take an array?' The signature itself checks nothing, but "
                "InferenceServer (Module 4) reads it. "
                "Name two benefits this gives over calling sklearn's predict() with an array."
            ),
            "options": [
                "A) None: a signature is only a comment for the reader, and no other class uses it",
                "B) (1) Missing inputs are refused: InferenceServer compares the names in a request with the signature and raises an error that names the missing ones. (2) The order is safe: a request gives values by name, and the server puts them into the order of the signature. A plain array has no names, so two swapped columns give a wrong prediction without any error",
                (
                    "C) (1) The signature chooses the best threshold. (2) It calibrates the probabilities"
                ),
                "D) (1) The signature repairs missing inputs with the average value. (2) It trains the model again when the data changes",
            ],
            "answer": "B",
            "explanation": (
                "sklearn's predict() does notice a wrong NUMBER of columns. It cannot notice "
                "that income and age have changed places in an array. "
                "With a signature, a renamed column shows up at once: the old name is missing, and "
                "the request is refused. The server also refuses values that are not numbers. "
                "It does not check whether a number makes sense: an age of 400 still passes, "
                "so your own code must check such limits."
            ),
            "learning_outcome": "Explain what a ModelSignature makes possible when a model is served",
        },
        {
            "id": "3.7.3",
            "lesson": "3.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student trains a model with TrainingPipeline and writes in the report: "
                "'AUC, average of five folds'. In kailash-ml 0.9.0, what is wrong?"
            ),
            "code": (
                "pipeline = TrainingPipeline(feature_store=None, registry=registry)\n"
                "eval_spec = EvalSpec(\n"
                "    metrics=['auc'], split_strategy='stratified_kfold', n_splits=5)\n"
                "\n"
                "result = await pipeline.train(\n"
                "    data=train_rows, schema=schema, model_spec=spec,\n"
                "    eval_spec=eval_spec, experiment_name='credit_lgbm')\n"
                "print(f\"AUC, average of five folds: {result.metrics['auc']:.3f}\")"
            ),
            "options": [
                "A) Nothing: n_splits=5 trains five models and averages their scores",
                "B) The pipeline cuts the rows into five folds, but it trains only once, on four of the folds, and scores on the remaining one. The number is one score on one fifth of the rows. For an average, use cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')",
                "C) AUC cannot be computed with stratified folds; use split_strategy='holdout'",
                "D) The scores of five folds must be added, not averaged",
            ],
            "answer": "B",
            "explanation": (
                "One fold gives one number, and you cannot see how much it would change with "
                "other rows. Five folds give five numbers: report their mean and their spread. "
                "HyperparameterSearch uses the same pipeline, so each of its trials is also "
                "judged on one fold. That is why Exercise 7 checks the best settings again on "
                "all five folds."
            ),
            "learning_outcome": "Know what a TrainingPipeline score with k-fold settings stands for",
        },
        {
            "id": "3.4.2",
            "lesson": "3.4",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "HyperparameterSearch with Bayesian optimisation reports this result after 50 trials:\n\n"
                "  Trial 47 (best): learning_rate=0.031, n_estimators=847, max_depth=5, AUC=0.863\n"
                "  Trial 38:        learning_rate=0.031, n_estimators=843, max_depth=5, AUC=0.862\n"
                "  Trial 45:        learning_rate=0.030, n_estimators=852, max_depth=5, AUC=0.861\n\n"
                "A student says 'I should keep running trials to find a better n_estimators'. "
                "What does this pattern indicate, and what should you do next?"
            ),
            "options": [
                "A) The search keeps coming back to the same region, and small changes there hardly change the score. More trials will probably gain very little, so stop. The open question is whether the score holds on other rows: check the best settings on all five folds of the training rows, and then once on the test rows",
                "B) Keep running — more trials always bring a clearly better score",
                "C) Similar trials mean the model is overfit; reduce n_estimators to 100",
                "D) Run the three trials again on the test rows and keep the one with the highest test score",
            ],
            "answer": "A",
            "explanation": (
                "847, 843 and 852 trees give almost the same score, so the exact number does not matter. "
                "A simple stopping rule: stop when the best score has "
                "risen by less than, say, 0.001 in the last 10 trials. "
                "This does not prove that no better region exists; it says that searching "
                "on is not worth the time. "
                "The best of 50 scores is also a little too good, because luck helped to choose it. That is why "
                "you check it on other rows. The test rows must not choose between the trials (option D), "
                "or their score is no longer an honest test."
            ),
            "learning_outcome": "Identify Bayesian optimisation convergence and determine when to stop trials",
        },
        {
            "id": "3.4.3",
            "lesson": "3.4",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A student runs HyperparameterSearch on the credit dataset with "
                "strategy='random' (50 trials). The best trial achieves AUC=0.851. "
                "With strategy='bayesian' (50 trials) the best trial achieves AUC=0.863. "
                "Both used the same search space and the same rows. "
                "The student concludes: 'Bayesian is always better, so I should always use it.' "
                "Under what conditions would random search be preferable?"
            ),
            "options": [
                "A) Random search is never preferable; Bayesian always finds better hyperparameters",
                (
                    "B) When many computers can run trials at the same time, when trials are very quick, or "
                    "when you can afford only a handful"
                ),
                "C) Random search is preferable when the dataset is large",
                "D) Bayesian search requires a GPU; use random search on CPU-only machines",
            ],
            "answer": "B",
            "explanation": (
                "Random trials do not depend on each other, but a Bayesian trial learns from the finished"
                " ones. With 8 computers, 50 random trials take about 7 rounds. Bayesian trials can also "
                "run at the same time, but then each one knows less about the others and the advantage "
                "shrinks. If trials are very quick, you can simply run ten times as many. And a handful "
                "of trials is too few to learn from: Optuna, which kailash-ml uses, draws its first 10 "
                "trials at random anyway. So with 10 trials the two methods do much the same. And one "
                "comparison proves little: with other random numbers, random search might have won. "
                "(HyperparameterSearch in kailash-ml 0.9.0 runs its trials one after the other. To use "
                "several computers you must share out the trials yourself.)"
            ),
            "learning_outcome": "Identify conditions where random search is a better choice than Bayesian optimisation",
        },
        {
            "id": "3.5.4",
            "lesson": "3.5",
            "type": "process_doc",
            "difficulty": "intermediate",
            "question": (
                "Exercise 5 connects three nodes (preprocess, train, evaluate) with two add_connection() "
                "calls. A student forgets the second call, so evaluate is not connected to train. "
                "WorkflowBuilder.build() completes without error, but the evaluate node never receives "
                "the result of the train node. What does this tell you about WorkflowBuilder's "
                "validation, and how would you detect the disconnected node before running?"
            ),
            "options": [
                "A) WorkflowBuilder raises an error for any disconnected node; this cannot happen",
                "B) add_connection() must be called twice — once for each direction of data flow",
                "C) Disconnected nodes always produce an error at runtime, not at build() time",
                (
                    "D) build() does not report a node without an incoming connection. Look through "
                    "workflow.connections: evaluate is missing as a to_node"
                ),
            ],
            "answer": "D",
            "explanation": (
                "build() stops if a connection names a node that does not exist. But it cannot know that you "
                "forgot a connection: every workflow has nodes without an incoming one, "
                "because something must run first. "
                "So the evaluate node runs, but without the train node's result. In Exercise 5 its code "
                "does not use that result, so you would see no error at all. "
                "After adding all connections, print workflow.connections and check that "
                "each step is linked to the one before it."
            ),
            "learning_outcome": "Understand what WorkflowBuilder.build() does not check, and check the connections yourself",
        },
        {
            "id": "3.2.3",
            "lesson": "3.2",
            "type": "architecture_decision",
            "difficulty": "intermediate",
            "question": (
                "You train XGBoost and LightGBM on your credit data every week. The job must finish "
                "within 30 minutes. On your server XGBoost needs 42 minutes and LightGBM 14 minutes. "
                "In 5-fold cross-validation XGBoost's mean AUC is 0.002 higher, while the scores of "
                "single folds differ by up to 0.010. "
                "Which would you choose and why?"
            ),
            "options": [
                "A) XGBoost — the 0.002 AUC improvement is always worth the extra training time",
                "B) LightGBM — it meets the 30-minute limit and XGBoost, with these settings, does not. A difference of 0.002 is small compared with the spread between the folds, so it is weak evidence that XGBoost is better at all",
                "C) Neither — use AutoMLEngine to choose a new algorithm every week",
                "D) XGBoost — only XGBoost can handle imbalanced classes",
            ],
            "answer": "B",
            "explanation": (
                "The time limit is a hard requirement, and the AUC difference is too small to "
                "matter against it. "
                "Do not turn this into a rule about the two libraries. Both group the values of a feature into "
                "bins (XGBoost by default since version 2.0), and which one is faster depends on the "
                "data, the settings and the computer. So measure both on your own data, as you did here. "
                "With fewer trees or a higher learning rate XGBoost may also fit into the 30 minutes."
            ),
            "learning_outcome": "Balance model performance vs training time in weekly retraining pipeline design",
        },
        {
            "id": "3.6.4",
            "lesson": "3.6",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student's function should read the ModelRun records, but the last line "
                "fails with \"TypeError: 'coroutine' object is not subscriptable\". "
                "db and ModelRun are defined as in Exercise 6. Which two bugs do you see?"
            ),
            "code": (
                "async def get_best_models():\n"
                "    await db.initialize()\n"
                "    return await db.express.list(\n"
                "        'ModelRun',\n"
                "        filters={'is_production_candidate': True},\n"
                "    )\n"
                "\n"
                "best = get_best_models()\n"
                "print(best[0])  # TypeError"
            ),
            "options": [
                "A) DataFlow must be imported with 'from kailash_dataflow import DataFlow', and list() must be called without await",
                "B) db.express.list() does not support boolean columns, and print() cannot show a record",
                "C) (1) get_best_models() is an async function, so calling it only returns a coroutine object: run it with asyncio.run(get_best_models()). (2) The argument of list() is called filter, not filters",
                "D) 'is_production_candidate' must be a string filter, and db.initialize() must come after list()",
            ],
            "answer": "C",
            "explanation": (
                "(1) Calling an async function does not run it. In a normal script "
                "asyncio.run(get_best_models()) runs it; in a notebook or inside another "
                "async function you write await get_best_models(). "
                "(2) The second bug shows only after the first is fixed, because the code inside "
                "the function never ran: list() then stops with a TypeError about the unknown "
                "argument 'filters'. Pass the dictionary as filter=... or as the second argument."
            ),
            "learning_outcome": "Run an async DataFlow query correctly and find the bug that the first error hides",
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
