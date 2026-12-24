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
                (
                    "A) Underfitting: the training error is still falling. A stronger Ridge penalty makes it "
                    "fall further"
                ),
                (
                    "B) Bad test points: the training error is lower at every degree. Choose the degree by "
                    "the training error"
                ),
                (
                    "C) Nothing special: every added degree makes the test error rise. Keep degree 15 as it "
                    "is"
                ),
                (
                    "D) Overfitting: the model learns the noise of the 80 points. Use Ridge and choose its "
                    "strength by cross-validation"
                ),
            ],
            "answer": "D",
            "explanation": (
                "From degree 1 to 4 both errors fall: the simple model was underfitting. After that only "
                "the training error falls, while the test error rises: the model is learning the noise of"
                " the 80 points. The gap between the two errors grows from 0.002 to 0.024, which is the "
                "sign of high variance. Ridge (L2) regularisation adds a penalty on the squared "
                "coefficients to the training error. The wild curves of a high degree need large "
                "coefficients, so the penalty holds them back and a degree-15 model stays smoother. The "
                "training error itself rises a little with the penalty. Cross-validation shows which "
                "strength works best. More training points would help too."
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
                (
                    "A) Ridge — it keeps all 33 features, which shows that the model used all the information"
                ),
                (
                    "B) ElasticNet — it combines the L1 and the L2 penalty, and MAS asks for both of them"
                ),
                (
                    "C) Lasso — it sets many coefficients to exactly zero, so there are only 10 inputs to "
                    "explain"
                ),
                (
                    "D) Neither — a credit model in Singapore must be a neural network, not a linear model"
                ),
            ],
            "answer": "C",
            "explanation": (
                "Lasso's L1 geometry produces corners in the constraint region that coincide with sparse "
                "solutions. The model with 10 features shows exactly which inputs the prediction uses, so"
                " it is auditable — a regulator can read and understand the coefficients. Ridge retains "
                "all 33 features with small but non-zero weights, making it harder to explain what "
                "feature X contributes when its coefficient is 0.003. No rule of MAS asks for Lasso, for "
                "another penalty or for a neural network; a short list is simply easier to explain and to"
                " check. One warning: if two features say almost the same, Lasso may keep either one, so "
                "do not read a zero as 'this feature has nothing to do with it'."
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
                "You train a LightGBM model on the credit scoring data and compute SHAP values. For "
                "customer A (declined for credit), the four largest SHAP values are:\n"
                "\n"
                "  debt_to_income: +0.42\n"
                "  credit_utilization: +0.31\n"
                "  months_employed: -0.18\n"
                "  income_sgd: -0.09\n"
                "\n"
                "(Positive SHAP = pushes toward default prediction)\n"
                "\n"
                "Which sentence tells the customer the reason in plain language and names the two factors"
                " that contributed most to the decline?"
            ),
            "options": [
                (
                    "A) 'Your application was declined mainly because of your high debt-to-income ratio and "
                    "high credit utilisation.'"
                ),
                (
                    "B) 'Your application was declined because our credit scoring model gave you a score "
                    "below the required limit.'"
                ),
                (
                    "C) 'Your application was declined because the SHAP values of your two main features were"
                    " +0.42 and +0.31.'"
                ),
                (
                    "D) 'Your application was declined mainly because of your short time in employment and "
                    "your low yearly income.'"
                ),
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
                (
                    "A) One of the scores was calculated wrongly. Both use the same ranking, so they must "
                    "fall together"
                ),
                (
                    "B) SMOTE changed the share of defaults in the test rows. After that, only ROC-AUC can be"
                    " compared"
                ),
                (
                    "C) After SMOTE, more good customers stand at the top of the risk list. Look at Average "
                    "Precision too"
                ),
                (
                    "D) Average Precision depends on the chosen threshold and ROC-AUC does not. Trust ROC-AUC"
                    " alone"
                ),
            ],
            "answer": "C",
            "explanation": (
                "With SMOTE, some good customers have moved to the top of the list. They are a tiny share"
                " of all good customers, so the false positive rate and ROC-AUC hardly notice. But they "
                "are a large share of the first names on the list, where precision is measured. So with "
                "rare defaults, look at both scores. An example: take 200,000 customers with 10,000 "
                "defaults. If 1,900 good customers move to the very top, the false positive rate rises by"
                " only 1 percentage point (1,900 of 190,000). But the first 2,000 names on the list are "
                "now mostly good customers, so precision there is poor. SMOTE does not always do this. In"
                " Exercise 3 it changes both scores very little. And it is applied to the training rows "
                "only, never to the test rows. Neither score needs a chosen threshold: both look at the "
                "whole ranking."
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
                "A) Platt scaling — its S-shaped curve can rise first and then stay flat at 42%",
                (
                    "B) Platt scaling — isotonic regression overfits on datasets larger than 10,000 samples"
                ),
                (
                    "C) Neither — a model with wrong probabilities can only be repaired by training it again"
                ),
                (
                    "D) Isotonic regression — it can follow a curve that rises and then stays flat at 42%"
                ),
            ],
            "answer": "D",
            "explanation": (
                "Platt scaling fits one S-shaped logistic curve with two numbers. That is enough for the "
                "common S-shaped errors and works with few rows. But such a curve can only level off near"
                " 0 or 1, not at 0.42. So here it has to compromise: it would put the group at 0.5 below "
                "0.42 and the group at 0.9 above it, and it would spoil the honest probabilities below "
                "0.4. Isotonic regression can follow any curve that never goes down: it learns a "
                "staircase from the data. With few rows (below about 1,000) it can learn noise; with "
                "50,000 that is no problem. Fit either one on rows that the model was not trained on, and"
                " compare the Brier scores on test rows."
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
                (
                    "A) runtime.execute() received the builder. It needs the workflow that build() returns"
                ),
                (
                    "B) The student did not check the workflow. validate() must come before runtime.execute()"
                ),
                (
                    "C) add_connection() has its arguments in the wrong order. It must start with 'train'"
                ),
                (
                    "D) LocalRuntime cannot run two connected nodes. Both steps must go into one node"
                ),
            ],
            "answer": "A",
            "explanation": (
                "The builder is only your drawing of the workflow. build() turns the drawing into a "
                "Workflow object, and the runtime runs that object. The error names the class it "
                "received, 'WorkflowBuilder': that is the clue. The builder has no validate(): build() "
                "checks the workflow. Always write runtime.execute(workflow.build())."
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
                (
                    "A) A config cannot hold values: three other nodes must send the three fields to this "
                    "node"
                ),
                (
                    "B) add_node() needs a fourth argument: a list of the connections that lead to this node"
                ),
                (
                    "C) roc_auc cannot be a float in a DataFlow node: it must be converted to a string first"
                ),
                (
                    "D) The values are one level too deep: the node looks for the fields at the top level"
                ),
            ],
            "answer": "D",
            "explanation": (
                "The node made for a DataFlow model takes one input for each field of the model. At the "
                "top level of this config the node finds only 'data'. Leave out 'data' and write the "
                "three fields directly into the config: {'model_name': 'lightgbm_v1', 'roc_auc': 0.84, "
                "'run_id': 'abc123'}. The error message lists exactly the fields that the node did not "
                "find, so compare that list with the top level of your config."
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
                "A student stores a result under the key 7. The create call works, but read('EvalResult',"
                " '7') returns None. What is the reason?"
            ),
            "code": (
                "from dataflow import DataFlow\n"
                "\n"
                "db = DataFlow(DB_URL)  # an absolute path, as in Exercise 6\n"
                "\n"
                "@db.model\n"
                "class EvalResult:\n"
                "    primary_key: int\n"
                "    model_name: str\n"
                "    roc_auc: float\n"
                "\n"
                "# later, inside an async function\n"
                "await db.express.create('EvalResult',\n"
                "    {'primary_key': 7, 'model_name': 'lgbm', 'roc_auc': 0.84})\n"
                "row = await db.express.read('EvalResult', '7')  # None"
            ),
            "options": [
                (
                    "A) The model does not inherit from a base class, so DataFlow cannot find its rows again"
                ),
                (
                    "B) @db.model got no table name, so create() and read() work with two different tables"
                ),
                (
                    "C) The key field is not called id, so DataFlow adds its own id, and read() looks there"
                ),
                (
                    "D) read() got the key as text, but primary_key is an int, so read('EvalResult', 7) works"
                ),
            ],
            "answer": "C",
            "explanation": (
                "DataFlow recognises the primary key by its name: 'id'. A field with any other name is an"
                " ordinary column, so DataFlow adds its own id (1, 2, 3, ...). The row above gets id 1, "
                "and the value 7 sits in a column that read() never looks at. That is why "
                "read('EvalResult', 7) finds nothing either. Rename the field primary_key to id. The "
                "model needs no base class and no table name. DataFlow also adds created_at and "
                "updated_at and fills them in, so leave both out of the model."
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
                (
                    "A) db.express — storing one record takes one line, and there are no steps to connect"
                ),
                (
                    "B) WorkflowBuilder — only a workflow can write to a DataFlow database; db.express can "
                    "read"
                ),
                (
                    "C) WorkflowBuilder — db.express keeps the record in memory and forgets it at the end"
                ),
                (
                    "D) db.express — it finds equal records by itself, so each result is stored only once"
                ),
            ],
            "answer": "A",
            "explanation": (
                "db.express is made for single records. A workflow must be built, checked and run as a "
                "graph. That is worth the extra work when there are several steps that depend on each "
                "other. For a single write it adds code and time, and nothing else. Both ways store the "
                "same row in the same table. Neither way looks for equal records: create the same result "
                "twice, and you have two rows. Inside an async function: await "
                "db.express.create('ModelRun', {...})"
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
                "You use TrainingPipeline with EvalSpec to evaluate a credit model. The spec includes auc"
                " as a metric, and you compute the other two with scikit-learn. On held-out rows you get:\n"
                "\n"
                "  auc: 0.847\n"
                "  average_precision: 0.392\n"
                "  brier_score: 0.089\n"
                "\n"
                "The production model in the ModelRegistry scores auc=0.831 on the same rows. Should you "
                "promote the new model to production now, or is something else needed first?"
            ),
            "options": [
                (
                    "A) Yes: the AUC is higher on the same rows, and it covers all thresholds, so no other "
                    "check is needed"
                ),
                (
                    "B) No: the AUC must rise by at least 5% before a production model may be replaced, and "
                    "it did not"
                ),
                (
                    "C) Not yet: first check the calibration, and compare both models at the threshold that "
                    "you really use"
                ),
                (
                    "D) Yes: a Brier score below 0.1 proves that the probabilities are honest, so no other "
                    "check is needed"
                ),
            ],
            "answer": "C",
            "explanation": (
                "0.847 against 0.831 looks promising, and there is no general rule that asks for 5% more."
                " But AUC looks at all thresholds together, and the bank uses one. At that threshold a "
                "model with a better AUC can still give more false alarms or more missed defaults. For a "
                "credit scoring model, you also need: (1) calibration check — does P(default | score=0.3)"
                " actually equal 30%? The reliability diagram shows it. (2) business threshold analysis —"
                " at the operational cut-off, did the false positive rate change? Compare the confusion "
                "matrices of both models. (3) fairness checks — did the improvement come at the cost of a"
                " demographic group? A Brier score alone is no proof (option D): with 13% defaults, a "
                "model that gives everyone 13% already scores 0.113. Call ModelRegistry.promote_model() "
                "only after these checks pass."
            ),
            "learning_outcome": "Identify the full model promotion checklist beyond raw metrics",
        },
        {
            "id": "3.7.2",
            "lesson": "3.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student registers a model in ModelRegistry but cannot retrieve it by name in a "
                "subsequent script. What is the reason?"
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
                "# Script 2 — serving\n"
                "conn = ConnectionManager('sqlite:///:memory:')\n"
                "await conn.initialize()\n"
                "registry = ModelRegistry(conn)\n"
                "loaded = await registry.get_model('credit_v1')  # ModelNotFoundError"
            ),
            "options": [
                (
                    "A) get_model() finds only models in production, and nobody has promoted 'credit_v1'"
                ),
                (
                    "B) A ModelRegistry belongs to one Python session; script 2 can never read from it"
                ),
                (
                    "C) register_model() stores only the metrics; the model itself is lost after script 1"
                ),
                (
                    "D) The registry exists only in the memory of script 1; script 2 starts with an empty one"
                ),
            ],
            "answer": "D",
            "explanation": (
                "A ModelRegistry keeps its records in the database behind the ConnectionManager. "
                "'sqlite:///:memory:' is a database in memory. It belongs to one connection and is gone "
                "when script 1 ends. To share models across scripts or services, point both to the same "
                "place, for example ConnectionManager('sqlite:///ascent03_models.db') or a PostgreSQL "
                "server. Without a stage, get_model() returns the newest version, also one that is still "
                "in staging. The model file itself goes into the folder .kailash_ml/artifacts where the "
                "script runs, so start both scripts in the same folder. ExperimentTracker and "
                "FeatureStore take a ConnectionManager in the same way."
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
                "You are building a production credit scoring pipeline for a Singapore bank. Which two "
                "Kailash packages, with which classes, do you combine to (a) train and version the model "
                "and (b) serve predictions via a REST API with session management?"
            ),
            "options": [
                (
                    "A) kailash-ml (TrainingPipeline + ModelRegistry) for training; kailash-nexus (Nexus) for"
                    " serving"
                ),
                (
                    "B) kailash-ml (TrainingPipeline + ModelRegistry) for training; kailash-kaizen (Delegate)"
                    " for serving"
                ),
                (
                    "C) kailash (WorkflowBuilder + LocalRuntime) for training; kailash-dataflow (DataFlow) "
                    "for serving"
                ),
                (
                    "D) kailash-ml (AutoMLEngine + ModelRegistry) for training; kailash-align "
                    "(AlignmentPipeline) for serving"
                ),
            ],
            "answer": "A",
            "explanation": (
                "kailash-ml covers the training: TrainingPipeline trains and scores a model, "
                "ModelRegistry numbers its versions and keeps their stage. kailash-nexus covers the "
                "serving: Nexus() offers a handler function or a workflow through a REST API and the "
                "command line, and create_session() starts a session. Inside the handler, InferenceServer"
                " (also kailash-ml) loads the model and calculates the prediction. Who may call the "
                "service is a separate decision that you must set up yourself. Delegate is for AI agents,"
                " DataFlow for databases and AlignmentPipeline for fine-tuning language models. Together:"
                " train → register → deploy via Nexus."
            ),
            "learning_outcome": "Identify the correct Kailash packages for training-to-serving pipelines",
        },
        {
            "id": "3.8.2",
            "lesson": "3.8",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "Exercise 8 takes a credit model from training to the stage 'production'. Which list "
                "gives the four steps in the right order, with the Kailash classes that do the work?"
            ),
            "options": [
                (
                    "A) 1. train and calibrate; 2. register and promote (ModelRegistry); 3. measure on new "
                    "rows (ModelVisualizer); 4. log the run (ExperimentTracker)"
                ),
                (
                    "B) 1. train and calibrate; 2. measure on the training rows; 3. register, and promote if "
                    "the scores are good (ModelRegistry); 4. log the run (ExperimentTracker)"
                ),
                (
                    "C) 1. train and calibrate; 2. measure on new rows; 3. register, and promote if the "
                    "scores are good (ModelRegistry); 4. log the run (ExperimentTracker)"
                ),
                (
                    "D) 1. train and calibrate; 2. write the model card; 3. register, and promote if the card"
                    " is complete (ModelRegistry); 4. log the run (ExperimentTracker)"
                ),
            ],
            "answer": "C",
            "explanation": (
                "The model is measured on rows it has not seen, because scores on the training rows look "
                "too good. Two numbers count: AUC-PR and the coverage of the conformal prediction sets. "
                "register_model() saves the model with the stage 'staging'. promote_model() is a separate"
                " call, and the exercise makes it only if AUC-PR is at least 0.30 and the coverage at "
                "least 0.88. If the check fails, the model stays in staging, and the tracker records that"
                " too, together with the settings and the scores. The order matters: a check after the "
                "promotion protects nobody. The model card is written as well, but it describes the "
                "model; it does not test it."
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
                "You train LightGBM on the credit dataset and draw a SHAP summary plot, which sorts the "
                "features by their mean absolute SHAP value. The feature credit_utilization is at the "
                "top, with SHAP values from -0.8 (low utilisation) to +1.2 (high utilisation). What do "
                "these numbers tell you about the feature, and what does a SHAP value of exactly 0.0 mean"
                " for a customer?"
            ),
            "options": [
                (
                    "A) The feature moves the raw score by -0.8 to +1.2. At 0.0 it moves this customer's "
                    "score neither up nor down"
                ),
                (
                    "B) The range is 2.0 wide, so the feature is twice as important as the base rate. At 0.0 "
                    "it has no importance"
                ),
                (
                    "C) The feature changes the probability of default by -80% to +120%. At 0.0 its value is "
                    "missing for this customer"
                ),
                (
                    "D) The range is not symmetric, so the model is biased. At 0.0 this customer has exactly "
                    "the average utilisation"
                ),
            ],
            "answer": "A",
            "explanation": (
                "SHAP values share out the difference between one prediction and the average prediction "
                "(the base value) among the features. Here they are parts of the raw score (the log-odds "
                "of default), not of the probability: for some customers credit_utilization lowers it by "
                "up to 0.8, for others it raises it by up to 1.2. The feature is at the top, so it has "
                "the largest average effect on the model's output. The place in the plot comes from the "
                "average size of the SHAP values, not from the range: a feature with one extreme customer"
                " has a wide range and can still be unimportant. A value of 0.0 means that the feature "
                "does not move this customer's score away from the average prediction. It says something "
                "about the effect, not about the feature's own value: the customer's utilisation need not"
                " be average. An asymmetric range is normal and is no sign of bias."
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
                "5-fold cross-validation would need 3 × 3 × 3 × 3 × 3 = 243 combinations and 1,215 model "
                "fits. You have time for about 40 trials. A colleague suggests Bayesian optimisation. "
                "Does it suit this situation, and what do you use in kailash-ml?"
            ),
            "options": [
                (
                    "A) No: only a full grid can find good settings. Use HyperparameterSearch with "
                    "strategy='grid'"
                ),
                (
                    "B) Yes: it learns from earlier trials. Use HyperparameterSearch with strategy='bayesian'"
                ),
                (
                    "C) Yes: it fits all 243 combinations in less time. Use HyperparameterSearch with "
                    "strategy='bayesian'"
                ),
                (
                    "D) No: it needs at least 10,000 trials to work. Use HyperparameterSearch with "
                    "strategy='random'"
                ),
            ],
            "answer": "B",
            "explanation": (
                "A grid grows quickly: every further setting with three values multiplies the work by "
                "three. And it forgets everything, because trial 40 does not use what trials 1 to 39 have"
                " shown. Bayesian optimisation keeps a simple model of which settings gave good scores "
                "and uses it to choose the next trial. So after some first trials it tries settings "
                "similar to those that scored well, and 40 trials are used better than 40 points of a "
                "grid. In kailash-ml, give HyperparameterSearch a SearchConfig(strategy='bayesian', "
                "n_trials=40), as in Exercise 7. It uses the library Optuna for this. Good results are "
                "likely, not guaranteed: check the winner on all five folds, because in kailash-ml 0.9.0 "
                "each trial is scored on one fold only."
            ),
            "learning_outcome": "Select a HyperparameterSearch strategy based on search space size and compute budget",
        },
        {
            "id": "3.3.3",
            "lesson": "3.3",
            "type": "process_doc",
            "difficulty": "advanced",
            "question": (
                "After applying cost-sensitive learning as in Exercise 3 (scale_pos_weight), your "
                "precision on the default class drops from 0.68 to 0.51 while recall rises from 0.42 to "
                "0.71. A bank risk manager says the lower precision is unacceptable (too many false "
                "alarms). The precision must be at least 0.65, and the recall as high as possible. How do"
                " you reach this?"
            ),
            "options": [
                (
                    "A) Keep the threshold and train again with a lower class weight; a threshold changes "
                    "only the recall"
                ),
                (
                    "B) Calibrate the model first; without honest probabilities no threshold can reach a "
                    "precision of 0.65"
                ),
                (
                    "C) Set the threshold to 0.65; the precision is then 0.65 as well, and the recall is as "
                    "high as possible"
                ),
                (
                    "D) Among the thresholds with a precision of at least 0.65 on validation rows, take the "
                    "one with the highest recall"
                ),
            ],
            "answer": "D",
            "explanation": (
                "precision_recall_curve() returns the precision and the recall for every possible "
                "threshold. Keep only the thresholds with a precision of at least 0.65. Among these, the "
                "one with the highest recall finds the most real defaults. In code: precision, recall, "
                "thresholds = precision_recall_curve(y_val, y_scores); ok = precision[:-1] >= 0.65; best "
                "= thresholds[ok][np.argmax(recall[:-1][ok])]. Do this on validation rows (y_val): the "
                "test rows only check the choice afterwards. A higher threshold usually gives a higher "
                "precision and a lower recall. But a threshold of 0.65 is not a precision of 0.65. And "
                "the model need not be calibrated for this: the curve uses only the order of the scores. "
                "Exercise 3 chooses its threshold in the same way, with the lowest cost as the goal."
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
                (
                    "A) Convert X to a Polars DataFrame, because Ridge needs the names of the columns"
                ),
                (
                    "B) Scale the features first, because the penalty depends on the units of the features"
                ),
                (
                    "C) Round credit_utilization to 0 or 1, because Ridge needs two classes as its target"
                ),
                (
                    "D) Put savings_balance last, because Ridge shrinks the last column more than the others"
                ),
            ],
            "answer": "B",
            "explanation": (
                "Ridge adds alpha times the sum of the squared coefficients. If you measure savings in "
                "dollars, the coefficient is very small, and its square is almost nothing. Measure the "
                "same savings in millions and the coefficient is a million times larger: now the penalty "
                "hits it. So without scaling, the unit decides how much a feature is shrunk. After "
                "scaling, both coefficients here shrink to about half. Exercise 1 uses "
                "PreprocessingPipeline with normalize=True for this reason. The order of the columns "
                "plays no part."
            ),
            "learning_outcome": "Explain why Ridge requires feature normalisation due to scale-dependent regularisation",
        },
        {
            "id": "3.6.3",
            "lesson": "3.6",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You use the ModelRun table of Exercise 6 for a project of your own. It holds 5 model "
                "runs with ROC-AUC [0.821, 0.834, 0.847, 0.839, 0.851]. You want to mark the best one as "
                "production candidate with db.express.update(). A colleague says 'just take the highest "
                "AUC and update that row'. What should you check first?"
            ),
            "options": [
                (
                    "A) Calibration, spread over the folds and model size: a lead of 0.004 may be luck"
                ),
                "B) Nothing: a higher AUC also means better probabilities and more stable scores",
                (
                    "C) The dates: the newest run has seen the latest data, so it is the best candidate"
                ),
                (
                    "D) The number of runs: with five of them, the highest AUC is significantly better"
                ),
            ],
            "answer": "A",
            "explanation": (
                "AUC measures only the order of the customers, so it does not show whether a predicted "
                "20% really means 20%. The 0.851 model may give worse probabilities than the 0.847 model,"
                " so compare brier_score and the reliability diagrams. A difference of 0.004 is often "
                "smaller than the difference between two folds. ModelRun stores one score per run and no "
                "spread, so calculate it with cross_val_score, or add a field for it to your own model. "
                "And if one run uses 1,000 trees and the other 200, the larger one is slower and harder "
                "to look after. Such a small gain may not be worth that. Neither the date of a run nor "
                "the number of runs answers these questions."
            ),
            "learning_outcome": "Apply multi-criteria model selection beyond AUC before marking a production candidate",
        },
        {
            "id": "3.5.3",
            "lesson": "3.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "Exercise 5 defines a ModelSignature, which lists the inputs and outputs of the credit "
                "model. A student asks: 'Why define a signature if sklearn models already take an array?'"
                " The signature itself checks nothing, but InferenceServer (Module 4) reads it. What does"
                " the server do with it that sklearn's predict() does not do with an array?"
            ),
            "options": [
                (
                    "A) Nothing new: it only compares the number of columns, and predict() does this as well"
                ),
                (
                    "B) It refuses requests with missing inputs, and it puts named values into the right "
                    "order"
                ),
                (
                    "C) It chooses the best threshold for the model, and it calibrates the probabilities"
                ),
                "D) It fills missing inputs with the average value, and it refuses an age of 400",
            ],
            "answer": "B",
            "explanation": (
                "InferenceServer compares the names in a request with the signature and raises an error "
                "that names the missing ones. A request gives its values by name, and the server puts "
                "them into the order of the signature. sklearn's predict() does notice a wrong NUMBER of "
                "columns. It cannot notice that income and age have changed places in an array: the "
                "prediction is then wrong without any error. With a signature, a renamed column shows up "
                "at once: the old name is missing, and the request is refused. The server also refuses "
                "values that are not numbers. It does not check whether a number makes sense: an age of "
                "400 still passes, so your own code must check such limits."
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
                (
                    "A) Nothing: n_splits=5 trains five models, and the result is their average score"
                ),
                "B) The pipeline trains only once and scores on one fold, so this is no average",
                (
                    "C) AUC cannot be computed with stratified folds, so use split_strategy='holdout'"
                ),
                (
                    "D) The result is the sum of the five scores, so it must be divided by five first"
                ),
            ],
            "answer": "B",
            "explanation": (
                "The pipeline cuts the rows into five folds, but it trains on four of them and scores on "
                "the remaining one. The number is one score on one fifth of the rows. For an average, use"
                " cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc'). One fold gives one "
                "number, and you cannot see how much it would change with other rows. Five folds give "
                "five numbers: report their mean and their spread. HyperparameterSearch uses the same "
                "pipeline, so each of its trials is also judged on one fold. That is why Exercise 7 "
                "checks the best settings again on all five folds."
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
                (
                    "A) The search has settled in one region. Stop, and check the best settings on all five "
                    "folds"
                ),
                (
                    "B) The score depends strongly on n_estimators. Run 50 more trials with values from 840 "
                    "to 860"
                ),
                (
                    "C) Similar trials are a sign of overfitting. Lower n_estimators to 100 and search again"
                ),
                (
                    "D) The three trials are equally good. Run them on the test rows and keep the best one"
                ),
            ],
            "answer": "A",
            "explanation": (
                "847, 843 and 852 trees give almost the same score, so the exact number does not matter. "
                "More trials in this region will probably gain very little. A simple stopping rule: stop "
                "when the best score has risen by less than, say, 0.001 in the last 10 trials. This does "
                "not prove that no better region exists; it says that searching on is not worth the time."
                " The best of 50 scores is also a little too good, because luck helped to choose it. That"
                " is why you check it on other rows: first on all five folds of the training rows, and "
                "then once on the test rows. Similar trials alone say nothing about overfitting. The test"
                " rows must not choose between the trials (option D), or their score is no longer an "
                "honest test."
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
                (
                    "A) Never: on the same rows and search space, Bayesian search finds better settings"
                ),
                (
                    "B) When trials are quick, when many run at the same time, or when you have only ten"
                ),
                (
                    "C) When the dataset is large, because Bayesian search must keep all rows in memory"
                ),
                "D) When there is no GPU, because Bayesian search cannot run its trials on a CPU",
            ],
            "answer": "B",
            "explanation": (
                "Random trials do not depend on each other, but a Bayesian trial learns from the finished"
                " ones. With 8 computers, 50 random trials take about 7 rounds. Bayesian trials can also "
                "run at the same time, but then each one knows less about the others and the advantage "
                "shrinks. If trials are very quick, you can simply run ten times as many. And a handful "
                "of trials is too few to learn from: Optuna, which kailash-ml uses, draws its first 10 "
                "trials at random anyway. So with 10 trials the two methods do much the same. And one "
                "comparison proves little: with other random numbers, random search might have won. A "
                "large dataset is no reason for random search: each trial then takes longer, so it is "
                "worth choosing the trials well. And Bayesian search needs no GPU. (HyperparameterSearch "
                "in kailash-ml 0.9.0 runs its trials one after the other. To use several computers you "
                "must share out the trials yourself.)"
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
                "the result of the train node. Its code does not use that result. What does this tell you"
                " about the checks of WorkflowBuilder, and how do you find the missing connection?"
            ),
            "options": [
                (
                    "A) build() reports it only as a warning. Read the log of build() for the node's name"
                ),
                (
                    "B) add_connection() works in one direction. Call it again with the two nodes exchanged"
                ),
                (
                    "C) The runtime stops at a node without an input. Run the workflow and read the error"
                ),
                (
                    "D) build() does not report it. Look for evaluate as a to_node in workflow.connections"
                ),
            ],
            "answer": "D",
            "explanation": (
                "build() stops if a connection names a node that does not exist. But it cannot know that "
                "you forgot a connection: every workflow has nodes without an incoming one, because "
                "something must run first. build() gives no warning either. So the evaluate node runs, "
                "but without the train node's result. Its code does not use that result, so you see no "
                "error at all. Print workflow.connections and check that each step is linked to the one "
                "before it. Here no connection has evaluate as its to_node: that is the missing one."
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
                (
                    "A) XGBoost — a mean over five folds has no error, so its lead of 0.002 is worth the wait"
                ),
                (
                    "B) LightGBM — it meets the limit, and a lead of 0.002 is small against the fold spread"
                ),
                (
                    "C) Neither — a spread of 0.010 means that both models fail; use AutoMLEngine every week"
                ),
                (
                    "D) LightGBM — it is faster than XGBoost on every dataset, so there was no need to "
                    "measure"
                ),
            ],
            "answer": "B",
            "explanation": (
                "The time limit is a hard requirement, and the AUC difference is too small to matter "
                "against it. Single folds differ by up to 0.010, which is normal, so a lead of 0.002 is "
                "weak evidence that XGBoost is better at all. Do not turn this into a rule about the two "
                "libraries. Both group the values of a feature into bins (XGBoost by default since "
                "version 2.0), and which one is faster depends on the data, the settings and the "
                "computer. So measure both on your own data, as you did here. With fewer trees or a "
                "higher learning rate XGBoost may also fit into the 30 minutes."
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
                (
                    "A) DataFlow is imported from the wrong package, and list() must be called without await"
                ),
                (
                    "B) db.express.list() cannot filter a boolean column, and print() cannot show a record"
                ),
                (
                    "C) The async function is called without asyncio.run(), and the argument is named filter"
                ),
                (
                    "D) The filter value True must be the text 'true', and db.initialize() must come last"
                ),
            ],
            "answer": "C",
            "explanation": (
                "(1) Calling an async function does not run it: you only get a coroutine object. In a "
                "normal script asyncio.run(get_best_models()) runs it; in a notebook or inside another "
                "async function you write await get_best_models(). (2) The second bug shows only after "
                "the first is fixed, because the code inside the function never ran: list() then stops "
                "with a TypeError about the unknown argument 'filters'. Pass the dictionary as filter=..."
                " or as the second argument."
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
