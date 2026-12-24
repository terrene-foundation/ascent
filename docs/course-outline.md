# ASCENT: ML Engineering from Foundations to Mastery

ASCENT is an open-source programme in machine learning (ML) engineering from Terrene Open Academy. The practical work uses the Kailash Python SDK, an open-source toolkit from the Terrene Foundation.

|                      |                                                                      |
| -------------------- | -------------------------------------------------------------------- |
| **Audience**         | Working professionals. You do not need to know Python                |
| **Length**           | 10 modules of 8 lessons: 80 lessons, about 320 hours                 |
| **Certificates**     | Foundation (Modules 1-6) and Advanced (Modules 7-10)                 |
| **Exercise formats** | Python files, Jupyter notebooks and Google Colab notebooks           |
| **Costs**            | Module 5 and parts of Module 9 use a language model that you pay for |

---

## How the course works

**Data from the first lesson.** You learn Python by working with data, not with abstract examples.

**Mathematics and practice.** The slides explain why a method works, then you use it in an exercise. The slides mark three levels of depth: Foundations, Theory and Advanced.

**Tools before details.** You first use ready-made Kailash tools. Later you learn to build workflows and services yourself. In Modules 7 to 9 you also build the core of many methods by hand.

**First wide, then deep.** Modules 1-6 go once through the whole ML process. Modules 7-10 go deeper into neural networks, language, alignment and governance.

## Prerequisites

- **Modules 1-6**: none. Take the modules in order, because each one builds on the ones before.
- **Modules 7-10**: the Foundation Certificate, or the same skills.

The exercises give you less code as you progress: about 70% in Module 1, falling to about 20% in Module 6. Modules 7-10 give between 20% and 30%.

---

## Foundation Certificate: Modules 1-6

### Module 1: Foundations: Statistics, Probability & Data

| Lesson | Title                        | What you learn                                                       |
| ------ | ---------------------------- | -------------------------------------------------------------------- |
| 1.1    | First Data Exploration       | Load a table with Polars and summarise it                            |
| 1.2    | Filtering & Transforming     | Select rows and columns, and create new columns                      |
| 1.3    | Functions & Aggregation      | Write functions and compute statistics per group                     |
| 1.4    | Joins & Multi-Table Data     | Combine tables from several sources                                  |
| 1.5    | Window Functions & Trends    | Moving averages and price trends over time                           |
| 1.6    | Data Visualization           | Interactive charts                                                   |
| 1.7    | Automated Data Profiling     | Find data problems automatically                                     |
| 1.8    | Data Cleaning & EDA Capstone | Clean messy data and write a report (exploratory data analysis, EDA) |

### Module 2: Feature Engineering & Experiment Design

| Lesson | Title                           | What you learn                                                                               |
| ------ | ------------------------------- | -------------------------------------------------------------------------------------------- |
| 2.1    | Probability & Bayesian Thinking | Common distributions; update an estimate with new data                                       |
| 2.2    | Estimation & Inference          | Confidence intervals and maximum likelihood                                                  |
| 2.3    | Hypothesis Testing              | Test a claim, choose a sample size, correct for many tests                                   |
| 2.4    | Bootstrap & Resampling          | Measure uncertainty by drawing new samples from your data                                    |
| 2.5    | CUPED & Variance Reduction      | Make A/B tests more precise with data from before the test; check results while data arrives |
| 2.6    | Sequential Testing & Causal     | Estimate the effect of a policy without a random experiment                                  |
| 2.7    | Feature Engineering             | Create and select useful input columns (features)                                            |
| 2.8    | Feature Store Capstone          | Store versions of features, without letting future data leak in                              |

### Module 3: Supervised ML: Theory to Production

| Lesson | Title                            | What you learn                                                 |
| ------ | -------------------------------- | -------------------------------------------------------------- |
| 3.1    | Bias-Variance & Regularisation   | Why models overfit, and how to limit it                        |
| 3.2    | Gradient Boosting                | Compare XGBoost, LightGBM and CatBoost                         |
| 3.3    | Class Imbalance & Calibration    | Handle rare outcomes; make predicted probabilities reliable    |
| 3.4    | SHAP, LIME & Fairness            | Explain predictions and check for unfair results               |
| 3.5    | Workflow Orchestration           | Connect loading, training and evaluation in one workflow       |
| 3.6    | DataFlow & Persistence           | Store ML results in a database                                 |
| 3.7    | Hyperparameter Search & Registry | Tune settings, keep model versions, move a model to production |
| 3.8    | Production Pipeline Capstone     | Build a full pipeline and document the model                   |

### Module 4: Unsupervised ML, Anomaly Detection & NLP

| Lesson | Title                         | What you learn                                                            |
| ------ | ----------------------------- | ------------------------------------------------------------------------- |
| 4.1    | Clustering                    | Find groups in customer data and compare methods                          |
| 4.2    | EM & Gaussian Mixture Models  | Groups with probabilities instead of fixed labels                         |
| 4.3    | Dimensionality Reduction      | Compress many columns into a few with PCA, t-SNE and UMAP                 |
| 4.4    | Anomaly Detection & Ensembles | Find unusual records and combine several detectors                        |
| 4.5    | NLP: Text to Topics           | Natural language processing (NLP): turn text into numbers and find topics |
| 4.6    | Drift Monitoring              | Notice when new data differs from the training data                       |
| 4.7    | Deep Learning Foundations     | Train a first image network and export it                                 |
| 4.8    | Capstone: Inference + Nexus   | Prepare a model for use through a web API and the command line            |

### Module 5: LLMs, AI Agents & RAG Systems

| Lesson | Title                          | What you learn                                                                 |
| ------ | ------------------------------ | ------------------------------------------------------------------------------ |
| 5.1    | LLM Fundamentals & Kaizen      | How large language models (LLMs) work; free text and structured answers        |
| 5.2    | Chain-of-Thought               | Compare step-by-step reasoning with direct answers                             |
| 5.3    | ReAct Agents                   | Agents that think, use a tool, and look at the result, within a budget         |
| 5.4    | RAG Systems                    | Retrieval-augmented generation (RAG): answers based on documents that you give |
| 5.5    | MCP Servers & Tools            | Offer tools to agents through the Model Context Protocol (MCP)                 |
| 5.6    | ML Agent Pipeline              | Get advice from six ML agents, and check it                                    |
| 5.7    | Multi-Agent Orchestration      | Let several agents work together                                               |
| 5.8    | Production Deployment Capstone | A protected web API with an agent and drift checks                             |

### Module 6: Alignment, Governance, RL & Production

| Lesson | Title                      | What you learn                                                    |
| ------ | -------------------------- | ----------------------------------------------------------------- |
| 6.1    | SFT Fine-Tuning            | Set up supervised fine-tuning (SFT) of a language model with LoRA |
| 6.2    | Preference Alignment       | Set up training on human preferences (DPO); plan an evaluation    |
| 6.3    | RL Fundamentals            | Reinforcement learning (RL): train a policy that manages stock    |
| 6.4    | Model Merging & Evaluation | How to combine fine-tuned models                                  |
| 6.5    | AI Governance with PACT    | Describe an organisation in a file and check who may do what      |
| 6.6    | Governed Agents            | Allow or block the actions of an agent by rule                    |
| 6.7    | Agent Governance at Scale  | Clearances, tool limits and an audit trail for many agents        |
| 6.8    | Foundation Capstone        | Join the skills of Modules 1-6 in one governed ML platform        |

---

## Advanced Certificate: Modules 7-10

### Module 7: Deep Learning

| Lesson | Title                      | What you learn                                                       |
| ------ | -------------------------- | -------------------------------------------------------------------- |
| 7.1    | Neural Network Foundations | Linear regression as a network with one neuron                       |
| 7.2    | Hidden Layers & XOR        | Why hidden layers solve problems that a straight line cannot         |
| 7.3    | Activation Functions       | Compare sigmoid, ReLU and GELU                                       |
| 7.4    | Loss & Initialisation      | Choose a loss function and good starting values                      |
| 7.5    | Backpropagation            | Compute gradients by hand and check them                             |
| 7.6    | Optimisers & Scheduling    | Compare SGD, momentum and Adam; change the learning rate over time   |
| 7.7    | CNNs                       | How image networks (convolutional neural networks) work; ONNX export |
| 7.8    | DL Pipeline Capstone       | Train, register, export and serve a deep learning (DL) model         |

### Module 8: NLP & Transformers

| Lesson | Title                                 | What you learn                                                          |
| ------ | ------------------------------------- | ----------------------------------------------------------------------- |
| 8.1    | Text Preprocessing                    | Split and clean text for a model                                        |
| 8.2    | BoW & TF-IDF                          | Bag of Words (BoW) and TF-IDF: turn word counts into numbers and search |
| 8.3    | Word Embeddings                       | Represent words as points, so that similar words are close together     |
| 8.4    | Sequence Models                       | RNNs and LSTMs, which read text in order                                |
| 8.5    | Attention Mechanisms                  | Build attention, the core of modern language models                     |
| 8.6    | Transformer Architecture              | Build a transformer encoder from its parts                              |
| 8.7    | TF-IDF Baseline + AutoMLEngine Search | Compare models for text classification; the ideas behind BERT and GPT   |
| 8.8    | NLP Pipeline Capstone                 | A full text pipeline with ONNX export                                   |

### Module 9: Fine-Tuning, Alignment & RL

| Lesson | Title                                   | What you learn                                                       |
| ------ | --------------------------------------- | -------------------------------------------------------------------- |
| 9.1    | LoRA Internals and Rank Selection       | Build LoRA by hand and choose its size                               |
| 9.2    | DPO and Reward Modelling                | Derive and test the DPO loss; check how good an LLM is as a judge    |
| 9.3    | GRPO                                    | Compare answers within a group; write rewards that can be checked    |
| 9.4    | Constitutional AI and Self-Critique     | Let a model criticise and improve its answers by written principles  |
| 9.5    | Inference Optimisation and Quantisation | Make models smaller and faster                                       |
| 9.6    | Reward Hacking and Goodhart's Law       | See how a model can exploit a bad reward, and what helps             |
| 9.7    | Safety Evaluation and Red-Teaming       | Attack a model on purpose and measure how often it fails             |
| 9.8    | Alignment Capstone                      | Plan a full alignment pipeline and state honestly what was simulated |

### Module 10: AI Governance, Safety & Enterprise

| Lesson | Title                                | What you learn                                                        |
| ------ | ------------------------------------ | --------------------------------------------------------------------- |
| 10.1   | Multi-Organisation Governance        | Rules between two organisations, such as a regulator and a bank       |
| 10.2   | Federated Learning with Privacy      | Train on data that stays with its owners, and add noise for privacy   |
| 10.3   | Privacy-Preserving ML                | Test whether a model or a dataset reveals personal data               |
| 10.4   | Model Cards and Compliance Artefacts | Document a model and its data; check it for bias                      |
| 10.5   | Adversarial Robustness               | Attack a model with changed inputs, and defend it                     |
| 10.6   | Compliance Automation with PACT      | Turn regulations into rules that a program checks                     |
| 10.7   | Enterprise ML Governance             | Manage many models: policies, retirement and incidents                |
| 10.8   | Advanced Capstone                    | Join all parts of Module 10 in one system and list its remaining gaps |

**Fine-tuning is set up, not run.** In Modules 6 and 9 the exercises prepare the training of language models but do not run it, because the installed versions of two packages do not work together for that. Example results are marked as made up. The reinforcement learning in Lesson 6.3 does run.

---

## Where each Kailash package appears

The table shows what the exercises use.

| Package                           | Purpose                                            | Modules                         |
| --------------------------------- | -------------------------------------------------- | ------------------------------- |
| `kailash-ml`                      | Data checks, training, tracking, monitoring        | 1-10                            |
| `kailash` (Core SDK)              | Database connections and workflows                 | 2-10; workflows from Lesson 3.5 |
| `kailash-dataflow`                | Database storage                                   | 3, 10                           |
| `kailash-nexus`                   | Web API and command line                           | 4, 5, 6, 10                     |
| `kailash-kaizen`, `kaizen-agents` | Structured answers from language models; AI agents | 5, 9, 10                        |
| `kailash-mcp`                     | Tools that AI agents can call                      | 5                               |
| `kailash-align`                   | Setup of fine-tuning and alignment                 | 6, 9                            |
| `kailash-pact`                    | Governance: roles, limits and access rules         | 6, 10                           |

---

## Three delivery formats

| Format               | Location                      | Setup                                                |
| -------------------- | ----------------------------- | ---------------------------------------------------- |
| **Local** (.py)      | `modules/ascentNN/local/`     | The installation below                               |
| **Jupyter** (.ipynb) | `modules/ascentNN/notebooks/` | The installation below                               |
| **Colab** (.ipynb)   | `modules/ascentNN/colab/`     | None. The first two cells of each notebook set it up |

The exercise is the same in all formats. All formats load data with `ASCENTDataLoader` from `shared/data_loader.py`. It downloads a file from GitHub when the file is not on the machine.

Each module also has a slide deck (web page and PDF) and speaker notes in `decks/ascentNN/`.

## Data

All 41 data files are in the `data/` folder of the course repository. Nearly all of them are synthetic: a program wrote them. They imitate real situations, many of them in Singapore, and contain problems for you to find, such as missing values and wrong entries. Do not use them to draw conclusions about the real world. The [dataset catalogue](../specs/datasets.md) names the few tables of real places and events.

---

## Assessment and certificates

Each module has a quiz with 24 to 32 questions, 270 in total. The questions ask you to find bugs, read results, choose a design or explain your steps. Some refer to your own exercise results. To take a quiz, run its file, for example `uv run python modules/assessment/quizzes/quiz_ascent01.py`. It asks one question at a time, explains each answer, and shows at the end if you reached 70%.

| Certificate    | Modules | Hours     | What you need                                                                                                             |
| -------------- | ------- | --------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Foundation** | 1-6     | about 192 | All 48 exercises, at least 70% in each of the 6 quizzes, and the final project in Lesson 6.8                              |
| **Advanced**   | 7-10    | about 128 | The Foundation Certificate, all 32 exercises, at least 70% in each of the 4 quizzes, and the final project in Lesson 10.8 |

The final projects are judged on four points: the project runs, it uses the Kailash tools where they fit, it stores its results in the right place, and a grader can check its output. The full rules are in [`specs/assessment.md`](../specs/assessment.md).

**For classes with grades**, [`docs/assessment/`](assessment/) has guidelines and rubrics for three more pieces of work: an individual portfolio (35% of the grade), a team capstone with at least 3 Kailash packages (35%) and a peer review of another team's capstone (10%).

---

## Installation

You need [Git](https://git-scm.com/), which downloads the course, and [uv](https://docs.astral.sh/uv/), a free tool that installs Python packages. The course needs Python 3.11, 3.12 or 3.13. `uv` downloads a suitable version if you do not have one.

```bash
# Get the course
git clone https://github.com/terrene-foundation/ascent.git
cd ascent

# Install the packages for all modules
uv venv
uv sync --extra full

# Copy the settings
cp .env.example .env
# For Module 5 and Lessons 9.2, 9.4 and 9.7: add your OpenAI key to .env

# Check the installation
uv run python -c "from kailash_ml import DataExplorer; print('Setup complete!')"
```

The [setup guide](setup-guide.md) explains Jupyter, Colab and what to do if something fails.
