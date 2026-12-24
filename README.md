# ASCENT

### ML Engineering from Foundations to Mastery

**10 modules. 80 lessons, each with an exercise. About 320 hours. No Python needed to start.**

ASCENT is an open-source programme in machine learning (ML) engineering from [Terrene Open Academy](https://terrene.foundation). It is for working professionals. It starts with your first line of Python and goes on to deep learning, language models, AI agents and AI governance. You learn the mathematics behind the methods and practise with the [Kailash Python SDK](https://github.com/terrene-foundation/kailash-py), an open-source toolkit from the Terrene Foundation.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20to%203.13-green.svg)](https://python.org)
[![Data](https://img.shields.io/badge/Data-Polars%20Native-orange.svg)](https://pola.rs)
[![Slides](https://img.shields.io/badge/Slides-1%2C358-purple.svg)](decks/README.md)

---

## The Programme

|                   | Foundation Certificate (M1-M6)                                                  | Advanced Certificate (M7-M10)                                         |
| ----------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| **Start level**   | No Python needed                                                                | Foundation Certificate, or the same skills                            |
| **Length**        | 48 lessons, about 192 hours                                                     | 32 lessons, about 128 hours                                           |
| **What you do**   | Walk through the whole ML process once, from raw data to a governed ML platform | Go deeper into neural networks, language, alignment and AI governance |
| **Final project** | Lesson 6.8: a governed ML platform                                              | Lesson 10.8: an AI system for a regulated industry                    |

To earn a certificate, you complete all exercises of its modules, score at least 70% in each module quiz, and pass the final project. The Advanced Certificate also requires the Foundation Certificate. The full rules are in [`specs/assessment.md`](specs/assessment.md).

### Module Map

| #   | Module                                          | What You Learn                                                                                                                     | Slides    |
| --- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------- |
| 1   | **Foundations: Statistics, Probability & Data** | Python from the start, tables with Polars, charts, automatic data checks, first statistics                                         | 87        |
| 2   | **Feature Engineering & Experiment Design**     | Probability, hypothesis tests, A/B tests, cause and effect, creating and storing useful input columns (features)                   | 131       |
| 3   | **Supervised ML: Theory to Production**         | Models that predict a known outcome, gradient boosting, explaining predictions, fairness, workflows, model versions                | 165       |
| 4   | **Unsupervised ML, Anomaly Detection & NLP**    | Finding groups, unusual records and topics in data without labels; noticing when data changes; a first neural network              | 147       |
| 5   | **LLMs, AI Agents & RAG Systems**               | Large language models (LLMs), answers based on your documents (RAG), agents that use tools, several agents together                | 146       |
| 6   | **Alignment, Governance, RL & Production**      | Fine-tuning and preference methods (LoRA, DPO), reinforcement learning (RL), access rules for AI, Foundation project               | 131       |
| 7   | **Deep Learning**                               | Neural networks built by hand, backpropagation, optimisers, image models, exporting and serving a model                            | 105       |
| 8   | **NLP & Transformers**                          | Natural language processing (NLP): text preparation, word embeddings, LSTMs, attention and the transformer, built from their parts | 163       |
| 9   | **Fine-Tuning, Alignment & RL**                 | How LoRA, DPO and GRPO work inside, faster inference, reward hacking, safety tests                                                 | 148       |
| 10  | **AI Governance, Safety & Enterprise**          | Rules across organisations, privacy, model documentation, attacks and defences, compliance checks, Advanced project                | 135       |
|     |                                                 | **Total**                                                                                                                          | **1,358** |

The [course outline](docs/course-outline.md) lists all 80 lessons.

### The Main Thread: Where Features Come From

A feature is a piece of information that a model uses to make a prediction, such as the floor area of a flat. The programme follows one question through the modules: who creates the features?

| Stage                    | Modules | Who creates the features                                                 |
| ------------------------ | ------- | ------------------------------------------------------------------------ |
| **Manual**               | M2-M3   | A person designs them from knowledge of the subject                      |
| **Automated**            | M4      | An algorithm finds groups, components and topics in the data             |
| **Architecture-driven**  | M7      | A neural network learns them inside its layers                           |
| **Learned & contextual** | M8      | Attention makes the features of a word depend on the words around it     |
| **Aligned**              | M9-M10  | Human preferences and governance rules shape what a model may see and do |

---

## Three Levels of Depth

The slides mark three levels, so that people with different backgrounds can use the same deck:

| Level           | Marker      | For                                | Example (Bias-Variance)                                                                                                                    |
| --------------- | ----------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| **Intuition**   | FOUNDATIONS | Readers without a background       | _Imagine throwing darts at a target. Bias is how far the centre of your throws is from the bullseye. Variance is how spread out they are._ |
| **Mathematics** | THEORY      | Readers who want the derivation    | E[(y-y_hat)^2] = Bias^2(y_hat) + Var(y_hat) + sigma^2, derived step by step                                                                |
| **Research**    | ADVANCED    | Readers who follow research papers | Double descent (Belkin et al., 2019): with very large models, the test error can fall again after it has risen                             |

---

## What's In The Box

| Component     | Count              | Details                                                                                                       |
| ------------- | ------------------ | ------------------------------------------------------------------------------------------------------------- |
| Lecture decks | 10 (1,358 slides)  | Web pages made with Reveal.js, each also as a PDF                                                             |
| Speaker notes | 10                 | Time and talking points for every slide                                                                       |
| Exercises     | 80                 | Each one as a Python file, a Jupyter notebook and a Colab notebook, with a complete solution                  |
| Datasets      | 41 files           | Nearly all synthetic (made by a program), many in a Singapore setting                                         |
| Quizzes       | 10 (270 questions) | Find bugs, read results, choose a design. Some questions refer to your own exercise results                   |
| SDK textbook  | 163 tutorials      | 83 for the Kailash Python SDK and 80 for the Kailash Rust SDK. See [`textbook/README.md`](textbook/README.md) |

**About the data.** The data imitates real situations, such as flat sales, taxi trips, loan applications and hospital records, but the rows are invented. Do not use it to draw conclusions about the real world. The few tables of real places and events are listed in [`specs/datasets.md`](specs/datasets.md).

**What is simulated.** Modules 6 and 9 teach how language models are fine-tuned and aligned, and you build the core calculations yourself. The exercises do not run a full training: the installed versions of two packages do not work together for that. The exercises mark made-up results as made up.

---

## Skills You Can Use Elsewhere

Kailash works on top of common open-source tools and public standards. You learn those too:

| What You Learn | Open-Source Tool or Public Standard           | What Kailash Adds                                               |
| -------------- | --------------------------------------------- | --------------------------------------------------------------- |
| Data           | **Polars**                                    | `DataExplorer`: automatic data checks with 8 types of alert     |
| Classical ML   | **scikit-learn**, XGBoost, LightGBM, CatBoost | `TrainingPipeline` and `ModelRegistry`: training and versions   |
| Deep learning  | **PyTorch**                                   | `ModelVisualizer`: interactive charts of the training           |
| Model serving  | **ONNX**, a common file format for models     | `OnnxBridge` and `InferenceServer`: export and serve models     |
| LLM agents     | **Model Context Protocol (MCP)**              | `Delegate` and `Signature`: cost budgets and structured answers |
| Governance     | EU AI Act, Singapore AI Verify                | PACT: roles, limits and an audit trail in code                  |

---

## Quick Start

You need [Git](https://git-scm.com/), which downloads the course, and [uv](https://docs.astral.sh/uv/), a free tool that installs Python packages. The course needs Python 3.11, 3.12 or 3.13. `uv` downloads a suitable version if you do not have one. The installation needs about 8 GB of disk space.

```bash
git clone https://github.com/terrene-foundation/ascent.git
cd ascent
uv venv
uv sync --extra full
cp .env.example .env

# macOS only: LightGBM needs OpenMP. Remove the "#" and run this line
# brew install libomp
```

Then open `modules/ascent01/local/ex_1.py` in an editor, fill in the blanks (`____`), and run it:

```bash
uv run python modules/ascent01/local/ex_1.py
```

After the lessons of a module, take its quiz. The quiz asks one question at a time, explains each answer, and shows your score at the end:

```bash
uv run python modules/assessment/quizzes/quiz_ascent01.py
```

To see the slides, open `decks/ascent01/deck.html` in a browser. You need an internet connection for this. The PDF next to it works without one.

- `uv sync` without `--extra full` installs less, but some exercises in Modules 3, 5 and 6 then stop because a package is missing.
- Module 5 needs an OpenAI API key, and three exercises of Module 9 (9.2, 9.4 and 9.7) use one if it is there. Put the key in the file `.env`. OpenAI charges for its use. All other modules work without a key.

The [setup guide](docs/setup-guide.md) has more detail.

### Three Delivery Formats

Each exercise has the same content in all three formats:

| Format       | Location                            | Best For                                    |
| ------------ | ----------------------------------- | ------------------------------------------- |
| Local Python | `modules/ascent*/local/*.py`        | Working in an editor such as VS Code        |
| Jupyter      | `modules/ascent*/notebooks/*.ipynb` | Trying things step by step on your computer |
| Google Colab | `modules/ascent*/colab/*.ipynb`     | Working in a browser without installing     |

The [setup guide](docs/setup-guide.md#option-3-google-colab) shows how to open a notebook in Colab.

### Data Loading

```python
from shared import ASCENTDataLoader

loader = ASCENTDataLoader()
df = loader.load("ascent01", "hdb_resale.parquet")
```

Reads the `data/` folder when you work inside this repository. Elsewhere, such as on Colab, it downloads each file from this repository on GitHub.

---

## Repository Structure

```
ascent/
  modules/
    ascent01-10/        10 modules, each with:
      README.md         Lessons, exercises and datasets
      solutions/        Complete solutions (instructor reference)
      local/            Python exercises (fill in the blanks)
      notebooks/        Jupyter notebooks
      colab/            Colab notebooks (each one runs alone)
    assessment/quizzes/ 10 module quizzes
  decks/
    ascent01-10/        10 lecture decks (HTML and PDF) with speaker notes
    assets/css/         Shared slide theme
  docs/                 Course outline, setup guide, Polars cheatsheet
    assessment/         Guidelines and rubrics for portfolio and team capstone
  textbook/
    python/             83 Kailash Python SDK tutorials
    rust/               80 Kailash Rust SDK tutorials
    markdown/, html/    The Python tutorials as pages to read
  specs/                The course plan: modules, assessment, datasets
  data/                 41 data files, by module
  shared/               Data loader and helper functions
  scripts/              Notebook converter, dataset generators, deck checker
  tests/                Checks for exercises, notebooks and data
```

---

## Kailash Platform

`uv sync` installs all of these packages, in the versions listed in `uv.lock`:

| Package                                                     | Version | Purpose                                        | Used in exercises of |
| ----------------------------------------------------------- | ------- | ---------------------------------------------- | -------------------- |
| [kailash](https://github.com/terrene-foundation/kailash-py) | 2.8.5   | Core SDK: workflows and database connections   | M2-M10               |
| kailash-ml                                                  | 0.9.0   | Data checks, training, tracking and monitoring | M1-M10               |
| kailash-dataflow                                            | 2.0.7   | Database storage                               | M3, M10              |
| kailash-nexus                                               | 2.0.1   | Web API and command line for your functions    | M4-M6, M10           |
| kailash-kaizen                                              | 2.7.3   | Structured answers from language models        | M5, M9, M10          |
| kaizen-agents                                               | 0.9.2   | Ready-made AI agents                           | M5, M9               |
| kailash-mcp                                                 | 0.2.3   | Tools that AI agents can call                  | M5                   |
| kailash-pact                                                | 0.8.1   | Governance: roles, limits and access rules     | M6, M10              |
| kailash-align                                               | 0.3.1   | Setup of fine-tuning and alignment             | M6, M9               |

---

## For Instructors

**Solutions come first.** The solutions in `modules/ascent*/solutions/` are the source of truth. The exercises are made from them by removing parts of the code.

**Less help over time.** Module 1 gives about 70% of the code. This falls to about 20% in Module 6. Modules 7 to 10 give between 20% and 30%. The final projects give more, about 40%, because they join many parts.

**Three levels in one deck.** The markers FOUNDATIONS, THEORY and ADVANCED help you choose the depth for your class.

**Speaker notes.** Every slide has a time and talking points. Many also have a tip for beginners who look confused or for experts who want more. Each deck is planned for about 3 hours. In Modules 7 and 8 you must skip some slides to finish in that time; the end of the notes lists them.

**Assessment.** The quizzes are in `modules/assessment/quizzes/`. Run a quiz file with `--answers` to print its questions with the answers. For a class with grades, `docs/assessment/` has guidelines and rubrics for a portfolio, a team capstone and a peer review.

---

## Why Terrene Foundation

[Terrene Foundation](https://terrene.foundation) is an independent non-profit (Singapore CLG).

**Open source.** The Foundation owns the Kailash Python SDK. The SDK and this course are published under Apache 2.0. No contributor has exclusive rights or special access.

**Open specifications.** CARE, EATP and CO are published under CC BY 4.0. You may build commercial products on them.

---

## Contributing

Contributions welcome via [pull request](https://github.com/terrene-foundation/ascent/pulls). Questions via [issues](https://github.com/terrene-foundation/ascent/issues).

## License

[Apache 2.0](LICENSE). Specifications (CARE, EATP, CO) under CC BY 4.0.
