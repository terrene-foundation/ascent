# Setup Guide

Three ways to run the course materials.

---

## Option 1: Local Python (Recommended)

You work with Python files in an editor such as VS Code.

### Requirements

- Python 3.11, 3.12 or 3.13. Do not use 3.14: the SDK version in this course loses the fields of a `Signature` there. `uv` picks a version that works, and downloads it if you do not have one
- [Git](https://git-scm.com/), which downloads the course
- [uv](https://docs.astral.sh/uv/), a free tool that installs Python packages
- 4GB+ RAM
- About 8 GB of free disk space for the course and its packages

### Setup

```bash
git clone https://github.com/terrene-foundation/ascent.git
cd ascent

# Create virtual environment and install the packages for all modules
uv venv
uv sync --extra full

# macOS only: LightGBM needs OpenMP. Remove the "#" and run this line
# brew install libomp

# Configure environment
cp .env.example .env
# For Module 5 and Lessons 9.2, 9.4 and 9.7: add your OpenAI key to .env

# Verify installation
uv run python -c "
import polars as pl
from kailash_ml import DataExplorer
print('Setup complete!')
print(f'polars {pl.__version__}')
"
```

`uv sync` without `--extra full` installs less. Exercises 3.2, 3.3, 3.4, 3.7, 5.4 and 6.3 then fail, because a package is missing.

A few exercises have a part that needs one more package. Without it, they skip that part or use another method. To run these parts too:

```bash
uv pip install lime umap-learn bertopic   # Exercises 3.4, 4.3, 4.4 and 4.5
```

### Running Exercises

Fill in the blanks (`____`) in the file first. Then run it:

```bash
uv run python modules/ascent01/local/ex_1.py
```

To compare, look at the complete solution in `modules/ascent01/solutions/ex_1.py`.

---

## Option 2: Jupyter Notebooks

Same as local, but interactive notebook environment.

### Additional Setup

```bash
# Jupyter is part of "--extra full"
uv sync --extra full

# Launch Jupyter
uv run jupyter notebook
```

### Running

Open any `.ipynb` file in `modules/ascent*/notebooks/`.

---

## Option 3: Google Colab

No local setup required. Runs in browser with free GPU access.

### Setup

1. Open [the course's notebooks in Colab](https://colab.research.google.com/github/terrene-foundation/ascent) and sign in with a Google account. A list of notebooks appears.
2. Choose a notebook from a `colab` folder, for example `modules/ascent01/colab/ex_1.ipynb`. Do not use the `notebooks` folders: those notebooks need the installation of Option 1.
3. Choose **File > Save a copy in Drive**. Without a copy, you lose your answers when you close the page.
4. Run the cells from top to bottom. You do not need any other file:
   - The first cell installs the packages, with the SDK versions that the lessons use.
   - The second cell, "Helper files", saves the course's helper files next to the notebook.
   - The exercise then downloads its own data from GitHub. You do not need to sign in to GitHub or connect Google Drive for this.
5. Module 5 and three notebooks of Module 9 (Exercises 2, 4 and 7) use an OpenAI model. OpenAI charges for this. Their first cell tells you how to add your key as a Colab secret named `OPENAI_API_KEY`.

To take a quiz in Colab, run this in a new cell:

```
!git clone -q --depth 1 https://github.com/terrene-foundation/ascent.git
%run ascent/modules/assessment/quizzes/quiz_ascent01.py
```

### Limitations

- Session timeout after inactivity

---

## Environment Variables

Module 5 needs an OpenAI key. Exercises 9.2, 9.4 and 9.7 use one if it is there, and skip that part if not:

| Variable            | Module | Purpose                                                       |
| ------------------- | ------ | ------------------------------------------------------------- |
| `OPENAI_API_KEY`    | 5, 9   | Your key for the language model                               |
| `DEFAULT_LLM_MODEL` | 5, 9   | The language model to use. `.env.example` already has a value |

No other module needs a key. The exercises do not use the other keys in `.env.example`.

---

## Troubleshooting

**polars import error**: Ensure you're using the virtual environment (`uv run` or `source .venv/bin/activate`).

**Data download fails**: The data loader downloads missing files from GitHub into `.data_cache/`. Check your internet connection and run the cell again.
