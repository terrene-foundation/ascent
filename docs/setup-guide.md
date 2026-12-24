# Setup Guide

Three ways to run the course materials.

---

## Option 1: Local Python (Recommended)

Best performance, full async support, all Kailash features including Nexus deployment.

### Requirements

- Python 3.11, 3.12 or 3.13. Do not use 3.14: the SDK version in this course loses the fields of a `Signature` there. `uv` picks a version that works, and downloads it if you do not have one
- [uv](https://docs.astral.sh/uv/) package manager
- 4GB+ RAM

### Setup

```bash
git clone https://github.com/terrene-foundation/ascent.git
cd ascent

# Create virtual environment and install dependencies
uv venv
uv sync

# For full course (includes deep learning, RL, agents):
uv sync --extra full

# Configure environment
cp .env.example .env
# Edit .env with your API keys (OpenAI: Modules 5 and 9. Hugging Face: Module 6)

# Verify installation
uv run python -c "
import polars as pl
from kailash_ml import DataExplorer
print('Setup complete!')
print(f'polars {pl.__version__}')
"
```

### Running Exercises

```bash
# Run a local Python exercise
uv run python modules/ascent01/local/01_polars_fundamentals.py

# Run tests to validate your solutions
uv run pytest tests/test_module1.py -v
```

---

## Option 2: Jupyter Notebooks

Same as local, but interactive notebook environment.

### Additional Setup

```bash
# Install notebook extras
uv sync --extra notebooks

# Launch Jupyter
uv run jupyter notebook
```

### Running

Open any `.ipynb` file in `modules/ascent*/notebooks/`.

---

## Option 3: Google Colab

No local setup required. Runs in browser with free GPU access.

### Setup

1. Open any notebook from `modules/ascent*/colab/` in Google Colab
2. Run the cells from top to bottom. You do not need any other file:
   - The first cell installs the packages, with the SDK versions that the lessons use.
   - The second cell, "Helper files", saves the course's helper files next to the notebook.
   - The exercise then downloads its own data from GitHub. You do not need to sign in to GitHub or connect Google Drive.

3. Module 5 and some notebooks of Module 9 use an OpenAI model. OpenAI charges for this. Their first cell tells you how to add your key as a Colab secret named `OPENAI_API_KEY`.

### Limitations

- No Nexus deployment (Module 4 exercise 6 is local-only)
- Colab free tier: CPU only (GPU exercises are bonus)
- Session timeout after inactivity

---

## Environment Variables

Module 5 needs a key. Parts of Module 9 use one:

| Variable            | Module       | Purpose                  |
| ------------------- | ------------ | ------------------------ |
| `OPENAI_API_KEY`    | 5, 9         | Kaizen agents, RAG       |
| `DEFAULT_LLM_MODEL` | 5, 9         | Model selection          |
| `HF_TOKEN`          | 6            | Align fine-tuning        |
| `GROQ_API_KEY`      | 5 (optional) | Alternative LLM provider |

Modules 1-4 require no API keys.

---

## Troubleshooting

**polars import error**: Ensure you're using the virtual environment (`uv run` or `source .venv/bin/activate`).

**Data download fails**: The data loader downloads missing files from GitHub into `.data_cache/`. Check your internet connection and run the cell again.
