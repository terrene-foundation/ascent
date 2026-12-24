# Delivery Contract

Every ASCENT exercise MUST exist in three delivery formats. The exercise code is identical across formats; only the environment setup differs.

## The Three Formats

| Format  | Path                                    | Audience                        | Data loading         |
| ------- | --------------------------------------- | ------------------------------- | -------------------- |
| Local   | `modules/ascentNN/local/ex_N.py`        | Students with local Python/venv | `shared.data_loader` |
| Jupyter | `modules/ascentNN/notebooks/ex_N.ipynb` | Students with local JupyterLab  | `shared.data_loader` |
| Colab   | `modules/ascentNN/colab/ex_N.ipynb`     | Students using Google Colab     | `shared.data_loader` |

The fourth, invisible-to-students format is the **solution**: `modules/ascentNN/solutions/ex_N.py`. Solutions are the source of truth for every exercise; the three student-facing formats are derived from the solution by stripping scaffolding.

## Solution-First Authoring Flow

1. Author writes the complete working solution in `modules/ascentNN/solutions/ex_N.py`.
2. The solution MUST run end-to-end without errors against the live dataset.
3. The `exercise-designer` agent strips scaffolding to produce the `local/ex_N.py` form at the target scaffolding ratio for the module.
4. The notebook and colab forms are generated from the `local/ex_N.py` body plus the format-specific setup blocks.
5. Any fix discovered during stripping or notebook generation flows back to the solution first, not sideways into a single format.

## Format-Specific Setup Blocks

### Local (`.py`)

```python
from dotenv import load_dotenv
load_dotenv()

from shared import ASCENTDataLoader
loader = ASCENTDataLoader()
df = loader.load("ascentNN", "dataset.csv")
```

### Jupyter notebook

Same as local, but wrapped in cells. The first cell contains the environment setup; subsequent cells contain the exercise body split by logical step.

### Colab notebook

A Colab notebook runs alone, without the repository. `scripts/py_to_notebook.py` puts two cells in front of the exercise:

1. **Setup**: installs every package that the exercise and its helper files import. The Kailash packages have the versions in `uv.lock`. In a notebook that uses an OpenAI model, it also reads the key from Colab Secrets.
2. **Helper files**: saves exact copies of the `shared/` files that the exercise needs next to the notebook, and makes Python import those.

`ASCENTDataLoader` downloads each file from the `data/` folder of the public repository, without a login. If the user has connected Google Drive and it holds a folder `ascent_data`, the loader reads that first. `tests/test_colab_notebooks.py` checks this contract.

## Shared Data Loader

`shared/data_loader.py` is the single module that resolves dataset paths across all three environments. Exercises MUST NOT hand-roll `pl.read_csv("./data/...")` — that path is correct only in the local environment and breaks in notebooks and Colab.

The loader accepts `(module_id, filename)` and returns a Polars DataFrame regardless of environment. This indirection is the contract that lets the exercise body remain identical across formats.

## Consistency Rules

- **Exercise body invariant**: The logical body of the exercise (imports → solution logic → assertions → output) MUST be byte-identical across all three student-facing formats, aside from notebook cell splits.
- **Scaffolding invariant**: A blank in `local/ex_N.py` MUST appear in the same location in `notebooks/ex_N.ipynb` and `colab/ex_N.ipynb`. The exercise-designer agent is responsible for preserving this.
- **Data loading invariant**: Every exercise MUST use `ASCENTDataLoader`, not a direct path. Violations are caught by `tests/test_consistency.py`.
- **Solution executability**: Every solution MUST be runnable by `tests/test_solutions.py` against the actual dataset. Solutions that require manual setup or fail on the live dataset are BLOCKED.

## Notebook Validation

`scripts/validate_notebooks.py` (invoked via `/validate-notebooks`) runs every notebook against the actual dataset and compares outputs. Divergence between formats is a HIGH finding — the exercise body is no longer truly identical.

## Polars-Native

No pandas in any exercise. kailash-ml is polars-native and ASCENT teaches polars from Lesson 1. A pandas-to-polars cheatsheet for instructors lives at `docs/polars-cheatsheet.md`, but student-facing code uses `polars` or `kailash_ml` APIs exclusively.

```python
# DO
import polars as pl
df = pl.read_csv("data.csv")

# DO NOT
import pandas as pd
df = pd.read_csv("data.csv")
```

## Environment Prerequisites

All three formats assume the Kailash stack is installed. The `local` and `notebook` forms rely on the project `.venv` managed by `uv sync`. The `colab` form installs the stack in the notebook itself.

- `.venv` MUST be created via `uv venv` + `uv sync`. See `.claude/rules/python-environment.md`.
- `.env` MUST load before any operation. See `.claude/rules/env-models.md`.

## Three-Format Rule File

The operational enforcement of this contract lives at `.claude/rules/three-format.md`. This spec file captures the **what** (the contract); the rule file captures the **how** (the enforcement gates).
