#!/usr/bin/env python3
# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Convert local .py exercise files to Jupyter and Colab .ipynb notebooks.

Usage:
    python scripts/py_to_notebook.py modules/ascent01/local/ex_1.py
    python scripts/py_to_notebook.py --all          # Convert all modules
    python scripts/py_to_notebook.py --module ascent01  # Convert one module

A Jupyter notebook runs inside the course folder. A Colab notebook runs alone,
so its first cell installs every package that it imports, and its second cell
saves exact copies of the `shared/` files that it needs.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def py_to_cells(source: str) -> list[dict]:
    """Split a Python exercise file into notebook cells.

    Strategy:
    - The docstring becomes a markdown cell
    - Each `# ══════` TASK section becomes a markdown heading + code cell
    - Top-level code blocks become code cells
    - Comments starting with `# ──` become markdown cells
    """
    lines = source.split("\n")
    cells = []
    current_code: list[str] = []
    in_docstring = False
    docstring_lines: list[str] = []

    def flush_code():
        nonlocal current_code
        code = "\n".join(current_code).strip()
        if code:
            cells.append(make_code_cell(code))
        current_code = []

    # Track whether we've seen the module docstring (first triple-quote block)
    seen_module_docstring = False

    i = 0
    while i < len(lines):
        line = lines[i]

        # Detect docstring start/end — only convert the MODULE docstring
        # (first triple-quoted block at column 0) to markdown. All other
        # triple-quoted strings (e.g., org_yaml = """\n...\n""") stay as code.
        if '"""' in line and not in_docstring:
            # Only treat as docstring if: (1) at start of line, (2) haven't
            # seen the module docstring yet, (3) not an assignment like x = """
            is_module_docstring = (
                not seen_module_docstring
                and line.lstrip().startswith('"""')
                and "=" not in line.split('"""')[0]
            )
            if is_module_docstring:
                in_docstring = True
                docstring_lines = []
                # Check if single-line docstring
                if line.count('"""') >= 2:
                    in_docstring = False
                    seen_module_docstring = True
                    content = line.strip().strip('"').strip()
                    if content:
                        cells.append(make_markdown_cell(content))
                    i += 1
                    continue
                i += 1
                continue
            else:
                # Not a module docstring — treat as code
                current_code.append(line)
                i += 1
                continue
        elif '"""' in line and in_docstring:
            in_docstring = False
            seen_module_docstring = True
            # Convert docstring to markdown
            md = "\n".join(docstring_lines).strip()
            if md:
                cells.append(make_markdown_cell(md))
            i += 1
            continue
        elif in_docstring:
            docstring_lines.append(line)
            i += 1
            continue

        # Detect TASK section headers (═══)
        if re.match(r"^# [═]{10,}", line):
            flush_code()
            # Read the task title (next non-empty, non-border line)
            j = i + 1
            title_lines = []
            while j < len(lines) and not re.match(r"^# [═]{10,}", lines[j]):
                if lines[j].startswith("# ") and lines[j] != "#":
                    title_lines.append(lines[j][2:])
                elif lines[j] == "#":
                    title_lines.append("")
                else:
                    break
                j += 1
            # Skip closing border
            if j < len(lines) and re.match(r"^# [═]{10,}", lines[j]):
                j += 1

            if title_lines:
                md = "\n".join(title_lines).strip()
                cells.append(make_markdown_cell(f"## {md}"))

            i = j
            continue

        # Detect section markers (── )
        if re.match(r"^# ── .+──", line):
            flush_code()
            title = line.strip("# ─").strip()
            cells.append(make_markdown_cell(f"### {title}"))
            i += 1
            continue

        # Regular code line
        current_code.append(line)
        i += 1

    flush_code()
    return cells


def make_code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")],
    }


def make_markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")],
    }


def make_notebook(cells: list[dict], kernel: str = "python3") -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": kernel,
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _detect_packages(source: str) -> str:
    """Detect which Kailash packages are needed from import statements."""
    packages = ["polars", "plotly", "python-dotenv"]
    # Map import patterns to pip packages — covers both old (kailash_X) and
    # current (from X import) import styles used across the exercises
    pkg_map = {
        "kailash_ml": "kailash-ml",
        "from kailash_ml": "kailash-ml",
        "kailash_align": "kailash-align",
        "from kailash_align": "kailash-align",
        "from align": "kailash-align",
        "kailash_pact": "kailash-pact",
        "from kailash_pact": "kailash-pact",
        "from pact": "kailash-pact",
        "kailash_nexus": "kailash-nexus",
        "from kailash_nexus": "kailash-nexus",
        "from nexus": "kailash-nexus",
        "kailash_mcp": "kailash-mcp",
        "from kailash.mcp": "kailash",
        "from kailash.": "kailash",
        "from kailash_kaizen": "kailash-kaizen",
        "from kaizen_agents": "kaizen-agents",
        "from kaizen": "kailash-kaizen",
        "import sentence_transformers": "sentence-transformers",
        "from kailash_dataflow": "kailash-dataflow",
        "from dataflow": "kailash-dataflow",
    }
    for pattern, pkg in pkg_map.items():
        if pattern in source:
            if pkg not in packages:
                packages.append(pkg)
    return " ".join(packages)


# ── The helper files that a Colab notebook carries ──────────────────────────


def imported_modules(source: str, package: str = "") -> set[str]:
    """Every dotted name that `source` may import, at any depth.

    `from a.b import c` gives `a.b` and `a.b.c`, because `c` can be a module.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package or None)
            names |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
    return names


def shared_files(exercise_source: str) -> dict[str, str]:
    """The `shared/` files that the exercise needs: path -> text.

    Follows imports as Python does: importing `shared.data_loader` also runs
    `shared/__init__.py`.
    """
    files: dict[str, str] = {}
    to_do = imported_modules(exercise_source)
    while to_do:
        parts = to_do.pop().split(".")
        if parts[0] != "shared":
            continue
        for end in range(1, len(parts) + 1):
            module = Path(*parts[:end])
            for path in (module / "__init__.py", module.with_suffix(".py")):
                if path.as_posix() not in files and (REPO_ROOT / path).is_file():
                    text = (REPO_ROOT / path).read_text(encoding="utf-8")
                    files[path.as_posix()] = text
                    to_do |= imported_modules(text, ".".join(path.parent.parts))
    return dict(sorted(files.items()))


_HELPER_CELL = """\
# @title Helper files: run this cell. You do not need to read it.
# It saves the course's helper files in a folder named `shared`, next to this
# notebook. The exercise imports from them. If you change a file, change it
# here, run this cell again, and then run the exercise from its first cell.
import importlib
import sys
from pathlib import Path


def is_course(folder):
    return (folder / "modules/ascent01").is_dir() and (folder / "shared").is_dir()


def save_helper_files(files):
    here = Path.cwd()
    course = next((folder for folder in (here, *here.parents) if is_course(folder)), None)
    if course:
        print(f"✓ This is the course folder: using the helper files in {course / 'shared'}")
    else:
        for name, text in files.items():
            path = here / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\\n")
        print(f"✓ Saved {len(files)} helper files in {here / 'shared'}")
    # Use these files, not a copy loaded earlier or another package named `shared`.
    for name in list(sys.modules):
        if name.split(".")[0] == "shared":
            del sys.modules[name]
    sys.path.insert(0, str(course or here))
    importlib.invalidate_caches()


save_helper_files({
%s
})"""


def helper_cell_source(files: dict[str, str]) -> str:
    """The cell that saves `files` and makes Python import them."""
    for path, text in files.items():
        if "'''" in text or not text.endswith("\n"):
            raise ValueError(f"{path}: use \"\"\" instead of ''', and end the last line")
    entries = [f"\"{path}\": r'''{text}'''," for path, text in files.items()]
    return _HELPER_CELL % "\n\n".join(entries)


def make_helper_cell(files: dict[str, str]) -> dict:
    """The helper cell, folded in Colab (`cellView`) and in Jupyter."""
    cell = make_code_cell(helper_cell_source(files))
    cell["metadata"] = {"cellView": "form", "jupyter": {"source_hidden": True}}
    return cell


# ── The packages that a Colab notebook installs ─────────────────────────────

# Imports that work on every Colab machine without installing anything.
COLAB_IMPORTS = {"google", "matplotlib", "numpy", "requests", "scipy", "sklearn", "torch"}

# Import name -> pip package, for every other import. An import that is in
# neither list stops the converter: add it to the one it belongs to.
IMPORT_PACKAGES = {
    "kailash": "kailash",
    "kailash_ml": "kailash-ml",
    "kailash_align": "kailash-align",
    "kailash_mcp": "kailash-mcp",
    "dataflow": "kailash-dataflow",
    "kaizen": "kailash-kaizen",
    "kaizen_agents": "kaizen-agents",
    "nexus": "kailash-nexus",
    "pact": "kailash-pact",
    "bertopic": "bertopic",
    "catboost": "catboost",
    "dotenv": "python-dotenv",
    "fastapi": "fastapi",
    "gymnasium": "gymnasium",
    "hdbscan": "hdbscan",
    "imblearn": "imbalanced-learn",
    "lightgbm": "lightgbm",
    "lime": "lime",
    "nest_asyncio": "nest-asyncio",
    "onnxruntime": "onnxruntime",
    "plotly": "plotly",
    "polars": "polars",
    "pydantic": "pydantic",
    "sentence_transformers": "sentence-transformers",
    "shap": "shap",
    "stable_baselines3": "stable-baselines3",
    "umap": "umap-learn",
    "xgboost": "xgboost",
}

# Engines that import one more package, but only once they run.
ENGINE_PACKAGES = {
    "HyperparameterSearch": "optuna",
    "Nexus": "kailash-mcp",
    "RLTrainer": "stable-baselines3",
}

# Packages that a Kailash package imports but does not tell pip about.
UNDECLARED = {"kailash-kaizen": {"kailash-mcp"}}

# Packages outside Kailash that also get the version in uv.lock.
ALSO_PINNED = {"optuna", "sentence-transformers", "stable-baselines3"}


@lru_cache(maxsize=None)
def packages_to_pin() -> dict[str, dict]:
    """The packages that need the version in uv.lock, by name."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    return {
        package["name"]: package
        for package in lock["package"]
        if package["name"].startswith(("kailash", "kaizen")) or package["name"] in ALSO_PINNED
    }


def pin_versions(packages: set[str]) -> list[str]:
    """Fix the version of every package in `packages_to_pin` that the install brings in.

    The lessons fit the versions in uv.lock. Without a version, pip installs the
    newest one, also for a Kailash package that another one needs.
    """
    locked = packages_to_pin()
    pinned: set[str] = set()
    to_do = packages & locked.keys()
    while to_do:
        name = to_do.pop()
        pinned.add(name)
        needs = {d["name"] for d in locked[name]["dependencies"]} | UNDECLARED.get(name, set())
        to_do |= needs & (locked.keys() - pinned)
    pins = [f"{name}=={locked[name]['version']}" for name in sorted(pinned)]
    return pins + sorted(packages - locked.keys())


def colab_packages(sources: list[str]) -> list[str]:
    """What pip must install for the exercise, its helper files and its engines."""
    names = {name.split(".")[0] for text in sources for name in imported_modules(text)}
    names -= {*sys.stdlib_module_names, *COLAB_IMPORTS, "shared"}
    if unknown := names - IMPORT_PACKAGES.keys():
        raise ValueError(f"Add to IMPORT_PACKAGES or COLAB_IMPORTS: {sorted(unknown)}")
    packages = {IMPORT_PACKAGES[name] for name in names}
    for engine, package in ENGINE_PACKAGES.items():
        if any(engine in text for text in sources):
            packages.add(package)
    return pin_versions(packages)


# ── The setup cells ─────────────────────────────────────────────────────────

# `asyncio.run()` cannot start inside a notebook, which already runs an event
# loop. Most calls become `await`; this makes the others work.
_ALLOW_ASYNCIO_RUN = """

# Let asyncio.run() work inside a notebook
import nest_asyncio
nest_asyncio.apply()"""

_ASK_FOR_KEY = """

# This notebook sends questions to an AI model at OpenAI. You need your own
# OpenAI key, and OpenAI charges you for each question. To add the key:
#   1. Click the key icon on the left side of Colab.
#   2. Add a secret named OPENAI_API_KEY, with your key as its value.
#   3. Switch on "Notebook access" for it, and run this cell again.
# {without_key}
import os
from google.colab import userdata
os.environ.setdefault("DEFAULT_LLM_MODEL", "{model}")
try:
    os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
except Exception as problem:
    print(f"There is no OpenAI key ({{type(problem).__name__}}). {without_key}")"""


def needs_asyncio_run(cells: list[dict]) -> bool:
    """True if the notebook still calls asyncio.run(), or tells students to."""
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    return "asyncio.run" in code


def key_instructions(source: str) -> str:
    """How to add an OpenAI key, for an exercise that uses one."""
    if "OPENAI_API_KEY" not in source:
        return ""
    settings = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    model = re.search(r"(?m)^DEFAULT_LLM_MODEL=(\S+)$", settings)
    stops = "SystemExit" in source
    return _ASK_FOR_KEY.format(
        model=model.group(1),
        without_key=(
            "Without a key, this notebook stops near its start."
            if stops
            else "Without a key, the parts that ask the model are skipped."
        ),
    )


def jupyter_setup_cell(source: str = "", asyncio_run: bool = False) -> dict:
    packages = _detect_packages(source)
    extra = _ALLOW_ASYNCIO_RUN if asyncio_run else ""
    return make_code_cell(f"%pip install -q {packages}{extra}")


def colab_setup_cell(sources: list[str], asyncio_run: bool = False) -> dict:
    """The first cell. `sources`: the exercise, then its helper files."""
    extra = _ALLOW_ASYNCIO_RUN if asyncio_run else ""
    packages = colab_packages([*sources, extra])
    return make_code_cell(
        "# Google Colab setup: run this cell first. It takes a few minutes.\n"
        f"!pip install -q {' '.join(packages)}"
        f"{extra}{key_instructions(sources[0])}"
    )


def convert_asyncio_for_notebook(cells: list[dict]) -> list[dict]:
    """Replace asyncio.run(func()) with top-level await for notebooks."""
    converted = []
    for cell in cells:
        if cell["cell_type"] != "code":
            converted.append(cell)
            continue

        source = "".join(cell["source"])

        # Replace asyncio.run(...) with await ... — handles:
        #   asyncio.run(main())  →  await main()
        #   result = asyncio.run(func(a, b))  →  result = await func(a, b)
        #   asyncio.run(some_coroutine())  →  await some_coroutine()
        source = re.sub(
            r"(\w[\w, ]*)\s*=\s*asyncio\.run\((.+?)\)\s*$",
            r"\1 = await \2",
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r"^(\s*)asyncio\.run\((.+?)\)\s*$",
            r"\1await \2",
            source,
            flags=re.MULTILINE,
        )

        cell = {**cell, "source": [line + "\n" for line in source.split("\n")]}
        converted.append(cell)

    # Remove `import asyncio` if no cell needs it any more
    code = "".join("".join(c["source"]) for c in converted if c["cell_type"] == "code")
    if "asyncio" not in code.replace("import asyncio", ""):
        for cell in converted:
            if cell["cell_type"] == "code":
                kept = re.sub(r"import asyncio\n?", "", "".join(cell["source"]))
                cell["source"] = kept.splitlines(keepends=True)

    return converted


def exercise_cells(source: str) -> list[dict]:
    """The cells of the exercise itself, the same in both notebooks."""
    cells = py_to_cells(source)

    # Strip copyright/license from first cell (already in docstring)
    if cells and cells[0]["cell_type"] == "code":
        first_source = "".join(cells[0]["source"])
        if first_source.strip().startswith("# Copyright"):
            # Remove copyright lines from first code cell
            lines = first_source.split("\n")
            clean_lines = [
                l for l in lines if not l.startswith("# Copyright") and not l.startswith("# SPDX")
            ]
            cells[0]["source"] = [
                line + "\n" for line in "\n".join(clean_lines).strip().split("\n")
            ]

    return convert_asyncio_for_notebook(cells)


def jupyter_notebook(source: str) -> dict:
    """The notebook for the course folder."""
    cells = exercise_cells(source)
    return make_notebook([jupyter_setup_cell(source, needs_asyncio_run(cells)), *cells])


def colab_notebook(source: str) -> dict:
    """The notebook that runs alone on Google Colab."""
    cells = exercise_cells(source)
    files = shared_files(source)
    setup = colab_setup_cell([source, *files.values()], needs_asyncio_run(cells))
    helpers = [make_helper_cell(files)] if files else []
    return make_notebook([setup, *helpers, *cells])


def convert_file(py_path: Path):
    """Convert a single .py exercise to Jupyter and Colab notebooks."""
    source = py_path.read_text(encoding="utf-8")
    module_dir = py_path.parent.parent  # e.g., modules/ascent01
    name = py_path.with_suffix(".ipynb").name

    notebooks = {"notebooks": jupyter_notebook(source), "colab": colab_notebook(source)}
    for folder, notebook in notebooks.items():
        path = module_dir / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(notebook, f, indent=1)
        print(f"  {folder}: {path}")


def main():
    parser = argparse.ArgumentParser(description="Convert .py exercises to notebooks")
    parser.add_argument("file", nargs="?", help="Single .py file to convert")
    parser.add_argument("--all", action="store_true", help="Convert all modules")
    parser.add_argument("--module", help="Convert a specific module (e.g., ascent01)")
    args = parser.parse_args()

    root = REPO_ROOT / "modules"

    if args.file:
        convert_file(Path(args.file))
    elif args.module:
        local_dir = root / args.module / "local"
        if not local_dir.exists():
            print(f"No local/ directory found at {local_dir}")
            sys.exit(1)
        for py_file in sorted(local_dir.glob("ex_*.py")):
            print(f"Converting {py_file.name}...")
            convert_file(py_file)
    elif args.all:
        for module_dir in sorted(root.iterdir()):
            local_dir = module_dir / "local"
            if local_dir.exists() and list(local_dir.glob("ex_*.py")):
                print(f"\n=== {module_dir.name} ===")
                for py_file in sorted(local_dir.glob("ex_*.py")):
                    print(f"Converting {py_file.name}...")
                    convert_file(py_file)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
