# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""A Colab notebook runs alone, so it must bring everything that it needs.

These checks read files and never run an exercise, so they take seconds. They
build each notebook from its script, in memory. Only the last test looks at the
committed notebooks. It fails until they are generated again:

    python scripts/py_to_notebook.py --all

Run: uv run pytest tests/test_colab_notebooks.py -v
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from functools import lru_cache
from modulefinder import ModuleFinder
from pathlib import Path

import pytest

import scripts.py_to_notebook as generator

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULES = REPO_ROOT / "modules"
EXERCISES = [
    path.relative_to(MODULES).as_posix()
    for folder in ("local", "solutions")
    for path in sorted(MODULES.glob(f"ascent*/{folder}/ex_*.py"))
]
LOCK = {p["name"]: p for p in tomllib.loads((REPO_ROOT / "uv.lock").read_text())["package"]}
SDK = {name: p for name, p in LOCK.items() if name.startswith(("kailash", "kaizen"))}


def code_cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


@lru_cache(maxsize=None)
def parts_of(exercise: str) -> tuple[str, dict[str, str], list[str]]:
    """The setup cell, the helper files, and the cells of the exercise."""
    source = (MODULES / exercise).read_text(encoding="utf-8")
    setup, helpers, *cells = code_cells(generator.colab_notebook(source))
    assert helpers.startswith("# @title Helper files")
    call = ast.parse(helpers).body[-1].value
    return setup, ast.literal_eval(call.args[0]), cells


def installed_by(setup: str) -> dict[str, str]:
    (line,) = re.findall(r"(?m)^!pip install -q (.+)$", setup)
    return dict((package.split("==") + [""])[:2] for package in line.split())


# ── The helper files ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("exercise", EXERCISES)
def test_notebook_carries_exactly_the_files_it_imports(exercise: str, tmp_path: Path) -> None:
    _, files, _ = parts_of(exercise)
    for name, text in files.items():
        assert text.encode() == (REPO_ROOT / name).read_bytes(), name
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    finder = ModuleFinder(path=[str(tmp_path)])  # Python's own search, in these files only
    finder.run_script(str(MODULES / exercise))
    missing, maybe = finder.any_missing_maybe()
    assert not [m for m in missing + maybe if m.split(".")[0] == "shared"]
    found = {m.__file__ for name, m in finder.modules.items() if name.split(".")[0] == "shared"}
    assert found == {str(tmp_path / name) for name in files}


def run_python(program: str, folder: Path) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", program],
        cwd=folder, capture_output=True, encoding="utf-8", check=True,
    )  # fmt: skip
    return done.stdout.splitlines()


def test_helper_cell_wins_over_other_copies(tmp_path: Path) -> None:
    """An imported or installed `shared` must not hide the files in the cell,
    and running an edited cell again must replace the files in use."""
    other, work = tmp_path / "other", tmp_path / "work"
    (other / "shared").mkdir(parents=True)
    (other / "shared" / "__init__.py").write_text("VALUE = 'from elsewhere'\n")
    work.mkdir()
    cell = generator.helper_cell_source({"shared/__init__.py": "VALUE = r'from the cell\\n é'\n"})
    program = f"""
import sys
sys.path.insert(0, {str(other)!r})
import shared
print(shared.VALUE)
for cell in ({cell!r}, {cell.replace("from the", "edited in the")!r}):
    exec(cell)
    from shared import VALUE
    print(VALUE)
"""
    values = [line for line in run_python(program, work) if "✓" not in line]
    assert values == ["from elsewhere", r"from the cell\n é", r"edited in the cell\n é"]


@pytest.mark.parametrize("start", [".", "modules/ascent01/colab"])
def test_helper_cell_keeps_the_course_folders_own_files(start: str, tmp_path: Path) -> None:
    """Opened anywhere in the course folder, it must use the real `shared/`
    and leave neither a change nor a copy of it."""
    (tmp_path / "modules" / "ascent01" / "colab").mkdir(parents=True)
    own = tmp_path / "shared" / "__init__.py"
    own.parent.mkdir()
    own.write_text("VALUE = 'changed, not committed'\n")
    cell = generator.helper_cell_source(
        {"shared/__init__.py": "VALUE = 'from the cell'\n", "shared/new.py": "x = 1\n"}
    )
    lines = run_python(f"exec({cell!r})\nimport shared\nprint(shared.VALUE)", tmp_path / start)
    assert lines[-1] == "changed, not committed"
    assert own.read_text() == "VALUE = 'changed, not committed'\n"
    assert not list(tmp_path.rglob("new.py"))


@pytest.mark.parametrize("text", ["x = '''a'''\n", "x = 1"])
def test_a_helper_file_that_cannot_be_copied_exactly_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="shared/x.py"):
        generator.helper_cell_source({"shared/x.py": text})


# ── The setup cell ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("exercise", EXERCISES)
def test_notebook_installs_what_it_imports(exercise: str) -> None:
    setup, files, cells = parts_of(exercise)
    installed = installed_by(setup)
    lines = "\n".join([*cells, *files.values()])
    imported = set(re.findall(r"(?m)^\s*(?:from|import) (\w+)", lines))
    needed = {generator.IMPORT_PACKAGES[n] for n in imported & generator.IMPORT_PACKAGES.keys()}
    assert needed <= installed.keys()
    for name in installed.keys() & SDK.keys():
        assert installed[name] == SDK[name]["version"], name
        also = {d["name"] for d in SDK[name]["dependencies"]} & SDK.keys()
        assert also <= installed.keys(), f"pip would choose its own version for {name}"
    # kaizen imports kailash_mcp, but does not tell pip that it needs it.
    assert "kailash-kaizen" not in installed or "kailash-mcp" in installed
    # A package outside Kailash is pinned when the lock has it.
    for name in installed.keys() & generator.ALSO_PINNED & LOCK.keys():
        assert installed[name] == LOCK[name]["version"], name


def test_an_unknown_import_stops_the_converter() -> None:
    with pytest.raises(ValueError, match="not_a_known_package"):
        generator.colab_packages(["import os\nimport not_a_known_package\n"])


@pytest.mark.parametrize(
    "source, package",
    [
        ("from kailash_ml import HyperparameterSearch\nsearch = ____\n", "optuna"),
        ("from nexus import Nexus\napp = ____\n", "kailash-mcp"),
    ],
)
def test_engines_bring_the_package_they_use_later(source: str, package: str) -> None:
    pin = f"{package}=={LOCK[package]['version']}"
    assert pin in generator.colab_packages([source])


@pytest.mark.parametrize(
    "source", ["from stable_baselines3 import PPO\n", "from kailash_ml import RLTrainer\n"]
)
def test_reinforcement_learning_gets_the_locked_stable_baselines3(source: str) -> None:
    pin = f"stable-baselines3=={LOCK['stable-baselines3']['version']}"
    assert pin in generator.colab_packages([source])


@pytest.mark.parametrize("exercise", EXERCISES)
def test_setup_cell_explains_the_key_only_when_it_is_used(exercise: str) -> None:
    setup, _, cells = parts_of(exercise)
    assert "drive" not in setup  # no notebook may ask for access to a whole Drive
    assert ("secret named OPENAI_API_KEY" in setup) == ("OPENAI_API_KEY" in "".join(cells))


# ── The exercise ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("exercise", EXERCISES)
def test_every_cell_is_valid_python(exercise: str) -> None:
    setup, _, cells = parts_of(exercise)
    for cell in [re.sub(r"(?m)^!.*$", "", setup), *cells]:
        compile(cell, exercise, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


@pytest.mark.parametrize("exercise", EXERCISES)
def test_asyncio_works_where_the_notebook_still_uses_it(exercise: str) -> None:
    setup, _, cells = parts_of(exercise)
    code = "\n".join(cells)
    if "asyncio." in code:
        assert re.search(r"(?m)^import asyncio", code)
    assert ("nest_asyncio.apply()" in setup) == ("asyncio.run" in code)


@pytest.mark.parametrize("exercise", EXERCISES)
def test_the_course_has_every_data_file(exercise: str) -> None:
    source = (MODULES / exercise).read_text(encoding="utf-8")
    for module, name in re.findall(r"\.load\(\s*\"(ascent\w+)\",\s*\"([^\"]+)\"", source):
        assert (REPO_ROOT / "data" / module / name).is_file(), f"{module}/{name}"


# ── The committed notebooks ──────────────────────────────────────────────────


@pytest.mark.parametrize("folder", ["notebooks", "colab"])
def test_committed_notebooks_match_the_generator(folder: str) -> None:
    make = {"notebooks": generator.jupyter_notebook, "colab": generator.colab_notebook}[folder]
    fresh = {
        path.parent.parent / folder / f"{path.stem}.ipynb": make(path.read_text(encoding="utf-8"))
        for path in MODULES.glob("ascent*/local/ex_*.py")
    }
    committed = set(MODULES.glob(f"ascent*/{folder}/*.ipynb"))
    assert committed == set(fresh)
    stale = [
        str(path.relative_to(MODULES))
        for path, notebook in sorted(fresh.items())
        if json.loads(path.read_text(encoding="utf-8")) != notebook
    ]
    assert not stale, f"Run: python scripts/py_to_notebook.py --all ({len(stale)}: {stale[:3]})"
